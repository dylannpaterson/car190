"""Plot Amber CAR201 differential-color data against full-history and H5 models.

The default comparison is EP3 pass 5 relative to the EP3 pass-1 reference:
F129-F184 change versus the reference F087-F158 color. It compares the saved
full-history joint-fit predictions with predictions from the reader-compatible
H5 export; no model fit is performed here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import odr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = (
    ROOT
    / "20261117/production/pipeline_runs/relative_response/production/plots/"
    "relative_response/car201/amber_eric_v3_vs_joint_modulated_measurement_predictions.csv"
)
DEFAULT_AMBER_PHOTOMETRY = (
    ROOT / "car201_data/ambers_photometry/photometry-all-star-epochs.parquet"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "20261117/production/pipeline_runs/relative_response/analysis-figures"
)
DEFAULT_MODEL_VALIDATION = (
    ROOT
    / "20261117/production/pipeline_runs/relative_response/production/"
    "wavelength_response_bundle/final/joint_modulated_v2.validation.json"
)
DEFAULT_EFFAREA_DIR = ROOT / "external_reference_data/roman_effarea_v8_20240301"
DEFAULT_SED_POSTERIORS = ROOT / "car201_data/sed/v2/faint-posteriors-v2.h5"
DEFAULT_SED_GRID = ROOT / "car201_data/sed/v2/btsettl-spectral-grid.h5"
KEYS = ["detector", "source_id"]
DEFAULT_ANOMALY_BLUE = "F129"
DEFAULT_ANOMALY_RED = "F184"
DEFAULT_COLOR_BLUE = "F087"
DEFAULT_COLOR_RED = "F158"
REFERENCE_PASS = "ep3_pass1"
DEFAULT_TARGET_PASS = "ep3_pass5"
MODEL_COLUMN = "joint_modulated_model_delta_mag"
FULL_HISTORY_COLUMN = "saved_joint_fit_model_delta_mag"
PASS_TO_EPOCH = {
    "ep3_pass1": "r010430300100",
    "ep3_pass2": "r010430300200",
    "ep3_pass3": "r010430300300",
    "ep3_pass4": "r010430300400",
    "ep3_pass5": "r010430300500",
    "ep3_pass6": "r010430300600",
    "ep4_pass1": "r010430400100",
    "ep4_pass2": "r010430400200",
    "ep4_pass3": "r010430400300",
    "ep4_pass4": "r010430400400",
    "ep4_pass5": "r010430400500",
    "ep4_pass6": "r010430400600",
}


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--amber-photometry", type=Path, default=DEFAULT_AMBER_PHOTOMETRY)
    parser.add_argument("--model-validation", type=Path, default=DEFAULT_MODEL_VALIDATION)
    parser.add_argument("--effarea-dir", type=Path, default=DEFAULT_EFFAREA_DIR)
    parser.add_argument("--sed-posteriors", type=Path, default=DEFAULT_SED_POSTERIORS)
    parser.add_argument("--sed-grid", type=Path, default=DEFAULT_SED_GRID)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--anomaly-blue", default=DEFAULT_ANOMALY_BLUE)
    parser.add_argument("--anomaly-red", default=DEFAULT_ANOMALY_RED)
    parser.add_argument("--color-blue", default=DEFAULT_COLOR_BLUE)
    parser.add_argument("--color-red", default=DEFAULT_COLOR_RED)
    parser.add_argument("--brightness-filter", default=None)
    parser.add_argument("--uniform-ice-nm", type=float, default=None)
    parser.add_argument("--stem", default=None)
    parser.add_argument("--target-pass", default=DEFAULT_TARGET_PASS)
    parser.add_argument("--bins", type=int, default=6)
    args = parser.parse_args(argv)
    if args.brightness_filter is None:
        args.brightness_filter = args.anomaly_blue
    if args.stem is None:
        pass_slug = args.target_pass.replace("_pass", "p")
        suffix = (
            f"_uniform_{int(round(args.uniform_ice_nm))}nm"
            if args.uniform_ice_nm is not None
            else ""
        )
        args.stem = (
            f"amber_{pass_slug}_{args.anomaly_blue.lower()}_{args.anomaly_red.lower()}"
            f"_vs_{args.color_blue.lower()}_{args.color_red.lower()}_anomaly{suffix}"
        )
    return args


def _pivot_field(frame: pd.DataFrame, field: str, prefix: str) -> pd.DataFrame:
    values = frame.pivot(index=KEYS, columns="filter", values=field)
    values.columns = [f"{prefix}_{name}" for name in values.columns]
    return values


def _reference_errors(
    amber_path: Path, target_rows: pd.DataFrame, filters: tuple[str, ...]
) -> tuple[pd.DataFrame, float]:
    """Match reference magnitudes back to Amber rows to recover their errors."""
    reference_rows = target_rows[
        KEYS + ["filter", "reference_mag_obs"]
    ].drop_duplicates()
    raw = pd.read_parquet(
        amber_path,
        columns=["source_id", "sca", "filter", "mag_obs", "mag_err"],
    )
    raw = raw.loc[raw["filter"].isin(filters)].copy()
    raw["source_id"] = raw["source_id"].astype(str)
    raw["detector"] = raw["sca"].astype(str)
    raw = raw[KEYS + ["filter", "mag_obs", "mag_err"]]

    candidates = reference_rows.merge(
        raw, on=KEYS + ["filter"], how="left", validate="one_to_many"
    )
    candidates["reference_match_abs_diff"] = np.abs(
        candidates["mag_obs"] - candidates["reference_mag_obs"]
    )
    candidates = candidates.sort_values(
        ["reference_match_abs_diff", "mag_err"], na_position="last"
    ).drop_duplicates(KEYS + ["filter"], keep="first")
    matched = candidates["reference_match_abs_diff"].to_numpy(dtype=float)
    finite = np.isfinite(matched)
    if not np.all(finite):
        missing = int(np.count_nonzero(~finite))
        raise ValueError(f"Could not match {missing} Amber reference magnitudes to input rows")
    max_difference = float(np.max(matched)) if matched.size else 0.0
    if max_difference > 1.0e-5:
        raise ValueError(
            "Amber reference-magnitude/error match is not exact enough: "
            f"maximum absolute difference is {max_difference:.6g} mag"
        )

    errors = candidates.pivot(index=KEYS, columns="filter", values="mag_err")
    errors.columns = [f"referr_{name}" for name in errors.columns]
    return errors, max_difference


def _assemble_sample(
    predictions_path: Path,
    amber_path: Path,
    target_pass: str,
    anomaly_blue: str,
    anomaly_red: str,
    color_blue: str,
    color_red: str,
    brightness_filter: str,
) -> tuple[pd.DataFrame, float]:
    filters = tuple(dict.fromkeys((color_blue, color_red, anomaly_blue, anomaly_red, brightness_filter)))
    predictions = pd.read_csv(predictions_path, dtype={"source_id": str})
    required = {
        *KEYS,
        "filter",
        "pass",
        "mag_obs",
        "mag_err",
        "reference_mag_obs",
        "observed_delta_mag",
        MODEL_COLUMN,
        FULL_HISTORY_COLUMN,
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Prediction table is missing columns: {missing}")

    target = predictions.loc[
        predictions["pass"].eq(target_pass)
        & predictions["filter"].isin(filters)
    ].copy()
    if target.empty:
        raise ValueError(f"No Amber prediction rows found for {target_pass}")
    if target.duplicated(KEYS + ["filter"]).any():
        raise ValueError("Prediction table has duplicate detector/source/filter rows")

    wide = _pivot_field(target, "reference_mag_obs", "ref")
    for column, prefix in (
        ("observed_delta_mag", "obs"),
        (MODEL_COLUMN, "model"),
        (FULL_HISTORY_COLUMN, "full"),
        ("mag_err", "err"),
    ):
        wide = wide.join(_pivot_field(target, column, prefix), how="outer")

    reference_errors, maximum_reference_match_difference = _reference_errors(
        amber_path, target, filters
    )
    wide = wide.join(reference_errors, how="left")

    complete_fields = list(
        dict.fromkeys(
            [
                f"ref_{color_blue}",
                f"ref_{color_red}",
                f"ref_{brightness_filter}",
                f"obs_{anomaly_blue}",
                f"obs_{anomaly_red}",
                f"model_{anomaly_blue}",
                f"model_{anomaly_red}",
                f"full_{anomaly_blue}",
                f"full_{anomaly_red}",
                f"err_{anomaly_blue}",
                f"err_{anomaly_red}",
                f"referr_{color_blue}",
                f"referr_{color_red}",
                f"referr_{anomaly_blue}",
                f"referr_{anomaly_red}",
            ]
        )
    )
    sample = wide.dropna(subset=complete_fields).copy()
    numeric = sample[complete_fields].to_numpy(dtype=float)
    sample = sample.loc[np.all(np.isfinite(numeric), axis=1)].copy()
    sample["reference_color_mag"] = sample[f"ref_{color_blue}"] - sample[f"ref_{color_red}"]
    sample["observed_anomaly_mag"] = sample[f"obs_{anomaly_blue}"] - sample[f"obs_{anomaly_red}"]
    sample["model_anomaly_mag"] = sample[f"model_{anomaly_blue}"] - sample[f"model_{anomaly_red}"]
    sample["full_history_anomaly_mag"] = sample[f"full_{anomaly_blue}"] - sample[f"full_{anomaly_red}"]
    sample["source_brightness_mag"] = sample[f"ref_{brightness_filter}"]
    sample["sigma_color_mag"] = np.hypot(
        sample[f"referr_{color_blue}"], sample[f"referr_{color_red}"]
    )
    sample["sigma_anomaly_mag"] = np.sqrt(
        sample[f"err_{anomaly_blue}"] ** 2
        + sample[f"referr_{anomaly_blue}"] ** 2
        + sample[f"err_{anomaly_red}"] ** 2
        + sample[f"referr_{anomaly_red}"] ** 2
    )
    positive_errors = (sample["sigma_color_mag"] > 0.0) & (
        sample["sigma_anomaly_mag"] > 0.0
    )
    sample = sample.loc[positive_errors].copy()
    if sample.empty:
        raise ValueError("No complete, finite Amber/model rows remain for the plot")
    sample = sample.reset_index()
    return sample, maximum_reference_match_difference


def _weighted_bins(x, y, y_error, bin_count):
    edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, bin_count + 1)))
    if edges.size < 3:
        return []
    result = []
    assignments = np.searchsorted(edges[1:-1], x, side="right")
    for bin_index in range(edges.size - 1):
        selected = assignments == bin_index
        if bin_index == edges.size - 2:
            selected |= x == edges[-1]
        if np.count_nonzero(selected) < 2:
            continue
        local_x = x[selected]
        local_y = y[selected]
        local_error = y_error[selected]
        weights = 1.0 / local_error**2
        mean = float(np.sum(weights * local_y) / np.sum(weights))
        effective_n = float(np.sum(weights) ** 2 / np.sum(weights**2))
        scatter2 = float(np.sum(weights * (local_y - mean) ** 2) / np.sum(weights))
        standard_error = np.sqrt(max(scatter2, 0.0) / effective_n)
        result.append(
            {
                "x": float(np.average(local_x, weights=weights)),
                "y": mean,
                "three_sigma": 3.0 * standard_error,
                "count": int(np.count_nonzero(selected)),
            }
        )
    return result


def _fit_odr(x, y, x_error, y_error):
    def line(parameters, color):
        return parameters[0] * color + parameters[1]

    data = odr.RealData(x, y, sx=x_error, sy=y_error)
    fit = odr.ODR(
        data,
        odr.Model(line),
        beta0=[0.0, float(np.median(y))],
        maxit=1000,
    ).run()
    if fit.info > 4 or np.any(~np.isfinite(fit.beta)):
        raise RuntimeError(f"ODR did not converge: {fit.stopreason}")
    return fit


def _evaluate_uniform_ice_h5(
    sample: pd.DataFrame,
    h5_path: Path,
    amber_path: Path,
    effarea_dir: Path,
    sed_posteriors_path: Path,
    sed_grid_path: Path,
    target_pass: str,
    anomaly_blue: str,
    anomaly_red: str,
    ice_thickness_nm: float,
) -> np.ndarray:
    """Evaluate reader H5 delta_mag(blue) - delta_mag(red) at uniform thickness vs 0 nm."""
    import sys
    import h5py

    pipeline_dir = str(Path(__file__).resolve().parent)
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    import fit_car201_zane_star_reflectance_modulation as stellar

    if target_pass not in PASS_TO_EPOCH:
        raise ValueError(f"Unsupported target_pass for uniform-ice evaluation: {target_pass}")
    epoch_id = PASS_TO_EPOCH[target_pass]

    amber = pd.read_parquet(
        amber_path,
        columns=["source_id", "sca", "filter", "epoch", "x_pixel", "y_pixel"],
    )
    amber = amber.loc[
        amber["epoch"].eq(epoch_id) & amber["filter"].isin((anomaly_blue, anomaly_red))
    ].copy()
    amber["source_id"] = amber["source_id"].astype(str)
    amber["detector"] = amber["sca"].astype(str)
    amber = amber.drop_duplicates(KEYS + ["filter"])
    piv_x = amber.pivot(index=KEYS, columns="filter", values="x_pixel").add_prefix("x_")
    piv_y = amber.pivot(index=KEYS, columns="filter", values="y_pixel").add_prefix("y_")
    coords = sample[KEYS].merge(piv_x.reset_index(), on=KEYS, how="left").merge(
        piv_y.reset_index(), on=KEYS, how="left"
    )
    if coords[[f"x_{anomaly_blue}", f"y_{anomaly_blue}", f"x_{anomaly_red}", f"y_{anomaly_red}"]].isna().any().any():
        raise ValueError("Missing pixel coordinates for uniform-ice evaluation")

    with h5py.File(h5_path, "r") as handle:
        w_h5 = handle["reflectance/wavelength_nm"][:].astype(float)
        n_h5 = handle["film/n"][:].astype(float)
        k_h5 = handle["film/kappa"][:].astype(float)
        b_h5 = handle["film/b"][:].astype(complex)
        mean_r = handle["reflectance/mean"][:].astype(complex)
        modes = handle["reflectance/modes"][:].astype(complex)
        sca = handle["superpixels/sca"][:]
        row = handle["superpixels/row"][:]
        col = handle["superpixels/col"][:]
        tile_mask = (row % 16 == 0) & (col % 16 == 0)
        amps = handle["reflectance/amplitudes"][tile_mask].astype(complex)
        scas_t = sca[tile_mask].astype(int)
        trows = (row[tile_mask] // 16).astype(int)
        tcols = (col[tile_mask] // 16).astype(int)

    r_all = mean_r[None, :] + amps @ modes
    rho = np.abs(r_all)
    phi = np.angle(r_all)
    abs_b = np.abs(b_h5)[None, :]
    arg_b = np.angle(b_h5)[None, :]
    k_wave = (2.0 * np.pi * n_h5 / w_h5)[None, :]
    ka_wave = (2.0 * np.pi * k_h5 / w_h5)[None, :]
    atten = np.exp(-2.0 * ka_wave * ice_thickness_nm)
    g_d = phi + 2.0 * k_wave * ice_thickness_nm + arg_b
    g_0 = phi + arg_b
    s_d = (1.0 - rho**2) * atten / (
        1.0 + (abs_b * rho * atten) ** 2 + 2.0 * abs_b * rho * atten * np.cos(g_d)
    )
    s_0 = (1.0 - rho**2) / (1.0 + (abs_b * rho) ** 2 + 2.0 * abs_b * rho * np.cos(g_0))
    tile_lookup = {
        (int(s), int(r), int(c)): i
        for i, (s, r, c) in enumerate(zip(scas_t, trows, tcols))
    }

    w_sed = np.arange(475.0, 2350.1, 5.0)
    sed_post = stellar.load_sed_posteriors(sed_posteriors_path)
    unique_ids = sample["source_id"].unique().tolist()
    photon_shapes, _, fallbacks = stellar.reconstruct_sed_photon_shapes(
        unique_ids, sed_post, sed_grid_path, w_sed
    )
    if fallbacks:
        raise ValueError(f"Unexpected nearest-grid SED fallbacks: {fallbacks}")
    id_to_sed = {sid: i for i, sid in enumerate(unique_ids)}

    s_d_sed = np.array([np.interp(w_sed, w_h5, s_d[i]) for i in range(s_d.shape[0])])
    s_0_sed = np.array([np.interp(w_sed, w_h5, s_0[i]) for i in range(s_0.shape[0])])
    quad = np.full_like(w_sed, 5.0)
    quad[0] = quad[-1] = 2.5

    ea_sed: dict[int, dict[str, np.ndarray]] = {}
    for s_num in range(1, 19):
        df = pd.read_csv(
            effarea_dir / f"Roman_effarea_v8_SCA{s_num:02d}_20240301.ecsv",
            comment="#",
            skipinitialspace=True,
        )
        w_ea = df["Wave"].to_numpy(dtype=float) * 1000.0
        ea_sed[s_num] = {
            fl: np.interp(w_sed, w_ea, df[fl].to_numpy(dtype=float), left=0.0, right=0.0)
            for fl in (anomaly_blue, anomaly_red)
        }

    dm_blue = np.empty(len(sample), dtype=float)
    dm_red = np.empty(len(sample), dtype=float)
    for idx in range(len(sample)):
        s_num = int(str(coords.at[idx, "detector"])[3:])
        sed = photon_shapes[id_to_sed[str(coords.at[idx, "source_id"])]]
        for fl, out in ((anomaly_blue, dm_blue), (anomaly_red, dm_red)):
            tc = int(np.clip(np.floor(float(coords.at[idx, f"x_{fl}"]) / 256.0), 0, 15))
            tr = int(np.clip(np.floor(float(coords.at[idx, f"y_{fl}"]) / 256.0), 0, 15))
            ti = tile_lookup[(s_num, tr, tc)]
            w = ea_sed[s_num][fl] * sed * quad
            out[idx] = -2.5 * np.log10(np.dot(w, s_d_sed[ti]) / np.dot(w, s_0_sed[ti]))
    return dm_blue - dm_red


def _plot(
    sample,
    output_dir: Path,
    stem: str,
    target_pass: str,
    bins: int,
    anomaly_blue: str,
    anomaly_red: str,
    color_blue: str,
    color_red: str,
    brightness_filter: str,
    uniform_ice_nm: float | None = None,
):
    x = sample["reference_color_mag"].to_numpy(dtype=float)
    y = sample["observed_anomaly_mag"].to_numpy(dtype=float)
    model_y = sample["model_anomaly_mag"].to_numpy(dtype=float)
    full_history_y = sample["full_history_anomaly_mag"].to_numpy(dtype=float)
    x_error = sample["sigma_color_mag"].to_numpy(dtype=float)
    y_error = sample["sigma_anomaly_mag"].to_numpy(dtype=float)
    brightness = sample["source_brightness_mag"].to_numpy(dtype=float)

    fit = _fit_odr(x, y, x_error, y_error)
    weights = 1.0 / y_error**2

    def comparison_metrics(prediction):
        residual = y - prediction
        offset = float(np.sum(weights * residual) / np.sum(weights))
        chi2 = float(np.sum(weights * (residual - offset) ** 2))
        chi2_raw = float(np.sum(weights * residual**2))
        dof = max(1, len(sample) - 1)
        return offset, chi2 / dof, chi2_raw / dof

    h5_offset, h5_reduced_chi2, h5_reduced_chi2_raw = comparison_metrics(model_y)
    full_offset, full_reduced_chi2, full_reduced_chi2_raw = comparison_metrics(full_history_y)
    model_difference_mmag = 1000.0 * (full_history_y - model_y)
    model_difference_summary = {
        "median_mmag": float(np.median(model_difference_mmag)),
        "mean_mmag": float(np.mean(model_difference_mmag)),
        "rms_mmag": float(np.sqrt(np.mean(model_difference_mmag**2))),
        "p95_absolute_mmag": float(np.quantile(np.abs(model_difference_mmag), 0.95)),
        "max_absolute_mmag": float(np.max(np.abs(model_difference_mmag))),
    }
    binned = _weighted_bins(x, y, y_error, bins)

    figure, axis = plt.subplots(figsize=(12.5, 7.6))
    points = axis.scatter(
        x,
        y,
        c=brightness,
        cmap="cool_r",
        s=9,
        alpha=0.38,
        linewidths=0,
        rasterized=True,
        label="Amber observed data",
        zorder=2,
    )
    if uniform_ice_nm is not None:
        uniform_y = sample["uniform_ice_anomaly_mag"].to_numpy(dtype=float)
        u_offset, u_chi2_after, u_chi2_raw = comparison_metrics(uniform_y)
        axis.scatter(
            x,
            uniform_y,
            color="#2b6e1f",
            s=11,
            alpha=0.62,
            linewidths=0,
            rasterized=True,
            label=f"Reader H5 (uniform {uniform_ice_nm:.0f} nm ice vs 0 nm)",
            zorder=3,
        )
    else:
        axis.scatter(
            x,
            model_y,
            color="#13851b",
            s=11,
            alpha=0.60,
            linewidths=0,
            rasterized=True,
            label="Reader H5 (rank-one history export)",
            zorder=3,
        )
        axis.scatter(
            x,
            full_history_y,
            color="#df7810",
            marker="x",
            s=13,
            alpha=0.58,
            linewidths=0.7,
            rasterized=True,
            label="Saved joint fit (full tile histories)",
            zorder=4,
        )
    line_x = np.linspace(float(np.min(x)), float(np.max(x)), 200)
    slope, intercept = fit.beta
    slope_error, intercept_error = fit.sd_beta
    axis.plot(
        line_x,
        slope * line_x + intercept,
        color="black",
        linewidth=1.8,
        label=(
            f"ODR data fit (slope: {slope:+.4f} ± {slope_error:.4f}, "
            f"offset: {1000.0 * intercept:+.1f} ± {1000.0 * intercept_error:.1f} mmag)"
        ),
        zorder=5,
    )
    if binned:
        bin_x = np.asarray([item["x"] for item in binned])
        bin_y = np.asarray([item["y"] for item in binned])
        bin_error = np.asarray([item["three_sigma"] for item in binned])
        axis.errorbar(
            bin_x,
            bin_y,
            yerr=bin_error,
            fmt="o-",
            color="#f01818",
            markerfacecolor="#f01818",
            markeredgecolor="#f01818",
            linewidth=1.4,
            markersize=6,
            capsize=3,
            label="Inverse-variance bin mean ±3σ",
            zorder=6,
        )
    axis.axhline(0.0, color="0.4", linestyle="--", linewidth=1.0, zorder=1)
    axis.set_xlim(-2.0, 2.0)
    axis.set_ylim(-0.15, 0.15)
    axis.set_xlabel(
        rf"Reference color: $m_{{{color_blue}}}-m_{{{color_red}}}$ (EP3 pass 1; mag)",
        fontsize=12,
    )
    axis.set_ylabel(
        rf"Differential anomaly: $\Delta(m_{{{anomaly_blue}}}-m_{{{anomaly_red}}})$ "
        f"({target_pass.replace('_', ' ').upper().replace('PASS', 'pass ')} − EP3 pass 1; mag)",
        fontsize=12,
    )
    axis.grid(True, alpha=0.22)
    axis.legend(loc="upper right", fontsize=9, framealpha=0.94)
    if uniform_ice_nm is not None:
        stats_text = (
            f"Uniform {uniform_ice_nm:.0f} nm (Reader H5):\n"
            f"Model median: {1000.0 * float(np.median(uniform_y)):+.2f} mmag\n"
            f"Weighted offset (data−model): {1000.0 * u_offset:+.2f} mmag\n"
            f"χ²ν (raw / after offset): {u_chi2_raw:.2f} / {u_chi2_after:.2f}"
        )
    else:
        stats_text = (
            f"Reader H5: offset {1000.0 * h5_offset:+.2f} mmag; "
            f"χ²ν {h5_reduced_chi2:.2f}\n"
            f"Full histories: offset {1000.0 * full_offset:+.2f} mmag; "
            f"χ²ν {full_reduced_chi2:.2f}\n"
            f"Full−H5 anomaly: RMS {model_difference_summary['rms_mmag']:.2f} mmag"
        )
    axis.text(
        0.018,
        0.968,
        stats_text,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "white", "edgecolor": "0.7", "alpha": 0.94},
        zorder=7,
    )
    colorbar = figure.colorbar(points, ax=axis, pad=0.025)
    colorbar.set_label(
        rf"Source brightness: reference $m_{{{brightness_filter}}}$ (mag)", fontsize=11
    )

    if uniform_ice_nm is not None:
        subtitle_line = (
            f"2026-11-17 joint modulated H5 evaluated at uniform {uniform_ice_nm:.0f} nm ice vs 0 nm; "
            f"{len(sample):,} matched stars"
        )
        footer_text = (
            f"Per-star BT-Settl SEDs and detector-specific Roman v8 effective areas evaluated at uniform "
            f"{uniform_ice_nm:.0f} nm ice on each star's SCA/tile."
        )
    else:
        subtitle_line = (
            f"2026-11-17 joint fit: full histories vs reader-H5 export; "
            f"{len(sample):,} matched stars (in-sample)"
        )
        footer_text = (
            "Saved fit retains independent per-tile histories on its native 5-nm grid; "
            "the reader H5 uses a rank-one history export on its 1-nm grid."
        )

    figure.suptitle(
        f"Amber CAR201 differential-color anomaly: {anomaly_blue}−{anomaly_red} | {target_pass} vs EP3 pass 1\n"
        + subtitle_line,
        fontsize=14,
        y=0.985,
    )
    figure.tight_layout(rect=(0.015, 0.025, 0.99, 0.915))
    figure.text(
        0.5,
        0.008,
        footer_text,
        ha="center",
        fontsize=8,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    figure.savefig(png_path, dpi=200, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)

    summary = {
        "target_pass": target_pass,
        "reference_pass": REFERENCE_PASS,
        "reference_color": f"{color_blue} - {color_red}",
        "anomaly": f"observed/model delta({anomaly_blue}) - delta({anomaly_red})",
        "source_brightness": f"reference {brightness_filter} magnitude",
        "model": "2026-11-17 joint CAR190 + Amber fit",
        "uniform_ice_nm": float(uniform_ice_nm) if uniform_ice_nm is not None else None,
        "reader_h5_prediction_column": MODEL_COLUMN,
        "full_history_prediction_column": FULL_HISTORY_COLUMN,
        "full_history_source": (
            "saved joint_fit.npz predictions before unchanged-reader H5 packaging; "
            "independent per-tile histories"
        ),
        "sample_size": int(len(sample)),
        "odr_slope": float(slope),
        "odr_slope_standard_error": float(slope_error),
        "odr_intercept_mag": float(intercept),
        "odr_intercept_standard_error_mag": float(intercept_error),
        "model_comparisons": {
            "reader_h5_rank_one_history_export": {
                "weighted_data_minus_model_offset_mag": h5_offset,
                "weighted_data_minus_model_offset_mmag": 1000.0 * h5_offset,
                "reduced_chi2_raw": h5_reduced_chi2_raw,
                "reduced_chi2_after_fitted_offset": h5_reduced_chi2,
            },
            "saved_fit_full_tile_histories": {
                "weighted_data_minus_model_offset_mag": full_offset,
                "weighted_data_minus_model_offset_mmag": 1000.0 * full_offset,
                "reduced_chi2_raw": full_reduced_chi2_raw,
                "reduced_chi2_after_fitted_offset": full_reduced_chi2,
            },
        },
        "full_history_minus_h5_differential_anomaly": model_difference_summary,
        "chi2_degrees_of_freedom": int(max(1, len(sample) - 1)),
        "bin_count_requested": int(bins),
        "bin_count_used": int(len(binned)),
        "output_png": str(png_path),
        "output_pdf": str(pdf_path),
    }
    if uniform_ice_nm is not None:
        summary["model_comparisons"][f"reader_h5_uniform_{int(round(uniform_ice_nm))}nm"] = {
            "model_median_mmag": 1000.0 * float(np.median(uniform_y)),
            "weighted_data_minus_model_offset_mag": u_offset,
            "weighted_data_minus_model_offset_mmag": 1000.0 * u_offset,
            "reduced_chi2_raw": u_chi2_raw,
            "reduced_chi2_after_fitted_offset": u_chi2_after,
        }
    return summary, png_path, pdf_path


def main(argv=None):
    args = _parse_args(argv)
    validation = json.loads(args.model_validation.read_text())
    sample, reference_match_difference = _assemble_sample(
        args.predictions,
        args.amber_photometry,
        args.target_pass,
        anomaly_blue=args.anomaly_blue,
        anomaly_red=args.anomaly_red,
        color_blue=args.color_blue,
        color_red=args.color_red,
        brightness_filter=args.brightness_filter,
    )
    if args.uniform_ice_nm is not None:
        sample["uniform_ice_anomaly_mag"] = _evaluate_uniform_ice_h5(
            sample=sample,
            h5_path=Path(validation["output"]),
            amber_path=args.amber_photometry,
            effarea_dir=args.effarea_dir,
            sed_posteriors_path=args.sed_posteriors,
            sed_grid_path=args.sed_grid,
            target_pass=args.target_pass,
            anomaly_blue=args.anomaly_blue,
            anomaly_red=args.anomaly_red,
            ice_thickness_nm=args.uniform_ice_nm,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary, png_path, pdf_path = _plot(
        sample,
        args.output_dir,
        args.stem,
        args.target_pass,
        args.bins,
        anomaly_blue=args.anomaly_blue,
        anomaly_red=args.anomaly_red,
        color_blue=args.color_blue,
        color_red=args.color_red,
        brightness_filter=args.brightness_filter,
        uniform_ice_nm=args.uniform_ice_nm,
    )
    summary.update(
        {
            "predictions_input": str(args.predictions.resolve()),
            "amber_photometry_input": str(args.amber_photometry.resolve()),
            "model_validation_input": str(args.model_validation.resolve()),
            "reference_magnitude_max_match_difference_mag": reference_match_difference,
        }
    )
    summary["model_h5"] = validation["output"]
    summary["model_h5_sha256"] = validation["output_sha256"]
    summary["reader_h5_limitations"] = validation.get("outstanding_limitations", [])
    sample_path = args.output_dir / f"{args.stem}_stars.csv"
    summary_path = args.output_dir / f"{args.stem}_summary.json"
    sample.to_csv(sample_path, index=False)
    summary["sample_csv"] = str(sample_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Matched stars: {len(sample):,}")
    for label, values in summary["model_comparisons"].items():
        print(
            f"{label}: offset {values['weighted_data_minus_model_offset_mmag']:+.2f} mmag; "
            f"reduced chi2 (raw / after offset) {values['reduced_chi2_raw']:.2f} / {values['reduced_chi2_after_fitted_offset']:.2f}"
        )
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")
    print(f"Wrote {sample_path}")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
