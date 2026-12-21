"""Export machine-readable CSV datasets for every table and figure in the paper.

Run from the repository root:
    .venv/bin/python docs/export_paper_data.py --run-root 20261216/full_tmm_pipeline_v2

Writes 1-to-1 named CSV files plus README.md under docs/paper_data/.
Raw star-by-star CAR201 photometry catalogs are not exported; Figure 6 exports
only the plotted per-visit summary percentiles and model curves.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path[:0] = [
    str(DOCS),
    str(DOCS / "figures"),
    str(ROOT / "wfi_pipeline"),
    str(ROOT / "archive/exploratory/legacy_root_scripts"),
]

import generate_paper_figures as figgen  # noqa: E402
import paper_run_paths  # noqa: E402

RCS_ORIGIN_UTC = "2026-09-12T01:25:50.714+00:00"
FILTERS = ("F062", "F087", "F106", "F129", "F158", "F184", "F146", "F213")
LED_FILTERS = ("F062", "F087", "F106", "F129", "F158", "F184")
LED_CENTERS_NM = (623.521, 852.803, 1038.585, 1269.758, 1481.241, 1670.169)


def utc_iso_from_days(days: np.ndarray) -> list[str]:
    origin = datetime.fromisoformat(RCS_ORIGIN_UTC)
    return [
        (origin + timedelta(days=float(d))).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        for d in np.asarray(days, dtype=float)
    ]


def export_figure_01(out_dir: Path) -> None:
    from astropy.table import Table
    import fit_car201_zane_star_reflectance_modulation as stellar

    # 1a: LED spectra (5%-of-peak cutoff)
    led_table = Table.read(
        ROOT / "external_reference_data/WFI_RCS_LEDP_spectral_energy_distribution.ecsv"
    )
    led_bands = np.asarray(led_table["RCSLEDBand"], dtype=int)
    led_wave = np.asarray(led_table["RCSLEDSpectrumWavelength"], dtype=float)
    led_output = np.asarray(led_table["RCSLEDSpectrumRelativeOutput"], dtype=float)
    rows_1a = []
    for led in range(1, 7):
        sel = led_bands == led
        order = np.argsort(led_wave[sel])
        w = led_wave[sel][order]
        o = led_output[sel][order]
        peak = float(np.max(o))
        use = o >= 0.05 * peak
        for wi, oi in zip(w[use], o[use], strict=True):
            rows_1a.append({
                "led": led,
                "nominal_filter": LED_FILTERS[led - 1],
                "led_center_nm": LED_CENTERS_NM[led - 1],
                "wavelength_nm": float(wi),
                "relative_output_over_peak": float(oi / peak),
            })
    pd.DataFrame(rows_1a).to_csv(out_dir / "figure_01a_rcs_led_spectra.csv", index=False)

    # 1b: WFI02 effective areas (raw and peak-normalized)
    eff = pd.read_csv(
        ROOT / "external_reference_data/roman_effarea_v8_20240301/Roman_effarea_v8_SCA02_20240301.ecsv",
        comment="#",
        skipinitialspace=True,
    )
    df_1b = pd.DataFrame({"wavelength_nm": np.asarray(eff["Wave"], dtype=float) * 1000.0})
    for band in FILTERS:
        vals = np.asarray(eff[band], dtype=float)
        df_1b[f"{band}_area_m2"] = vals
        df_1b[f"{band}_over_peak"] = vals / float(np.max(vals))
    df_1b.to_csv(out_dir / "figure_01b_wfi02_effective_areas.csv", index=False)

    # 1c: Example K-type star reconstructed photon SED
    star_id = "2128134408017300864"
    wave_nm = np.arange(480.0, 2700.1, 5.0)
    sed_post = stellar.load_sed_posteriors(ROOT / "car201_data/sed/v2/faint-posteriors-v2.h5")
    photon_shape, params, fallback = stellar.reconstruct_sed_photon_shapes(
        [star_id], sed_post, ROOT / "car201_data/sed/v2/btsettl-spectral-grid.h5", wave_nm
    )
    if fallback:
        raise ValueError(f"Unexpected SED fallback: {fallback}")
    spec = np.asarray(photon_shape[0], dtype=float)
    pd.DataFrame({
        "gaia_dr3_source_id": star_id,
        "teff_k": float(params[0, 0]),
        "logg_cgs": float(params[0, 1]),
        "wavelength_nm": wave_nm,
        "photon_sed_over_peak": spec / float(np.max(spec)),
    }).to_csv(out_dir / "figure_01c_example_star_photon_sed.csv", index=False)


def export_figure_02(out_dir: Path) -> None:
    frame = figgen.raw_corrected_comparison_frame()
    df = pd.DataFrame({
        "detector": "WFI02",
        "tile_id": 135,
        "led": frame["led_corrected"].astype(int),
        "nominal_filter": [LED_FILTERS[int(x) - 1] for x in frame["led_corrected"]],
        "program": frame["program_corrected"].astype(int),
        "repeat": frame["repeat_corrected"].astype(int),
        "group": frame["group"].astype(int),
        "utc": frame["exposure_start_time_corrected"],
        "days_since_t0": frame["days_corrected"].astype(float),
        "n_pair_valid": frame["n_pair_valid_corrected"].astype(int),
        "raw_mean_millilog": frame["raw_mean_milli"].astype(float),
        "corrected_mean_millilog": frame["corrected_mean_milli"].astype(float),
        "correction_delta_millilog": frame["correction_delta_milli"].astype(float),
    }).sort_values(["led", "days_since_t0"]).reset_index(drop=True)
    df.to_csv(out_dir / "figure_02_wfi02_tile135_raw_vs_corrected.csv", index=False)


def export_figure_03(out_dir: Path) -> None:
    production = figgen.PRODUCTION_ROOT / "wfi02"
    warm_path = figgen.warmup_root(figgen.PRODUCTION_ROOT, figgen.DETECTOR) / "fits/tile_135/constant_rate_map.npz"
    rcs_path = production / figgen.FIT_SUBDIR / "fits/tile_135/posterior_samples.npz"
    joint_path = (
        production / figgen.FIT_SUBDIR
        / "experiments/car190_amber_joint_2day_reader_compatible_current_gray_v2/joint_weekly_ice_fit.npz"
    )
    rcs_days, rcs_d, rcs_r, resets = figgen.load_tile_history(rcs_path)
    warm_days, warm_d, warm_r, _ = figgen.load_tile_history(
        warm_path, constant_rate=True, fallback_days=rcs_days, fallback_resets=resets
    )
    with np.load(joint_path, allow_pickle=False) as arc:
        joint_days = np.asarray(arc["times"], dtype=float)
        joint_d = np.asarray(arc["fitted_thickness_nm"], dtype=float)[figgen.TILE]
    joint_r = np.empty_like(joint_d)
    segs_j = np.searchsorted(resets, joint_days, side="right")
    for seg in np.unique(segs_j):
        use = segs_j == seg
        joint_r[use] = np.gradient(joint_d[use], joint_days[use])

    rows = []
    for label, d_arr, th_arr, r_arr in (
        ("constant_rate_preliminary", warm_days, warm_d, warm_r),
        ("rcs_only_tmm", rcs_days, rcs_d, rcs_r),
        ("joint_rcs_stellar", joint_days, joint_d, joint_r),
    ):
        segs = np.searchsorted(resets - 1e-9, d_arr, side="right") + 1
        utcs = utc_iso_from_days(d_arr)
        for day, utc, seg, th, rt in zip(d_arr, utcs, segs, th_arr, r_arr, strict=True):
            rows.append({
                "model": label,
                "segment": int(seg),
                "days_since_t0": float(day),
                "utc": utc,
                "ice_thickness_nm": float(th),
                "deposition_rate_nm_day": float(rt),
            })
    pd.DataFrame(rows).to_csv(out_dir / "figure_03_wfi02_tile135_ice_history.csv", index=False)


def export_figure_04_and_table_09(out_dir: Path) -> None:
    from experiment_joint_wfi01_fixed_ice import LedModel
    import plot_joint_amber_car190_detailed as plotter
    from support_aligned_modulation import effective_area_support

    relative_root = figgen.PRODUCTION_ROOT / "wfi02" / figgen.FIT_SUBDIR
    joint_root = relative_root / "experiments/car190_amber_joint_2day_reader_compatible_current_gray_v2"
    warm_path = figgen.warmup_root(figgen.PRODUCTION_ROOT, figgen.DETECTOR) / "fits/tile_135/constant_rate_map.npz"
    rcs_only = pd.read_csv(relative_root / "fits/tile_135/tile_group_predictions.csv").sort_values("group")
    with np.load(relative_root / "fits/tile_135/posterior_samples.npz", allow_pickle=False) as post:
        post_days = np.asarray(post["observation_days"], dtype=float)
        post_led = np.asarray(post["observation_led"], dtype=int)
        resets = (
            np.asarray(post["reset_event_days"], dtype=float).reshape(-1)
            if "reset_event_days" in post
            else np.asarray(post["ice_reset_days"], dtype=float).reshape(-1)
        )
    with np.load(warm_path, allow_pickle=False) as warm:
        warm_days = post_days
        warm_led = post_led
        warm_pred = np.asarray(warm["_map_least_squares_prediction"], dtype=float).reshape(-1)
    np.testing.assert_array_equal(rcs_only["led"].to_numpy(int), warm_led)
    np.testing.assert_allclose(rcs_only["days"], warm_days, rtol=0, atol=1e-10)

    with np.load(joint_root / "joint_weekly_ice_fit.npz", allow_pickle=False) as jf:
        times = np.asarray(jf["times"], dtype=float)
        thickness = np.asarray(jf["fitted_thickness_nm"], dtype=float)
        theta = np.asarray(jf["shared_parameters"], dtype=float)
    area_path = ROOT / "external_reference_data/roman_effarea_v8_20240301/Roman_effarea_v8_SCA02_20240301.ecsv"
    joint_summary = json.loads((joint_root / "summary.json").read_text())
    with h5py.File(figgen.LED_QUADRATURE_H5, "r") as arc:
        led_wave_nm = np.asarray(arc["led_bands/wavelength_nm"][()], dtype=float)
        led_weights = np.asarray(arc["led_bands/weight"][()], dtype=float)
    led_model = LedModel(
        effective_area_support(area_path),
        detector="WFI02",
        relative_response_root=relative_root,
        optical_cache_root=Path(joint_summary["optical_cache_root"]),
        led_wavelength_nm=led_wave_nm,
        led_weights=led_weights,
    )
    joint_rows, _ = plotter.predict_car190(led_model, theta, times, thickness)

    # Table 9: WFI02 RCS likelihood by LED
    t9_rows = []
    for led_num, tile_items in enumerate(led_model.bands, start=1):
        rcs_chi2 = 0.0
        jnt_chi2 = 0.0
        n_grp = 0
        for tile, item in enumerate(tile_items):
            obs_g = np.asarray(item[7], dtype=float)
            err_g = np.asarray(item[8], dtype=float)
            days_g = np.asarray(item[9], dtype=float)
            rcs_g = np.asarray(item[6], dtype=float)
            sub = joint_rows.loc[(joint_rows["led"] == led_num) & (joint_rows["tile"] == tile)].sort_values("day")
            jnt_g = sub["predicted"].to_numpy(float)
            rcs_chi2 += float(np.sum(((rcs_g - obs_g) / err_g) ** 2))
            jnt_chi2 += float(np.sum(((jnt_g - obs_g) / err_g) ** 2))
            n_grp += len(days_g) - 1
        t9_rows.append({
            "led": led_num,
            "filter": LED_FILTERS[led_num - 1],
            "n_nonreference_tile_groups": n_grp,
            "rcs_only_weighted_chi2_per_group": rcs_chi2 / n_grp,
            "joint_weighted_chi2_per_group": jnt_chi2 / n_grp,
            "delta_mean_log_likelihood_joint_minus_rcs_only_per_group": 0.5 * (rcs_chi2 - jnt_chi2) / n_grp,
        })
    pd.DataFrame(t9_rows).to_csv(out_dir / "table_09_wfi02_rcs_likelihood_by_led.csv", index=False)

    # Figure 4: WFI02 tile 135 RCS model/data/residuals
    joint_tile = joint_rows.loc[joint_rows["tile"] == figgen.TILE]
    joint_pred = np.empty_like(warm_pred)
    obs = rcs_only["observed_log_change"].to_numpy(float)
    rcs_pred = rcs_only["model_log_change"].to_numpy(float)
    sigma = np.empty_like(obs)
    for led in range(1, 7):
        sub = joint_tile.loc[joint_tile["led"] == led].sort_values("day")
        use = rcs_only["led"].to_numpy(int) == led
        joint_pred[use] = sub["predicted"].to_numpy(float)
        sigma[use] = np.asarray(led_model.bands[led - 1][figgen.TILE][8], dtype=float)

    segs = np.searchsorted(resets - 1e-9, warm_days, side="right") + 1
    df_f4 = pd.DataFrame({
        "detector": "WFI02",
        "tile_id": 135,
        "led": rcs_only["led"].to_numpy(int),
        "nominal_filter": [LED_FILTERS[int(x) - 1] for x in rcs_only["led"]],
        "segment": segs.astype(int),
        "days_since_t0": warm_days,
        "utc": utc_iso_from_days(warm_days),
        "observed_millilog": obs * 1000.0,
        "effective_sigma_millilog": sigma * 1000.0,
        "preliminary_model_millilog": warm_pred * 1000.0,
        "rcs_only_model_millilog": rcs_pred * 1000.0,
        "joint_model_millilog": joint_pred * 1000.0,
        "rcs_only_residual_millilog": (obs - rcs_pred) * 1000.0,
        "joint_residual_millilog": (obs - joint_pred) * 1000.0,
    }).sort_values(["led", "days_since_t0"]).reset_index(drop=True)
    df_f4.to_csv(out_dir / "figure_04_wfi02_tile135_rcs_model_data.csv", index=False)


def export_figure_05_and_tables_05_06_A2(run_root: Path, out_dir: Path) -> None:
    import plot_joint_modulated_ice_trends as trends
    import plot_wfi_full_focal_plane_rates as focal

    bundle = trends.load_joint_modulated_plot_bundle(figgen.MODULATED_BUNDLE)
    reset_days, _ = trends._reset_metadata(bundle)
    days = np.asarray(bundle["observation_days"], dtype=float).reshape(-1)
    thickness = np.asarray(bundle["tile_ice_thickness"], dtype=float)
    rates = np.asarray(bundle["tile_instantaneous_rate_nm_day"], dtype=float)
    det_ids = np.asarray(bundle["detectors"]).astype(str)
    tile_ids = np.asarray(bundle["tile_ids"], dtype=int)
    tile_rows = np.asarray(bundle["tile_rows"], dtype=int)
    tile_cols = np.asarray(bundle["tile_cols"], dtype=int)

    seg1 = np.flatnonzero(days < reset_days[0] - 1e-9)
    seg2 = np.flatnonzero((days >= reset_days[0] - 1e-9) & (days < reset_days[1] - 1e-9))
    seg3 = np.flatnonzero((days >= reset_days[1] - 1e-9) & (days < reset_days[2] - 1e-9))
    seg4 = np.flatnonzero(days >= reset_days[2] - 1e-9)

    # Figure 5: 4,608 tiles x 3 segment-end thicknesses
    f5_rows = []
    for det in focal.SCAS:
        sel = np.flatnonzero(det_ids == det)
        sel = sel[np.argsort(tile_ids[sel])]
        for idx in sel:
            f5_rows.append({
                "detector": det,
                "tile_id": int(tile_ids[idx]),
                "tile_row": int(tile_rows[idx]),
                "tile_col": int(tile_cols[idx]),
                "pre_decon3_thickness_nm": float(thickness[idx, seg2[-1]]),
                "pre_decon4_thickness_nm": float(thickness[idx, seg3[-1]]),
                "final_seg4_thickness_nm": float(thickness[idx, seg4[-1]]),
            })
    pd.DataFrame(f5_rows).to_csv(
        out_dir / "figure_05_focal_plane_ice_thickness_segment_ends.csv", index=False
    )

    # Table 5: Segment-average and post-reset rates (exact match to generate_paper_figures.py)
    t5_rows = []
    for label, nodes in (
        ("Post-Decon1 to Decon2", seg1),
        ("Decon2 to Decon3", seg2),
        ("Decon3 to Decon4", seg3),
        ("Post-Decon4 to final RCS observation", seg4),
    ):
        dt = float(days[nodes[-1]] - days[nodes[0]])
        det_means = []
        for det in focal.SCAS:
            sel = np.flatnonzero(det_ids == det)
            slope = (thickness[sel, nodes[-1]] - thickness[sel, nodes[0]]) / dt
            det_means.append(float(np.mean(slope)))
        t5_rows.append({
            "summary_type": "segment_average",
            "interval_or_time": label,
            "span_days": dt,
            "rate_nm_day": float(np.mean(det_means)),
            "spread_low_nm_day": float(np.min(det_means)),
            "spread_high_nm_day": float(np.max(det_means)),
            "spread_definition": "detector_min_max",
        })

    post_reset_specs = (
        ("Decon2", seg2, reset_days[0], (0.5, 7.0, 20.0)),
        ("Decon3", seg3, reset_days[1], (0.5, 7.0, 20.0)),
        ("Post-Decon4", seg4, reset_days[2], (0.5, 7.0, 14.0)),
    )
    for name, nodes, rday, offsets in post_reset_specs:
        seg_days = days[nodes]
        for off in offsets:
            target = float(rday + off)
            det_meds = []
            for det in focal.SCAS:
                sel = np.flatnonzero(det_ids == det)
                interp_r = np.array([np.interp(target, seg_days, rates[idx, nodes]) for idx in sel])
                det_meds.append(float(np.median(interp_r)))
            p10, p90 = np.percentile(det_meds, [10.0, 90.0])
            t5_rows.append({
                "summary_type": "post_reset_median",
                "interval_or_time": f"{name}, +{off:g} days",
                "span_days": off,
                "rate_nm_day": float(np.median(det_meds)),
                "spread_low_nm_day": float(p10),
                "spread_high_nm_day": float(p90),
                "spread_definition": "detector_p10_p90",
            })
    pd.DataFrame(t5_rows).to_csv(out_dir / "table_05_segment_and_post_reset_rates.csv", index=False)

    # Table 6 (RCS-only vs Joint 4,608-tile robustness) & Table A2 (detector segment rates)
    jname = "car190_amber_joint_2day_reader_compatible_current_gray_v2"
    rcs_d3, jnt_d3, rcs_p4, jnt_p4, rcs_s4, jnt_s4, rcs_fn, jnt_fn = [], [], [], [], [], [], [], []
    det_seg_rcs = {s: [] for s in range(4)}
    det_seg_jnt = {s: [] for s in range(4)}
    ta2_rows = []
    for i in range(1, 19):
        det = f"WFI{i:02d}"
        dlow = det.lower()
        jf = np.load(run_root / f"production/{dlow}/full_tmm/experiments/{jname}/joint_weekly_ice_fit.npz", allow_pickle=False)
        times_j = np.asarray(jf["times"], float)
        base_d = np.asarray(jf["baseline_thickness_nm"], float)
        joint_d = np.asarray(jf["fitted_thickness_nm"], float)
        p0 = np.load(run_root / f"production/{dlow}/full_tmm/fits/tile_000/posterior_samples.npz", allow_pickle=False)
        res = np.sort(np.asarray(p0["reset_event_days"], float).reshape(-1))
        rcs_days = np.unique(np.asarray(p0["observation_days"], float).reshape(-1))
        idx = np.array([np.argmin(np.abs(times_j - d)) for d in rcs_days])
        bd, jd = base_d[:, idx], joint_d[:, idx]
        segs = np.searchsorted(res - 1e-9, rcs_days, side="right")
        j_rates_det = []
        for s in range(4):
            m = segs == s
            dt = float(rcs_days[m][-1] - rcs_days[m][0])
            det_seg_rcs[s].append(float(((bd[:, m][:, -1] - bd[:, m][:, 0]) / dt).mean()))
            jr = float(((jd[:, m][:, -1] - jd[:, m][:, 0]) / dt).mean())
            det_seg_jnt[s].append(jr)
            j_rates_det.append(jr)
        ta2_rows.append({
            "detector": det,
            "seg1_mean_rate_nm_day": j_rates_det[0],
            "seg2_mean_rate_nm_day": j_rates_det[1],
            "seg3_mean_rate_nm_day": j_rates_det[2],
            "seg4_mean_rate_nm_day": j_rates_det[3],
            "seg3_to_seg4_reduction_percent": 100.0 * (j_rates_det[2] - j_rates_det[3]) / j_rates_det[2],
        })
        m2, m3 = segs == 2, segs == 3
        rcs_d3.append(bd[:, m2][:, 0]); jnt_d3.append(jd[:, m2][:, 0])
        rcs_p4.append(bd[:, m2][:, -1]); jnt_p4.append(jd[:, m2][:, -1])
        rcs_s4.append(bd[:, m3][:, 0]); jnt_s4.append(jd[:, m3][:, 0])
        rcs_fn.append(bd[:, m3][:, -1]); jnt_fn.append(jd[:, m3][:, -1])

    pd.DataFrame(ta2_rows).to_csv(out_dir / "table_A2_detector_segment_rates.csv", index=False)

    rcs_d3 = np.concatenate(rcs_d3); jnt_d3 = np.concatenate(jnt_d3)
    rcs_p4 = np.concatenate(rcs_p4); jnt_p4 = np.concatenate(jnt_p4)
    rcs_s4 = np.concatenate(rcs_s4); jnt_s4 = np.concatenate(jnt_s4)
    rcs_fn = np.concatenate(rcs_fn); jnt_fn = np.concatenate(jnt_fn)
    t6_rows = [
        {"quantity": "Pre-Decon4 median thickness", "units": "nm", "rcs_only": float(np.median(rcs_p4)), "joint": float(np.median(jnt_p4))},
        {"quantity": "Pre-Decon4 maximum thickness", "units": "nm", "rcs_only": float(np.max(rcs_p4)), "joint": float(np.max(jnt_p4))},
        {"quantity": "Post-Decon3 median starting thickness", "units": "nm", "rcs_only": float(np.median(rcs_d3)), "joint": float(np.median(jnt_d3))},
        {"quantity": "Post-Decon4 median starting thickness", "units": "nm", "rcs_only": float(np.median(rcs_s4)), "joint": float(np.median(jnt_s4))},
        {"quantity": "Final Segment 4 median thickness", "units": "nm", "rcs_only": float(np.median(rcs_fn)), "joint": float(np.median(jnt_fn))},
        {"quantity": "Segment 1 mean rate", "units": "nm/day", "rcs_only": float(np.mean(det_seg_rcs[0])), "joint": float(np.mean(det_seg_jnt[0]))},
        {"quantity": "Segment 2 mean rate", "units": "nm/day", "rcs_only": float(np.mean(det_seg_rcs[1])), "joint": float(np.mean(det_seg_jnt[1]))},
        {"quantity": "Segment 3 mean rate", "units": "nm/day", "rcs_only": float(np.mean(det_seg_rcs[2])), "joint": float(np.mean(det_seg_jnt[2]))},
        {"quantity": "Segment 4 mean rate", "units": "nm/day", "rcs_only": float(np.mean(det_seg_rcs[3])), "joint": float(np.mean(det_seg_jnt[3]))},
    ]
    pd.DataFrame(t6_rows).to_csv(out_dir / "table_06_rcs_only_vs_joint_ice_history.csv", index=False)


def export_figure_06_and_tables_07_08_A1(run_root: Path, out_dir: Path) -> None:
    from astropy.time import Time
    from fit_amber_wfi01_student_t import profile_student_locations
    from reader_compatible_joint_forward import ReaderCompatiblePhotometryForward
    import run_amber_student_t_detectors as run
    import run_joint_car190_amber_inverse_wavelength_maxent as joint_fit

    anal = run_root / "analysis"
    cf = pd.read_csv(anal / "wfi_all_detector_car201_by_filter.csv")
    rl = pd.read_csv(anal / "wfi_all_detector_rcs_by_led.csv")
    mc = pd.read_csv(anal / "wfi_all_detector_model_comparison.csv")

    # Figure A1a & A1b (full 144-row CAR201 and 108-row RCS)
    cf.to_csv(out_dir / "figure_A1a_all_detector_car201_by_filter.csv", index=False)
    rl.to_csv(out_dir / "figure_A1b_all_detector_rcs_by_led.csv", index=False)

    # Table 7: Array-wide CAR201 NMAD by filter
    t7_rows = []
    for f in FILTERS:
        sub = cf[cf["filter"] == f]
        rcs_red = 100.0 * (sub["nmad_no_ice_mmag"] - sub["nmad_rcs_only_tmm_mmag"]) / sub["nmad_no_ice_mmag"]
        jnt_add = 100.0 * (sub["nmad_rcs_only_tmm_mmag"] - sub["nmad_joint_mmag"]) / sub["nmad_rcs_only_tmm_mmag"]
        t7_rows.append({
            "filter": f,
            "total_measurements": int(sub["n_measurements"].sum()),
            "median_no_ice_nmad_mmag": float(sub["nmad_no_ice_mmag"].median()),
            "median_rcs_only_nmad_mmag": float(sub["nmad_rcs_only_tmm_mmag"].median()),
            "median_joint_nmad_mmag": float(sub["nmad_joint_mmag"].median()),
            "median_rcs_only_reduction_over_no_ice_percent": float(rcs_red.median()),
            "median_additional_joint_reduction_percent": float(jnt_add.median()),
        })
    pd.DataFrame(t7_rows).to_csv(out_dir / "table_07_array_car201_nmad_by_filter.csv", index=False)

    # Table 8: WFI02 CAR201 residual metrics
    cf[cf["detector"] == "WFI02"].drop(columns=["detector"]).to_csv(
        out_dir / "table_08_wfi02_car201_residual_metrics.csv", index=False
    )

    # Table A1: Per-detector summary
    jname = "car190_amber_joint_2day_reader_compatible_current_gray_v2"
    ta1_rows = []
    for i in range(1, 19):
        det = f"WFI{i:02d}"
        dlow = det.lower()
        s = json.loads((run_root / f"production/{dlow}/full_tmm/experiments/{jname}/summary.json").read_text())
        ti = np.load(run_root / f"production/{dlow}/full_tmm/experiments/{jname}/training_inputs.npz", allow_pickle=False)
        valid = ti["valid"].astype(bool)
        err = np.asarray(ti["error"], float)[valid]
        if np.median(err) < 0.1:
            err = err * 1000.0
        rm = mc[mc["detector"] == det].iloc[0]
        sub_cf = cf[cf["detector"] == det]
        ta1_rows.append({
            "detector": det,
            "car201_measurements": int(rm["car201_measurements"]),
            "excess_scale_sigma_det_mmag": float(s["extra_student_t_scale_mmag"]),
            "median_phot_error_mmag": float(np.median(err)),
            "median_filter_nmad_rcs_only_mmag": float(sub_cf["nmad_rcs_only_tmm_mmag"].median()),
            "median_filter_nmad_joint_mmag": float(sub_cf["nmad_joint_mmag"].median()),
            "car201_delta_mean_logL_per_obs": float(rm["car201_delta_mean_log_likelihood_joint_minus_rcs_only_per_measurement"]),
            "rcs_joint_group_mean_rmse_millilog": float(rm["joint_all_led_group_mean_rmse_millilog"]),
            "rcs_joint_group_mean_nmad_millilog": float(rm["joint_all_led_group_mean_nmad_millilog"]),
            "rcs_delta_mean_logL_per_group": float(rm["rcs_delta_mean_log_likelihood_joint_minus_rcs_only_per_group"]),
        })
    pd.DataFrame(ta1_rows).to_csv(out_dir / "table_A1_detector_summary.csv", index=False)

    # Figure 6: WFI02 CAR201 visit summaries (p16/p50/p84) + dense zero-ice model curves
    fit_dir = figgen.PRODUCTION_ROOT / "wfi02" / figgen.FIT_SUBDIR / f"experiments/{jname}"
    from docs.paper_run_paths import load_joint_training_sample
    summary = json.loads((fit_dir / "summary.json").read_text())
    (
        source_ids, seds, _, _, _, _, frames, pass_names, pass_zero_point_group_ids, _roll_group_names
    ) = load_joint_training_sample("WFI02", summary, joint_fit)
    with np.load(fit_dir / "joint_fit.npz", allow_pickle=False) as arc:
        parameters = np.asarray(arc["parameters"], dtype=float)
        joint_pred_roll = np.asarray(arc["stellar_prediction_mag"], dtype=float) * 1000.0
    with np.load(fit_dir / "training_inputs.npz", allow_pickle=False) as arc:
        magnitude = np.asarray(arc["magnitude"], dtype=float)
        error = np.asarray(arc["error"], dtype=float)
        valid = np.asarray(arc["valid"], dtype=bool)
    with np.load(fit_dir / "joint_weekly_ice_fit.npz", allow_pickle=False) as arc:
        history_times = np.asarray(arc["times"], dtype=float)
        baseline_history = np.asarray(arc["baseline_thickness_nm"], dtype=float)
        fitted_history = np.asarray(arc["fitted_thickness_nm"], dtype=float)

    history_root = Path(summary["ice_history_fit_root"])
    model = joint_fit.model_for_raw_sample(
        "WFI02", source_ids, seds, valid, frames,
        ROOT / "external_reference_data/roman_effarea_v8_20240301/Roman_effarea_v8_SCA02_20240301.ecsv",
        history_root, Path(summary["optical_cache_root"]),
        pass_names=pass_names, pass_zero_point_group_ids=pass_zero_point_group_ids,
    )
    with np.load(history_root / "tile_000/posterior_samples.npz", allow_pickle=False) as arc:
        reset_days = np.asarray(arc["ice_reset_days"], dtype=float)
    ref_mjd = Time(run.workflow.fit_model.ICE_REFERENCE_UTC, format="isot", scale="utc").mjd
    pass_days = np.asarray([
        [joint_fit.common_pass_mjd(frames, band, name) - ref_mjd for name in pass_names]
        for band in run.FILTERS
    ])
    mode = model.mode_count
    zero_points = parameters[2 * mode :].reshape(len(run.FILTERS), model.zero_point_group_count)
    roll_mag = np.zeros((len(source_ids), len(run.FILTERS), len(pass_names)), dtype=float)
    for pi, grp in enumerate(model.pass_zero_point_group_ids):
        if grp:
            roll_mag[:, :, pi] = (-zero_points[:, grp - 1] / run.workflow.LOG_FLUX_PER_MAG)[None, :]
    ref = np.zeros(magnitude.shape[:2], dtype=float)
    for s in range(len(source_ids)):
        for fi in range(len(run.FILTERS)):
            vals = magnitude[s, fi, valid[s, fi]]
            if vals.size:
                ref[s, fi] = np.median(vals)
    observed = np.where(valid, (magnitude - ref[:, :, None]) * 1000.0, 0.0)
    roll_adj = np.where(valid, observed - roll_mag * 1000.0, 0.0)
    joint_no_roll = joint_pred_roll - roll_mag * 1000.0
    extra_scale = float(summary["extra_student_t_scale_mmag"])
    scales = np.where(valid, np.hypot(error * 1000.0, extra_scale), 1.0)
    gvalid = valid.reshape((-1, len(pass_names)))
    active = gvalid.sum(axis=1) >= 2
    gscales = scales.reshape((-1, len(pass_names)))
    res_j = (roll_adj - joint_no_roll).reshape((-1, len(pass_names)))
    loc_j = np.zeros(len(res_j))
    loc_j[active] = profile_student_locations(res_j[active], gscales[active], gvalid[active])[0]
    joint_location = loc_j.reshape(magnitude.shape[:2])

    model.reader_gray_log_by_tile = np.asarray(summary["reader_gray_log_offsets_by_tile"], float)[
        :, np.searchsorted(reset_days, pass_days, side="right")
    ]
    dense_end = float(history_times.max())
    dense_days = np.unique(np.r_[np.arange(0.0, dense_end + 1e-10, 0.25), pass_days.ravel(), dense_end])
    source_tiles = np.asarray(model.source_tile_ids, int)
    n_src, n_flt, n_tile = len(source_ids), len(run.FILTERS), baseline_history.shape[0]
    curve_cohort_valid = np.zeros((n_src, n_flt, len(dense_days)), dtype=bool)
    for fi in range(n_flt):
        avail = np.flatnonzero(valid[:, fi, :].any(axis=0))
        near = avail[np.argmin(np.abs(pass_days[fi, avail][None, :] - dense_days[:, None]), axis=1)]
        for pi in avail:
            curve_cohort_valid[:, fi, near == pi] = valid[:, fi, pi, None]
    hist_segs = np.searchsorted(reset_days, history_times, side="right")

    def interp_hist(hist, tdays):
        res = np.empty((n_tile, len(tdays)))
        tsegs = np.searchsorted(reset_days, tdays, side="right")
        for seg in range(len(reset_days) + 1):
            src = hist_segs == seg
            dst = tsegs == seg
            if not np.any(dst):
                continue
            for tile in range(n_tile):
                res[tile, dst] = np.interp(tdays[dst], history_times[src], hist[tile, src])
        return res

    dense_model = copy.copy(model)
    dense_fwd = ReaderCompatiblePhotometryForward(dense_model)
    base_ice = np.empty((n_src, n_flt, len(dense_days)))
    joint_ice = np.empty_like(base_ice)
    joint_ice_ref = None
    lfm = float(run.workflow.LOG_FLUX_PER_MAG)
    zero_mod = np.zeros(2 * mode)
    joint_mod = parameters[: 2 * mode]
    for start in range(0, len(dense_days), 20):
        stop = min(start + 20, len(dense_days))
        dchunk = dense_days[start:stop]
        targets = np.column_stack([pass_days[:, 0], np.tile(dchunk, (n_flt, 1))])
        ntime = 1 + len(dchunk)
        dense_model.pass_count = ntime
        dense_model.tile_thickness_by_id = np.empty((n_tile, n_flt, ntime))
        dense_model.source_tile_ids = np.empty((n_src, n_flt, ntime), dtype=int)
        dense_model.reader_gray_log_by_tile = np.zeros((n_tile, n_flt, ntime))
        for fi in range(n_flt):
            dense_model.tile_thickness_by_id[:, fi, :] = interp_hist(baseline_history, targets[fi])
            dense_model.source_tile_ids[:, fi, 0] = source_tiles[:, fi, 0]
            dist = np.abs(pass_days[fi][None, :, None] - dchunk[None, None, :])
            dist = np.where(valid[:, fi, :, None], dist, np.inf)
            dense_model.source_tile_ids[:, fi, 1:] = source_tiles[
                np.arange(n_src)[:, None], fi, np.argmin(dist, axis=1)
            ]
        base_abs = dense_fwd.evaluate_absolute(zero_mod)
        base_ice[:, :, start:stop] = -1000.0 * base_abs[:, :, 1:] / lfm
        for fi in range(n_flt):
            dense_model.tile_thickness_by_id[:, fi, :] = interp_hist(fitted_history, targets[fi])
        joint_abs = dense_fwd.evaluate_absolute(joint_mod)
        joint_ice[:, :, start:stop] = -1000.0 * joint_abs[:, :, 1:] / lfm
        if joint_ice_ref is None:
            joint_ice_ref = -1000.0 * joint_abs[:, :, 0] / lfm

    reader_gray = np.asarray(model.reader_gray_log_by_tile, dtype=float)
    gray_log_delta = np.zeros_like(joint_no_roll)
    for fi in range(n_flt):
        rtiles = source_tiles[:, fi, 0]
        rgray = reader_gray[rtiles, fi, 0]
        for pi in range(len(pass_names)):
            ctiles = source_tiles[:, fi, pi]
            gray_log_delta[:, fi, pi] = reader_gray[ctiles, fi, pi] - rgray
    gray_mag_delta = -1000.0 * gray_log_delta / lfm
    zero_ice_obs = roll_adj - joint_location[:, :, None] - gray_mag_delta + joint_ice_ref[:, :, None]

    # Visit summary CSV
    v_rows = []
    for fi, band in enumerate(run.FILTERS):
        for pi, pname in enumerate(pass_names):
            use = valid[:, fi, pi]
            if not use.any():
                continue
            vals = zero_ice_obs[use, fi, pi]
            p16, p50, p84 = np.quantile(vals, [0.16, 0.5, 0.84])
            v_rows.append({
                "detector": "WFI02",
                "filter": band,
                "pass": pname,
                "days_since_t0": float(pass_days[fi, pi]),
                "utc": utc_iso_from_days([pass_days[fi, pi]])[0],
                "n_valid_stars": int(use.sum()),
                "observed_zero_ice_frame_p16_mmag": float(p16),
                "observed_zero_ice_frame_median_mmag": float(p50),
                "observed_zero_ice_frame_p84_mmag": float(p84),
            })
    pd.DataFrame(v_rows).to_csv(out_dir / "figure_06_wfi02_car201_visits.csv", index=False)

    # Dense model curve CSV (omit unobserved Decon4 dryout gap just like Figure 6!)
    # Check segment masks matching generate_paper_figures.py
    gap_start = float(history_times[history_times < reset_days[2] - 1e-9].max())
    gap_end = float(history_times[history_times >= reset_days[2] - 1e-9].min())
    active_source = valid.sum(axis=2) >= 2
    keep = (dense_days <= gap_start + 1e-9) | (dense_days >= gap_end - 1e-9)
    c_rows = []
    utcs_dense = utc_iso_from_days(dense_days)
    segs_dense = np.searchsorted(reset_days - 1e-9, dense_days, side="right") + 1
    for fi, band in enumerate(run.FILTERS):
        for ti in np.flatnonzero(keep):
            use_src = active_source[:, fi] & curve_cohort_valid[:, fi, ti]
            bv = base_ice[use_src, fi, ti]
            jv = joint_ice[use_src, fi, ti]
            b16, b50, b84 = np.quantile(bv, [0.16, 0.5, 0.84])
            j16, j50, j84 = np.quantile(jv, [0.16, 0.5, 0.84])
            c_rows.append({
                "detector": "WFI02",
                "filter": band,
                "segment": int(segs_dense[ti]),
                "days_since_t0": float(dense_days[ti]),
                "utc": utcs_dense[ti],
                "rcs_only_p16_mmag": float(b16),
                "rcs_only_median_mmag": float(b50),
                "rcs_only_p84_mmag": float(b84),
                "joint_p16_mmag": float(j16),
                "joint_median_mmag": float(j50),
                "joint_p84_mmag": float(j84),
            })
    pd.DataFrame(c_rows).to_csv(out_dir / "figure_06_wfi02_car201_model_curves.csv", index=False)


def export_figure_07(out_dir: Path) -> None:
    import fit_car201_zane_star_reflectance_modulation as fitter
    import plot_joint_bundle_clean_complex_reflection as plotter

    bundle = plotter.load_bundle(figgen.MODULATED_BUNDLE)
    wavelengths = np.asarray(bundle["modulation_wavelengths_nm"], dtype=float)
    base_n, base_k = fitter.production.hgcdte_reference_optical_constants(wavelengths)
    spectral_basis = fitter.production.spectral_modulation_basis(wavelengths)
    tile_ids, unmodulated, modulated = plotter.tile_reflections(
        bundle, "WFI02", wavelengths, base_n, base_k, spectral_basis
    )
    sel = int(np.flatnonzero(tile_ids == figgen.TILE)[0])
    base = unmodulated[sel : sel + 1]
    joint = modulated[sel : sel + 1]
    ref_phase = plotter.phase_reference(base)
    base_phase = plotter.detailed_plotting.aligned_phase(base, ref_phase)[0]
    joint_phase = plotter.detailed_plotting.aligned_phase(joint, ref_phase)[0]

    pd.DataFrame({
        "detector": "WFI02",
        "tile_id": 135,
        "wavelength_nm": wavelengths,
        "reciprocal_wavelength_um_inv": 1000.0 / wavelengths,
        "rcs_only_amplitude": np.abs(base[0]),
        "rcs_only_phase_rad": base_phase,
        "rcs_only_real": np.real(base[0]),
        "rcs_only_imag": np.imag(base[0]),
        "joint_amplitude": np.abs(joint[0]),
        "joint_phase_rad": joint_phase,
        "joint_real": np.real(joint[0]),
        "joint_imag": np.imag(joint[0]),
    }).to_csv(out_dir / "figure_07_wfi02_tile135_complex_reflectance.csv", index=False)


def write_readme(out_dir: Path) -> None:
    readme = """# Paper Machine-Readable Data (`docs/paper_data/`)

Machine-readable CSV datasets underlying every numerical table and figure in
`docs/WFI_TMM_PRODUCTION_MODEL.md` / `.pdf`, generated deterministically from the
`20261216/full_tmm_pipeline_v2` production run by `docs/export_paper_data.py`.

Elapsed days (`days_since_t0`) are measured from `2026-09-12T01:25:50.714Z`.
Raw star-by-star CAR201 photometry catalogs are not redistributed here; Figure 6
provides the plotted per-visit summary percentiles and dense model curves.

## Tables

| File | Paper Table | Description |
| --- | --- | --- |
| `table_05_segment_and_post_reset_rates.csv` | Table 5 | Array-wide segment-average and post-reset ice-deposition rates (nm/day) and detector spreads. |
| `table_06_rcs_only_vs_joint_ice_history.csv` | Table 6 | Comparison of Stage 1 (RCS-only) and Stage 2 (joint) focal-plane ice thicknesses and segment rates across all 4,608 tiles. |
| `table_07_array_car201_nmad_by_filter.csv` | Table 7 | Array-median CAR201 NMADs (mmag) and median fractional NMAD reductions by filter across 18 detectors. |
| `table_08_wfi02_car201_residual_metrics.csv` | Table 8 | WFI02 CAR201 residual NMADs and Student-$t$ log-likelihood gains by filter. |
| `table_09_wfi02_rcs_likelihood_by_led.csv` | Table 9 | WFI02 RCS production-weighted $\\chi^2$/group and log-likelihood gains by LED (256 tiles). |
| `table_A1_detector_summary.csv` | Table A1 | Per-detector summary of CAR201 counts, excess scatter $\\sigma_{\\mathrm{det},D}$, median error, median filter NMAD, and CAR201/RCS gains. |
| `table_A2_detector_segment_rates.csv` | Table A2 | Per-detector mean ice-deposition rates for Segments 1--4 and Segment 3 $\\to$ 4 fractional reductions. |

## Figures

| File | Paper Figure | Description |
| --- | --- | --- |
| `figure_01a_rcs_led_spectra.csv` | Figure 1(a) | Six RCS LED relative spectra above the 5%-of-peak cutoff. |
| `figure_01b_wfi02_effective_areas.csv` | Figure 1(b) | WFI02 v8 filter effective areas ($\\mathrm{m}^2$ and peak-normalized). |
| `figure_01c_example_star_photon_sed.csv` | Figure 1(c) | Reconstructed photon SED (peak-normalized) for example WFI02 K-type star Gaia DR3 `2128134408017300864`. |
| `figure_02_wfi02_tile135_raw_vs_corrected.csv` | Figure 2 | Raw and count-space-corrected RCS group-mean log responses (millilog) for WFI02 tile 135 by LED and program. |
| `figure_03_wfi02_tile135_ice_history.csv` | Figure 3 | Preliminary constant-rate, RCS-only, and joint ice-thickness (nm) and deposition-rate (nm/day) histories for WFI02 tile 135. |
| `figure_04_wfi02_tile135_rcs_model_data.csv` | Figure 4 | Corrected RCS group means, effective uncertainties, model predictions, and residuals (millilog) for WFI02 tile 135 across all six LEDs. |
| `figure_05_focal_plane_ice_thickness_segment_ends.csv` | Figure 5 | Joint-model ice thickness (nm) for all 4,608 tiles at the ends of Segments 2, 3, and 4. |
| `figure_06_wfi02_car201_visits.csv` | Figure 6 | WFI02 CAR201 per-visit observed magnitude changes (16th, 50th, 84th percentiles, mmag) in the joint model's zero-ice frame. |
| `figure_06_wfi02_car201_model_curves.csv` | Figure 6 | Dense 0.25-day RCS-only and joint-model zero-ice magnitude response curves (16th, 50th, 84th percentiles, mmag) for WFI02. |
| `figure_07_wfi02_tile135_complex_reflectance.csv` | Figure 7 | Unmodulated (RCS-only) and modulated (joint) ice-free complex reflection amplitude, unwrapped phase, and real/imaginary components for WFI02 tile 135. |
| `figure_A1a_all_detector_car201_by_filter.csv` | Figure A1(a) | Complete 144-row unrounded CAR201 residual NMAD and Student-$t$ log-likelihood comparison (18 detectors $\\times$ 8 filters). |
| `figure_A1b_all_detector_rcs_by_led.csv` | Figure A1(b) | Complete 108-row unrounded RCS weighted $\\chi^2$/group and log-likelihood comparison (18 detectors $\\times$ 6 LEDs). |
"""
    (out_dir / "README.md").write_text(readme)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DOCS / "paper_data")
    args = parser.parse_args()

    paths = paper_run_paths.resolve_pipeline_run(args.run_root)
    figgen.STATS = paths.statistics_dir
    figgen.PRODUCTION_ROOT = paths.production_dir
    figgen.FIT_SUBDIR = paths.model_route
    if paths.reset_days:
        figgen.RESET_DAYS = np.asarray(paths.reset_days, dtype=float)
        figgen.RESET_NAMES = tuple(paths.reset_names)
    figgen.INPUT_ROOT = paths.input_dir
    ref_cand = figgen.PRODUCTION_ROOT / "wavelength_response_bundle/eric_v3_reference/ice_response_model_v3.h5"
    figgen.LED_QUADRATURE_H5 = ref_cand if ref_cand.is_file() else figgen.PINNED_LED_QUADRATURE
    figgen.MODULATED_BUNDLE = figgen.PRODUCTION_ROOT / "wavelength_response_bundle/wfi_all_2nm_rank16_modulated.npz"
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Exporting Figure 1...", flush=True)
    export_figure_01(out_dir)
    print("Exporting Figure 2...", flush=True)
    export_figure_02(out_dir)
    print("Exporting Figure 3...", flush=True)
    export_figure_03(out_dir)
    print("Exporting Figure 4 & Table 9...", flush=True)
    export_figure_04_and_table_09(out_dir)
    print("Exporting Figure 5 & Tables 5, 6, A2...", flush=True)
    export_figure_05_and_tables_05_06_A2(args.run_root.resolve(), out_dir)
    print("Exporting Figure 6 & Tables 7, 8, A1, Figure A1...", flush=True)
    export_figure_06_and_tables_07_08_A1(args.run_root.resolve(), out_dir)
    print("Exporting Figure 7...", flush=True)
    export_figure_07(out_dir)
    write_readme(out_dir)

    files = sorted(out_dir.iterdir())
    total_kb = sum(p.stat().st_size for p in files) / 1024.0
    print(f"Exported {len(files)} files ({total_kb:.1f} KiB total) to {out_dir}")


if __name__ == "__main__":
    main()
