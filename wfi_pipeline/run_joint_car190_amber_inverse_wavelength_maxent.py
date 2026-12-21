"""Fit one detector from raw CAR201 catalogs using 1/lambda MaxEnt and curvature."""

import argparse
import json
import os
import time
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import h5py
from scipy.optimize import minimize
from astropy.time import Time

import run_amber_student_t_detectors as run
from car201_photometry_forward_jacobian import CachedPhotometryForward
from reader_compatible_joint_forward import NonPassiveReflectionError
from experiment_joint_wfi01_fixed_ice import LedModel, TILE_COUNT, add_full_basis
from experiment_joint_wfi01_inverse_wavelength_curvature import (
    InverseWavelengthCurvature,
)
from experiment_joint_wfi01_inverse_wavelength_maxent import (
    ReciprocalWavelengthMaxEnt,
)
from experiment_joint_wfi01_weekly_ice import (
    led_loss,
    stellar_ice_gradient,
)
from fit_amber_wfi01_student_t import StudentObjective
from per_tile_rate_modulation import PerTileRateModulation
from support_aligned_modulation import effective_area_support


ROOT = Path(__file__).resolve().parents[1]
MAXENT_U_WEIGHT = 1890.5989417500793
CURVATURE_WEIGHT = 0.01
PHASE_SMOOTHNESS_WEIGHT = 100.0


def raw_common_training_sample(detector):
    """Rebuild Zane/Amber common repeated measurements from raw catalogs."""
    workflow = run.workflow
    config = workflow.fit_model.PASS_SET_CONFIG["ep3v2_ep4"]
    (
        zane_ids,
        zane_seds,
        _zane_magnitude,
        _zane_error,
        _zane_raw_valid,
        zane_valid,
        _saturated,
        _do_not_use,
        _source_has_saturation,
        _dq_flags,
        _zane_mjd,
        _zane_x,
        _zane_y,
        _zane_tile_ids,
    ) = workflow.fit_model.load_photometry_and_seds(
        workflow.PHOTOMETRY_DIR,
        workflow.FAINT_SED_PATH,
        detector=detector,
        pass_names=run.PASSES,
        window_start_utc=config["start"],
        window_end_utc=config["end"],
        require_common_source=False,
        exclude_dq_flagged=True,
        exclude_any_saturated_source=True,
    )
    zane_source_lookup = {source_id: index for index, source_id in enumerate(zane_ids)}
    filter_lookup = {name: index for index, name in enumerate(run.FILTERS)}
    pass_lookup = {name: index for index, name in enumerate(run.PASSES)}
    zane_indices = np.argwhere(zane_valid)
    zane_keys = pd.DataFrame({
        "source_id": [zane_ids[index] for index in zane_indices[:, 0]],
        "filter": [run.FILTERS[index] for index in zane_indices[:, 1]],
        "pass": [run.PASSES[index] for index in zane_indices[:, 2]],
    })

    amber = pd.read_parquet(run.AMBER)
    amber = amber.loc[amber["sca"] == detector].copy()
    amber["source_id"] = amber["source_id"].astype(str)
    epoch_map = {f"r010430300{i}00": f"ep3_pass{i}" for i in range(1, 7)}
    epoch_map.update({f"r010430400{i}00": f"ep4_pass{i}" for i in range(1, 6)})
    amber["pass"] = amber["epoch"].map(epoch_map)
    amber = amber.loc[amber["pass"].notna() & amber["source_id"].isin(zane_source_lookup)].copy()
    amber["mag_obs"] = pd.to_numeric(amber["mag_obs"], errors="coerce")
    amber["mag_err"] = pd.to_numeric(amber["mag_err"], errors="coerce")
    amber["mjd"] = pd.to_numeric(amber["mjd"], errors="coerce")
    amber["x_pixel"] = pd.to_numeric(amber["x_pixel"], errors="coerce")
    amber["y_pixel"] = pd.to_numeric(amber["y_pixel"], errors="coerce")
    amber = amber.loc[
        np.isfinite(amber["mag_obs"])
        & np.isfinite(amber["mag_err"])
        & (amber["mag_err"] > 0.0)
        & np.isfinite(amber["mjd"])
        & np.isfinite(amber["x_pixel"])
        & np.isfinite(amber["y_pixel"])
    ].copy()
    common = zane_keys.merge(
        amber,
        on=["source_id", "filter", "pass"],
        how="inner",
        validate="one_to_one",
    )
    repeated = common.groupby(["source_id", "filter"]).size()
    repeated_keys = set(repeated[repeated >= 2].index)
    key_index = pd.MultiIndex.from_frame(common[["source_id", "filter"]])
    common = common.loc[key_index.isin(repeated_keys)].copy()
    if common.empty:
        raise ValueError(f"No raw common repeated Zane/Amber measurements for {detector}")

    source_ids = sorted(common["source_id"].unique())
    source_lookup = {source_id: index for index, source_id in enumerate(source_ids)}
    shape = (len(source_ids), len(run.FILTERS), len(run.PASSES))
    magnitude = np.full(shape, np.nan)
    error = np.full(shape, np.nan)
    valid = np.zeros(shape, dtype=bool)
    indices = (
        common["source_id"].map(source_lookup).to_numpy(int),
        common["filter"].map(filter_lookup).to_numpy(int),
        common["pass"].map(pass_lookup).to_numpy(int),
    )
    if len(set(zip(*indices))) != len(common):
        raise ValueError(f"Duplicate raw Amber cells for {detector}")
    magnitude[indices] = common["mag_obs"].to_numpy(float)
    error[indices] = common["mag_err"].to_numpy(float)
    valid[indices] = True
    seds = {source_id: zane_seds[source_id] for source_id in source_ids}
    common["mjd_amber"] = common["mjd"]
    frames = []
    for pass_name in run.PASSES:
        frame_for_pass = common.loc[
            common["pass"] == pass_name,
            ["source_id", "filter", "mjd", "x_pixel", "y_pixel"],
        ].copy()
        frame_for_pass["pass"] = pass_name
        frames.append(frame_for_pass)
    return source_ids, seds, magnitude, error, valid, common, frames


def roll_offset_identifiability(valid, pass_zero_point_group_ids, filters=None):
    """Determine which per-filter roll-group offsets are connected to an earlier roll.

    For each filter, build the undirected connectivity graph over roll groups
    linked by stars observed in both roll groups. In each connected component,
    the lowest-index roll group is the gauge anchor (fixed to 0); every other
    roll group in that component has an identifiable free offset.
    """
    filter_names = tuple(run.FILTERS if filters is None else filters)
    groups = np.asarray(pass_zero_point_group_ids, dtype=int)
    n_groups = int(groups.max()) + 1
    support = []
    fitted_flags = np.zeros((len(filter_names), max(n_groups - 1, 0)), dtype=bool)
    for fi, band in enumerate(filter_names):
        present = [np.any(valid[:, fi, groups == g], axis=1) for g in range(n_groups)]
        adj = {g: set() for g in range(n_groups)}
        for g1 in range(n_groups):
            for g2 in range(g1 + 1, n_groups):
                if int(np.sum(present[g1] & present[g2])) > 0:
                    adj[g1].add(g2)
                    adj[g2].add(g1)
        visited = set()
        component_anchor = {}
        for g in range(n_groups):
            if g in visited:
                continue
            stack = [g]
            comp = set()
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                comp.add(node)
                stack.extend(adj[node] - visited)
            anchor = min(comp)
            for node in comp:
                component_anchor[node] = anchor
        for gid in range(1, n_groups):
            direct_to_0 = int(np.sum(present[0] & present[gid]))
            any_other = int(
                np.sum(
                    present[gid]
                    & np.logical_or.reduce([present[g] for g in range(n_groups) if g != gid])
                )
            )
            is_fitted = component_anchor[gid] != gid
            fitted_flags[fi, gid - 1] = is_fitted
            support.append({
                "filter": band,
                "roll_group_id": gid,
                "component_anchor_group_id": int(component_anchor[gid]),
                "cross_roll_stars_to_roll0": direct_to_0,
                "cross_roll_stars_to_any_other_roll": any_other,
                "offset_fitted": bool(is_fitted),
            })
    return fitted_flags, support


def raw_amber_v2_training_sample(
    detector,
    amber_path,
    sed_path,
    *,
    max_mjd=None,
    exclude_epochs=(),
    drop_orphan_rolls=True,
):
    """Build self-contained native-DQ Amber v2 + SED v3 repeated measurements."""
    workflow = run.workflow
    amber_path = Path(amber_path).resolve()
    sed_path = Path(sed_path).resolve()
    amber = pd.read_parquet(amber_path)
    if "early_commissioning" in amber.columns:
        amber = amber.loc[~amber["early_commissioning"].fillna(False).astype(bool)].copy()
    amber["mjd"] = pd.to_numeric(amber["mjd"], errors="coerce")
    if max_mjd is not None:
        amber = amber.loc[amber["mjd"] <= float(max_mjd)].copy()

    # Determine canonical guided roll groups and pass ordering across all SCAs
    roll_order = (
        amber.groupby("roll_group")["mjd"]
        .min()
        .sort_values()
        .index.astype(str)
        .tolist()
    )
    dropped_orphan_rolls = []
    if drop_orphan_rolls:
        epochs_per_roll = amber.groupby("roll_group")["epoch"].nunique()
        dropped_orphan_rolls = [r for r in roll_order if int(epochs_per_roll.get(r, 0)) < 2]
        if dropped_orphan_rolls:
            amber = amber.loc[~amber["roll_group"].isin(dropped_orphan_rolls)].copy()
            roll_order = [r for r in roll_order if r not in dropped_orphan_rolls]

    # Slice to this detector and apply per-SCA source-level saturation veto BEFORE
    # dropping any recommended anomalous epoch (matching audit-18sca-20261221.json).
    det = amber.loc[amber["sca"] == detector].copy()
    det["source_id"] = det["source_id"].astype(str)
    dq_vals = pd.to_numeric(det["dq_flag"], errors="coerce").fillna(0).astype(np.int64)
    sat_mask = (dq_vals & 2) != 0
    if "any_saturated_aperture" in det.columns:
        sat_mask = sat_mask | det["any_saturated_aperture"].fillna(False).astype(bool)
    saturated_sources = set(det.loc[sat_mask, "source_id"])

    excluded_set = set(str(e) for e in exclude_epochs)
    if excluded_set:
        amber = amber.loc[~amber["epoch"].astype(str).isin(excluded_set)].copy()
        det = det.loc[~det["epoch"].astype(str).isin(excluded_set)].copy()

    # Global canonical pass list and roll-group IDs after exclusions
    epoch_meta = (
        amber.groupby("epoch")
        .agg(mjd_min=("mjd", "min"), roll_group=("roll_group", "first"))
        .sort_values("mjd_min")
    )
    pass_names = tuple(epoch_meta.index.astype(str).tolist())
    roll_group_names = tuple(
        r for r in roll_order if r in set(epoch_meta["roll_group"].astype(str))
    )
    roll_lookup = {name: idx for idx, name in enumerate(roll_group_names)}
    pass_zero_point_group_ids = tuple(
        roll_lookup[str(epoch_meta.loc[ep, "roll_group"])] for ep in pass_names
    )

    dq_det = pd.to_numeric(det["dq_flag"], errors="coerce").fillna(0).astype(np.int64)
    det["mag_obs"] = pd.to_numeric(det["mag_obs"], errors="coerce")
    det["mag_err"] = pd.to_numeric(det["mag_err"], errors="coerce")
    det["x_pixel"] = pd.to_numeric(det["x_pixel"], errors="coerce")
    det["y_pixel"] = pd.to_numeric(det["y_pixel"], errors="coerce")
    det = det.loc[
        ((dq_det & 3) == 0)
        & (~det["source_id"].isin(saturated_sources))
        & det["filter"].isin(run.FILTERS)
        & np.isfinite(det["mag_obs"])
        & np.isfinite(det["mag_err"])
        & (det["mag_err"] > 0.0)
        & np.isfinite(det["mjd"])
        & np.isfinite(det["x_pixel"])
        & np.isfinite(det["y_pixel"])
    ].copy()

    candidate_ids = sorted(det["source_id"].unique())
    all_seds = workflow._load_successful_seds(((sed_path, "sed_v3"),), candidate_ids)
    det = det.loc[det["source_id"].isin(all_seds)].copy()
    det["pass"] = det["epoch"].astype(str)

    repeated = det.groupby(["source_id", "filter"]).size()
    repeated_keys = set(repeated[repeated >= 2].index)
    key_index = pd.MultiIndex.from_frame(det[["source_id", "filter"]])
    common = det.loc[key_index.isin(repeated_keys)].copy()
    if common.empty:
        raise ValueError(f"No native Amber v2 repeated measurements for {detector}")

    source_ids = sorted(common["source_id"].unique())
    source_lookup = {source_id: index for index, source_id in enumerate(source_ids)}
    filter_lookup = {name: index for index, name in enumerate(run.FILTERS)}
    pass_lookup = {name: index for index, name in enumerate(pass_names)}
    shape = (len(source_ids), len(run.FILTERS), len(pass_names))
    magnitude = np.full(shape, np.nan)
    error = np.full(shape, np.nan)
    valid = np.zeros(shape, dtype=bool)
    indices = (
        common["source_id"].map(source_lookup).to_numpy(int),
        common["filter"].map(filter_lookup).to_numpy(int),
        common["pass"].map(pass_lookup).to_numpy(int),
    )
    if len(set(zip(*indices))) != len(common):
        raise ValueError(f"Duplicate Amber v2 cells for {detector}")
    magnitude[indices] = common["mag_obs"].to_numpy(float)
    error[indices] = common["mag_err"].to_numpy(float)
    valid[indices] = True
    seds = {source_id: all_seds[source_id] for source_id in source_ids}
    common["mjd_amber"] = common["mjd"]
    frames = []
    for pass_name in pass_names:
        frame_for_pass = common.loc[
            common["pass"] == pass_name,
            ["source_id", "filter", "mjd", "x_pixel", "y_pixel"],
        ].copy()
        frame_for_pass["pass"] = pass_name
        frames.append(frame_for_pass)
    meta = {
        "pass_names": list(pass_names),
        "pass_zero_point_group_ids": list(pass_zero_point_group_ids),
        "roll_group_names": list(roll_group_names),
        "dropped_orphan_rolls": dropped_orphan_rolls,
        "excluded_epochs": sorted(excluded_set),
        "max_mjd": float(max_mjd) if max_mjd is not None else None,
        "amber_input": str(amber_path),
        "sed_posteriors_input": str(sed_path),
    }
    return source_ids, seds, magnitude, error, valid, common, frames, meta


def model_for_raw_sample(detector, source_ids, seds, valid, frames,
                         area_path, history_root, cache_root,
                         pass_names=None, pass_zero_point_group_ids=None):
    workflow = run.workflow
    passes = tuple(run.PASSES if pass_names is None else pass_names)
    wavelengths, effective_area = workflow._make_wavelength_grid(
        5.0, effective_area_path=area_path, full_effective_area_support=True
    )
    photon_shapes, _, fallback_count = workflow.fit_model.reconstruct_sed_photon_shapes(
        source_ids, seds, workflow.SED_GRID_PATH, wavelengths
    )
    if fallback_count:
        raise ValueError(f"Unexpected SED fallback for {detector}: {fallback_count}")
    tile_thickness = np.asarray(
        workflow._tile_histories(
            detector,
            np.array([
                [common_pass_mjd(frames, band, pass_name) for pass_name in passes]
                for band in run.FILTERS
            ]) - Time(workflow.fit_model.ICE_REFERENCE_UTC, format="isot", scale="utc").mjd,
            history_root=history_root,
        ),
        dtype=float,
    )
    source_tile_ids = workflow._source_tile_ids(source_ids, frames, passes=passes)
    optical_arrays = workflow._optical_tile_arrays(detector, wavelengths, cache_root)
    pass_groups = (
        workflow.fit_model.PASS_SET_CONFIG["ep3v2_ep4"]["zero_point_group_ids"]
        if pass_zero_point_group_ids is None
        else list(pass_zero_point_group_ids)
    )
    model = workflow.fit_model.RealPhotometryFit(
        wavelengths,
        effective_area,
        photon_shapes,
        tile_thickness,
        source_tile_ids,
        *optical_arrays,
        "per-gap",
        entropy_weight=0.0,
        phase_smoothness_weight=PHASE_SMOOTHNESS_WEIGHT,
        pass_zero_point_group_ids=pass_groups,
    )
    add_full_basis(model, effective_area_support(area_path))
    return model


def common_pass_mjd(frames, band, pass_name):
    frame = next(frame for frame in frames if len(frame) and frame["pass"].iloc[0] == pass_name)
    values = frame.loc[frame["filter"] == band, "mjd"].to_numpy(float)
    if not values.size:
        raise ValueError(f"No matched Amber epoch for {band}/{pass_name}")
    return float(np.median(values))


def tile_baseline_at_times(detector, history_root, times, reset_days):
    baseline = np.empty((TILE_COUNT, len(times)), dtype=float)
    reset_days = np.asarray(reset_days, dtype=float).reshape(-1)
    target_segment = np.searchsorted(reset_days, times, side="right")
    reset_reference = None
    for tile in range(TILE_COUNT):
        path = Path(history_root) / f"tile_{tile:03d}/posterior_samples.npz"
        with np.load(path, allow_pickle=False) as archive:
            days = np.asarray(archive["observation_days"], dtype=float).reshape(-1)
            thickness = np.asarray(archive["tile_ice_thickness"], dtype=float).reshape(-1, days.size)[0]
            resets = np.sort(np.asarray(
                archive.get("ice_reset_days", archive.get("ice_reset_day", [])), dtype=float
            ).reshape(-1))
        if reset_reference is None:
            reset_reference = resets
        elif not np.allclose(resets, reset_reference, rtol=0.0, atol=1e-8):
            raise ValueError(f"{detector} tile histories disagree on ice reset days")
        source_segment = np.searchsorted(resets, days, side="right")
        for segment in range(len(reset_days) + 1):
            use_target = target_segment == segment
            use_source = source_segment == segment
            if not np.any(use_target):
                continue
            if not np.any(use_source):
                raise ValueError(f"No baseline history in segment {segment} for tile {tile}")
            if (times[use_target].min() < days[use_source].min() - 1e-9
                    or times[use_target].max() > days[use_source].max() + 1e-9):
                raise ValueError(f"{detector} model time lies outside tile {tile} history")
            baseline[tile, use_target] = np.interp(
                times[use_target], days[use_source], thickness[use_source]
            )
    if reset_reference is None or not np.allclose(reset_reference, reset_days, rtol=0.0, atol=1e-8):
        raise ValueError(f"{detector} production reset days differ from configured boundaries")
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", required=True, choices=run.workflow.DETECTORS)
    parser.add_argument("--statistics-dir", type=Path,
                        default=ROOT / "20261111/corrected_statistics_4h_thinned")
    parser.add_argument(
        "--production-root",
        type=Path,
        help="Run output root containing detector fit products; defaults to statistics-dir/production.",
    )
    parser.add_argument(
        "--joint-input-root",
        type=Path,
        help=(
            "Detector fit root containing fits/ and tile_statistics/. Defaults to "
            "the detector's relative_response/ root under production-root."
        ),
    )
    parser.add_argument(
        "--optical-cache-root",
        type=Path,
        help="Six-LED optical cache root; defaults to relative_response_mode.json under joint-input-root.",
    )
    parser.add_argument("--maxiter", type=int, default=700,
                        help="Maximum L-BFGS-B iterations in this optimizer segment")
    parser.add_argument("--ftol", type=float, default=1e-7,
                        help="Relative objective-reduction stopping tolerance")
    parser.add_argument("--gtol", type=float, default=1e-4,
                        help="Projected-gradient stopping tolerance")
    parser.add_argument("--resume", action="store_true",
                        help="Continue the same joint optimization from its saved checkpoint")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reset-config", type=Path, default=ROOT / "wfi_pipeline/reset_events.yaml")
    parser.add_argument("--reciprocal-maxent-weight", type=float, default=MAXENT_U_WEIGHT)
    parser.add_argument(
        "--response-convention", choices=("original", "eric-reader"), default="original",
        help="Separate experiment: fit OUR TMM modulation using the unchanged reader's band normalization.",
    )
    parser.add_argument("--initial-fit-dir", type=Path,
                        help="Initialize from an existing full-history joint fit, without modifying it")
    parser.add_argument("--amber-photometry-path", type=Path, default=None,
                        help="Use self-contained native-DQ Amber v2 parquet directly instead of Zane/Amber v1 merge")
    parser.add_argument("--sed-posteriors-path", type=Path, default=None,
                        help="Stellar SED posteriors H5 (e.g. car201-posteriors-v3-all.h5)")
    parser.add_argument("--exclude-epoch", action="append", default=[],
                        help="Exclude a CAR201 epoch ID (repeatable, e.g. --exclude-epoch r010430400600)")
    parser.add_argument("--max-mjd", type=float, default=None,
                        help="Upper MJD cut for CAR201 observations (defaults to Stage 1 RCS max MJD in Amber v2 mode)")
    parser.add_argument("--keep-orphan-rolls", action="store_true",
                        help="Do not automatically drop roll groups with fewer than 2 passes after MJD filtering")
    args = parser.parse_args()
    if (args.maxiter <= 0 or not np.isfinite(args.ftol) or args.ftol <= 0.0
            or not np.isfinite(args.gtol) or args.gtol <= 0.0):
        parser.error("--maxiter, --ftol, and --gtol must be finite and positive")
    detector = args.detector
    production_root = (
        Path(args.production_root)
        if args.production_root is not None
        else args.statistics_dir / "production"
    )
    default_relative_root = production_root / detector.lower() / "relative_response"
    relative_root = (
        Path(args.joint_input_root)
        if args.joint_input_root is not None
        else default_relative_root
    )
    if args.optical_cache_root is None:
        mode_path = relative_root / "relative_response_mode.json"
        mode_config = json.loads(mode_path.read_text())
        from wfi_relative_response import resolve_portable_path

        optical_cache_root = resolve_portable_path(mode_config["response_cache_root"])
    else:
        mode_path = None
        optical_cache_root = Path(args.optical_cache_root)
    history_root = relative_root / "fits"
    cache_root = optical_cache_root
    reset_days = None
    reset_event_names = None
    for tile_id in range(TILE_COUNT):
        fit_path = history_root / f"tile_{tile_id:03d}/posterior_samples.npz"
        if not fit_path.is_file():
            raise FileNotFoundError(fit_path)
        with np.load(fit_path, allow_pickle=False) as fit_archive:
            local_days = np.asarray(
                fit_archive.get(
                    "reset_event_days",
                    fit_archive.get("ice_reset_days", fit_archive.get("ice_reset_day", [])),
                ),
                dtype=float,
            ).reshape(-1)
            local_names = np.asarray(
                fit_archive.get(
                    "reset_event_names",
                    [
                        "second_decon" if index == 0 else
                        "third_decon" if index == 1 else
                        f"reset_event_{index + 1}"
                        for index in range(local_days.size)
                    ],
                )
            ).astype(str).reshape(-1)
        if reset_days is None:
            reset_days = local_days
            reset_event_names = local_names
        elif not np.allclose(reset_days, local_days, rtol=0.0, atol=1.0e-10):
            raise ValueError("Per-tile fit archives disagree on reset-event days")
        elif not np.array_equal(reset_event_names, local_names):
            raise ValueError("Per-tile fit archives disagree on reset-event names")
    from reset_events import load_reset_config

    reset_config = load_reset_config(args.reset_config)
    configured_names = [event["name"] for event in reset_config["events"]]
    if reset_days.size != len(configured_names) or not np.array_equal(
        reset_event_names, np.asarray(configured_names).astype(str)
    ):
        raise ValueError("Fit reset-event count does not match the shared reset config")
    for index, event in enumerate(reset_config["events"]):
        if "day" in event and not np.isclose(
            reset_days[index], float(event["day"]), rtol=0.0, atol=1.0e-10
        ):
            raise ValueError(f"Fit reset boundary differs for event {event['name']}")
    import experiment_joint_wfi01_weekly_ice as weekly_ice

    weekly_ice.RESETS = reset_days.copy()
    detector_number = int(detector[3:])
    area_path = (
        ROOT / "external_reference_data/roman_effarea_v8_20240301"
        / f"Roman_effarea_v8_SCA{detector_number:02d}_20240301.ecsv"
    ).resolve()
    if not area_path.is_file():
        raise FileNotFoundError(f"Missing detector-specific effective area: {area_path}")
    experiment_name = (
        "car190_amber_joint_2day_reader_compatible"
        if args.response_convention == "eric-reader" else
        "car190_amber_joint_2day_reciprocal_maxent"
    )
    output = args.output_dir or relative_root / "experiments" / experiment_name
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"Refusing to overwrite existing fit output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    reference_mjd = Time(run.workflow.fit_model.ICE_REFERENCE_UTC, format="isot", scale="utc").mjd
    if args.amber_photometry_path is not None:
        if args.sed_posteriors_path is None:
            parser.error("--sed-posteriors-path is required with --amber-photometry-path")
        max_mjd = args.max_mjd
        if max_mjd is None:
            with np.load(history_root / "tile_000/posterior_samples.npz", allow_pickle=False) as ref_arch:
                max_rcs_day = float(np.max(np.asarray(ref_arch["observation_days"], dtype=float)))
            max_mjd = reference_mjd + max_rcs_day
        (
            source_ids, seds, magnitude, error, valid, common, frames, sample_meta
        ) = raw_amber_v2_training_sample(
            detector,
            args.amber_photometry_path,
            args.sed_posteriors_path,
            max_mjd=max_mjd,
            exclude_epochs=args.exclude_epoch,
            drop_orphan_rolls=not args.keep_orphan_rolls,
        )
        pass_names = tuple(sample_meta["pass_names"])
        pass_zero_point_group_ids = tuple(sample_meta["pass_zero_point_group_ids"])
        roll_group_names = tuple(sample_meta["roll_group_names"])
        print(
            f"{detector}: native Amber v2 sample has {len(source_ids)} stars and "
            f"{int(valid.sum())} measurements across {len(pass_names)} passes "
            f"({len(roll_group_names)} roll groups)",
            flush=True,
        )
    else:
        source_ids, seds, magnitude, error, valid, common, frames = raw_common_training_sample(detector)
        pass_names = tuple(run.PASSES)
        pass_zero_point_group_ids = tuple(
            run.workflow.fit_model.PASS_SET_CONFIG["ep3v2_ep4"]["zero_point_group_ids"]
        )
        roll_group_names = tuple(
            run.workflow.fit_model.PASS_SET_CONFIG["ep3v2_ep4"]["zero_point_group_names"]
        )
        sample_meta = {
            "pass_names": list(pass_names),
            "pass_zero_point_group_ids": list(pass_zero_point_group_ids),
            "roll_group_names": list(roll_group_names),
            "dropped_orphan_rolls": [],
            "excluded_epochs": [],
            "max_mjd": None,
            "amber_input": str(run.AMBER.resolve()),
            "sed_posteriors_input": str(run.workflow.FAINT_SED_PATH.resolve()),
        }
        print(f"{detector}: raw common sample has {len(source_ids)} stars and {int(valid.sum())} Amber measurements", flush=True)
    model = model_for_raw_sample(
        detector, source_ids, seds, valid, frames, area_path, history_root, cache_root,
        pass_names=pass_names, pass_zero_point_group_ids=pass_zero_point_group_ids,
    )
    objective = StudentObjective(model, magnitude, error, valid)
    forward_class = CachedPhotometryForward
    stellar_gradient_function = stellar_ice_gradient
    mode = model.mode_count
    led_kwargs = {}
    if args.response_convention == "eric-reader":
        h5_path = ROOT / "20261111/corrected_statistics_4h_thinned/production/wavelength_response_bundle/eric_v3_reference/ice_response_model_v3.h5"
        with h5py.File(h5_path, "r") as h5:
            led_kwargs = {
                "led_wavelength_nm": h5["led_bands/wavelength_nm"][()],
                "led_weights": h5["led_bands/weight"][()],
            }
    led = LedModel(
        effective_area_support(area_path), detector=detector,
        relative_response_root=relative_root,
        optical_cache_root=cache_root,
        **led_kwargs,
    )
    if led.basis.shape[0] != mode:
        raise ValueError(f"{detector}: CAR190/Amber modulation basis mismatch")

    star_days = np.array([
        [common_pass_mjd(frames, band, pass_name) - reference_mjd for pass_name in pass_names]
        for band in run.FILTERS
    ])
    led_days = np.unique(np.concatenate([item[9] for tiles in led.bands for item in tiles]))
    times = np.unique(np.r_[led_days, star_days.ravel()])
    baseline = tile_baseline_at_times(detector, history_root, times, reset_days)
    trajectory = PerTileRateModulation(times, baseline, reset_days, spacing_days=2.0)
    star_indices = np.searchsorted(times, star_days)
    np.testing.assert_allclose(times[star_indices], star_days, rtol=0.0, atol=1e-10)
    led_indices = [[np.searchsorted(times, item[9]) for item in tiles] for tiles in led.bands]

    if args.response_convention == "eric-reader":
        from reader_compatible_joint_forward import (
            ReaderCompatiblePhotometryForward,
            stellar_ice_gradient as reader_stellar_ice_gradient,
        )
        forward_class = ReaderCompatiblePhotometryForward
        stellar_gradient_function = reader_stellar_ice_gradient
        # Preserve the existing source model's fixed decon throughput terms,
        # not Eric's unrelated fitted gray levels. Roll/L-flat terms remain free
        # nuisance parameters in the stellar objective, as before.
        grey_offsets = np.zeros((TILE_COUNT, reset_days.size + 1), dtype=float)
        for tile in range(TILE_COUNT):
            gray_source = history_root / f"tile_{tile:03d}/posterior_samples.npz"
            with np.load(gray_source, allow_pickle=False) as source:
                if "reset_event_tile_log_offsets" in source:
                    tile_offsets = np.asarray(
                        source["reset_event_tile_log_offsets"], dtype=float
                    ).reshape(-1)
                else:
                    tile_offsets = np.asarray(
                        [source["post_reset_tile_log_offset"]]
                        + ([source["post_third_decon_tile_log_offset"]]
                           if "post_third_decon_tile_log_offset" in source else []),
                        dtype=float,
                    ).reshape(-1)
                if tile_offsets.size != reset_days.size:
                    raise ValueError(f"{detector} tile {tile} has incomplete reset offsets")
                # Stage 1 adds cumulative reset offsets to observed log flux
                # (observed_adj = y + sum_{r: t >= t_r} gamma_r), so the
                # predicted observed log response shifts by -cumsum(gamma).
                grey_offsets[tile, 1:] = -np.cumsum(tile_offsets)

        def gray_at_days(days):
            return grey_offsets[:, np.searchsorted(reset_days, np.asarray(days), side="right")]

        model.reader_gray_log_by_tile = gray_at_days(star_days)

    curvature = InverseWavelengthCurvature(
        effective_area_support(area_path), mode, grid_points=513,
        amplitude_scale=0.30, phase_scale=1.0,
    )
    maxent = ReciprocalWavelengthMaxEnt(curvature)
    nopt = len(objective.coordinate_scale) + 1
    ice_parameters = np.zeros((TILE_COUNT, trajectory.parameter_count), dtype=float)
    initial_shared = np.zeros(objective.coordinate_scale.size, dtype=float)
    initial = np.r_[initial_shared / objective.coordinate_scale, np.log(6.0), ice_parameters.ravel()]
    if args.initial_fit_dir is not None:
        with np.load(args.initial_fit_dir / "joint_fit.npz", allow_pickle=False) as previous:
            np.testing.assert_array_equal(previous["source_ids"].astype(str), source_ids)
            np.testing.assert_array_equal(previous["stellar_valid"], valid)
            previous_shared = np.asarray(previous["parameters"], float)
        with np.load(args.initial_fit_dir / "joint_weekly_ice_fit.npz", allow_pickle=False) as previous:
            np.testing.assert_allclose(previous["times"], times, rtol=0, atol=1e-10)
            np.testing.assert_allclose(previous["baseline_thickness_nm"], baseline, rtol=0, atol=1e-10)
            previous_ice = np.asarray(previous["ice_parameters"], float)
            previous_extra = float(previous["extra_student_t_scale_mmag"])
        initial = np.r_[previous_shared / objective.coordinate_scale,
                        np.log(previous_extra), previous_ice.ravel()]
    if args.resume:
        checkpoint_path = output / "optimizer_checkpoint.npz"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"No joint-fit checkpoint to resume: {checkpoint_path}")
        with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
            initial = np.asarray(checkpoint["coordinates"], dtype=float)
        if initial.shape != (nopt + TILE_COUNT * trajectory.parameter_count,):
            raise ValueError("Saved optimizer checkpoint dimensions do not match this fit")

    sigma = np.full(trajectory.parameter_count, 1.5)
    for event_index, event in enumerate(reset_config["events"]):
        prior = event.get("relative_response_warmup") or event.get("thickness_prior", {})
        sigma[trajectory.specs[event_index + 1]["initial_index"]] = float(
            prior.get("log_sigma", 1.5)
        )
    roll_fitted_flags, roll_support = roll_offset_identifiability(
        valid, pass_zero_point_group_ids, run.FILTERS
    )
    zp_bounds = []
    for fi in range(len(run.FILTERS)):
        for gid in range(model.zero_point_group_count):
            if roll_fitted_flags[fi, gid]:
                zp_bounds.append((-25.0, 25.0))
            else:
                zp_bounds.append((0.0, 0.0))
                initial[2 * mode + fi * model.zero_point_group_count + gid] = 0.0
    shared_bounds = [(-3.0, 3.0)] * mode + [(-10.0, 10.0)] * mode
    shared_bounds += zp_bounds
    shared_bounds += [(np.log(1e-4), np.log(100.0))]
    shared_bounds[7] = shared_bounds[8] = (-6.0, 6.0)
    bounds = shared_bounds + [(-np.log(4.0), np.log(4.0))] * (
        TILE_COUNT * trajectory.parameter_count
    )
    calls = 0

    def total(values):
        nonlocal calls
        ice_parameters_local = values[nopt:].reshape(TILE_COUNT, trajectory.parameter_count)
        thickness, jacobian = trajectory.evaluate(ice_parameters_local, with_jacobian=True)
        model.tile_thickness_by_id = thickness[:, star_indices]
        objective.forward = forward_class(model)
        try:
            stellar, stellar_gradient = objective(values[:nopt])
        except NonPassiveReflectionError:
            # Keep line-search probes inside the passive optical domain instead
            # of aborting a long multistart/continuation run.
            optical = values[:2 * mode]
            barrier = 1.0e12 + 1.0e8 * float(optical @ optical)
            barrier_gradient = np.zeros_like(values)
            barrier_gradient[:2 * mode] = 2.0e8 * optical
            return barrier, barrier_gradient
        physical = values[:2 * mode] * objective.coordinate_scale[:2 * mode]
        maxent_cost, maxent_gradient = maxent.evaluate(physical, args.reciprocal_maxent_weight)
        curvature_cost, curvature_gradient, _, _ = curvature.evaluate(physical, CURVATURE_WEIGHT)
        led_cost, led_optical, led_ice = led_loss(
            led, physical, thickness, jacobian, led_indices
        )
        stellar_ice = stellar_gradient_function(objective, values[:nopt], jacobian, star_indices)
        ice_prior = 0.5 * np.sum((ice_parameters_local / sigma[None, :]) ** 2)
        gradient = np.empty_like(values)
        gradient[:nopt] = stellar_gradient
        gradient[:2 * mode] += (
            maxent_gradient + curvature_gradient + led_optical
        ) * objective.coordinate_scale[:2 * mode]
        gradient[nopt:] = (
            led_ice + stellar_ice + ice_parameters_local / sigma[None, :] ** 2
        ).ravel()
        calls += 1
        if calls % 10 == 0:
            print(
                f"{detector}: eval {calls}; joint={stellar + led_cost + ice_prior + maxent_cost + curvature_cost:.5f}; "
                f"CAR190 chi2={2*led_cost:.3f}; reciprocal MaxEnt={maxent_cost:.3f}; curvature={curvature_cost:.3f}",
                flush=True,
            )
        return stellar + led_cost + ice_prior + maxent_cost + curvature_cost, gradient

    initial_value, initial_gradient = total(initial)
    check_indices = (0, mode, nopt, len(initial) - 1)
    gradient_errors = []
    for index in check_indices:
        step = 1e-4
        upper, lower = initial.copy(), initial.copy()
        upper[index] += step
        lower[index] -= step
        numerical = (total(upper)[0] - total(lower)[0]) / (2.0 * step)
        gradient_errors.append(abs(numerical - initial_gradient[index]) / (1.0 + abs(numerical)))
    if max(gradient_errors) > 2e-3:
        raise RuntimeError(f"{detector}: joint reciprocal-MaxEnt gradient check failed: {gradient_errors}")

    def checkpoint(values):
        np.savez_compressed(output / "optimizer_checkpoint.npz", coordinates=values)

    started = time.monotonic()
    result = minimize(
        total, initial, jac=True, bounds=bounds, method="L-BFGS-B", callback=checkpoint,
        options={"maxiter": args.maxiter, "ftol": args.ftol, "gtol": args.gtol, "maxls": 30},
    )
    final_value, _ = total(result.x)
    fitted_parameters = result.x[nopt:].reshape(TILE_COUNT, trajectory.parameter_count)
    fitted_thickness, fitted_ice_jacobian = trajectory.evaluate(
        fitted_parameters, with_jacobian=True
    )
    model.tile_thickness_by_id = fitted_thickness[:, star_indices]
    objective.forward = forward_class(model)
    stellar_value, stellar_prediction, _, _, _, _ = objective.state(result.x[:nopt])
    shared_parameters = result.x[:nopt - 1] * objective.coordinate_scale
    maxent_cost, _ = maxent.evaluate(shared_parameters[:2 * mode], args.reciprocal_maxent_weight)
    curvature_cost, _, amp_cost, phase_cost = curvature.evaluate(
        shared_parameters[:2 * mode], CURVATURE_WEIGHT
    )
    fitted_led_cost, _, _ = led_loss(
        led,
        shared_parameters[:2 * mode],
        fitted_thickness,
        fitted_ice_jacobian,
        led_indices,
    )
    led_observation_count = sum(
        np.asarray(item[6]).size for band_tiles in led.bands for item in band_tiles
    )
    report = {
        "detector": detector,
        "run_mode": (
            "native_amber_v2_sed_v3_student_t_joint_fit"
            if args.amber_photometry_path is not None else
            "raw_common_zane_amber_student_t_joint_fit"
        ),
        "pass_set": (
            f"amber_v2_{len(pass_names)}pass"
            if args.amber_photometry_path is not None else
            "ep3v2_ep4"
        ),
        "response_convention": args.response_convention,
        "full_independent_tile_histories_in_fit": True,
        "initial_fit_dir": str(args.initial_fit_dir) if args.initial_fit_dir is not None else None,
        "amber_input": sample_meta["amber_input"],
        "sed_posteriors_input": sample_meta["sed_posteriors_input"],
        "pass_names": sample_meta["pass_names"],
        "pass_zero_point_group_ids": sample_meta["pass_zero_point_group_ids"],
        "roll_group_names": sample_meta["roll_group_names"],
        "dropped_orphan_rolls": sample_meta["dropped_orphan_rolls"],
        "excluded_epochs": sample_meta["excluded_epochs"],
        "max_mjd": sample_meta["max_mjd"],
        "roll_identifiability": roll_support,
        "training_selection": (
            "native Amber v2 guided passes within RCS MJD span; (dq_flag & 3) == 0; "
            "per-SCA source-level saturation veto; orphan roll groups dropped; "
            f"excluded epochs={sample_meta['excluded_epochs']}; "
            "successful SED v3 (faint+bright) posteriors; source/filter groups require >=2 visits"
            if args.amber_photometry_path is not None else
            "raw ep3v2/ep4 Zane rows with current DQ/saturation cuts, union of pass source coverage, "
            "successful faint-v2 SEDs, joined to finite Amber rows; source/filter groups require >=2 visits; "
            "no prior fit tables, manual exclusions, or repeat-outlier output tables used"
        ),
        "training_stars": len(source_ids),
        "training_measurements": int(valid.sum()),
        "CAR190_observations": int(led_observation_count),
        "initialization": (
            "existing saved joint modulation, roll offsets, extra scale, and full tile rate controls"
            if args.initial_fit_dir is not None else
            "zero spectral modulation, zero roll offsets, and zero rate-control multipliers; no warm-up fit"
        ),
        "ice_history_fit_root": str(history_root),
        "reset_days": reset_days.tolist(),
        "reset_event_names": configured_names,
        "reset_config_sha256": reset_config["sha256"],
        "optical_cache_root": str(cache_root),
        "relative_response_root": str(relative_root),
        "joint_input_root": str(relative_root),
        "spectral_maxent": "relative entropy of reconstructed log-amplitude integrated over normalized reciprocal wavelength",
        "reciprocal_maxent_weight": float(args.reciprocal_maxent_weight),
        "curvature_weight": CURVATURE_WEIGHT,
        "optimizer_ftol": float(args.ftol),
        "optimizer_gtol": float(args.gtol),
        "curvature_grid_points": 513,
        "phase_smoothness_weight": PHASE_SMOOTHNESS_WEIGHT,
        "ice_rate_control_spacing_days": 2.0,
        "total_ice_parameters": int(fitted_parameters.size),
        "ice_histories_refitted": True,
        "TMM_parameters_refitted": False,
        "reader_gray_log_offsets_by_tile": grey_offsets.tolist() if args.response_convention == "eric-reader" else None,
        "reader_gray_source": str(history_root / "tile_###/posterior_samples.npz") if args.response_convention == "eric-reader" else None,
        "maxent_penalty_final": float(maxent_cost),
        "curvature_penalty_final": float(curvature_cost),
        "curvature_log_amplitude_penalty_final": float(amp_cost),
        "curvature_phase_penalty_final": float(phase_cost),
        "car190_chi2": float(2.0 * fitted_led_cost),
        "stellar_objective_including_phase_regularization": float(stellar_value),
        "joint_objective_initial": float(initial_value),
        "joint_objective_final": float(final_value),
        "extra_student_t_scale_mmag": float(np.exp(result.x[nopt - 1])),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "iterations": int(result.nit),
        "seconds": float(time.monotonic() - started),
        "gradient_check_max_relative_discrepancy": float(max(gradient_errors)),
        "ice_change_p16_median_p84_nm": np.percentile(fitted_thickness - baseline, [16, 50, 84], axis=0).tolist(),
        "max_abs_ice_change_nm": float(np.max(np.abs(fitted_thickness - baseline))),
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        output / "joint_weekly_ice_fit.npz",
        times=times,
        baseline_thickness_nm=baseline,
        fitted_thickness_nm=fitted_thickness,
        ice_parameters=fitted_parameters,
        shared_parameters=shared_parameters,
        extra_student_t_scale_mmag=np.exp(result.x[nopt - 1]),
        source_ids=np.asarray(source_ids),
        amber_prediction_mag=stellar_prediction / 1000.0,
        car190_chi2=2.0 * fitted_led_cost,
    )
    np.savez_compressed(
        output / "joint_fit.npz",
        parameters=shared_parameters,
        source_ids=np.asarray(source_ids),
        stellar_valid=valid,
        stellar_prediction_mag=stellar_prediction / 1000.0,
        wavelengths_nm=model.wavelengths_nm,
        basis=model.basis,
        pass_names=np.asarray(pass_names),
        pass_zero_point_group_ids=np.asarray(pass_zero_point_group_ids, dtype=np.int16),
        roll_group_names=np.asarray(roll_group_names),
        car190_chi2=2.0 * fitted_led_cost,
        ice_history_fit_root=str(history_root),
        optical_cache_root=str(cache_root),
    )
    np.savez_compressed(output / "training_inputs.npz", magnitude=magnitude, error=error, valid=valid)
    console_report = {
        key: value for key, value in report.items()
        if key not in ("ice_change_p16_median_p84_nm", "reader_gray_log_offsets_by_tile")
    }
    print(json.dumps(console_report, indent=2), flush=True)
    if not result.success:
        raise RuntimeError(f"{detector}: joint fit failed: {result.message}")


if __name__ == "__main__":
    main()
