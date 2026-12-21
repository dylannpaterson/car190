"""Resolve pipeline output directories used by paper analysis tools."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PaperRunPaths:
    run_root: Path
    statistics_dir: Path
    production_dir: Path
    input_dir: Path | None
    model_route: str = "relative_response"
    reset_days: tuple[float, ...] = ()
    reset_names: tuple[str, ...] = ()


def resolve_pipeline_run(path: Path) -> PaperRunPaths:
    """Resolve a pipeline run root, date root, or its ``production`` parent.

    Supported inputs include the pipeline output directory itself, its date
    directory (for example ``20261216`` or ``20261117``), or the date
    directory's ``production`` directory. The pipeline manifest is
    authoritative for the model route, reset boundaries, and input-data root.
    """
    requested = Path(path).expanduser().resolve()
    candidates = (
        requested,
        requested / "full_tmm_pipeline",
        requested / "production/pipeline_runs/full_tmm",
        requested / "pipeline_runs/full_tmm",
        requested / "production/pipeline_runs/relative_response",
        requested / "pipeline_runs/relative_response",
    )
    run_root = next(
        (candidate for candidate in candidates if (candidate / "pipeline_manifest.json").is_file()),
        None,
    )
    if run_root is None:
        raise FileNotFoundError(
            f"No pipeline manifest found at or below {requested}"
        )

    manifest = json.loads((run_root / "pipeline_manifest.json").read_text())
    statistics_dir = run_root / "corrected_statistics_4h_thinned"
    production_dir = run_root / "production"
    if not statistics_dir.is_dir():
        raise FileNotFoundError(
            f"Pipeline statistics are not ready: {statistics_dir}"
        )
    if not production_dir.is_dir():
        raise FileNotFoundError(
            f"Pipeline production outputs are not ready: {production_dir}"
        )

    input_value = manifest.get("input_path")
    input_dir = Path(input_value).expanduser().resolve() if input_value else None
    model_route = str(manifest.get("model_route") or "relative_response")
    settings = manifest.get("settings", {})
    reset_config_events = settings.get("reset_configuration", {}).get("events", [])
    if reset_config_events:
        reset_days = tuple(float(event["day"]) for event in reset_config_events)
        reset_names = tuple(str(event["name"]) for event in reset_config_events)
    else:
        raw_days = settings.get("reset_event_days") or ()
        reset_days = tuple(float(day) for day in raw_days)
        default_names = ("second_decon", "third_decon", "dry_out")
        reset_names = tuple(
            default_names[i] if i < len(default_names) else f"reset_{i + 2}"
            for i in range(len(reset_days))
        )
    return PaperRunPaths(
        run_root=run_root,
        statistics_dir=statistics_dir,
        production_dir=production_dir,
        input_dir=input_dir,
        model_route=model_route,
        reset_days=reset_days,
        reset_names=reset_names,
    )


def load_joint_training_sample(detector: str, summary: dict, joint_fit_module):
    """Load CAR201 training inputs matching a saved Stage 2 summary (v1 or Amber v2 + SED v3)."""
    if summary.get("run_mode") == "native_amber_v2_sed_v3_student_t_joint_fit":
        (
            source_ids,
            seds,
            magnitude,
            error,
            valid,
            common,
            frames,
            meta,
        ) = joint_fit_module.raw_amber_v2_training_sample(
            detector,
            summary["amber_input"],
            summary["sed_posteriors_input"],
            max_mjd=summary.get("max_mjd"),
            exclude_epochs=summary.get("excluded_epochs") or (),
            drop_orphan_rolls=bool(summary.get("dropped_orphan_rolls", True)),
        )
        return (
            source_ids,
            seds,
            magnitude,
            error,
            valid,
            common,
            frames,
            tuple(meta["pass_names"]),
            tuple(meta["pass_zero_point_group_ids"]),
            tuple(meta["roll_group_names"]),
        )
    source_ids, seds, magnitude, error, valid, common, frames = (
        joint_fit_module.raw_common_training_sample(detector)
    )
    run_mod = joint_fit_module.run
    cfg = run_mod.workflow.fit_model.PASS_SET_CONFIG["ep3v2_ep4"]
    return (
        source_ids,
        seds,
        magnitude,
        error,
        valid,
        common,
        frames,
        tuple(run_mod.PASSES),
        tuple(cfg["zero_point_group_ids"]),
        tuple(cfg["zero_point_group_names"]),
    )
