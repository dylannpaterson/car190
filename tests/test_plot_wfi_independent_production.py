from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import plot_wfi_independent_production as plotting


def test_rate_trajectory_plot_uses_archived_prior_center():
    prior_center = 12.0
    data = {
        "reset_days": np.asarray([12.9]),
        "modeled": np.zeros((1, 2)),
        "node_rates": np.ones((2, 2)),
        "node_thickness": np.ones((2, 2)),
        "node_multipliers": np.ones((2, 2)),
        "days": np.asarray([0.0, 1.0]),
        "repeats": np.asarray([0, 1]),
        "ar_rows": [],
        "trajectory_rate_prior_mean_nm_day": prior_center,
    }
    with tempfile.TemporaryDirectory() as temporary:
        output_root = Path(temporary)
        with (
            patch.object(plotting, "tile_fit_dirs", return_value=[]),
            patch.object(plotting, "load_time_annotations", return_value=[]),
            patch.object(plotting, "load_detector_data", return_value=data),
            patch.object(plotting, "production_plot_data", return_value={}),
            patch.object(plotting, "save_independent_trajectory_plot"),
            patch.object(plotting, "save_rate_histogram"),
            patch.object(plotting, "save_tile_rate_map_plot"),
            patch.object(plotting, "save_tile_map_plot"),
            patch.object(plotting, "save_tile_fit_plot"),
            patch.object(plotting, "save_tile_data_model_time_plot"),
            patch.object(plotting, "save_tile_fit_scatter_plot"),
            patch.object(plotting, "save_independent_map_plot"),
            patch.object(plotting, "read_csv_rows", return_value=[]),
            patch.object(plotting, "save_np_node_plot") as save_node_plot,
        ):
            plotting.save_detector_plots(
                "WFI02",
                output_root=output_root,
                statistics_path=output_root / "statistics.csv",
            )

    plotted_samples = save_node_plot.call_args.args[1]
    assert plotted_samples["trajectory_rate_prior_mean_nm_day"].item() == prior_center
