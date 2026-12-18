import numpy as np

from assemble_eric_v3_ice_response_candidate import gray_levels_from_log_offsets


def test_incremental_gray_offsets_match_unchanged_reader_step_factors():
    offsets = np.log(np.array([
        [0.9998, 1.0004, 0.9996],
        [1.0002, 0.9997, 1.0003],
    ]))
    names = ["second_decon", "third_decon", "dry_out"]

    levels = gray_levels_from_log_offsets(offsets, names)

    np.testing.assert_allclose(
        1.0 + np.cumsum(levels, axis=1),
        np.exp(-np.cumsum(offsets, axis=1)),
        rtol=1e-14,
        atol=1e-14,
    )


def test_two_reset_gray_conversion_uses_negated_cumulative_offsets():
    offsets = np.log(np.array([
        [0.9998, 1.0004],
        [1.0002, 0.9997],
    ]))

    levels = gray_levels_from_log_offsets(
        offsets, ["second_decon", "third_decon"]
    )

    np.testing.assert_allclose(
        1.0 + np.cumsum(levels, axis=1),
        np.exp(-np.cumsum(offsets, axis=1)),
        rtol=1e-14,
        atol=1e-14,
    )
