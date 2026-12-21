# Paper Machine-Readable Data (`docs/paper_data/`)

Machine-readable CSV datasets underlying every numerical table and figure in
`docs/WFI_TMM_PRODUCTION_MODEL.md` / `.pdf`, generated deterministically from the
`20261216/full_tmm_pipeline_v3` production run by `docs/export_paper_data.py`.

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
| `table_09_wfi02_rcs_likelihood_by_led.csv` | Table 9 | WFI02 RCS production-weighted $\chi^2$/group and log-likelihood gains by LED (256 tiles). |
| `table_A1_detector_summary.csv` | Table A1 | Per-detector summary of CAR201 counts, excess scatter $\sigma_{\mathrm{det},D}$, median error, median filter NMAD, and CAR201/RCS gains. |
| `table_A2_detector_segment_rates.csv` | Table A2 | Per-detector mean ice-deposition rates for Segments 1--4 and Segment 3 $\to$ 4 fractional reductions. |

## Figures

| File | Paper Figure | Description |
| --- | --- | --- |
| `figure_01a_rcs_led_spectra.csv` | Figure 1(a) | Six RCS LED relative spectra above the 5%-of-peak cutoff. |
| `figure_01b_wfi02_effective_areas.csv` | Figure 1(b) | WFI02 v8 filter effective areas ($\mathrm{m}^2$ and peak-normalized). |
| `figure_01c_example_star_photon_sed.csv` | Figure 1(c) | Reconstructed photon SED (peak-normalized) for example WFI02 K-type star Gaia DR3 `2128134408017300864`. |
| `figure_02_wfi02_tile135_raw_vs_corrected.csv` | Figure 2 | Raw and count-space-corrected RCS group-mean log responses (millilog) for WFI02 tile 135 by LED and program. |
| `figure_03_wfi02_tile135_ice_history.csv` | Figure 3 | Preliminary constant-rate, RCS-only, and joint ice-thickness (nm) and deposition-rate (nm/day) histories for WFI02 tile 135. |
| `figure_04_wfi02_tile135_rcs_model_data.csv` | Figure 4 | Corrected RCS group means, effective uncertainties, model predictions, and residuals (millilog) for WFI02 tile 135 across all six LEDs. |
| `figure_05_focal_plane_ice_thickness_segment_ends.csv` | Figure 5 | Joint-model ice thickness (nm) for all 4,608 tiles at the ends of Segments 2, 3, and 4. |
| `figure_06_wfi02_car201_visits.csv` | Figure 6 | WFI02 CAR201 per-visit observed magnitude changes (16th, 50th, 84th percentiles, mmag) in the joint model's zero-ice frame. |
| `figure_06_wfi02_car201_model_curves.csv` | Figure 6 | Dense 0.25-day RCS-only and joint-model zero-ice magnitude response curves (16th, 50th, 84th percentiles, mmag) for WFI02. |
| `figure_07_wfi02_tile135_complex_reflectance.csv` | Figure 7 | Unmodulated (RCS-only) and modulated (joint) ice-free complex reflection amplitude, unwrapped phase, and real/imaginary components for WFI02 tile 135. |
| `figure_A1a_all_detector_car201_by_filter.csv` | Figure A1(a) | Complete 144-row unrounded CAR201 residual NMAD and Student-$t$ log-likelihood comparison (18 detectors $\times$ 8 filters). |
| `figure_A1b_all_detector_rcs_by_led.csv` | Figure A1(b) | Complete 108-row unrounded RCS weighted $\chi^2$/group and log-likelihood comparison (18 detectors $\times$ 6 LEDs). |
