# WFI Nexus Reduction Handoff

The calibrated-data reducer runs on Nexus. Its standard mode uses S3 with a MAST
supplement; an explicit single-detector mode can instead fetch all calibrated
images from MAST without accessing S3. Keep reduction runtime, MAST access, and
telemetry queries on Nexus; the local model-pipeline refactor starts from the
corrected-statistics directory transferred from the dated Nexus run.

## Run on Nexus

Run the maintained Nexus checkout with its normal credential and software
environment. For the production 256-pixel tile layout, explicitly pass
`--tile-size 256`:

```bash
./run_wfi_reduction_pipeline.py --tile-size 256
```

The default reduces WFI01–WFI18 sequentially; use `--detector WFI##` for one
detector, or `--workers N` to reduce several detectors concurrently. The
pipeline's default run root is date-named (`YYYYMMDD`); pass `--run-root PATH`
only when the desired dated data root is elsewhere. A single-detector example is:

```bash
./run_wfi_reduction_pipeline.py \
  --detector WFI01 \
  --tile-size 256 \
  --run-root /path/to/wfi_data/20261113
```

To rebuild one detector using MAST only, pass `--mast-only` and an explicit
detector. This mode does not list, download, or otherwise access the S3 bucket.
It also rebuilds raw detector statistics and refits the side-swap and
count-space corrections rather than reusing earlier statistics or correction
tables:

```bash
./run_wfi_reduction_pipeline.py \
  --mast-only \
  --detector WFI17 \
  --tile-size 256 \
  --run-root /path/to/CAR190_reduction
```

Both modes use the MAST index, explicit PD2 photodiode-telemetry queries, and
the `WFI_MCE_ADC_WTSM00` detector-temperature stream. Public MAST access works
anonymously; an optional local `mast_api_token.txt` is used when valid, and a
rejected token falls back to anonymous access. Images are streamed into memory;
there is no persistent image cache.
After photodiode and side-swap scaling, each detector's reduction estimates a
grey log gain per tile for program 1063 relative to 1039 before fitting ACM.
It compares local log-count trends (three samples per side, temperature
adjusted when available) at program switches. At least four LEDs must contribute
to a switch. Known step windows, long gaps and large temperature excursions
are excluded. A tile needs at least three usable switches, both directions
with consistent sign, and a median offset of at least 0.001 in log counts
and three robust scatter widths. Otherwise the applied offset is zero.

Check `program_switch_count` and `program_1063_log_correction` in the tile
fit summary. `program_log_correction` in the exposure table is already part
of `count_log_correction`. Version 2 correction caches predate this fit and
must be regenerated. No detector-specific offset or extra CLI flag is needed.

## Handoff artifacts

Each dated run root contains:

```text
<run-root>/
  raw_statistics/          # uncorrected detector-count sufficient statistics
  statistics/              # side-swap-corrected, photodiode-scaled statistics
  corrected_statistics/    # count-space corrections already applied
  corrections/             # side-swap and count-correction tables/provenance
  telemetry/               # PD2 and WTSM00 telemetry used by the run
  diagnostics/             # reduction/correction diagnostics
  all_wfi_rcs_flat_index.csv
  *_rrn_inventory.csv
  pipeline.log
  pipeline_manifest.json
```

Transfer the dated run root (or at minimum its `corrected_statistics/` folder
and manifest) to the local model environment. Use the manifest to verify the
source run and the selected tile size. The canonical correction input for model
fitting is the corrected statistics; the same count-correction table must not
be applied again.

The local pipeline's default production input is the 4-hour, 256-pixel derived
directory. It is made from the transferred corrected statistics without
changing them:

```bash
python wfi_pipeline/thin_wfi_statistics.py \
  --source-dir /path/to/20261113/corrected_statistics \
  --output-dir /path/to/20261113/corrected_statistics_4h_thinned \
  --spacing-hours 4 \
  --tile-size 256
```

This thinning preserves all Program 1039 rows and selects complete Program 1063
six-LED cycles. It does not average the sufficient statistics or apply another
correction. Keep the original `corrected_statistics/` tree as the canonical
audit input and use the output manifest to record which thinned input was fit.

## Nexus dependencies and troubleshooting boundary

Use the Nexus deployment's existing `run_wfi_reduction_pipeline.py` and its
installed MAST/ASDF/telemetry dependencies. Do not try to run the reduction
from the local model checkout: Nexus credentials, MAST connectivity, and the
reduction runtime are intentionally not part of the local fit pipeline. A
failed or partial reduction is not a valid handoff; require a complete
`pipeline_manifest.json` and all expected detector corrected-statistics files
before transferring the run.
