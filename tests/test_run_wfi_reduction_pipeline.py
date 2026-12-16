import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from astroquery.exceptions import LoginError
import numpy as np
from wfi_pipeline import run_wfi_reduction_pipeline as reducer


class ProgramAlignmentTests(unittest.TestCase):
    def series(self, gain):
        repeat = np.arange(35)
        days = repeat * 0.2 + 0.01 * np.sin(repeat)
        alternate = (repeat // 7) % 2 == 1
        acm = (repeat >= 14).astype(float)
        return [
            dict(
                days=days,
                repeat=repeat,
                program=np.where(alternate, "1063", "1039"),
                values=np.exp(0.01 * (led - 3) * days + gain * alternate + 0.023 * acm),
                day26_step=acm,
            )
            for led in range(1, 7)
        ]

    def test_recovers_either_gain_sign_without_absorbing_acm(self):
        for gain in (-0.004, 0.0, 0.009):
            data = self.series(gain)
            data[0]["values"][21:] *= 1.02  # one anomalous LED
            correction, count = reducer.fit_program_alignment(data, None)
            self.assertEqual(count, 3)
            self.assertAlmostEqual(correction, -gain)

    def test_one_transition_or_opposing_evidence_cannot_set_gain(self):
        data = self.series(0.006)
        for entry in data:
            entry["values"][28:] *= np.exp(0.012)
        self.assertEqual(reducer.fit_program_alignment(data, None), (0.0, 3))
        for entry in data:
            entry["days"][20:] += 10
            entry["days"][21:] += 10
            entry["days"][28:] += 10
        self.assertEqual(reducer.fit_program_alignment(data, None), (0.0, 1))


class ReductionPipelineSourceModeTests(unittest.TestCase):
    def test_local_defaults_resolve_from_repository_root(self):
        repository_root = Path(reducer.__file__).resolve().parents[1]
        self.assertEqual(reducer.ROOT, repository_root)
        self.assertEqual(reducer.DEFAULT_MAST_TOKEN, repository_root / "mast_api_token.txt")
        self.assertEqual(
            reducer.DEFAULT_TEMPERATURE_QUADRATIC_COEFFICIENTS,
            repository_root / "temperature_quadratic_coefficients.csv",
        )

    def test_invalid_local_mast_token_falls_back_to_anonymous_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            token_path = Path(temporary) / "mast_api_token.txt"
            token_path.write_text("invalid-token")
            authenticated_session = Mock()
            authenticated_session.login.side_effect = LoginError("invalid token")
            anonymous_session = Mock()
            with patch(
                "astroquery.mast.MastMissions",
                side_effect=[authenticated_session, anonymous_session],
            ):
                session = reducer.login_to_mast(token_path)

        self.assertIs(session, anonymous_session)
        authenticated_session.login.assert_called_once_with(token="invalid-token")

    def test_missing_mast_token_is_optional(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.assertIsNone(
                reducer._read_mast_token(Path(temporary) / "missing-token.txt")
            )

    def test_roman_telem_resolves_from_active_conda_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            conda_prefix = root / "conda"
            binary = conda_prefix / "bin" / "roman-telem"
            binary.parent.mkdir(parents=True)
            binary.write_text("#!/bin/sh\n")
            binary.chmod(0o755)

            with (
                patch.object(reducer.sys, "executable", str(root / "other" / "python")),
                patch.object(reducer.sys, "prefix", str(root / "venv")),
                patch.object(reducer.sys, "exec_prefix", str(root / "base")),
                patch.dict(reducer.os.environ, {"CONDA_PREFIX": str(conda_prefix)}),
                patch.object(reducer.shutil, "which", return_value=None),
            ):
                self.assertEqual(
                    reducer.resolve_roman_telem_binary(),
                    str(binary),
                )

    def test_ice_monitor_telemetry_passes_mast_token_only_in_environment(self):
        secret = "test-mast-token-not-for-logs"
        telemetry = {"source": "roman-telem-ice-monitor", "values": {}}

        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            token_path = temporary_path / "mast_api_token.txt"
            token_path.write_text(f"MAST_API_TOKEN={secret}\n")
            output_path = temporary_path / "telemetry" / "pd2.csv"
            exposure_path = output_path.with_name("pd2_exposures.csv")
            status_messages = []

            def fake_run(command, *, check, env):
                exposure_path.parent.mkdir(parents=True, exist_ok=True)
                exposure_path.write_text("stub")
                self.assertTrue(check)
                self.assertNotIn(secret, command)
                self.assertEqual(env["MAST_API_TOKEN"], secret)

            with (
                patch.dict(reducer.os.environ, {"MAST_API_TOKEN": "stale-token"}),
                patch.object(reducer.subprocess, "run", side_effect=fake_run) as run,
                patch.object(
                    reducer,
                    "load_ice_monitor_photodiode_exposure_summary",
                    return_value=telemetry,
                ),
                patch.object(
                    reducer,
                    "resolve_roman_telem_binary",
                    return_value="/env/bin/roman-telem",
                ),
                patch.object(reducer, "status", side_effect=status_messages.append),
            ):
                result = reducer.run_ice_monitor_telemetry(
                    [
                        {
                            "exposure_start_time": "2026-09-12T01:25:50.714Z",
                            "exposure_end_time": "2026-09-12T01:26:50.714Z",
                        }
                    ],
                    token_path,
                    "pd2",
                    1039,
                    output_path,
                )

            self.assertIs(result, telemetry)
            run.assert_called_once()
            self.assertTrue(status_messages)
            self.assertNotIn(secret, " ".join(status_messages))

    def test_mast_only_all_detectors_is_default_and_s3_is_opt_in(self):
        args = reducer.parse_args([])
        self.assertTrue(args.mast_only)
        self.assertIsNone(args.detector)

        args = reducer.parse_args(["--detector", "WFI17"])
        self.assertTrue(args.mast_only)
        self.assertEqual(args.detector, "WFI17")

        args = reducer.parse_args(["--s3-with-mast-supplement"])
        self.assertFalse(args.mast_only)

        with self.assertRaises(SystemExit):
            reducer.parse_args(
                [
                    "--reuse-corrections-from",
                    "20261202",
                ]
            )
        with self.assertRaises(SystemExit):
            reducer.parse_args(["--mast-only", "--s3-with-mast-supplement"])

    def test_default_main_uses_mast_only_and_requests_all_detectors(self):
        rows = [
            {"detector": detector, "program": program}
            for detector in reducer.DEFAULT_DETECTORS
            for program in reducer.UNIFIED_PROGRAMS
        ]
        telemetry = {
            "source": "roman-telem-ice-monitor",
            "channel": "pd2",
            "mnemonic": "test",
            "summary_path": "telemetry.csv",
            "exposure_summary_path": "",
            "values": {},
            "reference_mode": "first_non_warmup_per_led",
            "reference_values": {},
        }

        with tempfile.TemporaryDirectory() as temporary:
            run_root = Path(temporary) / "reduction"
            with (
                patch.object(reducer, "list_s3_products") as list_s3,
                patch.object(reducer, "refresh_index", return_value=rows) as refresh,
                patch.object(reducer, "read_index_rows", return_value=rows),
                patch.object(reducer, "prepare_temperature_telemetry", return_value=(None, None)),
                patch.object(reducer, "read_optional_index", return_value={}),
                patch.object(reducer.shutil, "copy2"),
                patch.object(reducer, "run_ice_monitor_telemetry", return_value=telemetry),
                patch.object(reducer, "merge_telemetry_summaries", return_value=telemetry),
                patch.object(reducer, "login_to_mast", return_value=object()),
                patch.object(reducer, "make_image_fetcher", return_value=object()),
                patch.object(reducer, "run_detector") as run_detector,
                patch.object(reducer, "configure_pipeline_log", return_value=Path("pipeline.log")),
            ):
                reducer.main(
                    [
                        "--tile-size",
                        "256",
                        "--run-root",
                        str(run_root),
                    ]
                )

            list_s3.assert_not_called()
            self.assertEqual(
                refresh.call_args.kwargs["detectors"],
                list(reducer.DEFAULT_DETECTORS),
            )
            self.assertEqual(run_detector.call_count, len(reducer.DEFAULT_DETECTORS))
            for call in run_detector.call_args_list:
                self.assertEqual(call.args[0], [])
                self.assertTrue(call.kwargs["force_raw_rebuild"])

            run_dir = run_root / reducer.utc_run_date()
            manifest = json.loads((run_dir / "pipeline_manifest.json").read_text())
            self.assertEqual(manifest["source_mode"], "mast_only")
            self.assertFalse(manifest["s3_listing_performed"])
            self.assertEqual(
                manifest["detectors_requested"],
                list(reducer.DEFAULT_DETECTORS),
            )

    def test_mast_only_main_skips_s3_and_requests_a_fresh_raw_rebuild(self):
        rows = [
            {"detector": "WFI17", "program": program}
            for program in reducer.UNIFIED_PROGRAMS
        ]
        telemetry = {
            "source": "roman-telem-ice-monitor",
            "channel": "pd2",
            "mnemonic": "test",
            "summary_path": "telemetry.csv",
            "exposure_summary_path": "",
            "values": {},
            "reference_mode": "first_non_warmup_per_led",
            "reference_values": {},
        }

        with tempfile.TemporaryDirectory() as temporary:
            run_root = Path(temporary) / "reduction"
            with (
                patch.object(reducer, "list_s3_products") as list_s3,
                patch.object(reducer, "refresh_index", return_value=rows) as refresh,
                patch.object(reducer, "read_index_rows", return_value=rows),
                patch.object(reducer, "prepare_temperature_telemetry", return_value=(None, None)),
                patch.object(reducer, "read_optional_index", return_value={}),
                patch.object(reducer.shutil, "copy2"),
                patch.object(reducer, "run_ice_monitor_telemetry", return_value=telemetry),
                patch.object(reducer, "merge_telemetry_summaries", return_value=telemetry),
                patch.object(reducer, "login_to_mast", return_value=object()),
                patch.object(reducer, "make_image_fetcher", return_value=object()),
                patch.object(reducer, "run_detector") as run_detector,
                patch.object(reducer, "configure_pipeline_log", return_value=Path("pipeline.log")),
            ):
                reducer.main(
                    [
                        "--mast-only",
                        "--detector",
                        "WFI17",
                        "--tile-size",
                        "256",
                        "--run-root",
                        str(run_root),
                    ]
                )

            list_s3.assert_not_called()
            refresh.assert_called_once()
            self.assertEqual(refresh.call_args.kwargs["detectors"], ["WFI17"])
            run_detector.assert_called_once()
            self.assertEqual(run_detector.call_args.args[0], [])
            self.assertTrue(run_detector.call_args.kwargs["force_raw_rebuild"])

            run_dir = run_root / reducer.utc_run_date()
            manifest = json.loads((run_dir / "pipeline_manifest.json").read_text())
            self.assertEqual(manifest["source_mode"], "mast_only")
            self.assertFalse(manifest["s3_listing_performed"])
            self.assertTrue(manifest["mast_only"])


class AsdfImageLoadingTests(unittest.TestCase):
    def test_image_arrays_load_without_converting_an_unrelated_wcs(self):
        try:
            import asdf
            from asdf import tagged
            from asdf.extension import Converter, Extension, TagDefinition
        except ModuleNotFoundError:
            self.skipTest("ASDF is not installed")

        conversion_attempts = []

        class BrokenCelestialFrame:
            pass

        class BrokenCelestialFrameConverter(Converter):
            @property
            def tags(self):
                return ["tag:example.org:gwcs/celestial_frame-1.0.0"]

            @property
            def types(self):
                return [BrokenCelestialFrame]

            def to_yaml_tree(self, obj, tag, ctx):
                return {"reference_frame": {"name": "ICRS"}}

            def from_yaml_tree(self, node, tag, ctx):
                conversion_attempts.append(tag)
                return node["reference_frame"].name

        class BrokenWcsExtension(Extension):
            @property
            def extension_uri(self):
                return "asdf://example.org/extensions/broken-wcs-1.0.0"

            @property
            def tags(self):
                return [
                    TagDefinition(
                        "tag:example.org:gwcs/celestial_frame-1.0.0"
                    )
                ]

            @property
            def converters(self):
                return [BrokenCelestialFrameConverter()]

        image = np.arange(6, dtype=np.float32).reshape(2, 3)
        dq = np.zeros((2, 3), dtype=np.uint32)
        wcs = tagged.TaggedDict(
            {
                "reference_frame": tagged.TaggedDict(
                    {"name": "ICRS"},
                    tag="tag:example.org:astropy/coordinates/icrs-1.0.0",
                )
            },
            tag="tag:example.org:gwcs/celestial_frame-1.0.0",
        )
        original_open = asdf.open

        def open_with_broken_wcs_extension(*args, **kwargs):
            kwargs["extensions"] = [BrokenWcsExtension()]
            return original_open(*args, **kwargs)

        with tempfile.SpooledTemporaryFile() as buffer:
            with asdf.AsdfFile(
                {
                    "roman": {
                        "data": image,
                        "dq": dq,
                        "meta": {"wcs": wcs},
                    }
                }
            ) as handle:
                handle.write_to(buffer)

            buffer.seek(0)
            with patch.object(
                asdf,
                "open",
                side_effect=open_with_broken_wcs_extension,
            ):
                loaded_data, loaded_dq = reducer.load_asdf_buffer(
                    buffer,
                    "synthetic_calibrated_image.asdf",
                )

        np.testing.assert_array_equal(loaded_data, image)
        np.testing.assert_array_equal(loaded_dq, dq)
        self.assertEqual(loaded_data.dtype, image.dtype)
        self.assertEqual(loaded_dq.dtype, dq.dtype)
        self.assertEqual(conversion_attempts, [])


if __name__ == "__main__":
    unittest.main()
