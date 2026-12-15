import contextlib
import copy
import csv
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from benchmark_run import (
    DEVELOPMENT_DIR,
    LEGACY_DIR,
    PRODUCTION_DIR,
    RAW_FIELDS,
    ROOT,
    Experiment,
    ExperimentError,
    parse_args,
)


class ConfigurationTests(unittest.TestCase):
    def test_invalid_arguments_leave_output_untouched(self):
        cases = (
            (("--models", "dt,bogus"), "unsupported model"),
            (("--models", "lr, lr"), "duplicate models"),
            (("--fractions", "0.1,0.10"), "duplicate fractions"),
            (("--fractions", "abc"), "comma-separated"),
            (("--fractions", "0"), "in (0, 1]"),
            (("--fractions", "1.1"), "in (0, 1]"),
            (("--fractions", "nan"), "in (0, 1]"),
            (("--fractions", "inf"), "in (0, 1]"),
            (("--repeats", "0"), "must be positive"),
            (("--seed", "-1"), "repeat seed"),
            (("--seed", "4294967294", "--repeats", "3"), "repeat seed"),
            (("--threads", "0"), "must be positive"),
            (("--tdp", "-1"), "positive and finite"),
            (("--tdp", "inf"), "positive and finite"),
            (("--idle-power", "-1"), "between zero and --tdp"),
            (("--idle-power", "nan"), "between zero and --tdp"),
            (("--idle-power", "46"), "between zero and --tdp"),
            (("--dataset", "other:1590"), "positive integer"),
            (("--dataset", "openml:0"), "positive integer"),
            (("--dataset", "openml:1590:1"), "positive integer"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp, "new-run")
            for args, message in cases:
                with self.subTest(args=args):
                    stderr = io.StringIO()
                    with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                        parse_args(["--out", str(output), *args])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn(message, stderr.getvalue())
                    self.assertFalse(output.exists())

    def test_output_directory_isolation(self):
        self.assertEqual(parse_args([]).out, PRODUCTION_DIR / "adult")
        self.assertEqual(parse_args(["--dataset", "synthetic"]).out, DEVELOPMENT_DIR / "synthetic")
        self.assertEqual(parse_args(["--dataset", "openml:1590"]).dataset, "adult")
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp, "not-a-directory")
            file.write_text("fixture")
            cases = [
                ("adult", ""),
                ("adult", str(file)),
                ("adult", str(file / "child")),
                ("adult", str(LEGACY_DIR)),
                ("adult", str(LEGACY_DIR.with_name("RESULTS") / "child")),
                ("synthetic", str(PRODUCTION_DIR / "child")),
                ("synthetic", str(PRODUCTION_DIR.with_name("PRODUCTION") / "child")),
                ("adult", str(DEVELOPMENT_DIR / "child")),
            ]
            alias = Path(tmp, "archive")
            try:
                alias.symlink_to(LEGACY_DIR, target_is_directory=True)
            except OSError as exc:
                if getattr(exc, "winerror", None) != 1314:
                    raise
            else:
                cases.append(("adult", str(alias / "child")))
            for dataset, output in cases:
                with self.subTest(dataset=dataset, output=output):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        parse_args(["--dataset", dataset, "--out", output])


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name, "run")
        self.config = {
            "dataset": "synthetic",
            "base_seed": 42,
            "repeats": 2,
            "fractions": [0.5, 1.0],
            "auc": False,
            "tdp_w": 28,
            "measurement_protocol_version": 1,
            "threads": 1,
            "codecarbon": {"requested": False},
            "hardware": {"host_name_sha256": "fixture"},
            "dependency_versions": {"scikit-learn": "fixture"},
        }
        self.dataset = {"name": "sample", "openml_id": None, "n_samples": 60, "n_features": 3}
        self.pools = [{"num_threads": 1}]
        self.git = {"commit": "fixture", "dirty": False}
        self.experiment = Experiment(self.out, self.config)

    def start(self, models=("lr",)):
        return self.experiment.start(self.dataset, self.pools, models, self.git)

    def row(self, model="lr", repeat=0):
        row = dict.fromkeys(RAW_FIELDS, 0.0)
        row.update(model=model, fraction=0.5, repeat=repeat, seed=42 + repeat)
        return row

    def write_first_row(self):
        with self.start() as run:
            run.append(self.row())

    def snapshot(self):
        return {p.relative_to(self.out): p.read_bytes() for p in self.out.rglob("*") if p.is_file()}

    def test_compatible_resume_and_model_extension_preserve_metadata(self):
        self.write_first_row()
        before = self.snapshot()
        with self.start(("dt",)) as run:
            self.assertEqual(run.done, {("lr", 0.5, 0)})
            run.append(self.row(model="dt"))
            self.assertIn(("dt", 0.5, 0), run.done)
            with self.assertRaisesRegex(ExperimentError, "already been written"):
                run.append(self.row(model="dt"))
        after = self.snapshot()
        for path, data in before.items():
            self.assertTrue(after[path].startswith(data))
            if path.name != "raw_results.csv":
                self.assertEqual(after[path], data)
        records = list(self.experiment.invocations.glob("*.json"))
        with self.experiment.raw_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(records), 2)
        self.assertEqual([r["model"] for r in rows], ["lr", "dt"])
        self.assertEqual({r["run_id"] for r in rows}, {p.stem for p in records})
        for path in records:
            record = json.loads(path.read_text())
            self.assertEqual(record["git"], self.git)
            self.assertTrue(record["started_at_utc"].endswith("+00:00"))

    def test_incompatible_configuration_preserves_files(self):
        self.write_first_row()
        before = self.snapshot()
        for name, value in (
            ("dataset", "adult"),
            ("base_seed", 43),
            ("repeats", 1),
            ("fractions", [1.0]),
            ("auc", True),
            ("measurement_protocol_version", 2),
            ("hardware", {"host_name_sha256": "another host"}),
            ("dependency_versions", {"scikit-learn": "different"}),
            ("threads", 2),
            ("tdp_w", 45),
            ("codecarbon", {"requested": True}),
        ):
            with self.subTest(name=name):
                config = copy.deepcopy(self.config)
                config[name] = value
                incompatible = Experiment(self.out, config)
                with self.assertRaisesRegex(ExperimentError, f"Incompatible configuration for '{name}'"):
                    with incompatible.start(self.dataset, self.pools, ("lr",), self.git):
                        self.fail("Incompatible configuration was accepted")
                self.assertEqual(self.snapshot(), before)

    def test_loaded_dataset_or_effective_threadpool_change_is_rejected(self):
        self.write_first_row()
        before = self.snapshot()
        for dataset, pools in ((dict(self.dataset, n_samples=62), self.pools),
                               (self.dataset, [{"num_threads": 2}])):
            with self.assertRaisesRegex(ExperimentError, "dataset contents or effective threadpools"):
                with self.experiment.start(dataset, pools, ("lr",), self.git):
                    self.fail("Incompatible data or pools were accepted")
            self.assertEqual(self.snapshot(), before)

    def test_csv_schema_mismatch_leaves_all_files_untouched(self):
        self.write_first_row()
        raw = self.experiment.raw_path
        raw.write_bytes(raw.read_bytes().replace(b"accuracy,precision", b"accuracy,unexpected", 1))
        before = self.snapshot()
        with self.assertRaisesRegex(ExperimentError, "CSV schema mismatch"):
            with self.start():
                self.fail("Incompatible CSV was accepted")
        self.assertEqual(self.snapshot(), before)

    def test_auc_schema_round_trips_with_missing_values(self):
        self.config["auc"] = True
        self.experiment = Experiment(self.out, self.config)
        with self.start() as run:
            run.append(dict(self.row(), roc_auc=float("nan")))
        with self.start() as run:
            self.assertEqual(run.done, {("lr", 0.5, 0)})
            run.append(dict(self.row(repeat=1), roc_auc=0.8))
        with self.experiment.raw_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["roc_auc"] for row in rows], ["", "0.8"])

    def test_duplicate_existing_experimental_key_is_rejected(self):
        self.write_first_row()
        raw = self.experiment.raw_path
        original = raw.read_bytes()
        raw.write_bytes(original + original.splitlines(keepends=True)[-1])
        before = self.snapshot()
        with self.assertRaisesRegex(ExperimentError, "Duplicate experimental key"):
            with self.start():
                self.fail("Duplicate CSV keys were accepted")
        self.assertEqual(self.snapshot(), before)

    def test_legacy_directory_is_protected(self):
        self.out.mkdir()
        self.experiment.raw_path.write_text("archived,results\n")
        (self.out / "system_info.json").write_text('{"old": true}\n')
        before = self.snapshot()
        with self.assertRaisesRegex(ExperimentError, "without a compatible experiment.json"):
            with self.start():
                self.fail("Legacy directory was accepted")
        self.assertEqual(self.snapshot(), before)

    def test_csv_linked_to_another_experiment_is_rejected(self):
        self.write_first_row()
        record_path = next(self.experiment.invocations.glob("*.json"))
        record = json.loads(record_path.read_text())
        record["experiment_id"] = "another-experiment"
        record_path.write_text(json.dumps(record))
        before = self.snapshot()
        with self.assertRaisesRegex(ExperimentError, "Invalid or missing invocation metadata"):
            with self.start():
                self.fail("CSV linked to a different experiment was accepted")
        self.assertEqual(self.snapshot(), before)

    def test_failed_write_preserves_rows_and_resume_keys(self):
        with self.start() as run:
            run.append(self.row())
            before = run.raw_path.read_bytes()
            with patch.object(Path, "replace", side_effect=OSError("simulated write failure")):
                with self.assertRaisesRegex(OSError, "simulated write failure"):
                    run.append(self.row(repeat=1))
            self.assertEqual(run.raw_path.read_bytes(), before)
            self.assertNotIn(("lr", 0.5, 1), run.done)
            run.append(self.row(repeat=1))
            self.assertIn(("lr", 0.5, 1), run.done)

    def test_second_writer_cannot_enter(self):
        with self.start() as first:
            before = self.snapshot()
            with self.assertRaisesRegex(ExperimentError, "writer lock"):
                with Experiment(self.out, self.config).start(self.dataset, self.pools, ("dt",), self.git):
                    self.fail("Concurrent writer was accepted")
            self.assertEqual(self.snapshot(), before)
            self.assertTrue(first.lock_path.exists())
        self.assertFalse(self.experiment.lock_path.exists())

    def test_resume_after_clearing_stale_lock_preserves_committed_rows(self):
        self.write_first_row()
        before = self.snapshot()
        self.experiment.lock_path.touch(exist_ok=False)
        (self.out / ".benchmark-interrupted").write_bytes(b"uncommitted partial write")
        with self.assertRaisesRegex(ExperimentError, "writer lock"):
            with self.start():
                self.fail("Stale lock was bypassed")
        self.experiment.lock_path.unlink()
        with self.start() as run:
            self.assertEqual(run.done, {("lr", 0.5, 0)})
            run.append(self.row(repeat=1))
        after = self.snapshot()
        for path, data in before.items():
            if path.name == "raw_results.csv":
                self.assertTrue(after[path].startswith(data))
            else:
                self.assertEqual(after[path], data)


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("numpy", "pandas", "psutil", "sklearn", "threadpoolctl")),
    "benchmark runtime dependencies are unavailable",
)
class SyntheticBenchmarkTests(unittest.TestCase):
    def test_main_runs_and_resumes_without_openml(self):
        import benchmark

        make_classification = benchmark.make_classification
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "experiment")
            args = ["--dataset", "synthetic", "--out", str(out), "--repeats", "2",
                    "--fractions", "0.5,1.0", "--no-codecarbon", "--auc"]
            initial_args = [*args, "--models", "lr"]
            with patch.object(benchmark, "make_classification",
                              side_effect=lambda **kwargs: make_classification(**dict(kwargs, n_samples=120))), \
                 patch.object(benchmark, "fetch_openml", side_effect=AssertionError("Unexpected OpenML load")), \
                 contextlib.redirect_stdout(io.StringIO()):
                benchmark.main(initial_args)
                raw = out / "raw_results.csv"
                initial_rows = raw.read_bytes()
                initial_manifest = (out / "experiment.json").read_bytes()
                initial_record = next((out / "invocations").glob("*.json"))
                initial_metadata = initial_record.read_bytes()

                benchmark.main(initial_args)
                self.assertEqual(raw.read_bytes(), initial_rows)
                benchmark.main([*args, "--models", "dt"])

                files = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
                with self.assertRaisesRegex(ExperimentError, "base_seed"):
                    benchmark.main([*args, "--models", "dt", "--seed", "47"])
                self.assertEqual({p: p.read_bytes() for p in out.rglob("*") if p.is_file()}, files)

            self.assertTrue(raw.read_bytes().startswith(initial_rows))
            self.assertEqual((out / "experiment.json").read_bytes(), initial_manifest)
            self.assertEqual(initial_record.read_bytes(), initial_metadata)
            with raw.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["model"] for row in rows], ["lr"] * 4 + ["dt"] * 4)
            self.assertEqual(len({(row["model"], row["fraction"], row["repeat"]) for row in rows}), 8)
            self.assertTrue(all(row["roc_auc"] for row in rows))
            manifest = json.loads(initial_manifest)
            self.assertEqual(manifest["dataset"]["target_mapping"], {"0": 0, "1": 1})
            self.assertEqual(manifest["dataset"]["n_samples"], 120)
            records = {p.stem: json.loads(p.read_text()) for p in (out / "invocations").glob("*.json")}
            self.assertEqual(len(records), 3)
            self.assertTrue(all(r["experiment_id"] == manifest["experiment_id"] for r in records.values()))
            self.assertEqual({records[row["run_id"]]["models"][0] for row in rows}, {"lr", "dt"})

            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "analyze.py"), "--dir", str(out), "--energy", "est"],
                capture_output=True, text=True, env={**os.environ, "MPLCONFIGDIR": str(Path(tmp, "mpl"))},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Energy source: est", result.stdout)
            with (out / "summary.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
            self.assertTrue((out / "table_full_size.tex").is_file())
            self.assertEqual(raw.read_bytes(), files[raw])

            archive_path = shutil.make_archive(str(Path(tmp, "export")), "zip", root_dir=out)
            with zipfile.ZipFile(archive_path) as archive:
                self.assertEqual(archive.read("raw_results.csv"), files[raw])
                self.assertEqual(archive.read("experiment.json"), initial_manifest)
                self.assertEqual(archive.read(f"invocations/{initial_record.name}"), initial_metadata)

    def test_measurement_compatibility_ignores_comments_and_analyzer_packages(self):
        import benchmark

        source = (ROOT / "benchmark.py").read_text(encoding="utf-8")
        signature = benchmark.measurement_source_sha256(source)
        self.assertEqual(benchmark.measurement_source_sha256(source + "\n# Verification comment\n"), signature)
        self.assertNotEqual(benchmark.measurement_source_sha256(source.replace("time.sleep(0.01)", "time.sleep(0.02)")),
                            signature)
        args = parse_args(["--dataset", "synthetic", "--no-codecarbon"])
        versions = {"numpy": "1", "matplotlib": "1", "jinja2": "1", "codecarbon": "1"}
        before = benchmark.experiment_configuration(args, versions)
        self.assertEqual(before, benchmark.experiment_configuration(args, dict(versions, matplotlib="2", jinja2="2",
                                                                              codecarbon="2")))
        self.assertNotEqual(before, benchmark.experiment_configuration(args, dict(versions, numpy="2")))
        args.codecarbon = True
        self.assertNotEqual(benchmark.experiment_configuration(args, versions),
                            benchmark.experiment_configuration(args, dict(versions, codecarbon="2")))

    def test_dataset_fingerprint_is_stable_and_sensitive_to_content(self):
        import benchmark

        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        y = [0, 1, 0]
        X = benchmark.np.array(X)
        y = benchmark.np.array(y)

        def fingerprint(features, labels):
            with patch.object(benchmark, "make_classification", return_value=(features, labels)):
                return benchmark.load_data("synthetic")[2]["data_fingerprint_sha256"]

        reference = fingerprint(X, y)
        self.assertEqual(fingerprint(X.copy(), y.copy()), reference)
        self.assertNotEqual(fingerprint(X[::-1], y[::-1]), reference)
        self.assertNotEqual(fingerprint(X, 1 - y), reference)

    def test_git_metadata_uses_the_benchmark_checkout(self):
        import benchmark

        expected = benchmark.git_info()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"GIT_DIR": str(Path(tmp, "nonexistent-git-dir"))}):
                self.assertEqual(benchmark.git_info(), expected)

    def test_git_metadata_handles_paths_undecodable_in_windows_locale(self):
        import benchmark

        commit = "a" * 40

        def git_process(command, **kwargs):
            stdout = commit.encode("ascii") + b"\n" if "rev-parse" in command else b"?? \xe4\xb8\x90.txt\n"
            if kwargs.get("text"):
                stdout = stdout.decode("cp1252")
            return subprocess.CompletedProcess(command, 0, stdout=stdout)

        with patch.object(benchmark.subprocess, "run", side_effect=git_process):
            self.assertEqual(benchmark.git_info(), {"commit": commit, "dirty": True})


if __name__ == "__main__":
    unittest.main()
