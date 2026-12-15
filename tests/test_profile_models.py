import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark
import profile_models as profiler
from benchmark_run import DEVELOPMENT_DIR, LEGACY_DIR, MODEL_NAMES, PRODUCTION_DIR


class ProfileConfigurationTests(unittest.TestCase):
    def test_invalid_arguments_fail_before_loading_data_or_writing(self):
        cases = (
            (("--dataset", "other"), "invalid choice"),
            (("--models", "lr,lr"), "duplicate models"),
            (("--models", "mlp"), "unsupported model"),
            (("--fractions", "0.5,0.50"), "duplicate fractions"),
            (("--fractions", "inf"), "finite values"),
            (("--repeats", "0"), "must be positive"),
            (("--threads", "0"), "must be positive"),
            (("--seed", "4294967295", "--repeats", "2"), "repeat seed"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "invalid")
            with patch.object(benchmark, "load_data") as load:
                for args, message in cases:
                    with self.subTest(args=args):
                        stderr = io.StringIO()
                        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
                            profiler.main(["--out", str(out), *args])
                        self.assertIn(message, stderr.getvalue())
                load.assert_not_called()
            self.assertFalse(out.exists())

    def test_reserved_paths_and_existing_exports_are_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp, "occupied")
            existing.mkdir()
            csv_file = existing / "model_profiles.csv"
            csv_file.write_bytes(b"existing output")
            cases = (
                ("synthetic", LEGACY_DIR),
                ("synthetic", LEGACY_DIR.with_name("RESULTS") / "nested"),
                ("synthetic", PRODUCTION_DIR / "adult"),
                ("adult", DEVELOPMENT_DIR / "synthetic"),
                ("synthetic", profiler.PROFILE_DIR / "adult"),
                ("adult", profiler.PROFILE_DIR / "synthetic"),
                ("adult", existing),
            )
            with patch.object(benchmark, "load_data") as load:
                for dataset, directory in cases:
                    with self.subTest(dataset=dataset, directory=directory):
                        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                            profiler.main(["--dataset", dataset, "--out", str(directory)])
                load.assert_not_called()
            self.assertEqual(csv_file.read_bytes(), b"existing output")

    def test_default_paths_are_distinct_from_benchmark_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile_base = Path(tmp).resolve() / "runs" / "profiles"
            with patch.object(profiler, "PROFILE_DIR", profile_base):
                self.assertEqual(profiler.parse_args(["--dataset", "adult"]).out, profile_base / "adult")
                self.assertEqual(profiler.parse_args(["--dataset", "synthetic"]).out, profile_base / "synthetic")


class SyntheticProfileTests(unittest.TestCase):
    def test_five_model_profiles_and_metadata_are_reproducible(self):
        make_classification = benchmark.make_classification
        args = ["--dataset", "synthetic", "--fractions", "0.5,1.0", "--repeats", "2", "--seed", "42"]
        with tempfile.TemporaryDirectory() as tmp:
            first, second = (Path(tmp, name) for name in ("first", "second"))
            with patch.object(benchmark, "make_classification",
                              side_effect=lambda **kwargs: make_classification(**dict(kwargs, n_samples=120))), \
                 patch.object(benchmark, "fetch_openml", side_effect=AssertionError("Unexpected OpenML load")), \
                 patch.object(benchmark, "Meter", side_effect=AssertionError("Profiling must not use the meter")), \
                 contextlib.redirect_stdout(io.StringIO()):
                profiler.main([*args, "--out", str(first)])
                profiler.main([*args, "--out", str(second)])

            self.assertEqual({p.name for p in first.iterdir()}, {"model_profiles.csv", "profile_manifest.json"})
            raw = first / "model_profiles.csv"
            self.assertEqual(raw.read_bytes(), (second / raw.name).read_bytes())
            with raw.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames), profiler.CSV_FIELDS)
                rows = list(reader)
            expected_keys = {(model, fraction, repeat) for model in MODEL_NAMES
                             for fraction in (0.5, 1.0) for repeat in range(2)}
            self.assertEqual(len(rows), 20)
            self.assertEqual({(row["model"], float(row["fraction"]), int(row["repeat"])) for row in rows},
                             expected_keys)
            for row in rows:
                with self.subTest(key=(row["model"], row["fraction"], row["repeat"])):
                    self.assertEqual(row["dataset"], "synthetic")
                    self.assertEqual(int(row["seed"]), 42 + int(row["repeat"]))
                    self.assertEqual(int(row["n_train"]), {0.5: 48, 1.0: 96}[float(row["fraction"])])
                    self.assertEqual(int(row["n_features_after_prep"]), 30)
                    for key, fields in profiler.MODEL_FIELDS.items():
                        if key == row["model"]:
                            self.assertTrue(all(row[field] != "" for field in fields))
                        else:
                            self.assertTrue(all(row[field] == "" for field in fields))
                    self.check_counts(row)

            m1, m2 = (json.loads((out / "profile_manifest.json").read_text(encoding="utf-8"))
                      for out in (first, second))
            self.assertNotEqual(m1["profile_id"], m2["profile_id"])
            self.assertEqual(m1["dataset"], m2["dataset"])
            self.assertEqual(m1["configuration"], m2["configuration"])
            self.assertEqual(m1["fit_origin"], "reconstructed")
            self.assertEqual(m1["row_count"], len(rows))
            self.assertEqual(m1["schema_version"], 1)
            self.assertTrue(m1["started_at_utc"].endswith("+00:00"))
            self.assertEqual(m1["dataset"]["n_samples"], 120)
            self.assertIsNone(m1["dataset"]["openml_id"])
            self.assertEqual(m1["dataset"]["target_mapping"], {"0": 0, "1": 1})
            self.assertEqual(m1["configuration"]["models"], list(MODEL_NAMES))
            self.assertEqual(m1["configuration"]["base_seed"], 42)
            self.assertEqual(m1["configuration"]["fractions"], [0.5, 1.0])
            self.assertEqual(m1["configuration"]["model_configurations"]["rf"]["n_estimators"], 100)
            self.assertIn("scikit-learn", m1["environment"]["dependency_versions"])
            self.assertIn("dirty", m1["git"])

    def check_counts(self, row):
        def n(column):
            return int(row[column])

        key, d = row["model"], n("n_features_after_prep")
        if key == "lr":
            self.assertEqual(n("lr_n_features"), d)
            self.assertEqual(n("lr_coef_count"), d)
            self.assertEqual(n("lr_intercept_count"), 1)
            self.assertEqual(n("lr_total_fitted_count"), d + 1)
        elif key == "knn":
            self.assertEqual(n("knn_stored_samples"), n("n_train"))
            self.assertEqual(n("knn_stored_labels"), n("n_train"))
            self.assertEqual(n("knn_stored_features"), d)
            self.assertEqual(n("knn_stored_feature_values"), n("n_train") * d)
            self.assertEqual(n("knn_n_neighbors"), 5)
        elif key == "dt":
            self.assertGreater(n("dt_leaf_count"), 0)
            self.assertEqual(n("dt_node_count"), 2 * n("dt_leaf_count") - 1)
            self.assertGreaterEqual(n("dt_max_depth"), 0)
        elif key == "rf":
            self.assertEqual(n("rf_estimators"), 100)
            self.assertGreaterEqual(n("rf_total_leaves"), n("rf_estimators"))
            self.assertEqual(n("rf_total_nodes"), 2 * n("rf_total_leaves") - n("rf_estimators"))
            self.assertLessEqual(0, float(row["rf_mean_depth"]))
            self.assertLessEqual(float(row["rf_mean_depth"]), n("rf_max_depth"))
        elif key == "svm":
            vectors = n("svm_support_vectors")
            self.assertGreater(vectors, 0)
            self.assertLessEqual(vectors, n("n_train"))
            self.assertEqual(n("svm_support_vector_features"), d)
            self.assertEqual(n("svm_support_vector_values"), vectors * d)
            self.assertEqual(n("svm_dual_coef_count"), vectors)
            self.assertEqual(n("svm_intercept_count"), 1)


if __name__ == "__main__":
    unittest.main()
