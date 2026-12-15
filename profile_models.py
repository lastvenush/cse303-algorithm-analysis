"""Collect model-specific structural indicators from reconstructed classifier fits."""

import argparse
import csv
import hashlib
import io
import os
import platform
from pathlib import Path
from statistics import mean
from uuid import uuid4

from threadpoolctl import threadpool_info, threadpool_limits

import benchmark
from benchmark_run import (
    DEVELOPMENT_DIR,
    LEGACY_DIR,
    PRODUCTION_DIR,
    ROOT,
    ExperimentError,
    add_fit_arguments,
    atomic_output,
    is_reserved_path,
    utc_now,
    validate_fit_arguments,
    write_json,
)


PROFILE_DIR = ROOT / "runs" / "profiles"
SCHEMA_VERSION = 1
KEY_FIELDS = ("model", "dataset", "fraction", "repeat", "seed", "n_train", "n_features_after_prep")
MODEL_FIELDS = {
    "lr": ("lr_n_features", "lr_coef_count", "lr_intercept_count", "lr_total_fitted_count"),
    "knn": ("knn_stored_samples", "knn_stored_features", "knn_stored_feature_values",
            "knn_stored_labels", "knn_n_neighbors"),
    "dt": ("dt_node_count", "dt_leaf_count", "dt_max_depth"),
    "rf": ("rf_estimators", "rf_total_nodes", "rf_total_leaves", "rf_mean_depth", "rf_max_depth"),
    "svm": ("svm_support_vectors", "svm_support_vector_features", "svm_support_vector_values",
            "svm_dual_coef_count", "svm_intercept_count"),
}
CSV_FIELDS = KEY_FIELDS + tuple(field for group in MODEL_FIELDS.values() for field in group)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("adult", "synthetic"), default="adult")
    add_fit_arguments(parser)
    parser.add_argument("--out", help="new output directory (default: runs/profiles/<dataset>)")
    args = parser.parse_args(argv)
    try:
        validate_fit_arguments(args)
        if args.out is not None and not args.out.strip():
            raise ExperimentError("--out must be a nonempty directory path.")
        other_dataset = "synthetic" if args.dataset == "adult" else "adult"
        args.out = (Path(args.out).expanduser() if args.out is not None else PROFILE_DIR / args.dataset).resolve()
        for reserved in (LEGACY_DIR, DEVELOPMENT_DIR, PRODUCTION_DIR, PROFILE_DIR / other_dataset):
            if is_reserved_path(args.out, reserved):
                raise ExperimentError("Use a separate profiling --out directory outside archived results, "
                                      "benchmark output directories, and the other dataset's default profile path.")
        if args.out.exists():
            raise ExperimentError(f"--out already exists: {args.out}. Choose a new profiling directory.")
        parent = next(path for path in args.out.parents if path.exists())
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            raise ExperimentError(f"--out needs a writable parent directory: {args.out}")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return args


def complexity_indicators(key, model):
    if key == "lr":
        return {
            "lr_n_features": model.n_features_in_,
            "lr_coef_count": model.coef_.size,
            "lr_intercept_count": model.intercept_.size,
            "lr_total_fitted_count": model.coef_.size + model.intercept_.size,
        }
    if key == "knn":
        # The benchmark uses dense features and one encoded label per training sample.
        n, d = model.n_samples_fit_, model.n_features_in_
        return {
            "knn_stored_samples": n,
            "knn_stored_features": d,
            "knn_stored_feature_values": n * d,
            "knn_stored_labels": n,
            "knn_n_neighbors": model.n_neighbors,
        }
    if key == "dt":
        return {
            "dt_node_count": model.tree_.node_count,
            "dt_leaf_count": model.get_n_leaves(),
            "dt_max_depth": model.get_depth(),
        }
    if key == "rf":
        trees = model.estimators_
        depths = [tree.get_depth() for tree in trees]
        return {
            "rf_estimators": len(trees),
            "rf_total_nodes": sum(tree.tree_.node_count for tree in trees),
            "rf_total_leaves": sum(tree.get_n_leaves() for tree in trees),
            "rf_mean_depth": mean(depths),
            "rf_max_depth": max(depths),
        }
    if key == "svm":
        n, d = model.support_vectors_.shape
        return {
            "svm_support_vectors": n,
            "svm_support_vector_features": d,
            "svm_support_vector_values": n * d,
            "svm_dual_coef_count": model.dual_coef_.size,
            "svm_intercept_count": model.intercept_.size,
        }
    raise ExperimentError(f"Unsupported model {key!r}.")


def profile_rows(args, X, y):
    for repeat in range(args.repeats):
        seed = args.seed + repeat
        # Match the benchmark split and subsample. Profiling only uses the training inputs.
        X_full, _, y_full, _ = benchmark.train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        preprocessor = benchmark.build_preprocessor(X).fit(X_full)
        for fraction in args.fractions:
            if fraction < 1.0:
                X_subset, _, y_subset, _ = benchmark.train_test_split(
                    X_full, y_full, train_size=fraction, stratify=y_full, random_state=seed,
                )
            else:
                X_subset, y_subset = X_full, y_full
            features = preprocessor.transform(X_subset)
            for key in args.models:
                model = benchmark.make_model(key, seed).fit(features, y_subset)
                yield {
                    "model": key,
                    "dataset": args.dataset,
                    "fraction": fraction,
                    "repeat": repeat,
                    "seed": seed,
                    "n_train": len(y_subset),
                    "n_features_after_prep": features.shape[1],
                    **complexity_indicators(key, model),
                }


def main(argv=None):
    args = parse_args(argv)
    X, y, dataset = benchmark.load_data(args.dataset)
    started_at = utc_now()
    with threadpool_limits(limits=args.threads):
        pools = [{key: value for key, value in pool.items() if key != "filepath"} for pool in threadpool_info()]
        rows = list(profile_rows(args, X, y))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "profile_id": uuid4().hex,
        "started_at_utc": started_at,
        "fit_origin": "reconstructed",
        "row_count": len(rows),
        "implementation_sha256": {
            filename: hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
            for filename in ("profile_models.py", "benchmark.py", "benchmark_run.py")
        },
        "dataset": dataset,
        "configuration": {
            "dataset": args.dataset,
            "models": list(args.models),
            "model_configurations": {key: benchmark.make_model(key, args.seed).get_params() for key in args.models},
            "fractions": list(args.fractions),
            "base_seed": args.seed,
            "repeats": args.repeats,
            "seed_policy": "base_seed + zero-based repeat",
            "test_size": 0.2,
            "stratified": True,
            "preprocessing_fit_on": "full training partition before subsampling, once per repeat",
            "threads": args.threads,
        },
        "environment": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "cpu": platform.processor(),
            "logical_cores": os.cpu_count(),
            "python": platform.python_version(),
            "dependency_versions": benchmark.installed_versions(),
            "threadpools": pools,
        },
        "git": benchmark.git_info(),
    }
    # An exclusive directory creation keeps independent profiling runs from overwriting one another.
    args.out.mkdir(parents=True, exist_ok=False)
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    with atomic_output(args.out / "model_profiles.csv") as stream:
        stream.write(csv_text.getvalue().encode("utf-8"))
    write_json(args.out / "profile_manifest.json", manifest)
    print(f"Wrote {len(rows)} reconstructed model profiles to {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"profile_models.py: {exc}") from exc
