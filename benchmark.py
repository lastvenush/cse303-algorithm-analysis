"""
CSE303 Project - Time / Memory / Energy / Performance benchmark of ML classifiers.

Measures, for every (model, training-data fraction, repeat):
  * training time and inference time          (perf_counter)
  * peak RAM during fit / predict             (psutil, sampled RSS in a thread)
  * energy during fit / predict               (CodeCarbon if available + a CPU-time based estimate)
  * Accuracy, Precision, Recall, F1 (+ optional ROC-AUC)

Results are stored in a resumable experiment directory.

Usage examples:
  python benchmark.py --tdp 28 --out runs/production/adult
  python benchmark.py --dataset synthetic --models lr --repeats 1 --out runs/development/smoke
"""
import ast
import gc
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
import warnings
from importlib import metadata

import numpy as np
import pandas as pd
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml, make_classification
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_info, threadpool_limits

from benchmark_run import (MEASUREMENT_PROTOCOL_VERSION, MODEL_NAMES, ROOT,
                           Experiment, ExperimentError, parse_args)

try:
    from codecarbon import EmissionsTracker
except Exception:  # codecarbon not installed
    EmissionsTracker = None

warnings.filterwarnings("ignore")

CODECARBON_OPTIONS = {
    "measure_power_secs": 1,
    "save_to_file": False,
    "log_level": "error",
    "allow_multiple_runs": True,
}


# ----------------------------------------------------------------------------- data
def load_data(name):
    """Return X (DataFrame), y (ndarray of ints) and a dataset description dict."""
    if name == "synthetic":
        X, y = make_classification(n_samples=60000, n_features=30, n_informative=15,
                                   n_redundant=5, n_classes=2, flip_y=0.03,
                                   class_sep=1.0, random_state=0)
        X = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        desc = {"name": "synthetic make_classification", "openml_id": None}
    else:
        data_id = 1590 if name == "adult" else int(name.split(":")[1])
        ds = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        X, y = ds.data, ds.target
        desc = {"name": ds.details.get("name", str(data_id)), "openml_id": data_id}
    encoder = LabelEncoder()
    y = encoder.fit_transform(y.astype(str) if hasattr(y, "astype") else y)
    desc.update(n_samples=len(X), n_features=X.shape[1], n_classes=int(len(np.unique(y))),
                class_balance=np.bincount(y).tolist(),
                target_mapping={str(label): i for i, label in enumerate(encoder.classes_)})
    X = X.reset_index(drop=True)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(X, index=True).to_numpy(dtype="<u8").tobytes())
    fingerprint.update(np.asarray(y, dtype="<i8").tobytes())
    fingerprint.update(json.dumps(list(zip(map(str, X.columns), map(str, X.dtypes)))).encode("utf-8"))
    desc["data_fingerprint_sha256"] = fingerprint.hexdigest()
    return X, np.asarray(y), desc


def build_preprocessor(X):
    num = X.select_dtypes(include=["number"]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    parts = []
    if num:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore",
                                                            sparse_output=False))]), cat))
    return ColumnTransformer(parts)


# ----------------------------------------------------------------------------- models
def make_model(key, seed):
    return {
        "lr":  LogisticRegression(max_iter=1000, random_state=seed),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "dt":  DecisionTreeClassifier(random_state=seed),
        "rf":  RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed),
        "svm": SVC(kernel="rbf", random_state=seed),
    }[key]


# ----------------------------------------------------------------------------- meter
class Meter:
    """Context manager measuring wall time, peak RAM and energy of a code block."""

    def __init__(self, args):
        self.args = args
        self.proc = psutil.Process()
        self.cores = psutil.cpu_count(logical=False) or psutil.cpu_count()

    def _sample(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.01)

    def __enter__(self):
        gc.collect()
        self.base = self.peak = self.proc.memory_info().rss
        self.tracker = None
        if self.args.codecarbon and EmissionsTracker is not None:
            try:
                self.tracker = EmissionsTracker(**CODECARBON_OPTIONS)
                self.tracker.start()
            except Exception:
                self.tracker = None
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._sample, daemon=True)
        self._th.start()
        ct = self.proc.cpu_times()
        self.cpu0 = ct.user + ct.system
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.time_s = time.perf_counter() - self.t0
        ct = self.proc.cpu_times()
        cpu_time = ct.user + ct.system - self.cpu0
        self._stop.set(); self._th.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)
        self.peak_abs_mb = self.peak / 2**20
        self.peak_delta_mb = (self.peak - self.base) / 2**20
        # Energy model E = P_avg * T, with P_avg from CPU utilisation (TDP-based estimate)
        util = min(cpu_time / (self.time_s * self.cores), 1.0) if self.time_s > 0 else 0
        p_avg = self.args.idle_power + (self.args.tdp - self.args.idle_power) * util
        self.energy_est_j = p_avg * self.time_s
        self.energy_cc_j = np.nan
        if self.tracker is not None:
            try:
                self.tracker.stop()
                self.energy_cc_j = self.tracker.final_emissions_data.energy_consumed * 3.6e6
            except Exception:
                pass


# ----------------------------------------------------------------------------- main
def installed_versions():
    versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "psutil", "threadpoolctl",
                    "scipy", "joblib", "codecarbon", "matplotlib", "jinja2"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def measurement_source_sha256(source):
    names = {"load_data", "build_preprocessor", "make_model", "Meter", "warm_up", "measure_models"}
    definitions = {node.name: node for node in ast.parse(source).body if getattr(node, "name", None) in names}
    for node in definitions.values():
        if ast.get_docstring(node) is not None:
            node.body.pop(0)
    measurement_code = "\n".join(ast.dump(definitions[name]) for name in sorted(names))
    return hashlib.sha256(measurement_code.encode("utf-8")).hexdigest()


def experiment_configuration(args, versions):
    return {
        "measurement_protocol_version": MEASUREMENT_PROTOCOL_VERSION,
        "measurement_source_sha256": measurement_source_sha256((ROOT / "benchmark.py").read_text(encoding="utf-8")),
        "dataset": args.dataset,
        "base_seed": args.seed,
        "repeats": args.repeats,
        "seed_policy": "base_seed + zero-based repeat; shared stratified 80/20 split and stratified subsampling",
        "fractions": list(args.fractions),
        "model_configurations": {
            key: make_model(key, args.seed).get_params() for key in MODEL_NAMES
        },
        "threads": args.threads,
        "tdp_w": args.tdp,
        "idle_power_w": args.idle_power,
        "auc": args.auc,
        "codecarbon": {
            "requested": args.codecarbon,
            "tracker_importable": args.codecarbon and EmissionsTracker is not None,
            "options": CODECARBON_OPTIONS,
        },
        "preprocessing": {
            "fit_on": "full training partition before subsampling, once per repeat",
            "timed": False,
            "numeric": "median imputation and StandardScaler",
            "categorical": "most-frequent imputation and dense one-hot encoding; ignore unknown categories",
        },
        "hardware": {
            "host_name_sha256": hashlib.sha256(platform.node().encode("utf-8")).hexdigest(),
            "os": platform.platform(),
            "architecture": platform.machine(),
            "cpu": platform.processor(),
            "cores_physical": psutil.cpu_count(logical=False),
            "cores_logical": psutil.cpu_count(),
            "ram_bytes": psutil.virtual_memory().total,
            "gpu": "none used (CPU-only benchmark)",
        },
        "python": platform.python_version(),
        "dependency_versions": {
            name: version for name, version in versions.items()
            if name not in ("matplotlib", "jinja2") and (args.codecarbon or name != "codecarbon")
        },
    }


def git_info():
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    for variable in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(variable, None)

    def read(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(ROOT), *args], check=True, capture_output=True,
                env=env,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = read("rev-parse", "HEAD")
    status = read("status", "--porcelain", "--untracked-files=normal")
    return {
        "commit": commit.decode("ascii") if commit else None,
        "dirty": None if status is None else bool(status),
    }


def main(argv=None):
    args = parse_args(argv)
    versions = installed_versions()
    experiment = Experiment(args.out, experiment_configuration(args, versions))
    manifest = experiment.check()
    if manifest is not None:
        experiment.completed_keys(manifest)
    X, y, desc = load_data(args.dataset)
    print(json.dumps(desc, indent=2))

    with threadpool_limits(limits=args.threads):
        pools = [{k: v for k, v in pool.items() if k != "filepath"} for pool in threadpool_info()]
        pools.sort(key=lambda pool: json.dumps(pool, sort_keys=True))
        with experiment.start(desc, pools, args.models, git_info(), installed_versions=versions):
            warm_up(args.models)
            measure_models(args, experiment, X, y, desc["n_classes"])
    print("Done ->", experiment.raw_path)


def warm_up(models):
    # Warm up so that import / JIT / cache effects do not hit the first measurement.
    Xw = np.random.RandomState(0).randn(300, 5)
    yw = (Xw[:, 0] > 0).astype(int)
    for k in models:
        make_model(k, 0).fit(Xw, yw).predict(Xw)


def measure_models(args, experiment, X, y, n_classes):
    avg = "binary" if n_classes == 2 else "macro"
    for r in range(args.repeats):
        seed = args.seed + r
        # same split for every model: 80/20 stratified, then stratified subsample of the train part
        Xtr_full, Xte, ytr_full, yte = train_test_split(X, y, test_size=0.2,
                                                        stratify=y, random_state=seed)
        pre = build_preprocessor(X).fit(Xtr_full)       # preprocessing is NOT timed (same for all)
        Xte_np = pre.transform(Xte)
        for frac in args.fractions:
            if frac < 1.0:
                Xs, _, ys, _ = train_test_split(Xtr_full, ytr_full, train_size=frac,
                                                stratify=ytr_full, random_state=seed)
            else:
                Xs, ys = Xtr_full, ytr_full
            Xs_np = pre.transform(Xs)
            for key in args.models:
                if (key, frac, r) in experiment.done:
                    continue
                model = make_model(key, seed)
                with Meter(args) as m_fit:
                    model.fit(Xs_np, ys)
                with Meter(args) as m_inf:
                    pred = model.predict(Xte_np)
                row = dict(
                    model=key, fraction=frac, repeat=r, seed=seed,
                    n_train=len(ys), n_test=len(yte), n_features_after_prep=Xs_np.shape[1],
                    train_time_s=m_fit.time_s, infer_time_s=m_inf.time_s,
                    infer_time_ms_per_sample=1000 * m_inf.time_s / len(yte),
                    train_peak_ram_mb=m_fit.peak_abs_mb, train_ram_delta_mb=m_fit.peak_delta_mb,
                    infer_peak_ram_mb=m_inf.peak_abs_mb, infer_ram_delta_mb=m_inf.peak_delta_mb,
                    train_energy_est_j=m_fit.energy_est_j, infer_energy_est_j=m_inf.energy_est_j,
                    train_energy_cc_j=m_fit.energy_cc_j, infer_energy_cc_j=m_inf.energy_cc_j,
                    accuracy=accuracy_score(yte, pred),
                    precision=precision_score(yte, pred, average=avg, zero_division=0),
                    recall=recall_score(yte, pred, average=avg, zero_division=0),
                    f1=f1_score(yte, pred, average=avg, zero_division=0),
                )
                if args.auc:
                    try:
                        if hasattr(model, "predict_proba") and n_classes > 2:
                            row["roc_auc"] = roc_auc_score(yte, model.predict_proba(Xte_np), multi_class="ovr")
                        else:
                            s = model.decision_function(Xte_np) if hasattr(model, "decision_function") \
                                else model.predict_proba(Xte_np)[:, 1]
                            row["roc_auc"] = roc_auc_score(yte, s)
                    except Exception:
                        row["roc_auc"] = np.nan
                experiment.append(row)
                print(f"rep {r} frac {frac:<4} {key:<4} fit {row['train_time_s']:.2f}s "
                      f"pred {row['infer_time_s']:.2f}s f1 {row['f1']:.3f}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ExperimentError, OSError) as exc:
        raise SystemExit(f"benchmark.py: {exc}") from exc
