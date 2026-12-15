"""Command-line configuration and output storage for the benchmark."""

import argparse
import csv
import io
import json
import math
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


MODEL_NAMES = ("lr", "knn", "dt", "rf", "svm")
ROOT = Path(__file__).resolve().parent
LEGACY_DIR = ROOT / "results"
DEVELOPMENT_DIR = ROOT / "runs" / "development"
PRODUCTION_DIR = ROOT / "runs" / "production"
FORMAT_VERSION = 1
MEASUREMENT_PROTOCOL_VERSION = 1
MAX_SEED = 2**32 - 1
RAW_FIELDS = (
    "model", "fraction", "repeat", "seed", "n_train", "n_test", "n_features_after_prep",
    "train_time_s", "infer_time_s", "infer_time_ms_per_sample",
    "train_peak_ram_mb", "train_ram_delta_mb", "infer_peak_ram_mb", "infer_ram_delta_mb",
    "train_energy_est_j", "infer_energy_est_j", "train_energy_cc_j", "infer_energy_cc_j",
    "accuracy", "precision", "recall", "f1",
)


class ExperimentError(ValueError):
    """The requested experiment cannot safely use the output directory."""


def is_reserved_path(path, directory):
    # Reserve case variants on case-insensitive filesystems and before a directory exists.
    return Path(str(path).casefold()).is_relative_to(Path(str(directory.resolve()).casefold()))


def add_fit_arguments(parser):
    parser.add_argument("--models", default=",".join(MODEL_NAMES))
    parser.add_argument("--fractions", default="0.1,0.25,0.5,0.75,1.0")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1, help="BLAS/OpenMP thread limit")


def validate_fit_arguments(args):
    args.models = tuple(item.strip() for item in args.models.split(","))
    for model in args.models:
        if model not in MODEL_NAMES:
            raise ExperimentError(f"--models contains unsupported model {model!r}; choose from {', '.join(MODEL_NAMES)}.")
    if len(set(args.models)) != len(args.models):
        raise ExperimentError("--models contains duplicate models.")
    try:
        args.fractions = tuple(float(item) for item in args.fractions.split(","))
    except ValueError as exc:
        raise ExperimentError("--fractions must be a comma-separated list of numbers.") from exc
    if any(not 0 < value <= 1 for value in args.fractions):
        raise ExperimentError("--fractions must contain finite values in (0, 1].")
    if len(set(args.fractions)) != len(args.fractions):
        raise ExperimentError("--fractions contains duplicate fractions.")
    if args.repeats < 1:
        raise ExperimentError("--repeats must be positive.")
    if not 0 <= args.seed <= MAX_SEED or args.seed + args.repeats - 1 > MAX_SEED:
        raise ExperimentError(f"--seed and every repeat seed must be between 0 and {MAX_SEED}.")
    if args.threads < 1:
        raise ExperimentError("--threads must be positive.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="adult", help="adult | synthetic | openml:<id>")
    add_fit_arguments(parser)
    parser.add_argument("--tdp", type=float, default=45.0, help="CPU TDP assumption in watts")
    parser.add_argument("--idle-power", type=float, default=5.0, help="idle power assumption in watts")
    parser.add_argument("--no-codecarbon", dest="codecarbon", action="store_false")
    parser.add_argument("--auc", action="store_true", help="also compute ROC-AUC (untimed)")
    parser.add_argument("--out", help="output directory (default: a dataset-specific directory under runs/)")
    args = parser.parse_args(argv)

    try:
        validate_fit_arguments(args)
        if not math.isfinite(args.tdp) or args.tdp <= 0:
            raise ExperimentError("--tdp must be positive and finite.")
        if not math.isfinite(args.idle_power) or not 0 <= args.idle_power <= args.tdp:
            raise ExperimentError("--idle-power must be finite and between zero and --tdp.")
        if args.dataset not in ("adult", "synthetic"):
            match = re.fullmatch(r"openml:([0-9]+)", args.dataset)
            if match is None or int(match[1]) < 1:
                raise ExperimentError("--dataset must be adult, synthetic or openml:<positive integer>.")
            data_id = int(match[1])
            args.dataset = "adult" if data_id == 1590 else f"openml:{data_id}"

        synthetic = args.dataset == "synthetic"
        default_dir = DEVELOPMENT_DIR / "synthetic" if synthetic else PRODUCTION_DIR / args.dataset.replace(":", "-")
        if args.out is not None and not args.out.strip():
            raise ExperimentError("--out must be a nonempty directory path.")
        args.out = Path(args.out).expanduser().resolve() if args.out is not None else default_dir.resolve()
        for reserved, message in (
            (LEGACY_DIR, "The archived results/ directory is read-only."),
            (PRODUCTION_DIR if synthetic else DEVELOPMENT_DIR,
             "Synthetic and production runs must use separate output directories."),
        ):
            if is_reserved_path(args.out, reserved):
                raise ExperimentError(f"{message} Use a separate --out directory.")
        parent = next(path for path in (args.out, *args.out.parents) if path.exists())
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            raise ExperimentError(f"--out must be a writable directory: {args.out}")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))

    return args


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def atomic_output(path):
    """Replace a file only after its complete replacement has been written."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".benchmark-", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            yield temp
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            temp_path.replace(path)
        finally:
            temp.close()
            temp_path.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_output(path) as stream:
        stream.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))


class Experiment:
    """An immutable experiment manifest and one writer at a time."""

    def __init__(self, directory, configuration):
        self.directory = directory
        self.configuration = configuration
        self.manifest_path = directory / "experiment.json"
        self.raw_path = directory / "raw_results.csv"
        self.invocations = directory / "invocations"
        self.lock_path = directory / ".benchmark.lock"
        self.fields = (*RAW_FIELDS, "roc_auc", "run_id") if configuration["auc"] else (*RAW_FIELDS, "run_id")
        self.run_id = None

    def error(self, reason):
        return ExperimentError(f"{self.directory}: {reason} Use a separate --out directory for a new experiment.")

    def check(self, *, locked=False):
        """Check an existing experiment before loading a dataset or opening an output file."""
        if is_reserved_path(self.directory.resolve(), LEGACY_DIR):
            raise self.error("The archived results/ directory is read-only.")
        if not self.directory.exists():
            return None
        if not self.directory.is_dir():
            raise self.error("The output path is not a directory.")
        if any(path.is_symlink() for path in (self.manifest_path, self.raw_path, self.invocations, self.lock_path)):
            raise self.error("Experiment files and directories must not be symbolic links.")
        if not locked and self.lock_path.exists():
            raise self.error("The writer lock is present.")
        if not self.manifest_path.is_file():
            if any(path != self.lock_path for path in self.directory.iterdir()):
                raise self.error("A nonempty directory without a compatible experiment.json is read-only.")
            return None

        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest["format_version"] != FORMAT_VERSION:
                raise self.error("Unsupported manifest format.")
            saved = manifest["configuration"]
            if not isinstance(saved, dict) or not manifest["experiment_id"]:
                raise TypeError("Invalid manifest")
            for field, value in self.configuration.items():
                if field not in saved or saved[field] != value:
                    raise self.error(f"Incompatible configuration for {field!r}.")
            if saved.keys() != self.configuration.keys():
                raise self.error("Incompatible configuration fields.")
            if not isinstance(manifest["dataset"], dict) or not isinstance(manifest["threadpools"], list):
                raise TypeError("Invalid dataset or threadpool metadata")
        except (KeyError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
            raise self.error("Invalid experiment manifest.") from exc
        return manifest

    def completed_keys(self, manifest):
        if not self.raw_path.exists():
            return set()
        try:
            with self.raw_path.open("rb") as stream:
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    raise self.error("raw_results.csv has an incomplete final line.")
        except OSError as exc:
            raise self.error("Cannot read raw_results.csv or the file is empty.") from exc

        done = set()
        models_by_run = {}
        try:
            with self.raw_path.open(encoding="utf-8", newline="") as stream:
                rows = csv.reader(stream, strict=True)
                if next(rows, None) != list(self.fields):
                    raise self.error("CSV schema mismatch in raw_results.csv.")
                for row in rows:
                    if len(row) != len(self.fields):
                        raise self.error(f"CSV row {rows.line_num} has an unexpected number of fields.")
                    model, fraction, repeat, seed = row[:4]
                    try:
                        key = (model, float(fraction), int(repeat))
                        expected_seed = self.configuration["base_seed"] + key[2]
                        if (model not in MODEL_NAMES or key[1] not in self.configuration["fractions"]
                                or not 0 <= key[2] < self.configuration["repeats"] or int(seed) != expected_seed):
                            raise ValueError("Invalid configuration key or seed")
                    except ValueError as exc:
                        raise self.error(f"Invalid experimental key or seed at CSV row {rows.line_num}.") from exc
                    if key in done:
                        raise self.error(f"Duplicate experimental key {key!r} at CSV row {rows.line_num}.")
                    done.add(key)
                    models_by_run.setdefault(row[-1], set()).add(model)
        except (UnicodeError, csv.Error) as exc:
            raise self.error("Malformed raw_results.csv.") from exc
        for run_id, models in models_by_run.items():
            if not re.fullmatch(r"[0-9a-f]{32}", run_id):
                raise self.error(f"Invalid invocation ID {run_id!r}.")
            path = self.invocations / f"{run_id}.json"
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if (record["run_id"] != run_id or record["experiment_id"] != manifest["experiment_id"]
                        or not models.issubset(record["models"])):
                    raise ValueError("Invocation does not match experiment or model selection")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise self.error(f"Invalid or missing invocation metadata for run ID {run_id!r}.") from exc
        return done

    @contextmanager
    def start(self, dataset, threadpools, models, git, *, installed_versions=None):
        self.check()
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            self.lock_path.touch(exist_ok=False)
        except FileExistsError as exc:
            raise self.error("The writer lock is present.") from exc
        try:
            manifest = self.check(locked=True)
            if manifest is None:
                manifest = {
                    "format_version": FORMAT_VERSION,
                    "experiment_id": uuid4().hex,
                    "created_at_utc": utc_now(),
                    "configuration": self.configuration,
                    "dataset": dataset,
                    "threadpools": threadpools,
                }
                write_json(self.manifest_path, manifest)
            elif manifest["dataset"] != dataset or manifest["threadpools"] != threadpools:
                raise self.error("Incompatible dataset contents or effective threadpools.")

            self.done = self.completed_keys(manifest)
            self.invocations.mkdir(exist_ok=True)
            self.run_id = uuid4().hex
            write_json(self.invocations / f"{self.run_id}.json", {
                "run_id": self.run_id,
                "experiment_id": manifest["experiment_id"],
                "started_at_utc": utc_now(),
                "models": list(models),
                "git": git,
                "installed_versions": installed_versions,
            })
            yield self
        finally:
            self.run_id = None
            self.lock_path.unlink()

    def append(self, row):
        if self.run_id is None:
            raise self.error("An active invocation is required to write measurements.")
        key = (row["model"], row["fraction"], row["repeat"])
        if key in self.done:
            raise self.error(f"Experimental key {key!r} has already been written.")
        if set(row) != set(self.fields) - {"run_id"}:
            raise self.error("New measurement row does not match the CSV schema.")

        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=self.fields)
        if not self.raw_path.exists():
            writer.writeheader()
        values = {field: "" if isinstance(value, float) and math.isnan(value) else value
                  for field, value in row.items()}
        writer.writerow(dict(values, run_id=self.run_id))
        with atomic_output(self.raw_path) as stream:
            if self.raw_path.exists():
                with self.raw_path.open("rb") as previous:
                    shutil.copyfileobj(previous, stream)
            stream.write(output.getvalue().encode("utf-8"))
        self.done.add(key)

