# CSE303 Algorithm Analysis

This project compares classification performance, training and inference time,
peak process memory, and estimated energy for five scikit-learn classifiers.
The benchmark uses the [Adult Census Income dataset](https://www.openml.org/d/1590)
from OpenML (ID 1590). It predicts whether annual income exceeds $50,000 from
14 input features. The dataset has 48,842 records. The positive class is
`>50K` (11,687 records), and the negative class is `<=50K` (37,155 records).

## Installation

Create and activate a virtual environment, then install the dependencies.

```sh
python -m venv .venv
# macOS and Linux
source .venv/bin/activate
# Windows PowerShell equivalent
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The requirements support a fresh environment. The archived Windows environment
recorded Python **3.13.7**, scikit-learn **1.8.0**, NumPy **2.4.2**, pandas
**2.3.3**, psutil **7.2.2**, and CodeCarbon **3.3.3** in
[`results/system_info.json`](results/system_info.json). Versions of Matplotlib,
threadpoolctl, SciPy, and joblib were not recorded there. New runs record
their own actual versions, which can differ from the archived environment.

## Experimental design

The models are Logistic Regression (`lr`), K-Nearest Neighbors (`knn`),
Decision Tree (`dt`), Random Forest (`rf`), and RBF Support Vector Machine
(`svm`). The default protocol uses five stratified 80/20 train/test splits
with seeds 42–46. Each repeat uses stratified subsets of 10%, 25%, 50%, 75%,
and 100% of its training partition. All models within a configuration use the
same subset and test split. The default BLAS/OpenMP limit is one thread and
Random Forest uses one job.

Within each repeat, numeric features receive median imputation and
standardization. Categorical features receive most-frequent imputation and
dense one-hot encoding. The preprocessor is fitted to the full training
partition before subsampling and reused across fractions. The scaling study
therefore measures estimator cost with a common preprocessing policy. Even the
smaller fractions use transformation statistics learned from the full training
partition. The held-out test partition only goes through `transform`.

## Measurements

- **Time** is wall-clock time from `perf_counter()` around estimator `fit` and
  batch `predict` separately. Dataset loading and preprocessing are outside
  both windows. Warm-up and fixed execution order can affect short timings.
- **Memory** is the absolute process RSS peak sampled about every 10 ms, plus
  the increase above the phase's pre-measurement baseline. CSV columns named
  `*_mb` contain MiB. Shared data, fitted models, and earlier allocations
  can affect process RSS. Brief peaks can fall between samples.
- **Energy** includes a CPU-time-based estimate and optional CodeCarbon output,
  both in joules. `--tdp 28` and the default `--idle-power 5` are assumptions
  of 28 W and 5 W. They are not measured hardware power. The CPU-time estimate
  tracks elapsed time closely. CodeCarbon can use a hardware backend or a
  fallback estimate, and short runs are sensitive to tracker overhead.
- **Performance** includes Accuracy, Precision, Recall, and F1. `--auc` adds
  ROC-AUC outside the timed sections.

## Run development and production separately

Run a small synthetic smoke test without downloading Adult.

```sh
python benchmark.py --dataset synthetic --models lr --repeats 1 --fractions 0.1 --no-codecarbon --out runs/development/smoke
```

Run production experiments on the original Windows computer when the team is
ready to collect new measurements. This command creates a new experiment.

```sh
python benchmark.py --tdp 28 --out runs/production/adult
```

For an existing experiment, repeat the same command to resume, or specify a
compatible model subset with `--models`. Completed rows are skipped. A model
omitted from the initial command can be added later with matching settings.

### Output protection and provenance

- `experiment.json` records the measurement protocol, dataset fingerprint and
  target mapping, experimental settings, model configurations, hardware,
  dependency versions, and effective threadpools. The initial manifest is
  preserved on resume.
- `invocations/` stores a separate UTC-stamped record per invocation, including
  its model selection, installed package versions, and Git commit and dirty
  status when Git is available.
  Each new CSV row carries the invocation's `run_id`.
- Resume validates the manifest, CSV header, row keys, and ROC-AUC schema.
  Changes to the dataset, fractions, repetition policy, hardware, measurement
  dependencies, or measurement code require another output directory. Model
  selection, comments, formatting, Git status, and analyzer-only package
  versions may change within the same experiment.
- The writer lock prevents simultaneous writes. Each new row is committed by
  atomically replacing the CSV while retaining existing row bytes. If an abrupt
  termination leaves `.benchmark.lock` behind, confirm that no benchmark is
  running before removing that file and resuming. If the process stopped
  before it committed the initial manifest, use a fresh output directory.
- Default paths are `runs/production/adult`, `runs/production/openml-<id>`,
  and `runs/development/synthetic`, relative to the repository root. Use a
  separate subdirectory when starting another experiment. Git ignores
  paths under `runs/`.

To export a finished run for submission, archive its directory directly. This
includes `experiment.json`, `raw_results.csv`, and the invocation records
even when Git ignores the directory.

```sh
tar -czf runs/cse303-experiment.tar.gz -C runs/production adult
```

## Archived results and analysis

The original 125 measurements and their associated metadata are stored in
`results/`. The commands below describe the original implementation.
They are historical records.

```sh
python benchmark.py --tdp 28
python benchmark.py --tdp 28 --models svm
```

The team reports that both commands used the same Windows computer and
benchmark implementation, with a sleep interruption and restart during the
SVM rerun. The original terminal history is pending, and the archived
`system_info.json` describes the SVM invocation. Provenance for all archived
rows has therefore not been independently verified. The benchmark rejects
writes into `results/` and any nonempty legacy output directory without a
compatible manifest.

To analyse the archive, run the analyzer from the repository root.

```sh
python analyze.py
```

The analyzer reads `results/raw_results.csv` and
`profiles/adult-full-macos/model_profiles.csv` without modifying them. By
default it writes all tables and figures to `analysis_outputs/` and uses the
CPU-time-based energy estimate (`--energy est`), which is the energy source
used in the report. `--energy cc` selects the archived CodeCarbon tracker
output instead, and table and figure labels follow the selected source.
`--dir` selects another input directory and `--out` another output
directory. The analyzer refuses any output directory inside `results/` or
inside the input directory. It also stops if the full-size profile records
do not match the archive one to one on model, fraction, repeat and seed, or
if their training size or feature count differs.
[Analysis outputs](analysis_outputs/README.md)

## Structural profiling on Windows

Use PowerShell from the repository root on the original Windows computer.
Create the environment only if the project does not already have one. Record
the installed versions so the team can compare them with the archived
environment.

~~~powershell
py -3.13 -m venv .venv
$Python = ".\.venv\Scripts\python.exe"
& $Python -m pip install -r requirements.txt
~~~

Run the synthetic smoke test first. Each command below needs a new output
directory.

~~~powershell
& $Python profile_models.py --dataset synthetic --models lr --fractions 0.1 --repeats 1 --out runs/profiles/synthetic-smoke
~~~

Profile all five Adult models at full training size. This reconstructs 25
fits using seeds 42–46 and one thread.

~~~powershell
& $Python profile_models.py --dataset adult --models "lr,knn,dt,rf,svm" --fractions 1.0 --repeats 5 --seed 42 --threads 1 --out runs/profiles/adult-full
~~~

For structural scaling across the five training sizes, the optional grid
produces 125 profiles, including its own full-size rows.

~~~powershell
& $Python profile_models.py --dataset adult --models "lr,knn,dt,rf,svm" --fractions "0.1,0.25,0.5,0.75,1.0" --repeats 5 --seed 42 --threads 1 --out runs/profiles/adult-scaling
~~~

Before exporting the full-size Adult run, verify that both files exist and
that the manifest and CSV agree on the 25 expected rows. Check that the rows
are unique across five models and seeds 42–46, use fraction 1.0 and have
39,073 training examples. Verify that the manifest identifies OpenML dataset
1590 and reconstructed fits.

~~~powershell
Compress-Archive -LiteralPath ".\runs\profiles\adult-full\model_profiles.csv", ".\runs\profiles\adult-full\profile_manifest.json" -DestinationPath ".\runs\profiles\cse303-adult-full-profiles.zip"
~~~

If a command fails, save the error and keep the existing files. After fixing
the environment or input issue, retry with a fresh `--out` directory. Use the
adult-scaling paths and a distinct ZIP name for the optional scaling run.
Structural profiling adds fitted-object counts alongside the original
time, memory and energy measurements. The archive remains the source for
those measurements.
[Measurement methodology](docs/measurement_methodology.md) ·
[Profiling schema and analysis handoff](docs/model_profiling.md)

## Automated tests

```sh
python -B -m unittest discover -s tests -v
```

The tests use temporary directories and CSV or small synthetic fixtures. No
Adult download is needed.
