# Measurement methodology

## Scope and experiment provenance

The archived [raw results](../results/raw_results.csv) contain 125 rows for five
classifiers, five training fractions and five repeats. The dataset is Adult
Census Income from OpenML (ID 1590), with 48,842 records and 14 original
features. The split produces 39,073 training records and a 9,769-record test
set per repeat. Seeds are 42–46 and training fractions are 10%, 25%, 50%, 75%,
and 100% of the training split. The tests within a repeat use the same held-out
records for every model and fraction. Across repeats, the size stays fixed
while the membership can change.

The team reports running the original four-model block and the SVM rerun on
the same Windows machine with the same implementation. Terminal history is pending
and a sleep interruption was reported during the SVM rerun. The archived
[system metadata](../results/system_info.json) describes the SVM invocation.
It provides context for the measurements without independently establishing
provenance for all 125 rows.

## Preprocessing and data-size scaling

Each repeat creates a stratified 80/20 train/test split. The preprocessing
pipeline fits on the **full training partition**. Numeric columns use median
imputation and standardization. Categorical columns use most-frequent
imputation and dense one-hot encoding, with unknown categories ignored. The
test partition only goes through transformation. For each fraction below
100%, a second stratified split selects the training subset with the same
repeat seed. Within a repeat every fraction shares the previously fitted
transformation, and all models at a given fraction receive the same
transformed inputs.

Smaller training subsets therefore use imputation statistics, scaling
parameters and category information learned from the full training partition.
The curves characterize how estimators scale under fixed preprocessing within
each repeat. An end-to-end experiment in which only the smaller fraction is
available would need to fit its preprocessor on that fraction and time the
additional pipeline work. [Benchmark implementation](../benchmark.py)

## Wall-clock time

The benchmark uses separate `time.perf_counter()` windows around estimator
`fit` and batch `predict`. Loading data, splitting, fitting and applying
preprocessing, and computing quality metrics are outside the timed windows.
Inference time is for the entire fixed-size test batch. The CSV also gives
batch time divided by test size in milliseconds per example. This
throughput-derived average measures batch cost per example.
[Python clock documentation](https://docs.python.org/3.12/library/time.html#time.perf_counter)

The code warms up each selected model once on a generated 300-row,
five-feature dataset. This can prime imports and common paths while leaving
Adult-specific data shapes and algorithm paths cold. The loops keep a fixed
order of repeats, increasing fractions and selected models. Cache state,
background tasks and temperature may vary with that order. The historical
commands specify one BLAS/OpenMP thread through the default and the Random
Forest factory uses one job. Measurement and background threads may still run.

Garbage collection, sampler and tracker setup are outside the stopwatch, and
the sampler join and tracker shutdown follow the stopwatch. The RSS sampler
and tracker can still compete for resources during the timed section. A
fine-resolution stopwatch does not eliminate scheduling, initialization or
instrumentation effects. In the archive, 25 fit windows and 50 predict windows
are under 10 ms.

The KNN 10% inference row at seed 42 reports **1.631 s**, compared with
**0.232–0.237 s** for the other four repeats. The five-row mean and sample
standard deviation are **0.513 ± 0.625 s**. The cause is unverified. Possible
contributors include a first-use path that the warm-up did not exercise and
the runtime conditions of that repeat. Keep this row in the primary summary.
A median can provide a sensitivity check alongside that summary.
[Archived raw results](../results/raw_results.csv)

## Process memory

The benchmark queries `psutil.Process().memory_info().rss`, the resident
memory of the benchmark process. An RSS reading after garbage collection
and before starting the tracker or sampler sets the baseline. The sampler
reads RSS with a **10 ms sleep** between readings, and the code also reads
RSS after joining the sampler. Scheduling and query overhead can lengthen the
interval. Short peaks can fall between readings. The last reading also occurs
after the stopwatch, so the sampled interval and the timed interval differ.

- **Absolute sampled peak RSS** is the maximum of the baseline, periodic
  readings and final reading.
- **Peak RSS increase** is the absolute sampled peak minus the phase's
  baseline. A zero indicates that the readings showed no increase.

CSV names end in `_mb`, but bytes are divided by `2**20`. Report the values
in **MiB**. The same process holds Python, loaded libraries, transformed data,
allocator caches and model state. Freed allocations may stay resident in the
allocator. A model fitted before prediction is already present at the
inference baseline, so a small inference delta can coexist with a large
model. RSS describes the process and its workload. Structural model size
requires separate fitted-model indicators. [Profiling schema](model_profiling.md)

## CPU-time-based energy estimate

The estimator reads cumulative process user plus system CPU time before and
after each fit or predict. Let `C_cpu` denote that difference in CPU seconds,
`T` the corresponding wall-clock seconds and `N` the number of physical
cores, with logical cores as the fallback when the physical count is
unavailable. The CPU and wall-clock readings have slightly different
boundaries. The effective CPU counter resolution is also coarser than the
wall clock in the archived short operations.

```text
utilization = min(C_cpu / (T × N), 1) if T > 0, else 0
estimated_average_power_W = P_idle + (P_upper − P_idle) × utilization
estimated_energy_J = estimated_average_power_W × T
```

The CLI originally defaulted to **45 W** for `--tdp`. The reported Windows
commands set `--tdp 28`, as recorded in the archived SVM metadata. The idle
assumption was the default **5 W**. The 28 W upper parameter is an unverified
power assumption supplied to the model. With 10 recorded physical cores and
one fully busy thread, `C_cpu ≈ T`, giving `5 + (28 − 5) / 10 = 7.3 W` as
estimated average power.

With the recorded assumptions and 10 cores, CPU-time values back-calculated
from the non-saturated archived rows align with approximately 15.625 ms
increments. This is an observation about the archive. In 24 fits and 44
predictions the estimate matches `5 × T` within numerical tolerance, which
can occur when no CPU-time increment is observed. Over the 125 rows, Pearson
correlations between wall time and estimated energy are **0.999995 for fit**
and **0.999816 for predict**.

The formula leaves DRAM energy, memory accesses, different core types,
frequency, turbo boost and changing idle power outside its scope. It weights all
physical cores equally on the assumption that CPU time proxies for load.
The estimated joules characterize cost under these assumptions. Their close
dependence on runtime prevents an independent ranking of hardware energy
efficiency. [Archived raw results](../results/raw_results.csv)

## CodeCarbon

The original benchmark starts a separate CodeCarbon tracker per fit or
predict when available, with a 1 s sampling setting and tracker CSV output
disabled. The tracker starts before the stopwatch and stops after the RSS
thread joins and the final RSS reading. Tracker setup, shutdown and internal
work can change measurement overhead. The resulting tracker energy covers
a wider window than the wall-clock result. The code converts
`energy_consumed` from kWh to joules by multiplying by **3,600,000**.

The archive contains 90 fits and 88 predictions shorter than the configured
sampling interval. An example is KNN at 10%, seed 43, where a **0.891 ms** fit
is paired with **33.114 J** from the tracker. Dividing these values mixes
windows and does not establish estimator power. The archived fields do not
identify the active CPU backend, the tracking scope or component-specific
results. CodeCarbon can combine hardware readings with modelled component
values or fall back to estimated CPU power. Treat the archived CodeCarbon
values as tracker outputs of unverified scope and backend.
[CodeCarbon 3.3 methodology](https://docs.codecarbon.io/3.3/explanation/methodology/)

### Optional Windows validation

1. On the original machine, record the CodeCarbon version, selected backend,
   tracking mode, included CPU/RAM/GPU components, power profile and thread
   settings. Establish whether the available backend uses a hardware counter
   or modelled power.
2. Warm up with the actual input shapes. Use a separate, untimed setup and
   repeat fits with fresh estimators or repeat predictions with a fitted
   estimator. Align the tracker and wall-clock measurement boundaries. Use
   repeated batches spanning several sampling intervals and document how
   many operations each batch contains.
3. Repeat each batch several times, measure an idle or instrumentation
   baseline over the same duration, and report aggregate energy, elapsed
   duration and variability. Keep validation outputs separate from the
   archive. This validation remains optional future work.
