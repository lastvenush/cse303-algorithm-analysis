# Draft paper text: complexity analysis, results and discussion

Prepared from `analyze.py` outputs in this folder. All numbers are mean ± sample
standard deviation over five repeats (seeds 42–46) unless stated otherwise.
Table and figure file names refer to `tables/` and `figures/`.

> **Provenance notes to keep in the paper.**
> (1) Time, memory, energy and classification results come from the archived
> benchmark run on a Windows 11 laptop (Intel CPU, 10 physical cores, 15.7 GB RAM,
> Python 3.13.7, scikit-learn 1.8.0, CPU only, one BLAS/OpenMP thread).
> (2) Energy values are **estimated**, not measured: a CPU-time-based model with an
> assumed 5 W idle and 28 W upper power. CodeCarbon outputs are not used.
> (3) Structural model-size indicators come from a **separate profiling run on a
> MacBook (macOS)** that reconstructs the same fits (same seeds, split policy and
> preprocessing). They describe fitted model structure only and are not compared
> with the Windows timings as if they were the same objects.

---

## Theoretical Background and Complexity Analysis

Let *n* be the number of training samples, *d* the number of features after
preprocessing (*d* = 104–105 for Adult after one-hot encoding: 104 for seed 44,
where one category does not occur in the training partition, and 105 for the
other seeds), *m* the number of test samples (*m* = 9,769), *T* the number of
trees, *h* the tree depth, *I* the number of optimiser iterations and *n_sv* the
number of support vectors. Table `table_theoretical_complexity` summarises the
expected costs.

**Assumptions.** The expressions describe the asymptotic cost of the
scikit-learn 1.8 implementations with the default settings used in this study,
not exact operation counts. They assume (i) dense input with *d* and *m* fixed,
so that only *n* varies across the scaling experiments; (ii) for LR, an
iteration count *I* that is roughly independent of *n*, although in practice it
depends on convergence and is capped at 1,000; (iii) for KNN, brute-force
neighbour search, which scikit-learn's `auto` mode selects for dense input with
more than 15 features; (iv) for DT and RF, unpruned trees grown with the
default criteria, with the O(n log n) estimate holding for balanced trees and
RF using bootstrap samples and √d candidate features per split; (v) for SVM,
libsvm's SMO solver with the default 200 MB kernel cache, where the actual
exponent depends on the number of solver iterations and cache reuse, and a
number of support vectors that grows proportionally with *n*. Constant factors,
memory hierarchy effects and Python call overheads are not part of these
expressions. The measured exponents *k* are local slopes fitted to five
training sizes (n = 3,907 to 39,073) on a single CPU thread and should be read
as empirical trends within this range, not as asymptotic proofs.

**Logistic Regression (LR).** The L-BFGS solver evaluates the loss and gradient
over all samples in every iteration, so fitting costs O(I · n · d). The fitted
model is a weight vector of size O(d), and prediction is one dot product per test
sample, O(m · d), independent of *n*. Training time is therefore expected to grow
roughly linearly with *n* (k ≈ 1, if *I* stays roughly constant) and inference
time is expected to be flat (k ≈ 0).

**K-Nearest Neighbours (KNN).** KNN is a lazy learner: fitting only validates and
stores the training data, O(n · d) time and memory. With *d* = 104–105 dense
features, scikit-learn's `auto` setting uses brute-force search, so predicting
*m* samples computes O(m · n · d) distances. Almost all cost is shifted from
training to inference, and inference time is expected to grow linearly with *n*
(k ≈ 1).

**Decision Tree (DT).** CART sorts candidate split values at every node. For a
balanced tree, construction costs O(d · n log n) and prediction costs O(m · h)
with h = O(log n). An unpruned tree can become unbalanced; in the worst case h
grows linearly with *n* and construction approaches O(d · n²). Over the measured
range (n = 3,907 to 39,073), an O(n log n) cost corresponds to an effective
exponent of about k ≈ 1.11. Model memory is O(number of nodes) ≤ O(n).

**Random Forest (RF).** RF trains *T* = 100 trees on bootstrap samples, each split
examining about √d features, giving O(T · √d · n log n) training time and
O(m · T · h) prediction time. Memory grows with the total number of nodes,
O(T · nodes). The expected scaling is the same as DT (k ≈ 1.1 for training, a
slow logarithmic growth for inference), but with a constant factor about *T*
times larger.

**Support Vector Machine with RBF kernel (SVM).** The libsvm SMO solver needs
kernel evaluations between pairs of training samples; its training time lies
between O(n² · d) and O(n³ · d) depending on how well the kernel cache (200 MB
by default) is reused. Prediction evaluates the kernel between every test sample
and every support vector, O(m · n_sv · d). Because *n_sv* usually grows with
*n*, inference time is also expected to grow roughly linearly (k ≈ 1). Model
memory is O(n_sv · d).

---

## Experimental Results and Discussion

### Classification performance

Table `table_performance_full_size` and figures `fig_accuracy`, `fig_precision`,
`fig_recall` and `fig_f1` report the classification results. At the full
training size (n = 39,073), RF reaches the highest F1 (0.673 ± 0.008), followed
by SVM (0.666 ± 0.010) and LR (0.658 ± 0.013). KNN (0.632 ± 0.006) and DT
(0.621 ± 0.006) are lower. Accuracy ranges from 0.817 (DT) to 0.858 (SVM).
Because only about 24% of the records belong to the positive class (>50K),
accuracy alone hides clear differences between precision and recall: SVM has the
highest precision (0.764 ± 0.006) but one of the lowest recalls
(0.590 ± 0.013), whereas DT has the highest recall (0.625 ± 0.008) but the
lowest precision (0.617 ± 0.005). The F1 gap between the best three models is
small (≤ 0.015) and close to one or two standard deviations. All models improve
only slightly beyond 25% of the training data (`fig_f1`).

### Training time and empirical scaling

Figure `fig_train_time` shows training time against *n* on log-log axes, and
Table `table_theory_vs_measured` compares the fitted exponents *k* (time ∝ n^k)
with the theoretical expectations. SVM is by far the most expensive model to
train: 43.5 ± 2.2 s at full size, about 147 times LR (0.30 s) and 14 times RF
(3.16 s). Its measured exponent, k = 2.33, falls inside the theoretical range of
2–3 for SMO-based kernel SVMs and is the only clearly super-linear scaling in the
study. LR (k = 1.14) and RF (k = 0.98–1.00) scale close to linearly, as expected
from O(I · n · d) and O(T · √d · n log n). DT (k = 1.21) is somewhat steeper than
the balanced-tree estimate of k ≈ 1.11. This agrees with the profiling result
that the unpruned trees are far deeper (mean maximum depth 59) than a balanced
tree would be (log₂ 39,073 ≈ 15), which moves the cost towards the unbalanced
case. KNN fitting takes only 1–4 ms; at this scale the measurement is dominated by
fixed per-call costs (input validation and Python call overhead) and by
operating-system scheduling variability, so its exponent (k = 0.63) does not
represent an algorithmic trend.

### Inference time

Inference is always measured on a test partition of 9,769 samples
(`fig_infer_time`). Within each seed, the same test partition is used for all
training fractions and all models; across seeds, the stratified split and
therefore the membership of the test partition changes while its size stays
fixed. LR (k ≈ 0.02) and DT (k ≈ 0.08) have nearly
constant inference time, matching O(m · d) and O(m · h) with a slowly growing
depth. RF inference grows slowly (k ≈ 0.25), consistent with deeper trees as *n*
increases. The two instance-based models behave differently: KNN inference grows
linearly with the training size (median-based k = 0.98) because every query is
compared with all stored samples, and SVM inference (k = 0.95) grows almost
linearly because the number of support vectors increases with *n*. At full size,
SVM needs 8.23 ± 0.32 s and KNN 2.25 ± 0.03 s to classify the test set, compared
with 1.3 ms for LR. KNN therefore illustrates the training/inference trade-off
most clearly: it is the cheapest model to train and the second most expensive
to use.

### Memory usage

Tables `table_cost_full_size` and `table_peak_ram_all_fractions` and figures
`fig_train_peak_ram`, `fig_train_ram`, `fig_infer_peak_ram` and `fig_infer_ram`
report the resident set size (RSS) of the benchmark process in MiB. The process
baseline (Python, libraries and the preprocessed data) is about 250 MiB for all
models, so the RSS increase during fitting is the more informative quantity. LR
and KNN add less than 1 MiB, DT adds 17.1 ± 0.3 MiB, RF 117.7 ± 11.0 MiB and SVM
243.7 ± 2.7 MiB, giving a peak of 494.8 MiB for SVM. The SVM increase grows from
22 MiB at 10% to 244 MiB at 100% and flattens above 50%, which is consistent
with a working memory dominated by the bounded kernel cache. During inference
the fitted model is already resident, so RSS increases are small for all models
(≤ 4 MiB). This shows that process RSS describes the workload of each phase, not
the size of the stored model; model size is therefore reported separately from
structural indicators below.

### Estimated energy

Figures `fig_train_energy` and `fig_infer_energy` show the estimated energy.
Under the single-threaded setting, the estimate reduces to an almost constant
average power multiplied by wall-clock time (about 7.3 W; for SVM training,
317 J / 43.5 s ≈ 7.3 W). Accordingly, the Pearson correlation between time and
estimated energy over all 125 runs is 0.99999 for training and 0.9998 for
inference, and the energy exponents match the time exponents (e.g. SVM training
k = 2.33). The energy ranking therefore follows the time ranking: SVM training
costs about 317 J per fit versus 2.2 J for LR and 23 J for RF. These values
follow E = P_avg · T under assumed power parameters and should be read as an
estimated cost, not as measured hardware energy; effects of memory traffic,
frequency scaling or different core types are not captured.

### KNN inference outlier: mean versus median

Table `table_knn_infer_outlier` and figure `fig_knn_infer_mean_vs_median` list
the individual KNN inference times. At 10% of the training data, the run with
seed 42 took 1.631 s while the other four repeats took 0.232–0.237 s. This single
run raises the mean to 0.513 ± 0.625 s, 2.2 times the median (0.233 s). At all
other sizes the mean and median differ by at most 1%, and across all models and
sizes no other mean/median ratio exceeds 1.06 (`mean_vs_median_all_models`).
The cause of the outlier is not known; it is the first KNN prediction in the
run and may reflect a code path that the warm-up did not exercise. The raw data
were kept unchanged and the mean remains the primary statistic. As a
sensitivity check, the median-based exponent for KNN inference is k = 0.98
instead of 0.67, which agrees with the expected linear cost of brute-force
search.

### Model size and structural complexity

Table `table_model_structure` reports structural indicators of the fitted
models at full size (reconstructed fits from the separate macOS profiling run;
the 25 profile rows match the archived configurations in model, seed, training
size and number of features). The indicators explain the observed costs:

- **LR** stores only about 106 numbers (104–105 coefficients, depending on the
  categories present in each split, and one intercept), which
  explains its near-zero memory increase and constant inference time.
- **KNN** stores all 39,073 training samples, about 4.09 million feature values,
  so its "model" grows linearly with *n*, and so does its inference work.
- **SVM** keeps 13,162 ± 86 support vectors, about 34% of the training set,
  i.e. about 1.38 million stored values. Every prediction is compared with all of
  them, which explains why SVM inference is the slowest.
- **DT** has 11,377 ± 96 nodes and a maximum depth of 59 ± 11.
- **RF** has 1.35 million nodes in total over 100 trees (about 13,500 per tree,
  mean maximum depth 59), roughly 119 times as many nodes as the single tree,
  in line with its larger training memory and slower inference than DT.

These indicators have different meanings (coefficients, stored values, nodes)
and are not combined into a single parameter count.

### Performance–cost trade-off

Figures `fig_tradeoff_time`, `fig_tradeoff_energy`, `fig_tradeoff_infer_time`,
`fig_tradeoff_infer_energy`, `fig_tradeoff_train_peak_ram` and
`fig_tradeoff_overview` plot F1 against each cost dimension at full size. LR
gives the best balance: it reaches 98% of the best F1 (0.658 vs 0.673) at the
lowest training memory and inference time. RF gives the highest F1 (+0.015 over
LR) for about 11 times the training time and energy and about 110 times the
inference time of LR. In terms of F1, training and inference time and
estimated energy, RF is preferable to SVM: SVM costs about 14 times more to
train and 56 times more to run than RF, while its F1 is slightly lower. This
advantage does not hold for every cost dimension, however: during inference
SVM has a lower peak RSS than RF (262.6 vs 360.6 MiB), which is consistent
with RF keeping 100 trees with about 1.35 million nodes resident in memory. DT is
cheap but the least accurate, and KNN moves almost all cost to inference without
an accuracy advantage. Overall, higher computational cost does not guarantee
better classification on this dataset; beyond LR, the gains in F1 are small
compared with the increase in time, memory and estimated energy.

### Limitations

- Energy is estimated from CPU time with assumed power values (5 W idle, 28 W
  upper) and is almost proportional to runtime; it does not provide an
  independent hardware energy ranking.
- Memory is the sampled RSS of the whole process (about every 10 ms); short
  peaks can be missed and RSS also contains Python, libraries and data.
- Many fit and predict windows are shorter than 10 ms (e.g. KNN fitting, LR and
  DT inference). At this scale, fixed per-call overheads and system scheduling
  variability make up a large share of the measured time, so the corresponding
  exponents are less reliable than those of longer operations.
- The scaling curves use a preprocessor fitted on the full training partition,
  so they describe estimator cost under fixed preprocessing.
- Structural indicators come from a separate macOS profiling run of reconstructed
  fits; they align with the archived configurations but are not the identical
  fitted objects of the Windows run.
- Results are for one dataset, default hyperparameters and one CPU thread.
