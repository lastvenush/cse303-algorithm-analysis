# Model profiling outputs

`profile_models.py` reconstructs estimator fits from the selected dataset and
the benchmark's model factory, split policy and preprocessing. Each row
describes a newly fitted object. Use the archived benchmark for the original
timing, peak RSS and energy observations.

Each successful invocation creates a new output directory with
`model_profiles.csv` and `profile_manifest.json`. The default paths are
`runs/profiles/adult` and `runs/profiles/synthetic`. An existing directory
is rejected, including an existing empty directory. This makes reruns
explicit and protects prior artifacts. Treat the run as complete once both
files are present and the CSV row count matches the manifest. If a run is
interrupted, use another output directory.

## CSV schema (version 1)

The UTF-8 CSV has one row per model, fraction and zero-based repeat. An empty
cell denotes an indicator that does not apply. A numeric zero is meaningful
when applicable, such as the depth of a tree with only a root.

| Shared column | Meaning |
| --- | --- |
| `model` | `lr`, `knn`, `dt`, `rf`, or `svm`. |
| `dataset` | `adult` or `synthetic`. The Adult OpenML ID is in the manifest. |
| `fraction` | Fraction of the 80% training partition used for that fit, in (0, 1]. |
| `repeat` | Zero-based repeat index. |
| `seed` | Base seed plus repeat, used for split and subset selection and passed to the model factory. |
| `n_train` | Actual training examples after stratified subsampling. |
| `n_features_after_prep` | Number of dense input columns after preprocessing. |

| Model | Indicator | Definition |
| --- | --- | --- |
| LR | `lr_n_features` | Fitted input feature count. |
| LR | `lr_coef_count` | Number of elements in `coef_`. |
| LR | `lr_intercept_count` | Number of elements in `intercept_`. |
| LR | `lr_total_fitted_count` | Coefficient and intercept counts added together. |
| KNN | `knn_stored_samples` | Fitted sample count from `n_samples_fit_`. |
| KNN | `knn_stored_features` | Fitted feature count from `n_features_in_`. |
| KNN | `knn_stored_feature_values` | Samples × features for the dense feature matrix. |
| KNN | `knn_stored_labels` | One encoded label per stored sample in this single-output task. |
| KNN | `knn_n_neighbors` | Configured neighbor count. |
| DT | `dt_node_count` | Total nodes, including leaves. |
| DT | `dt_leaf_count` | Number of leaves. |
| DT | `dt_max_depth` | Fitted maximum depth in edges from the root. |
| RF | `rf_estimators` | Number of fitted trees. |
| RF | `rf_total_nodes` | Sum of node counts across trees. |
| RF | `rf_total_leaves` | Sum of leaf counts across trees. |
| RF | `rf_mean_depth` | Arithmetic mean of the trees' maximum depths. |
| RF | `rf_max_depth` | Maximum of the trees' maximum depths. |
| RBF SVM | `svm_support_vectors` | Rows in `support_vectors_`. |
| RBF SVM | `svm_support_vector_features` | Columns in `support_vectors_`. |
| RBF SVM | `svm_support_vector_values` | Number of elements in `support_vectors_`. |
| RBF SVM | `svm_dual_coef_count` | Number of elements in `dual_coef_`. |
| RBF SVM | `svm_intercept_count` | Number of elements in `intercept_`. |

Keep model-specific indicators named and separate. Nodes, coefficients and
stored values have different meanings and do not form a universal parameter
count. These counts do not include all indexing overhead, Python object
metadata or temporary fit buffers. The profiler does not persist fitted
objects. Serialized size would also depend on serialization format, package
versions and compression. [KNN fitted attributes](https://scikit-learn.org/1.8/modules/generated/sklearn.neighbors.KNeighborsClassifier.html),
[SVC fitted attributes](https://scikit-learn.org/1.8/modules/generated/sklearn.svm.SVC.html)

## Profile manifest

`profile_manifest.json` gives a unique profile ID, UTC start time, schema
version, row count and `fit_origin: "reconstructed"`. It records hashes of
the profiling and benchmark source files, Git commit and dirty status when
available, dataset dimensions, OpenML ID, dataset fingerprint and class
mapping, selected models and their configurations, repeat and split policy,
fractions, preprocessing policy, thread limits and effective threadpool
metadata, OS/CPU information, Python and dependency versions.

## Analysis handoff

Read the profile CSV independently with empty cells parsed as missing values.
Filter on `dataset == "adult"` for the project report. At full size,
`fraction == 1.0` has 25 rows for all five models and seeds 42–46. A full
scaling profile has 125 rows. Aggregate appropriate indicators per
`model, fraction` across distinct repeats and report their mean and sample
standard deviation when applicable.

To compare with the archival timing and quality results, keep the archive as a
separate table. If aligning configurations, join one-to-one on
`model, fraction, repeat, seed` after selecting Adult and verify `n_train`
and `n_features_after_prep` agree. Matching keys and dimensions support
configuration alignment. They do not independently establish that the
historical inputs, package versions or fitted objects are identical. Caption
the indicators as reconstructed fits and document the profiling environment.
