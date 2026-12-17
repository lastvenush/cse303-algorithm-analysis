"""Analyse the archived benchmark (raw_results.csv) and the structural model profiles.

Reads the archive read-only and writes every table and figure to a separate output
directory (default: analysis_outputs/). Produces:
  * mean / std / median summaries per (model, training fraction)
  * performance tables (Accuracy, Precision, Recall, F1)
  * cost tables (time, peak RSS, energy from the selected source) for training and inference
  * empirical scaling exponents (metric ~ n^k) from means and from medians
  * a mean-vs-median check of the KNN inference outlier
  * theoretical complexity vs. measured exponents
  * a model size / structural complexity table from the profiling run
  * scaling curves and performance-cost trade-off figures

Usage:
  python analyze.py                       # archive in results/, outputs in analysis_outputs/
  python analyze.py --dir <copy> --out <folder>
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["lr", "knn", "dt", "rf", "svm"]
LABELS = {"lr": "LR", "knn": "KNN", "dt": "DT", "rf": "RF", "svm": "SVM"}
COLORS = {"lr": "#1f77b4", "knn": "#ff7f0e", "dt": "#2ca02c", "rf": "#d62728", "svm": "#9467bd"}

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results", help="directory holding raw_results.csv (read only)")
ap.add_argument("--out", default="analysis_outputs", help="directory for new tables and figures")
ap.add_argument("--energy", choices=["cc", "est"], default="est",
                help="est = CPU-time-based estimate (default, used in the report); cc = CodeCarbon")
ap.add_argument("--profiles", default=os.path.join("profiles", "adult-full-macos", "model_profiles.csv"),
                help="structural profiling CSV produced by profile_models.py")
args = ap.parse_args()

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def is_within(path, parent):
    """True if path is parent itself or lies anywhere below it (symlinks resolved)."""
    path, parent = os.path.realpath(path), os.path.realpath(parent)
    return os.path.commonpath([path, parent]) == parent


# Never write into the archived results (results/ and all of its subdirectories) or into the input folder.
for protected, why in [(os.path.join(REPO_ROOT, "results"), "the archived results/ folder"),
                       (args.dir, "the input folder given by --dir")]:
    if is_within(args.out, protected):
        ap.error(f"--out {args.out!r} lies inside {why}; choose a separate output folder such as analysis_outputs/")
os.makedirs(args.out, exist_ok=True)
FIG_DIR = os.path.join(args.out, "figures")
TAB_DIR = os.path.join(args.out, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(args.dir, "raw_results.csv"))
df["train_energy_j"] = df[f"train_energy_{args.energy}_j"]
df["infer_energy_j"] = df[f"infer_energy_{args.energy}_j"]
# Labels follow the selected energy source so that tables and figures never mislabel CodeCarbon output.
E_TAG = "est." if args.energy == "est" else "CodeCarbon"          # short tag for table columns
E_NAME = "Estimated" if args.energy == "est" else "CodeCarbon"    # prefix for axis labels
print("Energy source:", "CPU-time-based estimate" if args.energy == "est" else "CodeCarbon tracker output")


# ----------------------------------------------------------------------------- helpers
def pm(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


def write_table(tab, name, caption=None):
    """Write a table as UTF-8 CSV and as a LaTeX tabular (± rendered as $\\pm$)."""
    tab.to_csv(os.path.join(TAB_DIR, f"{name}.csv"), index=False, encoding="utf-8")
    cols = list(tab.columns)
    esc = lambda v: str(v).replace("±", "$\\pm$").replace("%", "\\%").replace("_", "\\_")
    lines = ["\\begin{tabular}{" + "l" * len(cols) + "}", "\\toprule",
             " & ".join(esc(c) for c in cols) + " \\\\", "\\midrule"]
    lines += [" & ".join(esc(v) for v in row) + " \\\\" for row in tab.itertuples(index=False)]
    lines += ["\\bottomrule", "\\end{tabular}"]
    if caption:
        lines.insert(0, f"% {caption}")
    with open(os.path.join(TAB_DIR, f"{name}.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def save_fig(fname):
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(FIG_DIR, f"{fname}.{ext}"), dpi=200)
    plt.close()


def ordered(frame):
    frame = frame.copy()
    frame["_o"] = frame["model"].map(MODELS.index)
    return frame.sort_values(["_o", "fraction"] if "fraction" in frame else ["_o"]).drop(columns="_o")


# ----------------------------------------------------------------------------- summaries
metrics = ["train_time_s", "infer_time_s", "train_peak_ram_mb", "infer_peak_ram_mb",
           "train_ram_delta_mb", "infer_ram_delta_mb", "train_energy_j", "infer_energy_j",
           "accuracy", "precision", "recall", "f1"]
g = df.groupby(["model", "fraction"])[metrics]
summ = (g.mean().add_suffix("_mean")
        .join(g.std().add_suffix("_std"))
        .join(g.median().add_suffix("_median"))
        .reset_index())
summ["n_train"] = df.groupby(["model", "fraction"])["n_train"].first().values
summ["n_repeats"] = df.groupby(["model", "fraction"]).size().values
summ = ordered(summ)
summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
full = summ[summ.fraction == summ.fraction.max()]

# Original combined table at full size (kept for continuity with results/).
write_table(pd.DataFrame([{
    "Model": LABELS[r.model],
    "Train time (s)": pm(r.train_time_s_mean, r.train_time_s_std, 2),
    "Infer time (s)": pm(r.infer_time_s_mean, r.infer_time_s_std, 3),
    "Train RAM increase (MiB)": pm(r.train_ram_delta_mb_mean, r.train_ram_delta_mb_std, 1),
    f"Train energy {E_TAG} (J)": pm(r.train_energy_j_mean, r.train_energy_j_std, 1),
    f"Infer energy {E_TAG} (J)": pm(r.infer_energy_j_mean, r.infer_energy_j_std, 1),
    "Accuracy": pm(r.accuracy_mean, r.accuracy_std),
    "F1": pm(r.f1_mean, r.f1_std)} for r in full.itertuples()]), "table_full_size")

# ---- performance tables ----
perf_cols = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
write_table(pd.DataFrame([{"Model": LABELS[r.model],
                           **{lab: pm(getattr(r, f"{c}_mean"), getattr(r, f"{c}_std")) for c, lab in perf_cols}}
                          for r in full.itertuples()]),
            "table_performance_full_size", "Classification performance at n = 39,073 (mean ± std, 5 repeats)")
write_table(pd.DataFrame([{"Model": LABELS[r.model], "Fraction": f"{r.fraction:.0%}", "n_train": r.n_train,
                           **{lab: pm(getattr(r, f"{c}_mean"), getattr(r, f"{c}_std")) for c, lab in perf_cols}}
                          for r in summ.itertuples()]),
            "table_performance_all_fractions", "Classification performance per training size (mean ± std)")

# ---- cost tables: time, peak RSS (MiB), energy (selected source) ----
def cost_row(r):
    return {"Model": LABELS[r.model],
            "Train time (s)": pm(r.train_time_s_mean, r.train_time_s_std, 3),
            "Infer time (s)": pm(r.infer_time_s_mean, r.infer_time_s_std, 3),
            "Train peak RSS (MiB)": pm(r.train_peak_ram_mb_mean, r.train_peak_ram_mb_std, 1),
            "Train RSS increase (MiB)": pm(r.train_ram_delta_mb_mean, r.train_ram_delta_mb_std, 1),
            "Infer peak RSS (MiB)": pm(r.infer_peak_ram_mb_mean, r.infer_peak_ram_mb_std, 1),
            "Infer RSS increase (MiB)": pm(r.infer_ram_delta_mb_mean, r.infer_ram_delta_mb_std, 1),
            f"Train energy {E_TAG} (J)": pm(r.train_energy_j_mean, r.train_energy_j_std, 2),
            f"Infer energy {E_TAG} (J)": pm(r.infer_energy_j_mean, r.infer_energy_j_std, 2)}

write_table(pd.DataFrame([cost_row(r) for r in full.itertuples()]),
            "table_cost_full_size", "Training and inference cost at n = 39,073 (mean ± std, 5 repeats)")
write_table(pd.DataFrame([{**cost_row(r), "Fraction": f"{r.fraction:.0%}", "n_train": r.n_train}
                          for r in summ.itertuples()])
            [["Model", "Fraction", "n_train"] + list(cost_row(full.iloc[0]).keys())[1:]],
            "table_cost_all_fractions", "Training and inference cost per training size (mean ± std)")
write_table(pd.DataFrame([{"Model": LABELS[r.model], "Fraction": f"{r.fraction:.0%}", "n_train": r.n_train,
                           "Train peak RSS (MiB)": pm(r.train_peak_ram_mb_mean, r.train_peak_ram_mb_std, 1),
                           "Train RSS increase (MiB)": pm(r.train_ram_delta_mb_mean, r.train_ram_delta_mb_std, 1),
                           "Infer peak RSS (MiB)": pm(r.infer_peak_ram_mb_mean, r.infer_peak_ram_mb_std, 1),
                           "Infer RSS increase (MiB)": pm(r.infer_ram_delta_mb_mean, r.infer_ram_delta_mb_std, 1)}
                          for r in summ.itertuples()]),
            "table_peak_ram_all_fractions", "Process peak RSS and RSS increase per training size (MiB)")

# ---- empirical complexity exponent: metric ~ n^k (slope of log-log fit) ----
def slope(n, y):
    ok = y > 0
    return np.polyfit(np.log(n[ok]), np.log(y[ok]), 1)[0] if ok.sum() > 1 else np.nan

exp_targets = [("train_time_s", "train time"), ("infer_time_s", "infer time"),
               ("train_energy_j", "train energy"), ("infer_energy_j", "infer energy")]
exp_rows = []
for m in MODELS:
    d = summ[summ.model == m]
    row = {"Model": LABELS[m]}
    for col, name in exp_targets:
        row[f"k {name} (mean)"] = slope(d.n_train.values, d[f"{col}_mean"].values)
        row[f"k {name} (median)"] = slope(d.n_train.values, d[f"{col}_median"].values)
    exp_rows.append(row)
exp = pd.DataFrame(exp_rows).round(2)
write_table(exp, "table_empirical_exponents", "Empirical exponents k of metric ~ n^k from means and medians")
print("\nEmpirical exponents (metric ~ n^k):\n", exp.to_string(index=False))

# ---- mean vs median: KNN inference outlier and a robustness check for all models ----
knn = df[df.model == "knn"]
outlier_rows = []
for frac, d in knn.groupby("fraction"):
    t = d.sort_values("seed").infer_time_s
    outlier_rows.append({"Fraction": f"{frac:.0%}", "n_train": int(d.n_train.iloc[0]),
                         **{f"seed {s}": f"{v:.3f}" for s, v in zip(d.sort_values("seed").seed, t)},
                         "Mean ± std (s)": pm(t.mean(), t.std(), 3), "Median (s)": f"{t.median():.3f}",
                         "Mean / median": f"{t.mean() / t.median():.2f}"})
write_table(pd.DataFrame(outlier_rows), "table_knn_infer_outlier",
            "KNN inference time (s) per repeat; mean vs median sensitivity check (raw data unchanged)")

robust = []
for r in summ.itertuples():
    for col, name in [("train_time_s", "train time"), ("infer_time_s", "infer time")]:
        mean, med = getattr(r, f"{col}_mean"), getattr(r, f"{col}_median")
        robust.append({"Model": LABELS[r.model], "Fraction": f"{r.fraction:.0%}", "Metric": name,
                       "Mean (s)": round(mean, 4), "Median (s)": round(med, 4),
                       "Mean / median": round(mean / med, 2) if med > 0 else np.nan})
robust = pd.DataFrame(robust)
robust.to_csv(os.path.join(TAB_DIR, "mean_vs_median_all_models.csv"), index=False)
print("\nLargest mean/median ratios:\n",
      robust.sort_values("Mean / median", ascending=False).head(5).to_string(index=False))

# ---- theoretical complexity vs measured exponents ----
# n = training samples, d = features after preprocessing (104–105 depending on the split), m = test samples (9,769),
# T = trees (100), I = optimiser iterations, n_sv = support vectors, h = tree depth.
n_lo, n_hi = summ.n_train.min(), summ.n_train.max()
k_nlogn = 1 + np.log(np.log(n_hi) / np.log(n_lo)) / np.log(n_hi / n_lo)   # effective k of n log n here
theory = pd.DataFrame([
    {"Model": "LR", "Training time": "O(I · n · d)", "Inference time": "O(m · d)",
     "Model memory": "O(d)", "Training memory": "O(n · d) data + O(d) state",
     "Expected k train": "≈ 1 (if I roughly constant)", "Expected k infer": "≈ 0"},
    {"Model": "KNN", "Training time": "O(n · d) (stores data; brute force)", "Inference time": "O(m · n · d)",
     "Model memory": "O(n · d)", "Training memory": "O(n · d)",
     "Expected k train": "≤ 1 (copy only)", "Expected k infer": "≈ 1"},
    {"Model": "DT", "Training time": "O(d · n log n) balanced; up to O(d · n²) degenerate",
     "Inference time": "O(m · h), h = O(log n)…O(n)",
     "Model memory": "O(nodes) ≤ O(n)", "Training memory": "O(n · d)",
     "Expected k train": f"≈ {k_nlogn:.2f} (n log n)", "Expected k infer": "≈ 0 (log n)"},
    {"Model": "RF", "Training time": "O(T · √d · n log n)", "Inference time": "O(m · T · h)",
     "Model memory": "O(T · nodes)", "Training memory": "O(n · d) + O(T · nodes)",
     "Expected k train": f"≈ {k_nlogn:.2f} (n log n)", "Expected k infer": "≈ 0 (log n)"},
    {"Model": "SVM", "Training time": "O(n² · d) … O(n³ · d) (SMO)", "Inference time": "O(m · n_sv · d)",
     "Model memory": "O(n_sv · d)", "Training memory": "O(n · d) + kernel cache (≤ 200 MB)",
     "Expected k train": "2 … 3", "Expected k infer": "≈ 1 (n_sv grows with n)"},
])
write_table(theory, "table_theoretical_complexity", "Theoretical time and space complexity of the five classifiers")
cmp = theory[["Model", "Expected k train", "Expected k infer"]].merge(
    exp[["Model", "k train time (mean)", "k train time (median)", "k infer time (mean)", "k infer time (median)"]],
    on="Model")
write_table(cmp, "table_theory_vs_measured", "Expected vs. measured scaling exponents (time ~ n^k)")

# ---- model size / structural complexity from the profiling run (macOS, reconstructed fits) ----
if os.path.exists(args.profiles):
    prof = pd.read_csv(args.profiles)
    prof = prof[(prof.dataset == "adult") & (prof.fraction == 1.0)]
    indicators = {
        "lr": [("lr_total_fitted_count", "Fitted coefficients + intercept")],
        "knn": [("knn_stored_samples", "Stored training samples"),
                ("knn_stored_feature_values", "Stored feature values (n × d)")],
        "dt": [("dt_node_count", "Nodes"), ("dt_leaf_count", "Leaves"), ("dt_max_depth", "Max depth")],
        "rf": [("rf_estimators", "Trees"), ("rf_total_nodes", "Total nodes"),
               ("rf_total_leaves", "Total leaves"), ("rf_mean_depth", "Mean tree depth"),
               ("rf_max_depth", "Max tree depth")],
        "svm": [("svm_support_vectors", "Support vectors"),
                ("svm_support_vector_values", "Stored support-vector values (n_sv × d)"),
                ("svm_dual_coef_count", "Dual coefficients")],
    }
    srows = []
    for m in MODELS:
        d = prof[prof.model == m]
        for col, label in indicators[m]:
            v = d[col].astype(float)
            srows.append({"Model": LABELS[m], "Structural indicator": label,
                          "Mean ± std": pm(v.mean(), v.std(), 1 if v.std() > 0 else 0),
                          "Per training sample": (f"{(v / d.n_train).mean():.3f}"
                                                  if "depth" not in col and m in ("knn", "dt", "rf", "svm")
                                                  and col != "rf_estimators"
                                                  else "–"),
                          "Repeats": len(v)})
    write_table(pd.DataFrame(srows), "table_model_structure",
                "Model size / structural indicators at n = 39,073 (reconstructed fits, macOS profiling run)")

    # Configuration alignment with the archive (same keys and dimensions; not proof of identical fits).
    keys = ["model", "fraction", "repeat", "seed"]
    dims = ["n_train", "n_features_after_prep"]
    arch = df[df.fraction == 1.0][keys + dims]
    expected = len(MODELS) * df.seed.nunique()          # 5 models x 5 seeds = 25 full-size fits
    for name, frame in [("profile", prof), ("archive", arch)]:
        dup = frame[frame.duplicated(keys, keep=False)]
        if len(dup):
            raise SystemExit(f"Duplicate {name} records for keys {keys}:\n{dup[keys].to_string(index=False)}")
        if len(frame) != expected:
            raise SystemExit(f"Expected {expected} full-size {name} records, found {len(frame)}")
    j = prof[keys + dims].merge(arch, on=keys, how="outer", suffixes=("_profile", "_archive"),
                                validate="one_to_one", indicator=True)
    missing = j[j["_merge"] != "both"]
    if len(missing):
        raise SystemExit("Profile and archive records do not match one to one:\n"
                         + missing[keys + ["_merge"]].to_string(index=False))
    for col in dims:
        bad = j[j[f"{col}_profile"] != j[f"{col}_archive"]]
        if len(bad):
            raise SystemExit(f"{col} differs between profile and archive:\n"
                             + bad[keys + [f"{col}_profile", f"{col}_archive"]].to_string(index=False))
    align = pd.DataFrame([{
        "join keys": ", ".join(keys), "rows matched": len(j), "expected rows": expected,
        "n_train equal": True, "n_features_after_prep equal": True}])
    align.to_csv(os.path.join(TAB_DIR, "profile_archive_alignment.csv"), index=False)
    print("\nProfile/archive alignment:\n", align.to_string(index=False))
else:
    print(f"\nProfiling CSV not found at {args.profiles}; structural table skipped.")


# ----------------------------------------------------------------------------- figures
def scaling_plot(col, ylabel, fname, logy=True, stat="mean"):
    plt.figure(figsize=(4.2, 3.2))
    for m in MODELS:
        d = summ[summ.model == m]
        yerr = d[f"{col}_std"] if stat == "mean" else None
        plt.errorbar(d.n_train, d[f"{col}_{stat}"], yerr=yerr, marker="o", capsize=2,
                     color=COLORS[m], label=LABELS[m])
    plt.xscale("log")
    if logy:
        plt.yscale("log")
    plt.xlabel("Training set size n"); plt.ylabel(ylabel); plt.grid(alpha=.3); plt.legend(fontsize=7)
    save_fig(fname)


scaling_plot("train_time_s", "Training time (s)", "fig_train_time")
scaling_plot("infer_time_s", "Inference time (s)", "fig_infer_time")
scaling_plot("train_peak_ram_mb", "Peak RSS during fit (MiB)", "fig_train_peak_ram", logy=False)
scaling_plot("train_ram_delta_mb", "RSS increase during fit (MiB)", "fig_train_ram", logy=False)
scaling_plot("infer_peak_ram_mb", "Peak RSS during predict (MiB)", "fig_infer_peak_ram", logy=False)
scaling_plot("infer_ram_delta_mb", "RSS increase during predict (MiB)", "fig_infer_ram", logy=False)
scaling_plot("train_energy_j", f"{E_NAME} training energy (J)", "fig_train_energy")
scaling_plot("infer_energy_j", f"{E_NAME} inference energy (J)", "fig_infer_energy")
scaling_plot("accuracy", "Accuracy", "fig_accuracy", logy=False)
scaling_plot("precision", "Precision", "fig_precision", logy=False)
scaling_plot("recall", "Recall", "fig_recall", logy=False)
scaling_plot("f1", "F1-score", "fig_f1", logy=False)

# KNN inference: mean vs median
d = summ[summ.model == "knn"]
raw = df[df.model == "knn"]
plt.figure(figsize=(4.2, 3.2))
plt.scatter(raw.n_train, raw.infer_time_s, s=12, color="grey", alpha=.6, label="individual repeats")
plt.plot(d.n_train, d.infer_time_s_mean, marker="o", color=COLORS["knn"], label="mean")
plt.plot(d.n_train, d.infer_time_s_median, marker="s", ls="--", color="black", label="median")
plt.xscale("log"); plt.yscale("log"); plt.xlabel("Training set size n"); plt.ylabel("KNN inference time (s)")
plt.grid(alpha=.3); plt.legend(fontsize=7)
save_fig("fig_knn_infer_mean_vs_median")

# ---- performance-cost trade-off at full size ----
tradeoffs = [("train_time_s", "Training time (s)", "fig_tradeoff_time", True),
             ("train_energy_j", f"{E_NAME} training energy (J)", "fig_tradeoff_energy", True),
             ("infer_time_s", "Inference time (s)", "fig_tradeoff_infer_time", True),
             ("infer_energy_j", f"{E_NAME} inference energy (J)", "fig_tradeoff_infer_energy", True),
             ("train_peak_ram_mb", "Peak RSS during fit (MiB)", "fig_tradeoff_train_peak_ram", False)]
for xcol, xl, fname, logx in tradeoffs:
    plt.figure(figsize=(4.2, 3.2))
    for r in full.itertuples():
        plt.errorbar(getattr(r, f"{xcol}_mean"), r.f1_mean, xerr=getattr(r, f"{xcol}_std"), yerr=r.f1_std,
                     fmt="o", capsize=2, color=COLORS[r.model])
        plt.annotate(LABELS[r.model], (getattr(r, f"{xcol}_mean"), r.f1_mean),
                     textcoords="offset points", xytext=(5, 4), fontsize=8)
    if logx:
        plt.xscale("log")
    plt.xlabel(xl); plt.ylabel("F1-score"); plt.grid(alpha=.3)
    save_fig(fname)

# Combined training + inference cost vs F1 (one panel per cost dimension)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, (tcol, icol, xl) in zip(axes, [("train_time_s", "infer_time_s", "Time (s)"),
                                       ("train_energy_j", "infer_energy_j", f"{E_NAME} energy (J)"),
                                       ("train_peak_ram_mb", "infer_peak_ram_mb", "Peak RSS (MiB)")]):
    for r in full.itertuples():
        ax.scatter(getattr(r, f"{tcol}_mean"), r.f1_mean, marker="o", color=COLORS[r.model])
        ax.scatter(getattr(r, f"{icol}_mean"), r.f1_mean, marker="^", facecolors="none",
                   edgecolors=COLORS[r.model])
        ax.annotate(LABELS[r.model], (getattr(r, f"{tcol}_mean"), r.f1_mean),
                    textcoords="offset points", xytext=(4, 3), fontsize=7)
    if "RSS" not in xl:
        ax.set_xscale("log")
    ax.set_xlabel(xl); ax.grid(alpha=.3)
axes[0].set_ylabel("F1-score")
axes[0].scatter([], [], marker="o", color="grey", label="training")
axes[0].scatter([], [], marker="^", facecolors="none", edgecolors="grey", label="inference")
axes[0].legend(fontsize=7)
save_fig("fig_tradeoff_overview")

print("\nTables written to", TAB_DIR, "\nFigures written to", FIG_DIR)
