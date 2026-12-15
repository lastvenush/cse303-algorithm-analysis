"""Aggregate raw_results.csv -> mean/std tables, empirical complexity exponents and figures."""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results")
ap.add_argument("--energy", choices=["cc", "est"], default=None,
                help="cc = CodeCarbon, est = CPU-time/TDP estimate (default: cc if available)")
args = ap.parse_args()

df = pd.read_csv(os.path.join(args.dir, "raw_results.csv"))
if args.energy is None:
    args.energy = "cc" if df["train_energy_cc_j"].notna().any() else "est"
df["train_energy_j"] = df[f"train_energy_{args.energy}_j"]
df["infer_energy_j"] = df[f"infer_energy_{args.energy}_j"]
print("Energy source:", args.energy)

metrics = ["train_time_s", "infer_time_s", "train_peak_ram_mb", "infer_peak_ram_mb",
           "train_ram_delta_mb", "train_energy_j", "infer_energy_j",
           "accuracy", "precision", "recall", "f1"]
g = df.groupby(["model", "fraction"])[metrics]
summ = g.mean().join(g.std(), lsuffix="_mean", rsuffix="_std").reset_index()
summ["n_train"] = df.groupby(["model", "fraction"])["n_train"].first().values
summ.to_csv(os.path.join(args.dir, "summary.csv"), index=False)

# ---- table at full data size (mean +- std) ----
full = summ[summ.fraction == summ.fraction.max()]
def pm(m, s, d=3): return f"{m:.{d}f} ± {s:.{d}f}"
rows = []
for _, r in full.iterrows():
    rows.append({"Model": r.model.upper(),
                 "Train time (s)": pm(r.train_time_s_mean, r.train_time_s_std, 2),
                 "Infer time (s)": pm(r.infer_time_s_mean, r.infer_time_s_std, 3),
                 "Train RAM delta (MB)": pm(r.train_ram_delta_mb_mean, r.train_ram_delta_mb_std, 1),
                 "Train energy (J)": pm(r.train_energy_j_mean, r.train_energy_j_std, 1),
                 "Infer energy (J)": pm(r.infer_energy_j_mean, r.infer_energy_j_std, 1),
                 "Accuracy": pm(r.accuracy_mean, r.accuracy_std),
                 "F1": pm(r.f1_mean, r.f1_std)})
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(args.dir, "table_full_size.csv"), index=False)
open(os.path.join(args.dir, "table_full_size.tex"), "w").write(tab.to_latex(index=False))
print(tab.to_string(index=False))

# ---- empirical complexity exponent: time ~ n^k  (slope of log-log fit) ----
exp_rows = []
for m, d in summ.groupby("model"):
    row = {"Model": m.upper()}
    for col, name in [("train_time_s_mean", "train time"), ("infer_time_s_mean", "infer time"),
                      ("train_energy_j_mean", "train energy")]:
        ok = d[col] > 0
        row[f"exponent k ({name})"] = np.polyfit(np.log(d.n_train[ok]), np.log(d[col][ok]), 1)[0] if ok.sum() > 1 else np.nan
    exp_rows.append(row)
exp = pd.DataFrame(exp_rows).round(2)
exp.to_csv(os.path.join(args.dir, "empirical_exponents.csv"), index=False)
print("\nEmpirical exponents (metric ~ n^k):\n", exp.to_string(index=False))

# ---- scaling figures ----
def scaling_plot(col, ylabel, fname, logy=True):
    plt.figure(figsize=(4.2, 3.2))
    for m, d in summ.groupby("model"):
        plt.errorbar(d.n_train, d[f"{col}_mean"], yerr=d[f"{col}_std"], marker="o", capsize=2, label=m.upper())
    plt.xscale("log")
    if logy: plt.yscale("log")
    plt.xlabel("Training set size n"); plt.ylabel(ylabel); plt.grid(alpha=.3); plt.legend(fontsize=7)
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(args.dir, f"{fname}.{ext}"), dpi=200)
    plt.close()

scaling_plot("train_time_s", "Training time (s)", "fig_train_time")
scaling_plot("infer_time_s", "Inference time (s)", "fig_infer_time")
scaling_plot("train_ram_delta_mb", "Peak RAM increase during fit (MB)", "fig_train_ram", logy=False)
scaling_plot("train_energy_j", "Training energy (J)", "fig_train_energy")
scaling_plot("infer_energy_j", "Inference energy (J)", "fig_infer_energy")
scaling_plot("f1", "F1-score", "fig_f1", logy=False)

# ---- trade-off: F1 vs energy / time at full size ----
for xcol, xl, fname in [("train_energy_j", "Training energy (J)", "fig_tradeoff_energy"),
                        ("train_time_s", "Training time (s)", "fig_tradeoff_time")]:
    plt.figure(figsize=(4.2, 3.2))
    for _, r in full.iterrows():
        plt.errorbar(r[f"{xcol}_mean"], r.f1_mean, xerr=r[f"{xcol}_std"], yerr=r.f1_std, fmt="o", capsize=2)
        plt.annotate(r.model.upper(), (r[f"{xcol}_mean"], r.f1_mean), textcoords="offset points", xytext=(5, 4), fontsize=8)
    plt.xscale("log"); plt.xlabel(xl); plt.ylabel("F1-score"); plt.grid(alpha=.3); plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(os.path.join(args.dir, f"{fname}.{ext}"), dpi=200)
    plt.close()
print("\nFigures and tables written to", args.dir)