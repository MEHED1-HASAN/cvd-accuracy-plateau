"""Figures of the paper and supplement, built from the files in results/.

Usage: python code/figures.py [pipeline|replication|capacity|conflict|calibration|noise ...]
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "font.family": "Arial",
                     "pdf.fonttype": 42})
COL_W = 3.5      # IEEE column width (in)
TXT_W = 7.16     # IEEE text width (in)


def save(fig, name):
    name = os.path.join(FIG, name)
    fig.savefig(name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- Fig. S1 --
def fig_pipeline():
    ALL, TR, TE = "#E8E8E8", "#DCE8F5", "#E1F0DA"
    row1 = [("1", "Public CVD dataset\n70,000 records,\n11 attributes", ALL),
            ("2", "Domain-rule\nexclusion\n(68,616 records)", ALL),
            ("3", "Stratified 80/20\nsplit (primary seed\n42; 9 replicates)", ALL),
            ("4", "Percentile filter\nand scaler fitted\non training data", TR),
            ("5", "Bayesian tuning of\n8 classifiers (TPE,\ninner 5-fold CV)", TR)]
    row2 = [("6", "Training-only CV:\ncapacity, learning\ncurve, loss selection", TR),
            ("7", "Primary held-out\nevaluation\n(13,326 records)", TE),
            ("8", "Paired tests:\nMcNemar, DeLong,\nTOST; Holm / BH", TE),
            ("9", "Replication over\n10 stratified splits", ALL),
            ("10", "Label-conflict audit:\nnulls, tiers, label-\nnoise injection", ALL)]
    fig, ax = plt.subplots(figsize=(TXT_W, 1.75))
    w, h, gap = 0.18, 0.38, 0.022
    xs = [i * (w + gap) for i in range(5)]
    for r, (row, y) in enumerate(((row1, 0.58), (row2, 0.06))):
        for i, (num, txt, c) in enumerate(row):
            x = xs[i]
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                        fc=c, ec="#4D4D4D", lw=0.8))
            ax.text(x + w / 2, y + h / 2 - 0.045, txt, ha="center", va="center", fontsize=7.6,
                    linespacing=1.15)
            ax.text(x + 0.008, y + h - 0.02, num, ha="left", va="top", fontsize=6.6,
                    fontweight="bold", color="#1F3A5F")
            if i < 4:
                ax.annotate("", xy=(xs[i + 1], y + h / 2), xytext=(x + w, y + h / 2),
                            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333",
                                            mutation_scale=8))
    # connector 5 -> 6 (bottom of 5, around to top of 6)
    xm = xs[4] + w / 2
    ax.plot([xm, xm, xs[0] + w / 2, xs[0] + w / 2],
            [0.58, 0.52, 0.52, 0.47], color="#333333", lw=0.9)
    ax.annotate("", xy=(xs[0] + w / 2, 0.44), xytext=(xs[0] + w / 2, 0.47),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", mutation_scale=8))
    # legend
    for k, (c, lab) in enumerate(((ALL, "whole dataset / all splits"),
                                  (TR, "training partition only"),
                                  (TE, "held-out test partition"))):
        x0 = 0.05 + k * 0.32
        ax.add_patch(FancyBboxPatch((x0, -0.075), 0.022, 0.05, boxstyle="square,pad=0",
                                    fc=c, ec="#4D4D4D", lw=0.6))
        ax.text(x0 + 0.03, -0.05, lab, va="center", fontsize=7)
    ax.set_xlim(-0.005, xs[4] + w + 0.005)
    ax.set_ylim(-0.1, 0.98)
    ax.axis("off")
    save(fig, "figS1_pipeline.pdf")


# ---------------------------------------------------------------- Fig. 1 --
SHORT = {"LogReg": "LR", "KNN": "KNN", "RandomForest": "RF", "ExtraTrees": "ET",
         "HistGB": "HistGB", "XGBoost": "XGBoost", "LightGBM": "LightGBM",
         "CatBoost": "CatBoost", "Voting(3 GBMs)": "Soft voting", "Stacking(3 GBMs+LR)": "Stacking",
         "MLP": "MLP", "LR + pairwise interactions": "LR+int.",
         "Spline GAM (additive LR)": "Spline GAM",
         "LogReg (default)": "LR (def.)", "KNN (default, k=5)": "KNN (def.)",
         "RandomForest (default)": "RF (def.)", "HistGB (default)": "HistGB (def.)",
         "XGBoost (default)": "XGBoost (def.)", "LightGBM (default)": "LightGBM (def.)",
         "CatBoost (default)": "CatBoost (def.)"}


def fig_replication():
    rep = pd.read_csv(f"{RES}/repeat_splits.csv")
    vs = pd.read_csv(f"{RES}/vs_catboost_primary.csv")
    order = rep.groupby("model")["acc"].mean().sort_values().index.tolist()
    order = [m for m in order if m != "KNN (default, k=5)"] + (
        ["KNN (default, k=5)"] if "KNN (default, k=5)" in order else [])
    order = rep.groupby("model")["acc"].mean().sort_values().index.tolist()
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 2.6), sharey=True,
                           gridspec_kw={"width_ratios": [1.15, 1]})
    yy = np.arange(len(order))
    for i, m in enumerate(order):
        a = 100 * rep.loc[rep.model == m, "acc"].to_numpy()
        tuned = "(def" not in m
        col = "#1F77B4" if tuned else "#9A9A9A"
        ax[0].plot(a, np.full_like(a, i) + np.random.default_rng(i).uniform(-.18, .18, len(a)),
                   "o", ms=1.8, color=col, alpha=0.55)
        ax[0].errorbar(a.mean(), i, xerr=a.std(ddof=1), fmt="D", ms=3, color="k" if tuned else "#666666",
                       capsize=1.5, lw=0.8)
    ax[0].set_yticks(yy)
    ax[0].set_yticklabels([SHORT.get(m, m) for m in order], fontsize=6.3)
    ax[0].set_xlabel("Accuracy (%)")
    ax[0].set_title("(a) Ten splits")
    ax[0].grid(alpha=0.3, axis="x")
    for i, m in enumerate(order):
        if m == "CatBoost":
            ax[1].plot(0, i, "D", ms=3, color="k")
            continue
        r = vs[vs.model == m]
        if r.empty:
            continue
        r = r.iloc[0]
        eq = r["p_tost"] < 0.05
        ax[1].errorbar(r["delta_pp"], i, xerr=[[r["delta_pp"] - r["ci90_lo_pp"]],
                                               [r["ci90_hi_pp"] - r["delta_pp"]]],
                       fmt="o", ms=2.6, color="#2CA02C" if eq else "#D62728", capsize=1.5, lw=0.8)
    ax[1].axvspan(-0.5, 0.5, color="#2CA02C", alpha=0.08)
    ax[1].axvline(0, color="k", lw=0.6)
    for v in (-0.5, 0.5):
        ax[1].axvline(v, color="#2CA02C", lw=0.6, ls="--")
    ax[1].set_xlabel("$\\Delta$ vs CatBoost (pp)")
    ax[1].set_title("(b) Primary split")
    ax[1].grid(alpha=0.3, axis="x")
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig1_replication.pdf")


# ---------------------------------------------------------------- Fig. S2 --
def fig_capacity():
    cs = pd.read_csv(f"{RES}/cv_capacity.csv")
    ls = pd.read_csv(f"{RES}/cv_learning_curve.csv")
    es = cs[cs.setting == "early stopped"].sort_values("max_depth")
    dp = cs[cs.setting != "early stopped"].iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.65))
    kw = dict(capsize=1.5, lw=0.9, ms=2.6)
    ax[0].errorbar(es.max_depth, 100 * es.train_mean, 100 * es.train_sd, fmt="o-", label="training", **kw)
    ax[0].errorbar(es.max_depth, 100 * es.val_mean, 100 * es.val_sd, fmt="s-", label="CV validation", **kw)
    ax[0].set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax[0].set_xlabel("Maximum tree depth")
    ax[0].set_ylabel("Accuracy (%)")
    ax[0].set_title("(a) Model capacity")
    ax[0].text(0.97, 0.04, f"depth 16, unreg.: train {100 * dp.train_mean:.1f}%,\n"
               f"validation {100 * dp.val_mean:.1f}%", transform=ax[0].transAxes, ha="right",
               va="bottom", fontsize=6.2, bbox=dict(fc="white", ec="#999999", lw=0.5, pad=1.5))
    ax[1].errorbar(ls.n_train, 100 * ls.train_mean, 100 * ls.train_sd, fmt="o-", label="training", **kw)
    ax[1].errorbar(ls.n_train, 100 * ls.val_mean, 100 * ls.val_sd, fmt="s-", label="CV validation", **kw)
    ax[1].set_xscale("log")
    ticks = [2000, 5000, 10000, 20000, 40000]
    ax[1].set_xticks(ticks)
    ax[1].set_xticklabels(["2k", "5k", "10k", "20k", "40k"])
    ax[1].minorticks_off()
    ax[1].set_xlabel("Training records")
    ax[1].set_title("(b) Training-set size")
    lo = 100 * min(es.val_mean.min() - es.val_sd.max(), ls.val_mean.min() - ls.val_sd.max()) - 1.5
    hi = 100 * max(es.train_mean.max() + es.train_sd.max(), ls.train_mean.max() + ls.train_sd.max()) + 0.3
    for a in ax:
        a.set_ylim(lo, hi)
        a.grid(alpha=0.3)
    ax[1].legend(loc="lower right", fontsize=6.2, ncol=1, handlelength=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "figS2_capacity.pdf")


# ---------------------------------------------------------------- Fig. 2 --
def fig_conflict():
    nt = pd.read_csv(f"{RES}/conflict_nulls.csv")
    tl = pd.read_csv(f"{RES}/tiers_label_free.csv")
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.9), gridspec_kw={"width_ratios": [1, 1]})
    labs = ["Exact\n", "Near-\nident.", "10 of\n11", "9 of\n11"]
    x = np.arange(4)
    w = 0.27
    ax[0].bar(x - w, nt.obs_conflict_pct, w, label="observed", color="#1F77B4")
    ax[0].bar(x, nt.outcome_conflict_mean, w, yerr=nt.outcome_conflict_sd, label="outcome null",
              color="#FF7F0E", capsize=1)
    ax[0].bar(x + w, nt.attribute_conflict_mean, w, yerr=nt.attribute_conflict_sd,
              label="attribute null", color="#9A9A9A", capsize=1)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(labs, fontsize=6.5)
    ax[0].set_ylim(0, 118)
    ax[0].set_yticks([0, 20, 40, 60, 80])
    ax[0].set_ylabel("Records in conflict (%)", fontsize=7.5)
    ax[0].set_title("(a) Observed vs null", fontsize=8)
    ax[0].legend(fontsize=6.3, loc="upper left", handlelength=0.9, borderpad=0.3,
                 labelspacing=0.2, handletextpad=0.4)
    ax[0].grid(alpha=0.3, axis="y")
    t = np.arange(len(tl))
    ax[1].bar(t - 0.2, 100 * tl.cb_acc_with_neighbours, 0.4, color="#1F77B4", label="CatBoost")
    ax[1].bar(t + 0.2, 100 * tl.vote_acc_with_neighbours, 0.4, color="#BBBBBB",
              label="neighbor vote")
    for i, r in tl.iterrows():
        ax[1].text(i, 100 * max(r.cb_acc_with_neighbours, r.vote_acc_with_neighbours) + 1.0,
                   f"{r.pct_of_errors:.0f}%", ha="center", fontsize=7, color="#B22222")
    ax[1].set_xticks(t)
    ax[1].set_xticklabels(["T1", "T2", "T3", "T4"], fontsize=7.5)
    ax[1].set_ylim(50, 96)
    ax[1].set_ylabel("Test accuracy (%)", fontsize=7.5)
    ax[1].set_title("(b) Label-free tiers", fontsize=8)
    ax[1].legend(fontsize=6.3, loc="upper right", ncol=1, handlelength=0.9, borderpad=0.3,
                 columnspacing=0.8, handletextpad=0.4)
    ax[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig2_conflict.pdf")


# ---------------------------------------------------------------- Fig. S3 --
def fig_calibration():
    rel = pd.read_csv(f"{RES}/reliability_bins.csv")
    ops = pd.read_csv(f"{RES}/operating_points.csv")
    z = np.load(f"{RES}/test_predictions.npz", allow_pickle=True)
    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.7))
    for m, c, mk in (("CatBoost", "#1F77B4", "o"), ("LogReg", "#FF7F0E", "s")):
        r = rel[rel.model == m]
        ax[0].plot(r.mean_pred, r.obs_rate, mk + "-", ms=2.6, lw=0.9, color=c,
                   label=SHORT[m])
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.6)
    ax[0].set_xlabel("Predicted probability")
    ax[0].set_ylabel("Observed CVD rate")
    ax[0].set_title("(a) Reliability (deciles)")
    ax[0].legend(fontsize=6.5, loc="lower right", handlelength=0.8, borderpad=0.3, labelspacing=0.2, markerscale=0.7, handletextpad=0.4)
    names = list(z["names"])
    pv = z["probs"][:, names.index("CatBoost")]
    fpr, tpr, _ = roc_curve(z["y"], pv)
    ax[1].plot(100 * (1 - fpr), 100 * tpr, color="#1F77B4", lw=1)
    sel = ops[ops.operating_point.str.contains("default|sensitivity")]
    ax[1].plot(100 * sel.specificity, 100 * sel.recall, "o", ms=3, color="#D62728")
    for k, (_, r) in enumerate(sel.iterrows()):
        ax[1].annotate(f"{100 * r.specificity:.0f}/{100 * r.recall:.0f}",
                       (100 * r.specificity, 100 * r.recall),
                       xytext=(-17, -7) if k % 2 else (3, 1),
                       textcoords="offset points", fontsize=6.5)
    ax[1].set_xlabel("Specificity (%)")
    ax[1].set_ylabel("Sensitivity (%)")
    ax[1].set_title("(b) Operating points")
    ax[1].set_xlim(0, 100)
    ax[1].set_ylim(40, 100)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(w_pad=0.6)
    save(fig, "figS3_calibration.pdf")


# ---------------------------------------------------------------- Fig. 3 --
def fig_noise():
    s = pd.read_csv(f"{RES}/noise_injection_summary.csv")
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.9))
    sty = {"random": ("#1F77B4", "o", "random flips"), "boundary": ("#D62728", "s", "boundary flips")}
    for kind, (c, mk, lab) in sty.items():
        g = s[s.kind == kind].sort_values("rate")
        x = 100 * g.rate
        ax[0].errorbar(x, g.gap_k10_mean, g.gap_k10_std, fmt=mk + "-", color=c, ms=2.8, lw=1, capsize=1.5)
        ax[0].errorbar(x, g.gap_near_mean, g.gap_near_std, fmt=mk + "--", color=c, ms=2.8, lw=1,
                       capsize=1.5, mfc="white")
        ax[1].errorbar(x, 100 * g.cb_test_acc_clean_mean, 100 * g.cb_test_acc_clean_std, fmt=mk + "-",
                       color=c, ms=2.8, lw=1, capsize=1.5, label=lab)
    r = np.linspace(0, 0.2, 50)
    g0 = s[(s.kind == "random") & (s.rate == 0)]
    ax[0].plot(100 * r, g0.gap_k10_mean.iloc[0] * (1 - 2 * r) ** 2, ":", color="k", lw=0.9)
    ax[0].plot(100 * r, g0.gap_near_mean.iloc[0] * (1 - 2 * r) ** 2, ":", color="k", lw=0.9)
    ax[0].text(21.3, 1.62, "10-of-11", fontsize=6.8, va="center")
    ax[0].text(21.3, 0.62, "near-\nidentical", fontsize=6.8, va="center")
    ax[0].text(31, 3.95, r"dotted: $(1-2r)^2$", fontsize=6.8, color="#444444", ha="right")
    ax[0].set_xlim(-1, 32)
    ax[0].set_ylim(0, 4.4)
    ax[0].set_xlabel("Injected label noise (%)", fontsize=7.5)
    ax[0].set_ylabel("Null $-$ observed (pp)", fontsize=7.5)
    ax[0].set_title("(a) Audit signal", fontsize=8)
    ax[1].axhline(73.19, color="k", lw=0.6, ls="--")
    ax[1].set_ylim(71.5, 74.0)
    ax[1].set_xlim(-1, 21)
    ax[1].set_xlabel("Injected label noise (%)", fontsize=7.5)
    ax[1].set_ylabel("Clean-test accuracy (%)", fontsize=7.5)
    ax[1].set_title("(b) Tuned CatBoost", fontsize=8)
    ax[1].legend(fontsize=6.3, loc="lower left", handlelength=1.4, borderpad=0.3)
    for a in ax:
        a.grid(alpha=0.3)
        a.set_xticks([0, 5, 10, 20])
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig3_noise.pdf")


if __name__ == "__main__":
    import sys
    figs = {"pipeline": fig_pipeline, "replication": fig_replication, "capacity": fig_capacity,
            "conflict": fig_conflict, "calibration": fig_calibration, "noise": fig_noise}
    for k in (sys.argv[1:] or figs):
        figs[k]()
