"""Benchmark of ten classifiers on the Cardiovascular Disease dataset.

Stages (run in this order, or all at once with `all`):

  audit     class, sex, age, and cholesterol of the rows removed by cleaning
  ceiling   label-conflict analysis: exact, 10-of-11, 9-of-11, and
            tolerance-based near-identical matching, per-attribute breakdown,
            and permutation null models
  tune      Bayesian hyperparameter optimisation (Optuna TPE) of eight
            classifiers by inner 5-fold CV on the training split
  cv        5-fold CV on the training split (8 tuned models + 2 ensembles)
  test      held-out evaluation, accuracy by conflict tier, operating points,
            comparison with the small baseline search
  signif    McNemar tests and paired bootstrap for all 45 model pairs with
            Holm and Benjamini-Hochberg correction
  robust    confident-learning pruning, symmetric and generalised
            cross-entropy boosting
  capacity  depth sweep and learning curve scored on the test split
            (diagnostic only)

Usage:
  python code/benchmark.py <stage> [n_trials] [model ...]
  python code/benchmark.py all
  python code/benchmark.py tune 150 CatBoost    extend the study of one model

Tuning is stored in results/optuna_cardio.db, so an interrupted run resumes.
Environment variables:
  CARDIO_QUICK=1    small smoke test on an 8,000-row subsample
  CARDIO_OUT=<dir>  output directory (default: results/)

Protocol: one stratified 80/20 split (seed 42). Thresholds, scaler,
hyperparameters, early stopping, noise filters, and operating thresholds are
fitted on the training split only.
"""

import json
import os
import sys
import time
import warnings
from itertools import combinations

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
from scipy.special import expit

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             confusion_matrix, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier,
                              VotingClassifier, StackingClassifier)
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb
import lightgbm as lgb
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

SEED = 42
np.random.seed(SEED)
t0 = time.time()

QUICK = os.environ.get("CARDIO_QUICK") == "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("CARDIO_OUT", os.path.join(ROOT, "results"))
os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(ROOT, "data", "cardio_train.csv")
GRID_PARAMS = os.path.join(ROOT, "results", "baseline_search_params.json")   # small baseline search
BAYES_PARAMS = "bayes_best_params.json"

N_TRIALS_GBM, N_TRIALS_OTHER = (4, 3) if QUICK else (100, 50)
INNER_FOLDS = 2 if QUICK else 5
MAX_ROUNDS = 300 if QUICK else 5000
ES_ROUNDS = 30 if QUICK else 100
N_TREES_RF = 50 if QUICK else 500
N_BOOT = 300 if QUICK else 5000
N_PERM = 1 if QUICK else 5


def out(name):
    return os.path.join(OUT, name)


# ==========================================================================
# 1. LOAD + CLEAN + FEATURIZE  (shared by all stages)
# ==========================================================================
RAW = ["age", "gender", "height", "weight", "ap_hi", "ap_lo",
       "cholesterol", "gluc", "smoke", "alco", "active"]
FEATURES = ["age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active",
            "bmi", "pulse_pressure", "map", "bpd_ratio", "bmi_cat", "age_cat"]
PCT_COLS = ["ap_hi", "ap_lo", "height", "weight", "bmi"]


def domain_mask(d):
    bmi = d["weight"] / (d["height"] / 100) ** 2
    return ((d["ap_hi"] >= d["ap_lo"])                    # systolic >= diastolic
            & d["ap_hi"].between(60, 260) & d["ap_lo"].between(40, 220)
            & d["height"].between(100, 220) & d["weight"].between(30, 180)
            & bmi.between(12, 65))


def featurize(d):
    d = d.copy()
    d["age_years"] = d["age"] / 365.0
    d["bmi"] = d["weight"] / (d["height"] / 100) ** 2
    d["pulse_pressure"] = d["ap_hi"] - d["ap_lo"]
    d["map"] = (2 * d["ap_lo"] + d["ap_hi"]) / 3
    d["bpd_ratio"] = d["ap_lo"] / d["ap_hi"]
    d["bmi_cat"] = pd.cut(d["bmi"], bins=[0, 18.5, 25, 30, 100],
                          labels=[0, 1, 2, 3]).astype(int)
    d["age_cat"] = pd.cut(d["age_years"], bins=[20, 35, 50, 65, 100],
                          labels=[0, 1, 2, 3]).astype(int)
    return d


df_raw = pd.read_csv(DATA, sep=";")
if QUICK:
    df_raw = df_raw.sample(8000, random_state=SEED)
DOMAIN_KEEP = domain_mask(df_raw)
df = featurize(df_raw[DOMAIN_KEEP]).reset_index(drop=True)   # row_id = df index
X = df[FEATURES]
y = df["cardio"]


def split():
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)


# percentile cleaning -- thresholds fit on training data ONLY (no leakage)
def pct_fit(Xtr):
    return {c: np.percentile(Xtr[c], [0.5, 99.5]) for c in PCT_COLS}


def pct_mask(Xd, thr):
    m = np.ones(len(Xd), dtype=bool)
    for c, (lo, hi) in thr.items():
        m &= ((Xd[c] >= lo) & (Xd[c] <= hi)).to_numpy()
    return m


def prep(Xtr, ytr, Xev, yev):
    """Percentile thresholds and scaler fitted on Xtr only, applied to both."""
    thr = pct_fit(Xtr)
    mtr, mev = pct_mask(Xtr, thr), pct_mask(Xev, thr)
    sc = StandardScaler().fit(Xtr[mtr])
    return {"Xtr": sc.transform(Xtr[mtr]), "ytr": ytr[mtr].to_numpy(),
            "ids_tr": Xtr.index[mtr].to_numpy(),
            "Xev": sc.transform(Xev[mev]), "yev": yev[mev].to_numpy(),
            "ids_ev": Xev.index[mev].to_numpy()}


# ==========================================================================
# 2. MODELS
# ==========================================================================
BASE = ["LogReg", "KNN", "RandomForest", "ExtraTrees",
        "HistGB", "XGBoost", "LightGBM", "CatBoost"]
GBM = ["HistGB", "XGBoost", "LightGBM", "CatBoost"]
ITER_KEY = {"HistGB": "max_iter", "XGBoost": "n_estimators",
            "LightGBM": "n_estimators", "CatBoost": "iterations"}
VOTE, STACK = "Voting(3 GBMs)", "Stacking(3 GBMs+LR)"


def make_model(name, p):
    p = dict(p)
    if name == "LogReg":
        return LogisticRegression(max_iter=5000, random_state=SEED, **p)
    if name == "KNN":
        return KNeighborsClassifier(n_jobs=-1, **p)
    if name == "RandomForest":
        return RandomForestClassifier(n_jobs=-1, random_state=SEED, **p)
    if name == "ExtraTrees":
        return ExtraTreesClassifier(n_jobs=-1, random_state=SEED, **p)
    if name == "HistGB":
        return HistGradientBoostingClassifier(early_stopping=False,
                                              random_state=SEED, **p)
    if name == "XGBoost":
        return XGBClassifier(tree_method="hist", eval_metric="logloss",
                             random_state=SEED, n_jobs=-1, **p)
    if name == "LightGBM":
        return LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, **p)
    if name == "CatBoost":
        return CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=-1,
                                  allow_writing_files=False, **p)
    raise ValueError(name)


def make_all(bp):
    """The 8 tuned base models plus the two ensembles of the tuned GBMs."""
    mods = {n: make_model(n, bp[n]["params"]) for n in BASE}

    def gbms():
        return [(k, make_model(n, bp[n]["params"]))
                for k, n in (("xgb", "XGBoost"), ("lgb", "LightGBM"),
                             ("cb", "CatBoost"))]
    mods[VOTE] = VotingClassifier(gbms(), voting="soft")
    mods[STACK] = StackingClassifier(
        gbms(), final_estimator=LogisticRegression(max_iter=2000), cv=5, n_jobs=1)
    return mods


def fit_es(name, p, Xa, ya):
    """Fit a boosting model with early stopping (log-loss) on a 10% slice of
    its OWN training data; returns the model and the selected iteration count."""
    p = {k: v for k, v in p.items() if k != ITER_KEY[name]}
    if name == "HistGB":
        m = HistGradientBoostingClassifier(
            max_iter=MAX_ROUNDS, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=ES_ROUNDS // 2, scoring="loss",
            random_state=SEED, **p).fit(Xa, ya)
        return m, int(m.n_iter_)
    Xf, Xs, yf, ys = train_test_split(Xa, ya, test_size=0.10, stratify=ya,
                                      random_state=SEED)
    if name == "XGBoost":
        m = XGBClassifier(n_estimators=MAX_ROUNDS, early_stopping_rounds=ES_ROUNDS,
                          tree_method="hist", eval_metric="logloss",
                          random_state=SEED, n_jobs=-1, **p)
        m.fit(Xf, yf, eval_set=[(Xs, ys)], verbose=False)
        return m, int(m.best_iteration) + 1
    if name == "LightGBM":
        m = LGBMClassifier(n_estimators=MAX_ROUNDS, random_state=SEED,
                           n_jobs=-1, verbose=-1, **p)
        m.fit(Xf, yf, eval_set=[(Xs, ys)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=False)])
        return m, max(1, int(m.best_iteration_))
    if name == "CatBoost":
        m = CatBoostClassifier(iterations=MAX_ROUNDS, random_seed=SEED, verbose=0,
                               thread_count=-1, allow_writing_files=False, **p)
        m.fit(Xf, yf, eval_set=(Xs, ys), early_stopping_rounds=ES_ROUNDS,
              use_best_model=True)
        return m, int(m.get_best_iteration()) + 1
    raise ValueError(name)


def load_params():
    path = out(BAYES_PARAMS)
    if not os.path.exists(path):
        sys.exit(f"{path} not found -- run the `tune` stage first.")
    with open(path) as f:
        bp = json.load(f)
    missing = [n for n in BASE if n not in bp]
    if missing:
        sys.exit(f"models not tuned yet: {missing} -- run `tune` for them.")
    return bp


def ref_name(bp):
    """Reference model = best single model by inner-CV AUC on the training
    split, so the model reported in detail is chosen without the test set."""
    return max(BASE, key=lambda n: bp[n]["inner_cv_auc"])


def metrics(yt, pv, thr=0.5):
    pr = (pv >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
    return {"acc": (tp + tn) / len(yt),
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),              # sensitivity
            "specificity": tn / max(tn + fp, 1),
            "npv": tn / max(tn + fn, 1),
            "f1": f1_score(yt, pr),
            "auc": roc_auc_score(yt, pv)}


def mcnemar_p(ca, cb):
    """McNemar test on paired correctness vectors (exact binomial when the
    number of discordant pairs is < 25, else chi-square with continuity)."""
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    if b + c == 0:
        return 1.0
    if b + c < 25:
        return float(stats.binomtest(b, b + c, 0.5).pvalue)
    return float(stats.chi2.sf((abs(b - c) - 1) ** 2 / (b + c), 1))


def holm(p):
    p = np.asarray(p, float)
    m, adj, run = len(p), np.empty(len(p)), 0.0
    for i, idx in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (m - i) * p[idx]))
        adj[idx] = run
    return adj


def bh(p):
    p = np.asarray(p, float)
    m, adj, run = len(p), np.empty(len(p)), 1.0
    for k, idx in enumerate(np.argsort(p)[::-1]):
        run = min(run, p[idx] * m / (m - k))
        adj[idx] = run
    return adj


# ==========================================================================
# STAGE: audit  (does cleaning remove rows selectively?)
# ==========================================================================
def audit_rows(step, d, removed):
    age = d["age"] / 365.0
    groups = {"cardio": d["cardio"], "gender": d["gender"],
              "age_group": pd.cut(age, [0, 40, 50, 60, 200], right=False,
                                  labels=["<40", "40-49", "50-59", ">=60"]),
              "cholesterol": d["cholesterol"]}
    rows = []
    for var, s in groups.items():
        tab = pd.crosstab(s, pd.Series(np.asarray(removed), index=d.index)) \
                .reindex(columns=[False, True], fill_value=0)
        p = (stats.chi2_contingency(tab.values)[1]
             if tab[True].sum() > 0 and len(tab) > 1 else np.nan)
        for lvl in tab.index:
            nk, nr = int(tab.loc[lvl, False]), int(tab.loc[lvl, True])
            rows.append({"step": step, "variable": var, "level": str(lvl),
                         "n_retained": nk, "n_removed": nr,
                         "removal_rate_pct": 100 * nr / max(nk + nr, 1),
                         "share_of_retained_pct": 100 * nk / tab[False].sum(),
                         "share_of_removed_pct": 100 * nr / max(tab[True].sum(), 1),
                         "chi2_p": p})
    return rows


def stage_audit(args):
    print("\n[audit] rows removed by each cleaning step, by subgroup")
    h = df_raw.groupby("gender")["height"].mean()
    print("    gender code -> mean height (cm): "
          + ", ".join(f"{k}: {v:.1f}" for k, v in h.items())
          + "   (the taller code is men)")
    Xtr, Xte, _, _ = split()
    thr = pct_fit(Xtr)
    steps = [("domain rules (raw data)", df_raw, ~DOMAIN_KEEP.to_numpy()),
             ("percentile, training split", df.loc[Xtr.index], ~pct_mask(Xtr, thr)),
             ("percentile, test split", df.loc[Xte.index], ~pct_mask(Xte, thr))]
    rows = []
    for step, d, removed in steps:
        print(f"    {step:28s}: {len(d):,} rows, removed {removed.sum():,} "
              f"({100 * removed.mean():.2f}%) | CVD prevalence retained "
              f"{100 * d['cardio'][~removed].mean():.1f}% vs removed "
              f"{100 * d['cardio'][removed].mean():.1f}%")
        rows += audit_rows(step, d, removed)
    for c in PCT_COLS:
        lo, hi = thr[c]
        print(f"    percentile bounds {c:8s}: [{lo:.2f}, {hi:.2f}] -> removes "
              f"{int(((Xtr[c] < lo) | (Xtr[c] > hi)).sum())} training rows")
    res = pd.DataFrame(rows)
    res.to_csv(out("removal_audit.csv"), index=False)
    print(res.groupby(["step", "variable"])["chi2_p"].first()
             .to_string(float_format=lambda v: f"{v:.4f}"))
    print("    saved removal_audit.csv")


# ==========================================================================
# STAGE: ceiling  (label-conflict / redundancy analysis)
# ==========================================================================
# Tolerances for the stricter "near-identical" rule: two records match when
# they are equal on 10 attributes and the 11th differs by at most this much.
# The categorical attributes have no tolerance (a difference there is never
# "near-identical").
TOL = {"age": 365, "height": 2, "weight": 2, "ap_hi": 5, "ap_lo": 5}


def conflict_scan(d, k):
    """All records equal on some k-subset of the 11 raw attributes.
    Returns per-row conflict flag (group contains both labels), duplicate flag
    (group size > 1), the majority-label share of the largest conflicting
    group containing the row, the conflicting-group count summed over subsets,
    and the conflict-row count per dropped-attribute set."""
    yv = d["cardio"].to_numpy()
    n = len(d)
    conf_any, dup_any = np.zeros(n, bool), np.zeros(n, bool)
    share, best = np.full(n, np.nan), np.zeros(n, int)
    n_groups, per_subset = 0, {}
    for keys in combinations(RAW, k):
        gid = d.groupby(list(keys), sort=False).ngroup().to_numpy()
        size = np.bincount(gid)[gid]
        frac = np.bincount(gid, weights=yv)[gid] / size
        conf = (frac > 0) & (frac < 1)
        n_groups += len(np.unique(gid[conf]))
        upd = conf & (size > best)
        share[upd] = np.maximum(frac, 1 - frac)[upd]
        best[upd] = size[upd]
        conf_any |= conf
        dup_any |= size > 1
        per_subset["+".join(c for c in RAW if c not in keys) or "none"] = int(conf.sum())
    return {"conf": conf_any, "dup": dup_any, "share": share,
            "groups": n_groups, "per_subset": per_subset}


def tolerance_scan(d):
    """Near-identical conflicts: equal on 10 attributes, the 11th within TOL,
    opposite label. Majority share = label majority within that window."""
    yv = d["cardio"].to_numpy()
    n = len(d)
    conf_any, share, best = np.zeros(n, bool), np.full(n, np.nan), np.zeros(n, int)
    per_attr = {}
    for a, tol in TOL.items():
        keys = [c for c in RAW if c != a]
        gid = d.groupby(keys, sort=False).ngroup().to_numpy().astype(float)
        comb = gid * 1e5 + d[a].to_numpy(float)       # 1e5 > max(value) + tol
        lo, hi = comb - tol - 1e-6, comb + tol + 1e-6
        cnt = []
        for lab in (0, 1):
            s = np.sort(comb[yv == lab])
            cnt.append(np.searchsorted(s, hi, "right") - np.searchsorted(s, lo, "left"))
        n0, n1 = cnt
        conf = (n0 > 0) & (n1 > 0)
        size = n0 + n1
        upd = conf & (size > best)
        share[upd] = (np.maximum(n0, n1) / size)[upd]
        best[upd] = size[upd]
        conf_any |= conf
        per_attr[a] = int(conf.sum())
    return {"conf": conf_any, "share": share, "per_attr": per_attr}


def stage_ceiling(args):
    d = df[RAW + ["cardio"]]
    n = len(d)
    print(f"\n[ceiling] label-conflict analysis on {n:,} domain-cleaned rows")
    scans = {11: conflict_scan(d, 11), 10: conflict_scan(d, 10), 9: conflict_scan(d, 9)}
    tol = tolerance_scan(d)
    exact_dup_rows = int(d.duplicated(subset=RAW, keep=False).sum())

    rules = [("Exact (all 11)", scans[11]["groups"], scans[11]["conf"], scans[11]["share"]),
             ("Near-identical (10 equal, 11th within tolerance)", np.nan,
              tol["conf"], tol["share"]),
             ("At least 10 of 11", scans[10]["groups"], scans[10]["conf"], scans[10]["share"]),
             ("At least 9 of 11", scans[9]["groups"], scans[9]["conf"], scans[9]["share"])]
    res = pd.DataFrame([{"matching": r, "n_groups": g, "n_rows": int(c.sum()),
                         "pct_rows": 100 * c.mean(),
                         "mean_majority_share_pct": 100 * np.nanmean(s[c]) if c.any() else np.nan,
                         "ceiling_bound_pct": 100 * ((1 - c.mean()) + c.mean() * np.nanmean(s[c]))
                         if c.any() else 100.0}
                        for r, g, c, s in rules])
    print(f"    exact-duplicate rows (any label): {exact_dup_rows}")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    res.to_csv(out("noise_ceiling_results.csv"), index=False)

    # which attribute is "allowed to differ" in the 10-of-11 conflicts?
    per = pd.DataFrame({"dropped_attribute": list(scans[10]["per_subset"]),
                        "rows_in_10of11_conflict": list(scans[10]["per_subset"].values())})
    per["rows_in_tolerance_conflict"] = per["dropped_attribute"].map(tol["per_attr"])
    per["pct_of_dataset"] = 100 * per["rows_in_10of11_conflict"] / n
    per = per.sort_values("rows_in_10of11_conflict", ascending=False)
    print("\n    10-of-11 conflict rows by the attribute allowed to differ "
          "(a row can appear under several):")
    print(per.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    per.to_csv(out("noise_per_attribute.csv"), index=False)

    # redundancy diagnostics + permutation null models
    rng = np.random.default_rng(SEED)
    diag = [("rows", n), ("exact-duplicate rows", exact_dup_rows)]
    diag += [(f"distinct values: {c}", int(d[c].nunique())) for c in RAW]
    diag += [("ap_hi values ending in 0 (%)", 100 * (d["ap_hi"] % 10 == 0).mean()),
             ("ap_lo values ending in 0 (%)", 100 * (d["ap_lo"] % 10 == 0).mean()),
             ("integer weights (%)", 100 * (d["weight"] % 1 == 0).mean())]
    obs = {k: 100 * scans[k]["dup"].mean() for k in (10, 9)}
    diag += [(f"observed rows matching another row on >={k}/11 (%)", obs[k]) for k in (10, 9)]
    null_dup = {10: [], 9: []}
    null_conf, null_share = [], []
    for _ in range(N_PERM):
        dp = d.copy()
        for c in RAW:                     # keeps each marginal, breaks the joint
            dp[c] = rng.permutation(dp[c].to_numpy())
        for k in (10, 9):
            null_dup[k].append(100 * conflict_scan(dp, k)["dup"].mean())
        dl = d.copy()                     # keeps the features, breaks the label link
        dl["cardio"] = rng.permutation(dl["cardio"].to_numpy())
        s = conflict_scan(dl, 10)
        null_conf.append(100 * s["conf"].mean())
        null_share.append(100 * np.nanmean(s["share"][s["conf"]]))
    diag += [(f"column-permutation null: rows matching on >={k}/11 (%)",
              float(np.mean(null_dup[k]))) for k in (10, 9)]
    diag += [("observed >=10/11 conflict rows (%)", 100 * scans[10]["conf"].mean()),
             ("label-permutation null: >=10/11 conflict rows (%)", float(np.mean(null_conf))),
             ("observed >=10/11 mean majority share (%)",
              100 * np.nanmean(scans[10]["share"][scans[10]["conf"]])),
             ("label-permutation null: >=10/11 mean majority share (%)",
              float(np.mean(null_share)))]
    diag = pd.DataFrame(diag, columns=["metric", "value"])
    print("\n    redundancy diagnostics (null models averaged over "
          f"{N_PERM} permutation(s)):")
    print(diag.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    diag.to_csv(out("redundancy_diagnostics.csv"), index=False)

    flags = pd.DataFrame({"row_id": df.index,
                          "in11": scans[11]["conf"], "in10": scans[10]["conf"],
                          "in9": scans[9]["conf"], "intol": tol["conf"],
                          "share11": scans[11]["share"], "share10": scans[10]["share"],
                          "share9": scans[9]["share"], "sharetol": tol["share"]})
    flags.to_csv(out("ceiling_row_flags.csv"), index=False)
    print("    saved noise_ceiling_results.csv, noise_per_attribute.csv, "
          "redundancy_diagnostics.csv, ceiling_row_flags.csv")


TIERS = [  # (name, mask builder, majority-baseline column)
    ("outside every 9-of-11 conflict", lambda f: ~f.in9, None),
    ("in 9-of-11, not 10-of-11", lambda f: f.in9 & ~f.in10, "share9"),
    ("in 10-of-11, not exact", lambda f: f.in10 & ~f.in11, "share10"),
    ("in exact (11-of-11) conflict", lambda f: f.in11, "share11"),
    ("outside 10-of-11 conflicts", lambda f: ~f.in10, None),
    ("in 10-of-11 conflict (incl. exact)", lambda f: f.in10, "share10"),
    ("outside near-identical conflicts", lambda f: ~f.intol, None),
    ("in near-identical (tolerance) conflict", lambda f: f.intol, "sharetol"),
    ("overall", lambda f: f.in10 | ~f.in10, None),
]


def load_flags(ids):
    path = out("ceiling_row_flags.csv")
    if not os.path.exists(path):
        print("    (ceiling_row_flags.csv missing -- run `ceiling` for tier analysis)")
        return None
    return pd.read_csv(path).set_index("row_id").loc[ids]


def tier_table(f, yv, probs):
    """Accuracy of each model per conflict tier vs the tier's majority baseline;
    p = one-sided binomial test of 'model accuracy > majority baseline'."""
    rows = []
    for tier, mk, col in TIERS:
        mask = mk(f).to_numpy()
        nt = int(mask.sum())
        base = float(f[col][mask].mean()) if col and nt else np.nan
        for name, pv in probs.items():
            corr = ((pv[mask] >= 0.5).astype(int) == yv[mask])
            k = int(corr.sum())
            p = (stats.binomtest(k, nt, base, alternative="greater").pvalue
                 if nt >= 30 and 0 < base < 1 else np.nan)
            rows.append({"tier": tier, "n": nt, "pct_test": 100 * nt / len(yv),
                         "majority_baseline": base, "model": name,
                         "acc": k / nt if nt else np.nan, "p_acc_gt_baseline": p})
    return pd.DataFrame(rows)


# ==========================================================================
# STAGE: tune  (Bayesian optimisation of all eight classifiers)
# ==========================================================================
def suggest(name, t):
    if name == "LogReg":
        return {"C": t.suggest_float("C", 1e-4, 1e2, log=True)}
    if name == "KNN":
        return {"n_neighbors": t.suggest_int("n_neighbors", 5, 400, log=True),
                "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
                "p": t.suggest_int("p", 1, 2)}
    if name in ("RandomForest", "ExtraTrees"):
        return {"n_estimators": N_TREES_RF,
                "max_depth": t.suggest_int("max_depth", 4, 32),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 100, log=True),
                "max_features": t.suggest_float("max_features", 0.1, 1.0),
                "criterion": t.suggest_categorical("criterion", ["gini", "entropy"])}
    if name == "HistGB":
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 8, 256, log=True),
                "max_depth": t.suggest_int("max_depth", 3, 16),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 300, log=True),
                "l2_regularization": t.suggest_float("l2_regularization", 1e-4, 10, log=True),
                "max_features": t.suggest_float("max_features", 0.4, 1.0)}
    if name == "XGBoost":
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": t.suggest_int("max_depth", 2, 12),
                "min_child_weight": t.suggest_float("min_child_weight", 0.5, 100, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 100, log=True),
                "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "gamma": t.suggest_float("gamma", 0.0, 5.0)}
    if name == "LightGBM":
        depth = t.suggest_int("max_depth", 3, 14)
        leaves = t.suggest_int("num_leaves", 8, 512, log=True)
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": depth, "num_leaves": min(leaves, 2 ** depth),
                "min_child_samples": t.suggest_int("min_child_samples", 5, 500, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 100, log=True),
                "reg_alpha": t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "min_split_gain": t.suggest_float("min_split_gain", 0.0, 1.0)}
    if name == "CatBoost":
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "depth": t.suggest_int("depth", 3, 10),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 0.1, 30, log=True),
                "random_strength": t.suggest_float("random_strength", 0.05, 10, log=True),
                "bagging_temperature": t.suggest_float("bagging_temperature", 0.0, 3.0),
                "border_count": t.suggest_int("border_count", 32, 254)}
    raise ValueError(name)


def stage_tune(args):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    done_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    n_trials = next((int(a) for a in args if a.isdigit()), None)
    names = [a for a in args if a in BASE] or BASE

    Xtr, _, ytr, _ = split()
    skf = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED)
    folds = [prep(Xtr.iloc[a], ytr.iloc[a], Xtr.iloc[b], ytr.iloc[b])
             for a, b in skf.split(Xtr, ytr)]
    print(f"\n[tune] Optuna TPE, leakage-free inner {INNER_FOLDS}-fold CV on the "
          f"training split ({len(Xtr):,} rows); objective = mean ROC-AUC")

    def make_objective(name):
        def objective(trial):
            p = suggest(name, trial)
            trial.set_user_attr("params", p)
            aucs, accs, iters = [], [], []
            for k, f in enumerate(folds):
                if name in GBM:
                    m, it = fit_es(name, p, f["Xtr"], f["ytr"])
                    iters.append(it)
                else:
                    m = make_model(name, p).fit(f["Xtr"], f["ytr"])
                pv = m.predict_proba(f["Xev"])[:, 1]
                aucs.append(roc_auc_score(f["yev"], pv))
                accs.append(accuracy_score(f["yev"], (pv >= 0.5).astype(int)))
                trial.report(float(np.mean(aucs)), k)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("cv_acc", float(np.mean(accs)))
            if iters:
                trial.set_user_attr("n_iter", int(np.median(iters)))
            return float(np.mean(aucs))
        return objective

    storage = "sqlite:///" + os.path.abspath(out("optuna_cardio.db")).replace("\\", "/")
    best = {}
    if os.path.exists(out(BAYES_PARAMS)):
        with open(out(BAYES_PARAMS)) as f:
            best = json.load(f)
    for name in names:
        budget = n_trials or (N_TRIALS_GBM if name in GBM else N_TRIALS_OTHER)
        study = optuna.create_study(
            study_name=f"cardio_{name}", storage=storage, load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True,
                                               n_startup_trials=min(20, max(budget // 4, 1))),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1))
        done = sum(t.state in done_states for t in study.trials)
        ts = time.time()

        def progress(st, tr):
            if (tr.number + 1) % 10 == 0:
                print(f"      {name} trial {tr.number + 1}: best AUC "
                      f"{st.best_value:.4f} ({time.time() - ts:.0f}s)", flush=True)
        if done < budget:
            study.optimize(make_objective(name), n_trials=budget - done,
                           gc_after_trial=True, callbacks=[progress])
        bt = study.best_trial
        params = dict(bt.user_attrs["params"])
        if name in GBM:
            params[ITER_KEY[name]] = int(bt.user_attrs["n_iter"])
        n_complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        best[name] = {"params": params, "inner_cv_auc": bt.value,
                      "inner_cv_acc": bt.user_attrs["cv_acc"],
                      "n_trials": len(study.trials), "n_complete": n_complete,
                      "best_trial": bt.number}
        print(f"    {name:12s} trials={len(study.trials)} (complete {n_complete}) "
              f"inner-CV AUC={bt.value:.4f} acc={bt.user_attrs['cv_acc']:.4f} "
              f"params={params}", flush=True)
        with open(out(BAYES_PARAMS), "w") as f:          # save after every model
            json.dump(best, f, indent=2)

    # trial histories + convergence plot (all tuned models)
    rows = []
    for name in BASE:
        try:
            st = optuna.load_study(study_name=f"cardio_{name}", storage=storage)
        except KeyError:
            continue
        for t in st.trials:
            rows.append({"model": name, "trial": t.number, "state": t.state.name,
                         "auc": t.value, "acc": t.user_attrs.get("cv_acc"),
                         "params": json.dumps(t.user_attrs.get("params"))})
    tr = pd.DataFrame(rows)
    tr.to_csv(out("tuning_trials.csv"), index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, g in tr[tr.state == "COMPLETE"].groupby("model", sort=False):
        g = g.sort_values("trial")
        ax.plot(g["trial"] + 1, g["auc"].cummax(), lw=1.6, label=name)
    ax.set_xlabel("Trial"); ax.set_ylabel("Best inner-CV ROC-AUC so far")
    ax.set_title("Bayesian hyperparameter optimisation convergence")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out("tuning_convergence.png"), dpi=200)
    print(f"    saved {BAYES_PARAMS}, tuning_trials.csv, tuning_convergence.png")


# ==========================================================================
# STAGE: cv  (5-fold CV on the training split, tuned models + ensembles)
# ==========================================================================
def stage_cv(args):
    bp = load_params()
    Xtr, _, ytr, _ = split()
    # different shuffle seed from the inner tuning folds
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    print(f"\n[cv] 5-fold CV on the training split ({len(Xtr):,} rows)")
    rows = []
    for k, (a, b) in enumerate(skf.split(Xtr, ytr), 1):
        f = prep(Xtr.iloc[a], ytr.iloc[a], Xtr.iloc[b], ytr.iloc[b])
        for name, m in make_all(bp).items():
            ts = time.time()
            m.fit(f["Xtr"], f["ytr"])
            pv = m.predict_proba(f["Xev"])[:, 1]
            rows.append({"fold": k, "model": name, "fit_s": time.time() - ts,
                         **metrics(f["yev"], pv)})
        print(f"    fold {k}/5 done ({time.time() - t0:.0f}s)", flush=True)
    folds = pd.DataFrame(rows)
    folds.to_csv(out("cv_fold_scores.csv"), index=False)
    summ = folds.groupby("model", sort=False).agg(
        acc_mean=("acc", "mean"), acc_sd=("acc", "std"),
        auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
        f1_mean=("f1", "mean"), precision_mean=("precision", "mean"),
        recall_mean=("recall", "mean"), specificity_mean=("specificity", "mean"),
        fit_s_mean=("fit_s", "mean")).reset_index().sort_values("acc_mean", ascending=False)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    summ.to_csv(out("cv_results.csv"), index=False)
    print("    saved cv_results.csv, cv_fold_scores.csv (SD = sample SD over folds)")


# ==========================================================================
# STAGE: test  (held-out evaluation, tiers, bounds, operating points)
# ==========================================================================
def oof_probs(name, params, Xa, ya, n_splits=5):
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(ya))
    for a, b in skf.split(Xa, ya):
        oof[b] = make_model(name, params).fit(Xa[a], ya[a]).predict_proba(Xa[b])[:, 1]
    return oof


def stage_test(args):
    bp = load_params()
    ref = ref_name(bp)
    Xtr, Xte, ytr, yte = split()
    D = prep(Xtr, ytr, Xte, yte)
    print(f"\n[test] train {len(D['ytr']):,} / test {len(D['yev']):,} rows after "
          f"train-fitted percentile cleaning; reference model = {ref} "
          f"(best inner-CV AUC)")

    probs, fitted, rows = {}, {}, []
    for name, m in make_all(bp).items():
        ts = time.time()
        m.fit(D["Xtr"], D["ytr"])
        ft = time.time() - ts
        probs[name], fitted[name] = m.predict_proba(D["Xev"])[:, 1], m
        rows.append({"model": name, "fit_seconds": ft, **metrics(D["yev"], probs[name])})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    res.to_csv(out("test_metrics.csv"), index=False)
    names = list(probs)
    np.savez(out("test_predictions.npz"), ids=D["ids_ev"], y=D["yev"],
             names=np.array(names), probs=np.column_stack([probs[n] for n in names]))

    # --- small baseline search vs Bayesian optimisation -------
    if os.path.exists(GRID_PARAMS):
        with open(GRID_PARAMS) as f:
            grid = json.load(f)
        gain = []
        for n in ("XGBoost", "LightGBM", "CatBoost"):
            pv = make_model(n, grid[n]["params"]).fit(D["Xtr"], D["ytr"]).predict_proba(D["Xev"])[:, 1]
            g, b = metrics(D["yev"], pv), metrics(D["yev"], probs[n])
            p = mcnemar_p((pv >= 0.5).astype(int) == D["yev"],
                          (probs[n] >= 0.5).astype(int) == D["yev"])
            gain.append({"model": n, "grid_acc": g["acc"], "bayes_acc": b["acc"],
                         "delta_acc_pp": 100 * (b["acc"] - g["acc"]),
                         "grid_auc": g["auc"], "bayes_auc": b["auc"],
                         "delta_auc": b["auc"] - g["auc"], "mcnemar_p": p})
        gain = pd.DataFrame(gain)
        print("\n    small grid search vs Bayesian optimisation (held-out test):")
        print(gain.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        gain.to_csv(out("tuning_gain.csv"), index=False)

    # --- accuracy by conflict tier + ceiling bounds ------------------------
    f = load_flags(D["ids_ev"])
    if f is not None:
        tiers = tier_table(f, D["yev"], probs)
        tiers.to_csv(out("ceiling_validation_results.csv"), index=False)
        print(f"\n    accuracy by conflict tier ({ref}; p = binomial test of acc > baseline):")
        print(tiers[tiers.model == ref].drop(columns="model")
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        bounds = []
        pr = (probs[ref] >= 0.5).astype(int) == D["yev"]
        for rule, col, scol in (("10-of-11", "in10", "share10"),
                                ("near-identical (tolerance)", "intol", "sharetol")):
            inn = f[col].to_numpy()
            C, mshare = inn.mean(), float(f[scol][inn].mean())
            a_in, a_out = pr[inn].mean(), pr[~inn].mean()
            bounds.append({"rule": rule, "conflict_share_test": C,
                           "majority_baseline": mshare, "acc_in_conflict": a_in,
                           "acc_outside_conflict": a_out,
                           "observed_acc_decomposed": (1 - C) * a_out + C * a_in,
                           "model_derived_ceiling": (1 - C) * a_out + C * mshare,
                           "absolute_bound_perfect_outside": (1 - C) + C * mshare})
        bounds = pd.DataFrame(bounds)
        print("\n    ceiling bounds on the test set:")
        print(bounds.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        bounds.to_csv(out("ceiling_bounds.csv"), index=False)

    # --- screening operating points --------------------------------
    # thresholds chosen on out-of-fold predictions of the TRAINING split only
    oof = oof_probs(ref, bp[ref]["params"], D["Xtr"], D["ytr"])
    np.savez(out("train_oof.npz"), ids=D["ids_tr"], y=D["ytr"], oof=oof)
    fpr, tpr, thr = roc_curve(D["ytr"], oof)
    ops = [("default 0.5", 0.5), ("Youden (OOF)", float(thr[np.argmax(tpr - fpr)]))]
    ops += [(f"sensitivity >= {s:.2f} (OOF)",
             float(np.quantile(oof[D["ytr"] == 1], 1 - s))) for s in (0.80, 0.85, 0.90, 0.95)]
    op = pd.DataFrame([{"operating_point": nm, "threshold": t,
                        **metrics(D["yev"], probs[ref], t)} for nm, t in ops])
    print(f"\n    screening operating points of {ref} on the test set:")
    print(op.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    op.to_csv(out("operating_points.csv"), index=False)

    # --- figures -----------------------------------------------------------
    cv_path = out("cv_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    if os.path.exists(cv_path):
        cv = pd.read_csv(cv_path).sort_values("acc_mean")
        axes[0].barh(cv["model"], 100 * cv["acc_mean"], xerr=100 * cv["acc_sd"],
                     color="#4C72B0", capsize=3)
        axes[0].set_xlim(70, 75)
        axes[0].set_xlabel("5-fold CV accuracy (%)")
        axes[0].set_title("Cross-validation accuracy (mean ± SD)")
    for n in names:
        fp_, tp_, _ = roc_curve(D["yev"], probs[n])
        axes[1].plot(fp_, tp_, lw=2.2 if n == ref else 0.8,
                     alpha=1 if n == ref else 0.6,
                     label=f"{n} ({roc_auc_score(D['yev'], probs[n]):.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1].set_xlabel("False positive rate"); axes[1].set_ylabel("True positive rate")
    axes[1].set_title("Held-out ROC curves (AUC)")
    axes[1].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout(); fig.savefig(out("model_performance_comparison.png"), dpi=200)

    m = fitted[ref]
    if hasattr(m, "feature_importances_"):
        imp = 100 * np.asarray(m.feature_importances_, float)
        fi = pd.DataFrame({"feature": FEATURES, "importance_pct": imp / imp.sum() * 100})
        fi = fi.sort_values("importance_pct")
        fi.to_csv(out("feature_importance.csv"), index=False)
        fig, ax = plt.subplots(figsize=(6, 5.5))
        ax.barh(fi["feature"], fi["importance_pct"], color="#4C72B0")
        ax.set_xlabel("Share of total importance (%)")
        ax.set_title(f"Feature importance - tuned {ref}")
        fig.tight_layout(); fig.savefig(out("feature_importance.png"), dpi=200)
    print("    saved test_metrics.csv, test_predictions.npz, operating_points.csv, "
          "ceiling_validation_results.csv, ceiling_bounds.csv, tuning_gain.csv, "
          "model_performance_comparison.png, feature_importance.png")


# ==========================================================================
# STAGE: signif  (all pairs, with multiple-comparison correction)
# ==========================================================================
def stage_signif(args):
    path = out("test_predictions.npz")
    if not os.path.exists(path):
        sys.exit("run `test` first")
    z = np.load(path, allow_pickle=True)
    yv, names, P = z["y"], list(z["names"]), z["probs"]
    C = (P >= 0.5).astype(int) == yv[:, None]
    n, M = C.shape
    rng = np.random.default_rng(SEED)
    boot = np.empty((N_BOOT, M))
    for s in range(0, N_BOOT, 200):
        k = min(200, N_BOOT - s)
        boot[s:s + k] = C[rng.integers(0, n, (k, n))].mean(axis=1)
    rows = []
    for i, j in combinations(range(M), 2):
        dlt = boot[:, i] - boot[:, j]
        rows.append({"model_a": names[i], "model_b": names[j],
                     "acc_a": C[:, i].mean(), "acc_b": C[:, j].mean(),
                     "delta_pp": 100 * (C[:, i].mean() - C[:, j].mean()),
                     "ci_lo_pp": 100 * np.percentile(dlt, 2.5),
                     "ci_hi_pp": 100 * np.percentile(dlt, 97.5),
                     "p_bootstrap": min(1.0, 2 * min((dlt <= 0).mean(), (dlt >= 0).mean())),
                     "p_mcnemar": mcnemar_p(C[:, i], C[:, j])})
    res = pd.DataFrame(rows)
    res["p_mcnemar_holm"] = holm(res["p_mcnemar"])
    res["p_mcnemar_bh"] = bh(res["p_mcnemar"])
    res["p_bootstrap_holm"] = holm(res["p_bootstrap"])
    res.to_csv(out("significance_pairs.csv"), index=False)
    print(f"\n[signif] {len(res)} pairs, n = {n:,} test rows, {N_BOOT} bootstrap resamples")
    print(f"    McNemar p < 0.05: uncorrected {(res.p_mcnemar < 0.05).sum()}, "
          f"Holm {(res.p_mcnemar_holm < 0.05).sum()}, BH {(res.p_mcnemar_bh < 0.05).sum()}")
    print(res.sort_values("p_mcnemar").to_string(
        index=False, float_format=lambda v: f"{v:.4g}"))
    print("    saved significance_pairs.csv")


# ==========================================================================
# STAGE: robust  (noise-robust learning)
# ==========================================================================
def sce_obj(alpha, beta, A=-4.0):
    """Symmetric cross-entropy (Wang et al., ICCV 2019) for binary boosting:
    alpha*CE + beta*RCE, where RCE = -A*|y - p| with log(0) clipped to A."""
    def obj(z, dtr):
        yv = dtr.get_label()
        p = expit(z)
        w = p * (1 - p)
        g = alpha * (p - yv) - beta * A * (1 - 2 * yv) * w
        h = alpha * w - beta * A * (1 - 2 * yv) * w * (1 - 2 * p)
        return g, np.maximum(h, 1e-6)
    return obj


def gce_obj(q):
    """Generalised cross-entropy (Zhang & Sabuncu, NeurIPS 2018):
    L = (1 - p_y^q) / q, interpolating between CE (q->0) and MAE (q=1)."""
    def obj(z, dtr):
        s = 2 * dtr.get_label() - 1
        py = expit(s * z)
        g = -s * py ** q * (1 - py)
        h = py ** q * (1 - py) * (py - q * (1 - py))
        return g, np.maximum(h, 1e-6)
    return obj


def xgb_native(p):
    keys = ["learning_rate", "max_depth", "min_child_weight", "subsample",
            "colsample_bytree", "reg_lambda", "reg_alpha", "gamma"]
    q = {k: p[k] for k in keys if k in p}
    # max_delta_step bounds leaf updates where a robust loss has tiny curvature
    q.update(tree_method="hist", seed=SEED, max_delta_step=1.0,
             disable_default_eval_metric=1, eval_metric="auc")
    return q


def dmat(Xm, ym=None):
    return xgb.DMatrix(Xm, label=ym, base_margin=np.zeros(len(Xm)))


def native_select(obj, params, Xa, ya):
    """Early stopping on a 12% validation slice of the training split."""
    Xf, Xs, yf, ys = train_test_split(Xa, ya, test_size=0.12, stratify=ya,
                                      random_state=SEED)
    bst = xgb.train(params, dmat(Xf, yf), MAX_ROUNDS, evals=[(dmat(Xs, ys), "val")],
                    obj=obj, early_stopping_rounds=ES_ROUNDS, verbose_eval=False)
    rounds = bst.best_iteration + 1
    auc = roc_auc_score(ys, bst.predict(dmat(Xs), output_margin=True,
                                        iteration_range=(0, rounds)))
    return auc, rounds


def native_refit(obj, params, rounds, Xa, ya, Xe):
    bst = xgb.train(params, dmat(Xa, ya), rounds, obj=obj)
    return expit(bst.predict(dmat(Xe), output_margin=True))


def stage_robust(args):
    bp = load_params()
    ref = ref_name(bp)
    Xtr, Xte, ytr, yte = split()
    D = prep(Xtr, ytr, Xte, yte)
    Xa, ya, Xe, ye = D["Xtr"], D["ytr"], D["Xev"], D["yev"]
    print(f"\n[robust] noise-robust learning vs the tuned {ref} baseline")
    probs, info = {}, {}

    base_name = f"{ref} (tuned baseline)"
    probs[base_name] = make_model(ref, bp[ref]["params"]).fit(Xa, ya).predict_proba(Xe)[:, 1]

    # (1) confident learning (Northcutt et al., JAIR 2021): per-class
    #     thresholds on out-of-fold probabilities of the training split
    oof_path = out("train_oof.npz")
    z = np.load(oof_path) if os.path.exists(oof_path) else None
    if z is not None and np.array_equal(z["ids"], D["ids_tr"]):
        oof = z["oof"]
    else:
        oof = oof_probs(ref, bp[ref]["params"], Xa, ya)
    Pm = np.column_stack([1 - oof, oof])
    t = np.array([Pm[ya == j, j].mean() for j in (0, 1)])
    above = Pm >= t
    assigned = np.where(above, Pm, -1).argmax(1)
    issue = above.any(1) & (assigned != ya)
    print(f"    confident learning: per-class thresholds {t.round(4)}, flagged "
          f"{issue.sum():,} of {len(ya):,} training rows ({100 * issue.mean():.2f}%) "
          f"[label 0 -> 1: {int((issue & (ya == 0)).sum())}, "
          f"label 1 -> 0: {int((issue & (ya == 1)).sum())}]")
    cl_name = f"{ref} + confident-learning pruning"
    probs[cl_name] = make_model(ref, bp[ref]["params"]).fit(
        Xa[~issue], ya[~issue]).predict_proba(Xe)[:, 1]
    info[cl_name] = {"config": f"pruned {issue.sum()} rows",
                     "est_noise_rate_pct": 100 * issue.mean()}

    # (2) robust losses in XGBoost (tuned XGBoost structure, same protocol)
    params = xgb_native(bp["XGBoost"]["params"])
    cands = [("XGB cross-entropy (same protocol)", "CE", sce_obj(1.0, 0.0))]
    cands += [("XGB symmetric CE", f"alpha={a}, beta={b}", sce_obj(a, b))
              for a, b in ((1.0, 0.5), (1.0, 1.0), (0.5, 1.0), (0.1, 1.0))]
    cands += [("XGB generalised CE", f"q={q}", gce_obj(q)) for q in (0.3, 0.5, 0.7)]
    sel = []
    for fam, cfg, obj in cands:
        auc, rounds = native_select(obj, params, Xa, ya)
        sel.append({"family": fam, "config": cfg, "val_auc": auc, "rounds": rounds, "obj": obj})
        print(f"    {fam:34s} {cfg:22s} val AUC={auc:.4f} rounds={rounds}", flush=True)
    sel = pd.DataFrame(sel)
    sel.drop(columns="obj").to_csv(out("robust_loss_selection.csv"), index=False)
    for fam, g in sel.groupby("family", sort=False):
        r = g.loc[g["val_auc"].idxmax()]
        name = f"{fam} [{r['config']}]"
        probs[name] = native_refit(r["obj"], params, int(r["rounds"]), Xa, ya, Xe)
        info[name] = {"config": r["config"], "val_auc": r["val_auc"]}

    cb = (probs[base_name] >= 0.5).astype(int) == ye
    rows = []
    for name, pv in probs.items():
        ca = (pv >= 0.5).astype(int) == ye
        rows.append({"method": name, **info.get(name, {}), **metrics(ye, pv),
                     "delta_acc_vs_baseline_pp": 100 * (ca.mean() - cb.mean()),
                     "mcnemar_p_vs_baseline": mcnemar_p(ca, cb) if name != base_name else np.nan})
    res = pd.DataFrame(rows)
    print(res.drop(columns=[c for c in ("config", "val_auc") if c in res])
             .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    res.to_csv(out("robust_results.csv"), index=False)
    f = load_flags(D["ids_ev"])
    if f is not None:
        tiers = tier_table(f, ye, probs)
        tiers.to_csv(out("robust_tiers.csv"), index=False)
        keep = ["outside 10-of-11 conflicts", "in 10-of-11 conflict (incl. exact)",
                "in near-identical (tolerance) conflict", "overall"]
        print(tiers[tiers.tier.isin(keep)].pivot(index="model", columns="tier", values="acc")
              [keep].to_string(float_format=lambda v: f"{v:.4f}"))
    print("    saved robust_results.csv, robust_loss_selection.csv, robust_tiers.csv")


# ==========================================================================
# STAGE: capacity  (is the plateau a capacity/tuning artefact?)
# ==========================================================================
def stage_capacity(args):
    bp = load_params()
    ref = ref_name(bp)
    Xtr, Xte, ytr, yte = split()
    D = prep(Xtr, ytr, Xte, yte)
    Xa, ya, Xe, ye = D["Xtr"], D["ytr"], D["Xev"], D["yev"]
    print("\n[capacity] diagnostic only -- nothing here is used for model selection")

    # (a) depth sweep with early stopping, plus an unregularised deep model
    xp = {k: v for k, v in bp["XGBoost"]["params"].items() if k != "n_estimators"}
    rows = []
    for depth in ([2, 4] if QUICK else [1, 2, 3, 4, 5, 6, 8, 10, 12]):
        m, it = fit_es("XGBoost", {**xp, "max_depth": depth}, Xa, ya)
        pv = m.predict_proba(Xe)[:, 1]
        rows.append({"setting": f"depth {depth} (early stopped)", "max_depth": depth,
                     "rounds": it, "train_acc": accuracy_score(ya, m.predict(Xa)),
                     "test_acc": accuracy_score(ye, (pv >= 0.5).astype(int)),
                     "test_auc": roc_auc_score(ye, pv)})
    deep = XGBClassifier(n_estimators=200 if QUICK else 1000, max_depth=16,
                         learning_rate=0.1, min_child_weight=1, reg_lambda=0,
                         subsample=1.0, colsample_bytree=1.0, tree_method="hist",
                         random_state=SEED, n_jobs=-1).fit(Xa, ya)
    pv = deep.predict_proba(Xe)[:, 1]
    rows.append({"setting": "depth 16, unregularised, no early stopping",
                 "max_depth": 16, "rounds": deep.n_estimators,
                 "train_acc": accuracy_score(ya, deep.predict(Xa)),
                 "test_acc": accuracy_score(ye, (pv >= 0.5).astype(int)),
                 "test_auc": roc_auc_score(ye, pv)})
    cap = pd.DataFrame(rows)
    print(cap.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cap.to_csv(out("capacity_results.csv"), index=False)

    # (b) sample-size learning curve of the reference model
    rows = []
    for frac in ([0.3, 1.0] if QUICK else [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]):
        if frac < 1:
            Xs, _, ys, _ = train_test_split(Xa, ya, train_size=frac, stratify=ya,
                                            random_state=SEED)
        else:
            Xs, ys = Xa, ya
        if ref in GBM:
            m, _ = fit_es(ref, bp[ref]["params"], Xs, ys)
        else:
            m = make_model(ref, bp[ref]["params"]).fit(Xs, ys)
        pv = m.predict_proba(Xe)[:, 1]
        rows.append({"train_fraction": frac, "n_train": len(ys),
                     "train_acc": accuracy_score(ys, m.predict(Xs)),
                     "test_acc": accuracy_score(ye, (pv >= 0.5).astype(int)),
                     "test_auc": roc_auc_score(ye, pv)})
    lc = pd.DataFrame(rows)
    print(lc.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    lc.to_csv(out("learning_curve.csv"), index=False)
    asym = None
    try:   # acc(n) = a - b * n^(-c): a = accuracy with unlimited data
        popt, pcov = curve_fit(lambda n, a, b, c: a - b * n ** (-c),
                               lc["n_train"], lc["test_acc"], p0=(0.735, 1.0, 0.5),
                               bounds=([0.5, 0, 0.01], [1.0, 100, 2.0]), maxfev=20000)
        asym = (popt[0], float(np.sqrt(np.diag(pcov))[0]))
        print(f"    power-law asymptote of test accuracy: {100 * asym[0]:.2f}% "
              f"(SE {100 * asym[1]:.2f} pp)")
        pd.DataFrame([{"asymptote_acc": asym[0], "se": asym[1], "b": popt[1],
                       "c": popt[2]}]).to_csv(out("learning_curve_fit.csv"), index=False)
    except Exception as e:                       # too few points / no convergence
        print(f"    power-law fit failed: {e}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sweep = cap[cap["setting"].str.contains("early")]
    axes[0].plot(sweep["max_depth"], 100 * sweep["train_acc"], "o-", label="training")
    axes[0].plot(sweep["max_depth"], 100 * sweep["test_acc"], "s-", label="held-out test")
    axes[0].axhline(100 * cap.iloc[-1]["test_acc"], color="grey", ls=":",
                    label="depth 16 unregularised (test)")
    axes[0].set_xlabel("XGBoost max depth"); axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Model capacity sweep"); axes[0].legend(fontsize=8)
    axes[1].plot(lc["n_train"], 100 * lc["train_acc"], "o-", label="training")
    axes[1].plot(lc["n_train"], 100 * lc["test_acc"], "s-", label="held-out test")
    if asym:
        axes[1].axhline(100 * asym[0], color="grey", ls=":",
                        label=f"fitted asymptote {100 * asym[0]:.1f}%")
    axes[1].set_xscale("log"); axes[1].set_xlabel("Training rows")
    axes[1].set_title(f"Learning curve - tuned {ref}"); axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out("capacity_learning_curve.png"), dpi=200)
    print("    saved capacity_results.csv, learning_curve.csv, capacity_learning_curve.png")


# ==========================================================================
STAGES = {"audit": stage_audit, "ceiling": stage_ceiling, "tune": stage_tune,
          "cv": stage_cv, "test": stage_test, "signif": stage_signif,
          "robust": stage_robust, "capacity": stage_capacity}

if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    args = sys.argv[2:]
    if stage != "all" and stage not in STAGES:
        sys.exit(f"Unknown stage. Use: all | {' | '.join(STAGES)}")
    print("=" * 90)
    print(f"CARDIOVASCULAR DISEASE - BENCHMARK - stage: {stage}"
          + ("  [QUICK smoke-test mode]" if QUICK else ""))
    print(f"    {len(df_raw):,} raw rows -> {len(df):,} after domain rules")
    print("=" * 90)
    for s in (list(STAGES) if stage == "all" else [stage]):
        ts = time.time()
        STAGES[s](args)
        print(f"    [{s}] finished in {time.time() - ts:.0f}s")
    print(f"\nTotal runtime: {time.time() - t0:.0f}s")
