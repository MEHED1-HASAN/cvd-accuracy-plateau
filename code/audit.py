"""Label-conflict audit, robustness, calibration, and protocol-error analyses.

Uses the data, cleaning, split, and tuned hyperparameters of benchmark.py.
Hyperparameters are not re-tuned here.

Stages (python code/audit.py <stage|all>):
  dup       duplicate and near-duplicate records shared by the train and test
            splits; accuracy on a duplicate-free test subset
  repeat    ten stratified splits: tuned and default models, MLP, LR with
            pairwise interactions, spline GAM; TOST, DeLong, McNemar
  pairs     pairwise tests on the primary split (run as part of `repeat`)
  cvdiag    capacity sweep and learning curve by 5-fold CV on the training
            split; the CV-selected depth is scored on the test split
  conflict  four matching rules with attribute and outcome permutation nulls,
            tolerance sensitivity, and ambiguity tiers
  leak      accuracy under common protocol errors
  leak2     matched controls for the protocol errors
  noise     label-noise injection into the training split
  unfilt    performance without percentile filtering or domain rules,
            Cramer's V for the removal audit
  calib     Brier score, calibration slope and intercept, reliability curve,
            confusion matrices
  meta      dataset description, runtimes, software versions

Outputs are written to results/.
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
from scipy import stats
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import (StandardScaler, PolynomialFeatures,
                                   SplineTransformer)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import benchmark as R

SEED = R.SEED
RES = R.OUT
SPLIT_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]       # 42 = primary split
N_PERM = 50
MARGIN = 0.005                                        # TOST margin, +-0.5 pp
RAW = R.RAW
TOL_DEFAULT = {"age": 365, "height": 2, "weight": 2, "ap_hi": 5, "ap_lo": 5}
TOL_SETS = {"strict": {"age": 182, "height": 1, "weight": 1, "ap_hi": 0, "ap_lo": 0},
            "default": TOL_DEFAULT,
            "loose": {"age": 730, "height": 5, "weight": 5, "ap_hi": 10, "ap_lo": 10}}
CONT_IDX = [R.FEATURES.index(c) for c in ("age_years", "height", "weight", "ap_hi",
                                         "ap_lo", "bmi", "pulse_pressure", "map",
                                         "bpd_ratio")]


def res(name):
    return os.path.join(RES, name)


def primary():
    Xtr, Xte, ytr, yte = R.split()
    return R.prep(Xtr, ytr, Xte, yte)


def log(msg):
    print(msg, flush=True)


# ==========================================================================
# neighbourhood counting (exact, >=10/11, >=9/11, near-identical)
# ==========================================================================
def _group_counts(d, keys, ylab, ref):
    """Per record: number of reference records of each label in its group."""
    gid = d.groupby(list(keys), sort=False).ngroup().to_numpy()
    G = gid.max() + 1
    out = []
    for lab in (0, 1):
        m = ref & (ylab == lab)
        out.append(np.bincount(gid[m], minlength=G)[gid])
    return np.column_stack(out).astype(float)


def kofn_counts(d, ylab, ref):
    """Counts (n x 2, per label) of reference records matching each record on
    all 11, on >=10 and on >=9 of the 11 attributes (self included when self
    is a reference record). Uses the identities
      sum over 10-subsets = a10 + 11*a11,
      sum over 9-subsets  = a9 + 10*a10 + 55*a11,
    where a_k counts records matching on exactly k attributes."""
    a11 = _group_counts(d, RAW, ylab, ref)
    s10 = sum(_group_counts(d, k, ylab, ref) for k in combinations(RAW, 10))
    s9 = sum(_group_counts(d, k, ylab, ref) for k in combinations(RAW, 9))
    a10 = s10 - 11 * a11
    a9 = s9 - 10 * a10 - 55 * a11
    return {"exact": a11, "k10": a11 + a10, "k9": a11 + a10 + a9}


def tol_counts(d, ylab, ref, tol, a11):
    """Union over tolerance attributes of the windows 'other 10 attributes
    equal, this one within +-tol' (per label, reference records only)."""
    total = np.zeros((len(d), 2))
    for a, t in tol.items():
        keys = [c for c in RAW if c != a]
        gid = d.groupby(keys, sort=False).ngroup().to_numpy().astype(float)
        comb = gid * 1e5 + d[a].to_numpy(float)
        lo, hi = comb - t - 1e-6, comb + t + 1e-6
        for j, lab in enumerate((0, 1)):
            s = np.sort(comb[ref & (ylab == lab)])
            total[:, j] += np.searchsorted(s, hi, "right") - np.searchsorted(s, lo, "left")
    return total - (len(tol) - 1) * a11


def all_counts(d, ylab, ref, tol=TOL_DEFAULT):
    c = kofn_counts(d, ylab, ref)
    c["near"] = tol_counts(d, ylab, ref, tol, c["exact"])
    return c


RULES = [("exact", "Exact (all 11)"), ("near", "Near-identical"),
         ("k10", "At least 10 of 11"), ("k9", "At least 9 of 11")]


def own_label_stats(c, ylab):
    """Self-inclusive counts on the full data -> conflict / match flags and
    neighbourhood majority shares (self included and self excluded)."""
    out = {}
    for r, _ in RULES:
        cc = c[r].copy()
        n = cc.sum(1)
        opp = np.where(ylab == 1, cc[:, 0], cc[:, 1])
        same_excl = np.where(ylab == 1, cc[:, 1], cc[:, 0]) - 1
        out[r] = {"conflict": opp > 0, "match": n > 1,
                  "share_incl": cc.max(1) / n,
                  # leave-one-out neighbour vote: P(correct) for the record
                  "loo_correct": np.where(same_excl > opp, 1.0,
                                          np.where(same_excl == opp, 0.5, 0.0))}
    return out


def poibin_two_sided(k, ps):
    """Exact two-sided Poisson-binomial test (2 x smaller tail)."""
    pmf = np.array([1.0])
    for p in ps:
        pmf = np.convolve(pmf, [1 - p, p])
    lo, hi = pmf[:k + 1].sum(), pmf[k:].sum()
    return float(min(1.0, 2 * min(lo, hi)))


# ==========================================================================
# statistics helpers
# ==========================================================================
def delong(y, p1, p2):
    """DeLong et al. (1988) test for two correlated ROC-AUCs (fast midrank form)."""
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    v01, v10, aucs = [], [], []
    for p in (p1, p2):
        tx, ty = stats.rankdata(p[pos]), stats.rankdata(p[neg])
        tz = stats.rankdata(np.concatenate([p[pos], p[neg]]))
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    S = sx / m + sy / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0] - aucs[1], float(2 * stats.norm.sf(abs(z)))


def tost(ca, cb, margin=MARGIN):
    """Paired TOST for an accuracy difference (normal approximation).
    Equivalent at alpha=0.05 iff the 90% CI lies inside +-margin."""
    d = ca.astype(float) - cb.astype(float)
    n = len(d)
    mu, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    p_lo = stats.norm.sf((mu + margin) / se)
    p_hi = stats.norm.cdf((mu - margin) / se)
    return {"delta_pp": 100 * mu, "ci90_lo_pp": 100 * (mu - 1.645 * se),
            "ci90_hi_pp": 100 * (mu + 1.645 * se), "ci95_lo_pp": 100 * (mu - 1.96 * se),
            "ci95_hi_pp": 100 * (mu + 1.96 * se), "p_tost": float(max(p_lo, p_hi))}


def cramers_v(tab):
    tab = np.asarray(tab, float)
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    return float(np.sqrt(chi2 / (tab.sum() * (min(tab.shape) - 1))))


# ==========================================================================
# models beyond the tuned eight
# ==========================================================================
def default_models():
    return {
        "LogReg (default)": LogisticRegression(max_iter=5000),
        "KNN (default, k=5)": KNeighborsClassifier(n_jobs=-1),
        "RandomForest (default)": RandomForestClassifier(n_jobs=-1, random_state=SEED),
        "HistGB (default)": HistGradientBoostingClassifier(random_state=SEED),
        "XGBoost (default)": XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=-1),
        "LightGBM (default)": LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=-1),
        "CatBoost (default)": CatBoostClassifier(random_seed=SEED, verbose=0,
                                                 allow_writing_files=False),
    }


def family_model(name, cfg):
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden"]), alpha=cfg["alpha"],
                             early_stopping=True, validation_fraction=0.1,
                             n_iter_no_change=10, max_iter=300, batch_size=256,
                             random_state=SEED)
    if name == "LR + pairwise interactions":
        return make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                             LogisticRegression(C=cfg["C"], max_iter=5000))
    if name == "Spline GAM (additive LR)":
        ct = ColumnTransformer([("spl", SplineTransformer(n_knots=6, degree=3), CONT_IDX)],
                               remainder="passthrough")
        return make_pipeline(ct, LogisticRegression(C=cfg["C"], max_iter=5000))
    raise ValueError(name)


FAMILY_GRID = {
    "MLP": [{"hidden": h, "alpha": a} for h in ([64, 32], [128, 64, 32])
            for a in (1e-4, 1e-2)],
    "LR + pairwise interactions": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "Spline GAM (additive LR)": [{"C": c} for c in (0.01, 0.1, 1.0)],
}


def select_families():
    """3-fold inner CV (ROC-AUC) on the primary training partition only."""
    path = res("family_configs.json")
    if os.path.exists(path):
        return json.load(open(path))
    Xtr, _, ytr, _ = R.split()
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED)
    folds = [R.prep(Xtr.iloc[a], ytr.iloc[a], Xtr.iloc[b], ytr.iloc[b])
             for a, b in skf.split(Xtr, ytr)]
    best = {}
    for name, grid in FAMILY_GRID.items():
        scores = []
        for cfg in grid:
            auc = np.mean([roc_auc_score(f["yev"], family_model(name, cfg)
                                         .fit(f["Xtr"], f["ytr"]).predict_proba(f["Xev"])[:, 1])
                           for f in folds])
            scores.append((auc, cfg))
            log(f"    {name} {cfg}: inner AUC {auc:.4f}")
        auc, cfg = max(scores, key=lambda t: t[0])
        best[name] = {"cfg": cfg, "inner_auc": auc}
    json.dump(best, open(path, "w"), indent=2)
    return best


# ==========================================================================
# STAGE dup
# ==========================================================================
def stage_dup():
    D = primary()
    d = R.df[RAW]
    yall = R.df["cardio"].to_numpy()
    ref = np.zeros(len(d), bool)
    ref[D["ids_tr"]] = True
    c = all_counts(d, yall, ref)
    te = D["ids_ev"]
    yte = yall[te]
    rows = []
    for r, lab in RULES:
        cc = c[r][te]
        anym = cc.sum(1) > 0
        same = np.where(yte == 1, cc[:, 1], cc[:, 0]) > 0
        opp = np.where(yte == 1, cc[:, 0], cc[:, 1]) > 0
        rows.append({"rule": lab, "test_with_train_match": int(anym.sum()),
                     "pct_test": 100 * anym.mean(),
                     "with_same_outcome_match": int(same.sum()),
                     "with_opposite_outcome_match": int(opp.sum())})
    aud = pd.DataFrame(rows)
    log(aud.to_string(index=False))
    aud.to_csv(res("dup_audit.csv"), index=False)

    z = np.load(res("test_predictions.npz"), allow_pickle=True)
    assert np.array_equal(z["ids"], te)
    names, P = list(z["names"]), z["probs"]
    excl = {"all test records": np.ones(len(te), bool),
            "no exact match in training": c["exact"][te].sum(1) == 0,
            "no near-identical match in training": c["near"][te].sum(1) == 0}
    rows = []
    for k, m in excl.items():
        for i, n in enumerate(names):
            rows.append({"subset": k, "n": int(m.sum()), "model": n,
                         "acc": accuracy_score(yte[m], (P[m, i] >= 0.5).astype(int)),
                         "auc": roc_auc_score(yte[m], P[m, i])})
    sub = pd.DataFrame(rows)
    log(sub.pivot(index="model", columns="subset", values="acc").to_string())
    sub.to_csv(res("dup_free_accuracy.csv"), index=False)


# ==========================================================================
# STAGE repeat
# ==========================================================================
def stage_repeat():
    bp = R.load_params()
    fam = select_families()
    rows, prim = [], {}
    for s in SPLIT_SEEDS:
        ts = time.time()
        Xtr, Xte, ytr, yte = train_test_split(R.X, R.y, test_size=0.2,
                                              stratify=R.y, random_state=s)
        D = R.prep(Xtr, ytr, Xte, yte)
        mods = {f"{k}": m for k, m in R.make_all(bp).items()}
        mods.update(default_models())
        mods.update({n: family_model(n, v["cfg"]) for n, v in fam.items()})
        for name, m in mods.items():
            t1 = time.time()
            m.fit(D["Xtr"], D["ytr"])
            ft = time.time() - t1
            pv = m.predict_proba(D["Xev"])[:, 1]
            rows.append({"split_seed": s, "model": name, "fit_s": ft,
                         "train_acc": accuracy_score(D["ytr"], m.predict(D["Xtr"])),
                         "brier": brier_score_loss(D["yev"], pv),
                         **R.metrics(D["yev"], pv)})
            if s == 42:
                prim[name] = pv
        pd.DataFrame(rows).to_csv(res("repeat_splits.csv"), index=False)
        log(f"    split seed {s}: done in {time.time() - ts:.0f}s")
        if s == 42:
            np.savez(res("primary_predictions_all.npz"), ids=D["ids_ev"], y=D["yev"],
                     names=np.array(list(prim)),
                     probs=np.column_stack([prim[n] for n in prim]))
    rep = pd.DataFrame(rows)
    summ = rep.groupby("model", sort=False).agg(
        acc_mean=("acc", "mean"), acc_sd=("acc", "std"), acc_min=("acc", "min"),
        acc_max=("acc", "max"), auc_mean=("auc", "mean"), auc_sd=("auc", "std"),
        brier_mean=("brier", "mean"), train_acc=("train_acc", "mean"),
        fit_s=("fit_s", "mean")).reset_index()
    # per-split difference to CatBoost
    piv = rep.pivot(index="split_seed", columns="model", values="acc")
    summ["delta_vs_cb_mean_pp"] = summ["model"].map(lambda n: 100 * (piv[n] - piv["CatBoost"]).mean())
    summ["delta_vs_cb_sd_pp"] = summ["model"].map(lambda n: 100 * (piv[n] - piv["CatBoost"]).std())
    rank = piv.rank(axis=1, ascending=False)
    summ["times_ranked_first"] = summ["model"].map(lambda n: int((rank[n] == 1).sum()))
    log(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    summ.to_csv(res("repeat_summary.csv"), index=False)
    stage_pairs()


def stage_pairs():
    """Primary split: TOST / McNemar / DeLong of every model vs CatBoost, and
    DeLong for all 45 pairs of the ten main models (Holm + BH)."""
    z = np.load(res("primary_predictions_all.npz"), allow_pickle=True)
    names, P, yv = list(z["names"]), z["probs"], z["y"]
    C = (P >= 0.5).astype(int) == yv[:, None]
    ref = names.index("CatBoost")
    rows = []
    for i, n in enumerate(names):
        if i == ref:
            continue
        dauc, pd_ = delong(yv, P[:, i], P[:, ref])
        rows.append({"model": n, "acc": C[:, i].mean(), "auc": roc_auc_score(yv, P[:, i]),
                     **tost(C[:, i], C[:, ref]),
                     "p_mcnemar": R.mcnemar_p(C[:, i], C[:, ref]),
                     "delta_auc": dauc, "p_delong": pd_})
    vs = pd.DataFrame(rows)
    log(vs.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    vs.to_csv(res("vs_catboost_primary.csv"), index=False)

    main = names[:10]
    rows = []
    for a, b in combinations(range(10), 2):
        dauc, p = delong(yv, P[:, a], P[:, b])
        t = tost(C[:, a], C[:, b])
        rows.append({"model_a": main[a], "model_b": main[b], "delta_auc": dauc,
                     "p_delong": p, "delta_acc_pp": t["delta_pp"], "p_tost": t["p_tost"],
                     "ci90_lo_pp": t["ci90_lo_pp"], "ci90_hi_pp": t["ci90_hi_pp"]})
    pr = pd.DataFrame(rows)
    pr["p_delong_holm"] = R.holm(pr["p_delong"])
    pr["p_delong_bh"] = R.bh(pr["p_delong"])
    pr["p_tost_holm"] = R.holm(pr["p_tost"])
    sig = pd.read_csv(res("significance_pairs.csv"))
    pr = pr.merge(sig[["model_a", "model_b", "p_mcnemar", "p_mcnemar_holm",
                       "p_mcnemar_bh", "ci_lo_pp", "ci_hi_pp"]],
                  on=["model_a", "model_b"], how="left")
    pr.to_csv(res("pairs_full.csv"), index=False)
    log(f"    DeLong: raw {(pr.p_delong < .05).sum()}, Holm {(pr.p_delong_holm < .05).sum()}, "
        f"BH {(pr.p_delong_bh < .05).sum()} of 45 significant")


# ==========================================================================
# STAGE cvdiag
# ==========================================================================
DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12]
FRACS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]


def deep_xgb():
    return XGBClassifier(n_estimators=1000, max_depth=16, learning_rate=0.1,
                         min_child_weight=1, reg_lambda=0, subsample=1.0,
                         colsample_bytree=1.0, tree_method="hist",
                         random_state=SEED, n_jobs=-1)


def stage_cvdiag():
    bp = R.load_params()
    xp = {k: v for k, v in bp["XGBoost"]["params"].items() if k != "n_estimators"}
    Xtr, Xte, ytr, yte = R.split()
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    cap, lc = [], []
    for k, (a, b) in enumerate(skf.split(Xtr, ytr), 1):
        f = R.prep(Xtr.iloc[a], ytr.iloc[a], Xtr.iloc[b], ytr.iloc[b])
        for dpt in DEPTHS:
            m, it = R.fit_es("XGBoost", {**xp, "max_depth": dpt}, f["Xtr"], f["ytr"])
            cap.append({"fold": k, "setting": "early stopped", "max_depth": dpt, "rounds": it,
                        "train_acc": accuracy_score(f["ytr"], m.predict(f["Xtr"])),
                        "val_acc": accuracy_score(f["yev"], m.predict(f["Xev"]))})
        m = deep_xgb().fit(f["Xtr"], f["ytr"])
        cap.append({"fold": k, "setting": "depth 16 unregularised", "max_depth": 16,
                    "rounds": 1000, "train_acc": accuracy_score(f["ytr"], m.predict(f["Xtr"])),
                    "val_acc": accuracy_score(f["yev"], m.predict(f["Xev"]))})
        for fr in FRACS:
            if fr < 1:
                Xs, _, ys, _ = train_test_split(f["Xtr"], f["ytr"], train_size=fr,
                                                stratify=f["ytr"], random_state=SEED + k)
            else:
                Xs, ys = f["Xtr"], f["ytr"]
            m, _ = R.fit_es("XGBoost", xp, Xs, ys)
            lc.append({"fold": k, "fraction": fr, "n_train": len(ys),
                       "train_acc": accuracy_score(ys, m.predict(Xs)),
                       "val_acc": accuracy_score(f["yev"], m.predict(f["Xev"]))})
        log(f"    fold {k}/5 done")
        pd.DataFrame(cap).to_csv(res("cv_capacity_folds.csv"), index=False)
        pd.DataFrame(lc).to_csv(res("cv_learning_curve_folds.csv"), index=False)
    cap, lc = pd.DataFrame(cap), pd.DataFrame(lc)
    cs = cap.groupby(["setting", "max_depth"]).agg(
        train_mean=("train_acc", "mean"), train_sd=("train_acc", "std"),
        val_mean=("val_acc", "mean"), val_sd=("val_acc", "std"),
        rounds=("rounds", "median")).reset_index()
    ls = lc.groupby("fraction").agg(n_train=("n_train", "mean"),
                                    train_mean=("train_acc", "mean"), train_sd=("train_acc", "std"),
                                    val_mean=("val_acc", "mean"), val_sd=("val_acc", "std")).reset_index()
    log(cs.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    log(ls.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cs.to_csv(res("cv_capacity.csv"), index=False)
    ls.to_csv(res("cv_learning_curve.csv"), index=False)
    # depth chosen by CV, then a single held-out evaluation
    es = cs[cs.setting == "early stopped"]
    best_d = int(es.loc[es.val_mean.idxmax(), "max_depth"])
    D = primary()
    m, it = R.fit_es("XGBoost", {**xp, "max_depth": best_d}, D["Xtr"], D["ytr"])
    pv = m.predict_proba(D["Xev"])[:, 1]
    md = deep_xgb().fit(D["Xtr"], D["ytr"])
    out = pd.DataFrame([{"model": f"XGBoost, CV-selected depth {best_d}", "rounds": it,
                         "train_acc": accuracy_score(D["ytr"], m.predict(D["Xtr"])),
                         **R.metrics(D["yev"], pv)},
                        {"model": "XGBoost, depth 16 unregularised", "rounds": 1000,
                         "train_acc": accuracy_score(D["ytr"], md.predict(D["Xtr"])),
                         **R.metrics(D["yev"], md.predict_proba(D["Xev"])[:, 1])}])
    z = np.load(res("test_predictions.npz"), allow_pickle=True)
    cb = (z["probs"][:, list(z["names"]).index("CatBoost")] >= 0.5).astype(int) == z["y"]
    out["delta_vs_cb_pp"] = 100 * (out["acc"] - cb.mean())
    out["p_mcnemar"] = [R.mcnemar_p((pv >= 0.5).astype(int) == D["yev"], cb),
                        R.mcnemar_p(md.predict(D["Xev"]) == D["yev"], cb)]
    log(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    out.to_csv(res("cv_selected_depth_test.csv"), index=False)


# ==========================================================================
# STAGE conflict
# ==========================================================================
def stage_conflict():
    d = R.df[RAW].reset_index(drop=True)
    yall = R.df["cardio"].to_numpy()
    allref = np.ones(len(d), bool)
    rng = np.random.default_rng(SEED)

    def summarise(dd, yy):
        st = own_label_stats(all_counts(dd, yy, allref), yy)
        return {r: (100 * st[r]["conflict"].mean(), 100 * st[r]["match"].mean()) for r, _ in RULES}

    t1 = time.time()
    obs_c = all_counts(d, yall, allref)
    obs = own_label_stats(obs_c, yall)
    log(f"    observed scan {time.time() - t1:.1f}s")
    nulls = {"attribute": [], "outcome": []}
    for i in range(N_PERM):
        dp = d.copy()
        for col in RAW:
            dp[col] = rng.permutation(dp[col].to_numpy())
        nulls["attribute"].append(summarise(dp, yall))
        nulls["outcome"].append(summarise(d, rng.permutation(yall)))
        if (i + 1) % 10 == 0:
            log(f"    permutation {i + 1}/{N_PERM}")
    rows = []
    for r, lab in RULES:
        oc, om = 100 * obs[r]["conflict"].mean(), 100 * obs[r]["match"].mean()
        row = {"rule": lab, "obs_conflict_pct": oc, "obs_conflict_n": int(obs[r]["conflict"].sum()),
               "obs_match_pct": om,
               "share_incl_mean": 100 * obs[r]["share_incl"][obs[r]["conflict"]].mean(),
               "loo_vote_acc_conflict": 100 * obs[r]["loo_correct"][obs[r]["conflict"]].mean()}
        for nm, L in nulls.items():
            cv_ = np.array([x[r][0] for x in L])
            mv = np.array([x[r][1] for x in L])
            row[f"{nm}_conflict_mean"], row[f"{nm}_conflict_sd"] = cv_.mean(), cv_.std(ddof=1)
            row[f"{nm}_match_mean"], row[f"{nm}_match_sd"] = mv.mean(), mv.std(ddof=1)
            row[f"{nm}_conflict_p_ge"] = (1 + (cv_ >= oc).sum()) / (1 + len(cv_))
            row[f"{nm}_conflict_p_le"] = (1 + (cv_ <= oc).sum()) / (1 + len(cv_))
            row[f"{nm}_match_p_ge"] = (1 + (mv >= om).sum()) / (1 + len(mv))
            row[f"{nm}_match_p_le"] = (1 + (mv <= om).sum()) / (1 + len(mv))
        rows.append(row)
    nt = pd.DataFrame(rows)
    log(nt.T.to_string())
    nt.to_csv(res("conflict_nulls.csv"), index=False)

    # ---- test-set tiers --------------------------------------------------
    D = primary()
    te, tr = D["ids_ev"], D["ids_tr"]
    yte = yall[te]
    z = np.load(res("test_predictions.npz"), allow_pickle=True)
    assert np.array_equal(z["ids"], te)
    names = list(z["names"])
    pcb = z["probs"][:, names.index("CatBoost")]
    corr = (pcb >= 0.5).astype(int) == yte
    log(f"    CatBoost test accuracy {corr.mean():.4f}, errors {(~corr).sum()}")

    # (a) own-label tiers, neighbourhood-based
    o = {r: {k: v[te] for k, v in obs[r].items()} for r, _ in RULES}
    tiers_own = [("No conflict under any rule", ~o["k9"]["conflict"], None),
                 ("9-of-11 conflict only", o["k9"]["conflict"] & ~o["k10"]["conflict"], "k9"),
                 ("10-of-11, not near-identical", o["k10"]["conflict"] & ~o["near"]["conflict"], "k10"),
                 ("Near-identical conflict", o["near"]["conflict"], "near")]
    rows = []
    for nm, m, r in tiers_own:
        k, n = int(corr[m].sum()), int(m.sum())
        row = {"tier": nm, "n": n, "pct_test": 100 * n / len(te), "acc": k / n,
               "errors": n - k, "pct_of_errors": 100 * (n - k) / (~corr).sum()}
        if r:
            ps = o[r]["share_incl"][m]
            row.update(base_incl=ps.mean(), p_poibin=poibin_two_sided(k, ps),
                       base_loo=o[r]["loo_correct"][m].mean())
        rows.append(row)
    to = pd.DataFrame(rows)
    log(to.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    to.to_csv(res("tiers_own_label.csv"), index=False)

    # (b) label-free tiers: neighbours drawn from the TRAINING partition only,
    #     so a test record's tier does not depend on its own outcome
    ref = np.zeros(len(d), bool)
    ref[tr] = True
    ct = all_counts(d, yall, ref)
    mixed = {r: (ct[r][te, 0] > 0) & (ct[r][te, 1] > 0) for r, _ in RULES}
    has = {r: ct[r][te].sum(1) > 0 for r, _ in RULES}
    rng2 = np.random.default_rng(SEED)

    def vote(r):
        c0, c1 = ct[r][te, 0], ct[r][te, 1]
        tie = rng2.integers(0, 2, len(te))
        return np.where(c1 > c0, 1, np.where(c0 > c1, 0, tie))

    t4 = mixed["near"]
    t3 = mixed["k10"] & ~t4
    t2 = mixed["k9"] & ~mixed["k10"] & ~t4
    t1 = ~(t2 | t3 | t4)
    tiers_lf = [("No mixed training neighbourhood", t1, "k9"),
                ("Mixed only at 9 of 11", t2, "k9"),
                ("Mixed at 10 of 11, not near-identical", t3, "k10"),
                ("Mixed near-identical neighbourhood", t4, "near")]
    rows = []
    for nm, m, r in tiers_lf:
        v = vote(r)
        cv_ = v == yte
        hv = m & has[r]
        k, n = int(corr[m].sum()), int(m.sum())
        cc = ct[r][te][m]
        minority = (cc.min(1) / np.maximum(cc.sum(1), 1))
        rows.append({"tier": nm, "n": n, "pct_test": 100 * n / len(te), "acc": k / n,
                     "errors": n - k, "pct_of_errors": 100 * (n - k) / (~corr).sum(),
                     "n_with_neighbours": int(hv.sum()),
                     "vote_acc_with_neighbours": cv_[hv].mean() if hv.any() else np.nan,
                     "cb_acc_with_neighbours": corr[hv].mean() if hv.any() else np.nan,
                     "p_mcnemar_cb_vs_vote": R.mcnemar_p(corr[hv], cv_[hv]) if hv.any() else np.nan,
                     "mean_minority_share": 100 * minority[cc.sum(1) > 0].mean(),
                     "median_neighbours": float(np.median(cc.sum(1)))})
    tl = pd.DataFrame(rows)
    log(tl.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    tl.to_csv(res("tiers_label_free.csv"), index=False)
    np.savez(res("tier_flags_test.npz"), ids=te,
             own=np.select([m for _, m, _ in tiers_own], [0, 1, 2, 3]),
             lf=np.select([m for _, m, _ in tiers_lf], [0, 1, 2, 3]))
    # accuracy of every model per label-free tier (incl. noise-robust variants
    # would need their predictions; the ten main models are reported here)
    rows = []
    for i, n in enumerate(names):
        cc = (z["probs"][:, i] >= 0.5).astype(int) == yte
        for nm, m, _ in tiers_lf:
            rows.append({"model": n, "tier": nm, "acc": cc[m].mean()})
    pd.DataFrame(rows).to_csv(res("tiers_label_free_all_models.csv"), index=False)

    # accuracy gain if every conflicting record were correct
    near = tiers_own[3][1]
    log(f"    perfect on near-identical tier -> {100 * (corr.sum() + (~corr[near]).sum()) / len(te):.2f}%")

    # ---- tolerance sensitivity ----------------------------------------------
    rows = []
    for nm, tol in TOL_SETS.items():
        cn = tol_counts(d, yall, allref, tol, obs_c["exact"])
        st = own_label_stats({"near": cn, "exact": obs_c["exact"], "k10": obs_c["k10"],
                              "k9": obs_c["k9"]}, yall)["near"]
        cl = tol_counts(d, yall, ref, tol, ct["exact"])
        mixed_lf = (cl[te, 0] > 0) & (cl[te, 1] > 0)
        own_t = st["conflict"][te]
        rows.append({"tolerance": nm, **{f"tol_{k}": v for k, v in tol.items()},
                     "conflict_pct_all": 100 * st["conflict"].mean(),
                     "share_incl": 100 * st["share_incl"][st["conflict"]].mean(),
                     "test_own_n": int(own_t.sum()), "cb_acc_own": corr[own_t].mean(),
                     "test_lf_n": int(mixed_lf.sum()), "cb_acc_lf": corr[mixed_lf].mean()})
    ts = pd.DataFrame(rows)
    log(ts.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    ts.to_csv(res("tolerance_sensitivity.csv"), index=False)


# ==========================================================================
# STAGE leak
# ==========================================================================
def stage_leak():
    bp = R.load_params()
    cbp = bp["CatBoost"]["params"]
    rows = []
    D = primary()

    def cb_fit_eval(Xa, ya, Xe, ye, label):
        m = R.make_model("CatBoost", cbp).fit(Xa, ya)
        pv = m.predict_proba(Xe)[:, 1]
        rows.append({"scenario": label, "n_test": len(ye),
                     "acc": accuracy_score(ye, (pv >= 0.5).astype(int)),
                     "auc": roc_auc_score(ye, pv)})
        log(f"    {label}: {rows[-1]['acc']:.4f}")
        return m

    m0 = cb_fit_eval(D["Xtr"], D["ytr"], D["Xev"], D["yev"], "Correct protocol (reference)")
    # (1) percentile thresholds and scaler fitted on all data before the split
    thr = R.pct_fit(R.X)
    keep = R.pct_mask(R.X, thr)
    Xc, yc = R.X[keep], R.y[keep]
    sc = StandardScaler().fit(Xc)
    Xs = pd.DataFrame(sc.transform(Xc), index=Xc.index, columns=R.FEATURES)
    a, b, ya, yb = train_test_split(Xs, yc, test_size=0.2, stratify=yc, random_state=SEED)
    cb_fit_eval(a.to_numpy(), ya.to_numpy(), b.to_numpy(), yb.to_numpy(),
                "Cleaning and scaling fitted before the split")
    # (2) model selection on the test set: best of all completed boosting
    #     configurations from the Bayesian search, plus a test-optimised threshold
    tr = pd.read_csv(res("tuning_trials.csv"))
    tr = tr[(tr.state == "COMPLETE") & tr.model.isin(["XGBoost", "LightGBM"])]
    best = (0, None, None)
    for _, t in tr.iterrows():
        p = json.loads(t["params"])
        m, _ = R.fit_es(t["model"], p, D["Xtr"], D["ytr"])
        pv = m.predict_proba(D["Xev"])[:, 1]
        acc = accuracy_score(D["yev"], (pv >= 0.5).astype(int))
        if acc > best[0]:
            best = (acc, f"{t['model']} trial {t['trial']}", pv)
    rows.append({"scenario": f"Best of {len(tr)} configurations chosen on the test set",
                 "n_test": len(D["yev"]), "acc": best[0], "auc": roc_auc_score(D["yev"], best[2]),
                 "detail": best[1]})
    ths = np.unique(np.round(best[2], 3))
    accs = [accuracy_score(D["yev"], (best[2] >= t).astype(int)) for t in ths]
    rows.append({"scenario": "... plus decision threshold optimised on the test set",
                 "n_test": len(D["yev"]), "acc": max(accs), "auc": roc_auc_score(D["yev"], best[2]),
                 "detail": f"threshold {ths[int(np.argmax(accs))]:.3f}"})
    log(f"    test-set selection: {best[0]:.4f} ({best[1]}), +threshold {max(accs):.4f}")
    # (3) label-aware cleaning applied to the whole dataset before the split
    yall = R.df["cardio"].to_numpy()
    st = own_label_stats(all_counts(R.df[RAW].reset_index(drop=True), yall,
                                    np.ones(len(yall), bool)), yall)
    for rule, lab in (("near", "Near-identical conflicting records removed before the split"),
                      ("k10", "10-of-11 conflicting records removed before the split")):
        k = ~st[rule]["conflict"]
        Xk, yk = R.X[k], R.y[k]
        a, b, ya, yb = train_test_split(Xk, yk, test_size=0.2, stratify=yk, random_state=SEED)
        P = R.prep(a, ya, b, yb)
        cb_fit_eval(P["Xtr"], P["ytr"], P["Xev"], P["yev"], lab)
    #     confident learning on the full dataset (out-of-fold CatBoost)
    Xall = R.X.to_numpy()
    oof = np.zeros(len(yall))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xall, yall):
        oof[b] = R.make_model("CatBoost", cbp).fit(Xall[a], yall[a]).predict_proba(Xall[b])[:, 1]
    Pm = np.column_stack([1 - oof, oof])
    t = np.array([Pm[yall == j, j].mean() for j in (0, 1)])
    above = Pm >= t
    issue = above.any(1) & (np.where(above, Pm, -1).argmax(1) != yall)
    k = ~issue
    Xk, yk = R.X[k], R.y[k]
    a, b, ya, yb = train_test_split(Xk, yk, test_size=0.2, stratify=yk, random_state=SEED)
    P = R.prep(a, ya, b, yb)
    cb_fit_eval(P["Xtr"], P["ytr"], P["Xev"], P["yev"],
                f"Confident learning on all data before the split ({100 * issue.mean():.1f}% removed)")
    # (4) no held-out data: resubstitution accuracy
    rows.append({"scenario": "Resubstitution (training) accuracy, tuned CatBoost",
                 "n_test": len(D["ytr"]), "acc": accuracy_score(D["ytr"], m0.predict(D["Xtr"]))})
    md = deep_xgb().fit(D["Xtr"], D["ytr"])
    rows.append({"scenario": "Resubstitution accuracy, unregularised depth-16 XGBoost",
                 "n_test": len(D["ytr"]), "acc": accuracy_score(D["ytr"], md.predict(D["Xtr"]))})
    out = pd.DataFrame(rows)
    out["inflation_pp"] = 100 * (out["acc"] - out["acc"].iloc[0])
    log(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    out.to_csv(res("leakage_scenarios.csv"), index=False)


# ==========================================================================
# STAGE unfilt
# ==========================================================================
def stage_unfilt():
    bp = R.load_params()
    # (a) primary model on ALL 13,724 test records, values clipped to the
    #     training percentile bounds (no test record is discarded)
    Xtr, Xte, ytr, yte = R.split()
    thr = R.pct_fit(Xtr)
    mtr = R.pct_mask(Xtr, thr)
    sc = StandardScaler().fit(Xtr[mtr])

    def clip(Xd):
        Xd = Xd.copy()
        for c, (lo, hi) in thr.items():
            Xd[c] = Xd[c].clip(lo, hi)
        return Xd
    rows = []
    mte = R.pct_mask(Xte, thr)
    for name in ("LogReg", "XGBoost", "LightGBM", "CatBoost"):
        m = R.make_model(name, bp[name]["params"]).fit(sc.transform(Xtr[mtr]), ytr[mtr])
        pv = m.predict_proba(sc.transform(clip(Xte)))[:, 1]
        yy = yte.to_numpy()
        rows.append({"setting": "domain-cleaned test, all 13,724 (clipped)", "model": name,
                     "n": len(yy), **R.metrics(yy, pv)})
        rows.append({"setting": "percentile-removed test records only (clipped)", "model": name,
                     "n": int((~mte).sum()), **R.metrics(yy[~mte], pv[~mte])})
    # (b) no domain rules and no percentile removal: raw 70,000 records,
    #     training-percentile winsorisation of the continuous attributes
    raw = R.df_raw
    a, b = train_test_split(raw, test_size=0.2, stratify=raw["cardio"], random_state=SEED)
    cols = ["height", "weight", "ap_hi", "ap_lo"]
    bounds = {c: np.percentile(a[c], [0.5, 99.5]) for c in cols}

    def wins(dd):
        """Winsorise the raw attributes at the training percentiles, then derive."""
        dd = dd.copy()
        for c, (lo, hi) in bounds.items():
            dd[c] = dd[c].clip(lo, hi)
        dd = R.featurize(dd)
        return dd[R.FEATURES]
    ya, yb = a["cardio"].to_numpy(), b["cardio"].to_numpy()
    Xa, Xb = wins(a), wins(b)
    sc2 = StandardScaler().fit(Xa)
    for name in ("LogReg", "XGBoost", "LightGBM", "CatBoost"):
        m = R.make_model(name, bp[name]["params"]).fit(sc2.transform(Xa), ya)
        pv = m.predict_proba(sc2.transform(Xb))[:, 1]
        rows.append({"setting": "raw 70,000 records, no exclusion (winsorised)", "model": name,
                     "n": len(yb), **R.metrics(yb, pv)})
    out = pd.DataFrame(rows)
    log(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    out.to_csv(res("unfiltered_performance.csv"), index=False)

    # Cramer's V for the removal audit
    au = pd.read_csv(res("removal_audit.csv"))
    rows = []
    for (step, var), g in au.groupby(["step", "variable"], sort=False):
        tab = g[["n_retained", "n_removed"]].to_numpy()
        rows.append({"step": step, "variable": var, "chi2_p": g["chi2_p"].iloc[0],
                     "cramers_v": cramers_v(tab)})
    cv = pd.DataFrame(rows)
    log(cv.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    cv.to_csv(res("removal_audit_effect_sizes.csv"), index=False)
    pd.DataFrame([{"attribute": c, "lower": lo, "upper": hi} for c, (lo, hi) in thr.items()]) \
        .to_csv(res("percentile_bounds.csv"), index=False)


# ==========================================================================
# STAGE calib
# ==========================================================================
def calib_stats(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    # calibration-in-the-large: intercept with the slope fixed at 1 (offset)
    from scipy.optimize import minimize_scalar
    lp = logit(p)
    nll = lambda a: -np.sum(y * (a + lp) - np.log1p(np.exp(a + lp)))
    a0 = minimize_scalar(nll, bounds=(-2, 2), method="bounded").x
    bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    ece = sum(abs(p[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean()
              for k in np.unique(bins))
    return {"brier": brier_score_loss(y, p), "cal_intercept": float(a0),
            "cal_slope": float(lr.coef_[0, 0]), "ece": float(ece)}


def stage_calib():
    z = np.load(res("test_predictions.npz"), allow_pickle=True)
    names, P, yv = list(z["names"]), z["probs"], z["y"]
    rows, rel, cms = [], [], []
    for i, n in enumerate(names):
        rows.append({"model": n, **calib_stats(yv, P[:, i])})
        bins = pd.qcut(P[:, i], 10, labels=False, duplicates="drop")
        for k in np.unique(bins):
            m = bins == k
            rel.append({"model": n, "bin": int(k), "mean_pred": P[m, i].mean(),
                        "obs_rate": yv[m].mean(), "n": int(m.sum())})
        pr = (P[:, i] >= 0.5).astype(int)
        cms.append({"model": n, "TN": int(((pr == 0) & (yv == 0)).sum()),
                    "FP": int(((pr == 1) & (yv == 0)).sum()),
                    "FN": int(((pr == 0) & (yv == 1)).sum()),
                    "TP": int(((pr == 1) & (yv == 1)).sum())})
    out = pd.DataFrame(rows)
    log(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    out.to_csv(res("calibration.csv"), index=False)
    pd.DataFrame(rel).to_csv(res("reliability_bins.csv"), index=False)
    cm = pd.DataFrame(cms)
    log(cm.to_string(index=False))
    cm.to_csv(res("confusion_matrices.csv"), index=False)


# ==========================================================================
# STAGE meta
# ==========================================================================
def stage_meta():
    import sklearn, xgboost, lightgbm, catboost, optuna, scipy, platform
    d = R.df
    rows = []
    desc = {"age": ("days (analysed in years)", "continuous"), "gender": ("--", "1 = female, 2 = male"),
            "height": ("cm", "integer"), "weight": ("kg", "continuous"),
            "ap_hi": ("mmHg", "integer"), "ap_lo": ("mmHg", "integer"),
            "cholesterol": ("--", "1 normal, 2 above, 3 well above normal"),
            "gluc": ("--", "1 normal, 2 above, 3 well above normal"),
            "smoke": ("--", "binary, self-reported"), "alco": ("--", "binary, self-reported"),
            "active": ("--", "binary, self-reported"), "cardio": ("--", "binary outcome")}
    for c, (u, code) in desc.items():
        s = d[c] / 365.0 if c == "age" else d[c]
        r = {"variable": c, "unit": u, "coding": code, "distinct": int(d[c].nunique())}
        if d[c].nunique() > 3:
            r.update(summary=f"{s.mean():.1f} ({s.std():.1f})",
                     neg=f"{s[d.cardio == 0].mean():.1f}", pos=f"{s[d.cardio == 1].mean():.1f}")
        else:
            top = s.value_counts(normalize=True).sort_index()
            r.update(summary=", ".join(f"{k}: {100 * v:.1f}%" for k, v in top.items()),
                     neg="", pos="")
        rows.append(r)
    pd.DataFrame(rows).to_csv(res("dataset_description.csv"), index=False)
    log(pd.DataFrame(rows).to_string(index=False))
    # tuning runtimes from the Optuna storage
    storage = "sqlite:///" + os.path.abspath(res("optuna_cardio.db")).replace("\\", "/")
    rt = []
    for n in R.BASE:
        st = optuna.load_study(study_name=f"cardio_{n}", storage=storage)
        dur = [(t.datetime_complete - t.datetime_start).total_seconds()
               for t in st.trials if t.datetime_complete and t.datetime_start]
        rt.append({"model": n, "tuning_minutes": sum(dur) / 60, "n_trials": len(st.trials)})
    rt = pd.DataFrame(rt)
    tm = pd.read_csv(res("test_metrics.csv"))[["model", "fit_seconds"]]
    rt = rt.merge(tm, on="model", how="outer")
    log(rt.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    rt.to_csv(res("runtimes.csv"), index=False)
    ver = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
           "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
           "catboost": catboost.__version__, "optuna": optuna.__version__,
           "scipy": scipy.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    json.dump(ver, open(res("versions.json"), "w"), indent=2)
    log(str(ver))


def stage_leak2():
    """Matched controls for the protocol-error scenarios: (1) the primary
    partition with percentile bounds and scaler fitted on train+test, and
    (2) random removal of the same number of records before the split as each
    label-aware cleaning scenario, so that inflation is not split variation."""
    bp = R.load_params()
    cbp = bp["CatBoost"]["params"]
    lk = pd.read_csv(res("leakage_scenarios.csv"))
    n_conflict = pd.read_csv(res("conflict_nulls.csv")).set_index("rule")["obs_conflict_n"]
    rows = []
    Xtr, Xte, ytr, yte = R.split()
    Xall = pd.concat([Xtr, Xte])
    thr = R.pct_fit(Xall)
    mtr, mte = R.pct_mask(Xtr, thr), R.pct_mask(Xte, thr)
    sc = StandardScaler().fit(Xall[np.concatenate([mtr, mte])])
    m = R.make_model("CatBoost", cbp).fit(sc.transform(Xtr[mtr]), ytr[mtr])
    pv = m.predict_proba(sc.transform(Xte[mte]))[:, 1]
    rows.append({"scenario": "Cleaning and scaling fitted on train+test (same split)",
                 "n_test": int(mte.sum()), "acc": accuracy_score(yte[mte], (pv >= 0.5).astype(int)),
                 "auc": roc_auc_score(yte[mte], pv)})
    yall = R.df["cardio"].to_numpy()
    rng = np.random.default_rng(SEED)
    for scen in lk.scenario:
        if not ("removed before the split" in scen or scen.startswith("Confident learning")):
            continue
        if scen.startswith("Near"):
            nrem = int(n_conflict["Near-identical"])
        elif scen.startswith("10-of"):
            nrem = int(n_conflict["At least 10 of 11"])
        else:
            nrem = int(round(float(scen.split("(")[1].split("%")[0]) / 100 * len(yall)))
        accs = []
        for rep in range(3):
            k = np.ones(len(yall), bool)
            k[rng.choice(len(yall), nrem, replace=False)] = False
            Xk, yk = R.X[k], R.y[k]
            a, b, ya, yb = train_test_split(Xk, yk, test_size=0.2, stratify=yk, random_state=SEED)
            P = R.prep(a, ya, b, yb)
            mm = R.make_model("CatBoost", cbp).fit(P["Xtr"], P["ytr"])
            accs.append(accuracy_score(P["yev"], mm.predict(P["Xev"])))
        rows.append({"scenario": f"Control: {nrem} random records removed before the split (3 reps)",
                     "n_test": int(len(P["yev"])), "acc": float(np.mean(accs)),
                     "acc_sd": float(np.std(accs, ddof=1))})
        log(f"    {rows[-1]['scenario']}: {rows[-1]['acc']:.4f}")
    out = pd.DataFrame(rows)
    out["inflation_pp"] = 100 * (out["acc"] - lk["acc"].iloc[0])
    log(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    out.to_csv(res("leakage_controls.csv"), index=False)


NOISE_RATES = [0.0, 0.025, 0.05, 0.10, 0.20]
NOISE_SEEDS = [0, 1, 2]
NOISE_PERM = 5


def stage_noise():
    """Validation of the label-conflict audit by controlled label-noise injection.
    Known fractions of TRAINING labels are flipped, either uniformly at random or
    preferentially near the decision boundary (weight 1 - |2p - 1| from clean
    out-of-fold XGBoost probabilities). The unchanged audit is then re-run on the
    corrupted training partition, the label-free tiers of the (clean) test records
    are rebuilt from the corrupted training neighbourhoods, tuned CatBoost is
    refitted and scored on the clean test labels, and confident learning is
    scored by how many flipped records it recovers."""
    bp = R.load_params()
    D = primary()
    tr, te = D["ids_tr"], D["ids_ev"]
    d = R.df[RAW].reset_index(drop=True)
    yall = R.df["cardio"].to_numpy()
    ytr0, yte = D["ytr"].copy(), D["yev"]
    dtr = d.iloc[tr].reset_index(drop=True)
    allref_tr = np.ones(len(tr), bool)
    ref = np.zeros(len(d), bool)
    ref[tr] = True

    def oof_xgb(y):
        o = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(D["Xtr"], y):
            o[b] = R.make_model("XGBoost", bp["XGBoost"]["params"]).fit(
                D["Xtr"][a], y[a]).predict_proba(D["Xtr"][b])[:, 1]
        return o

    p_clean = oof_xgb(ytr0)
    w_boundary = 1 - np.abs(2 * p_clean - 1) + 1e-9
    log(f"    boundary weights: mean {w_boundary.mean():.3f}")

    rows = []
    for kind in ("random", "boundary"):
        for rate in NOISE_RATES:
            if rate == 0 and kind == "boundary":
                continue                      # identical to random at rate 0
            for seed in NOISE_SEEDS:
                t1 = time.time()
                rng = np.random.default_rng(1000 + seed)
                n_flip = int(round(rate * len(ytr0)))
                if n_flip:
                    pr = None if kind == "random" else w_boundary / w_boundary.sum()
                    flip = rng.choice(len(ytr0), n_flip, replace=False, p=pr)
                else:
                    flip = np.array([], int)
                yn = ytr0.copy()
                yn[flip] = 1 - yn[flip]
                flipped = np.zeros(len(yn), bool)
                flipped[flip] = True
                # (1) audit on the corrupted training partition
                st = own_label_stats(all_counts(dtr, yn, allref_tr), yn)
                obs = {r: 100 * st[r]["conflict"].mean() for r in ("near", "k10", "k9")}
                share = 100 * st["near"]["share_incl"][st["near"]["conflict"]].mean()
                nul = {r: [] for r in obs}
                for _ in range(NOISE_PERM):
                    yp = rng.permutation(yn)
                    sp = own_label_stats(all_counts(dtr, yp, allref_tr), yp)
                    for r in obs:
                        nul[r].append(100 * sp[r]["conflict"].mean())
                # (2) label-free tiers of the clean test records
                yfull = yall.copy()
                yfull[tr] = yn
                ct = all_counts(d, yfull, ref)
                mixed_near = (ct["near"][te, 0] > 0) & (ct["near"][te, 1] > 0)
                mixed_k10 = (ct["k10"][te, 0] > 0) & (ct["k10"][te, 1] > 0)
                # (3) tuned CatBoost on corrupted labels, scored on clean test labels
                m = R.make_model("CatBoost", bp["CatBoost"]["params"]).fit(D["Xtr"], yn)
                pv = m.predict_proba(D["Xev"])[:, 1]
                acc = accuracy_score(yte, (pv >= 0.5).astype(int))
                # (4) confident learning: recovery of flipped records
                o = oof_xgb(yn)
                Pm = np.column_stack([1 - o, o])
                thr = np.array([Pm[yn == j, j].mean() for j in (0, 1)])
                above = Pm >= thr
                issue = above.any(1) & (np.where(above, Pm, -1).argmax(1) != yn)
                rows.append({
                    "kind": kind, "rate": rate, "seed": seed, "n_flip": n_flip,
                    **{f"obs_{r}": obs[r] for r in obs},
                    **{f"null_{r}": float(np.mean(nul[r])) for r in obs},
                    **{f"gap_{r}": float(np.mean(nul[r])) - obs[r] for r in obs},
                    "near_majority_share": share,
                    "test_T4_pct": 100 * mixed_near.mean(),
                    "test_mixed_k10_pct": 100 * mixed_k10.mean(),
                    "cb_test_acc_clean": acc, "cb_test_auc_clean": roc_auc_score(yte, pv),
                    "cl_flag_pct": 100 * issue.mean(),
                    "cl_recall": issue[flipped].mean() if n_flip else np.nan,
                    "cl_precision": flipped[issue].mean() if n_flip else np.nan,
                    "flipped_flag_rate_vs_clean": (issue[flipped].mean() / max(issue[~flipped].mean(), 1e-9))
                    if n_flip else np.nan})
                log(f"    {kind:8s} rate {rate:.3f} seed {seed}: gap_near "
                    f"{rows[-1]['gap_near']:.2f} gap_k10 {rows[-1]['gap_k10']:.2f} "
                    f"acc {acc:.4f} CL flags {rows[-1]['cl_flag_pct']:.1f}% "
                    f"({time.time() - t1:.0f}s)")
                pd.DataFrame(rows).to_csv(res("noise_injection_runs.csv"), index=False)
    runs = pd.DataFrame(rows)
    # rate 0 belongs to both noise types
    zero = runs[runs.rate == 0].copy()
    zero["kind"] = "boundary"
    runs2 = pd.concat([runs, zero], ignore_index=True)
    num = [c for c in runs2.columns if c not in ("kind", "rate", "seed")]
    summ = runs2.groupby(["kind", "rate"])[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    log(summ[["kind", "rate", "gap_near_mean", "gap_near_std", "gap_k10_mean", "gap_k10_std",
              "test_T4_pct_mean", "cb_test_acc_clean_mean", "cl_flag_pct_mean",
              "cl_recall_mean", "cl_precision_mean"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    summ.to_csv(res("noise_injection_summary.csv"), index=False)


STAGES = {"dup": stage_dup, "conflict": stage_conflict, "calib": stage_calib,
          "unfilt": stage_unfilt, "meta": stage_meta, "cvdiag": stage_cvdiag,
          "leak": stage_leak, "repeat": stage_repeat, "leak2": stage_leak2, "noise": stage_noise, "pairs": stage_pairs}

if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    for s in (list(STAGES)[:-1] if st == "all" else [st]):
        t0 = time.time()
        log(f"\n===== {s} =====")
        STAGES[s]()
        log(f"    [{s}] {time.time() - t0:.0f}s")

