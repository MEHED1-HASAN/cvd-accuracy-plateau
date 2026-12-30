"""
Small baseline search: four hand-specified configurations per boosting model.

  search   select one configuration per model by ROC-AUC on a stratified 12%
           validation subset of the training split (early stopping, 120 rounds)
           and write results/baseline_search_params.json
  compare  refit the selected models on the training split and compare them
           with tuned CatBoost on the primary test set (default)

Usage: python code/baseline_search.py [search|compare]
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

import benchmark as R

MAX_ITER, PATIENCE = 3000, 120
CONFIGS = {
    "CatBoost": [dict(learning_rate=lr, depth=d, l2_leaf_reg=l2) for lr, d, l2 in
                 ((0.03, 8, 3.0), (0.05, 8, 3.0), (0.05, 10, 5.0), (0.03, 6, 1.0))],
    "LightGBM": [dict(learning_rate=lr, num_leaves=nl, max_depth=d, colsample_bytree=cs, reg_lambda=l2)
                 for lr, nl, d, cs, l2 in ((0.05, 48, 8, 0.8, 1.0), (0.03, 64, 10, 0.7, 2.0),
                                           (0.08, 31, 6, 0.9, 0.5), (0.05, 96, 12, 0.8, 1.0))],
    "XGBoost": [dict(learning_rate=lr, max_depth=d, subsample=ss, colsample_bytree=cs, reg_lambda=l2)
                for lr, d, ss, cs, l2 in ((0.05, 5, 0.8, 0.8, 1.0), (0.03, 7, 0.7, 0.7, 2.0),
                                          (0.08, 4, 0.9, 0.9, 0.5), (0.05, 8, 0.8, 0.8, 1.0))],
}


def fit_validated(name, p, Xf, yf, Xv, yv):
    """Fit with early stopping on validation ROC-AUC; return AUC and iterations."""
    if name == "CatBoost":
        m = CatBoostClassifier(iterations=MAX_ITER, eval_metric="AUC", random_seed=R.SEED,
                               verbose=0, allow_writing_files=False, **p)
        m.fit(Xf, yf, eval_set=(Xv, yv), early_stopping_rounds=PATIENCE, use_best_model=True)
        it = m.tree_count_
    elif name == "LightGBM":
        m = LGBMClassifier(n_estimators=MAX_ITER, random_state=R.SEED, verbose=-1, n_jobs=-1, **p)
        m.fit(Xf, yf, eval_set=[(Xv, yv)], eval_metric="auc",
              callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        it = m.best_iteration_
    else:
        m = XGBClassifier(n_estimators=MAX_ITER, tree_method="hist", eval_metric="auc",
                          early_stopping_rounds=PATIENCE, random_state=R.SEED, n_jobs=-1, **p)
        m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
        it = m.best_iteration
    return roc_auc_score(yv, m.predict_proba(Xv)[:, 1]), int(it)


def search():
    Xtr, Xte, ytr, yte = R.split()
    D = R.prep(Xtr, ytr, Xte, yte)
    Xf, Xv, yf, yv = train_test_split(D["Xtr"], D["ytr"], test_size=0.12,
                                      stratify=D["ytr"], random_state=R.SEED)
    best = {}
    for name, configs in CONFIGS.items():
        scored = []
        for p in configs:
            auc, it = fit_validated(name, p, Xf, yf, Xv, yv)
            scored.append((auc, it, p))
            print(f"    {name} {p}: AUC {auc:.4f}, {it} iterations", flush=True)
        auc, it, p = max(scored, key=lambda s: s[0])
        best[name] = {"params": {R.ITER_KEY[name]: it, **p}, "auc": auc}
    with open(R.GRID_PARAMS, "w") as f:
        json.dump(best, f, indent=2)


def compare():
    Xtr, Xte, ytr, yte = R.split()
    D = R.prep(Xtr, ytr, Xte, yte)
    z = np.load(R.out("test_predictions.npz"), allow_pickle=True)
    assert np.array_equal(z["ids"], D["ids_ev"])
    cb = (z["probs"][:, list(z["names"]).index("CatBoost")] >= 0.5).astype(int) == z["y"]
    with open(R.GRID_PARAMS) as f:
        grid = json.load(f)
    rows = []
    for n in ("XGBoost", "LightGBM", "CatBoost"):
        pv = R.make_model(n, grid[n]["params"]).fit(D["Xtr"], D["ytr"]).predict_proba(D["Xev"])[:, 1]
        c = (pv >= 0.5).astype(int) == D["yev"]
        rows.append({"model": f"{n} (grid search)", "acc": c.mean(), "n_correct": int(c.sum()),
                     "delta_vs_cb_pp": 100 * (c.mean() - cb.mean()), "p_mcnemar_vs_cb": R.mcnemar_p(c, cb)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(R.out("grid_vs_catboost.csv"), index=False)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "compare"
    if stage not in ("search", "compare"):
        sys.exit("Unknown stage. Use: search | compare")
    {"search": search, "compare": compare}[stage]()
