"""Sensitivity of the results to the percentile filter (tuned XGBoost).

  filter  percentile-filter sensitivity by 5-fold CV on the training split;
          every validation record is scored, with values clipped to the
          training-fold bounds, so all settings use the same records
  global  percentile filter and scaler fitted on all data before the split
          versus on the training split only, over 30 split seeds

Usage: python code/sensitivity_checks.py filter|global
"""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
import benchmark as R

P = R.load_params()["XGBoost"]["params"]
stage = sys.argv[1]


def bounds(X, tail):
    return {c: np.percentile(X[c], [tail, 100 - tail]) for c in R.PCT_COLS}


def clip(X, b):
    X = X.copy()
    for c, (lo, hi) in b.items():
        X[c] = X[c].clip(lo, hi)
    return X


def fit_score(Xa, ya, Xb, yb):
    sc = StandardScaler().fit(Xa)
    m = R.make_model("XGBoost", P).fit(sc.transform(Xa), ya)
    return float((m.predict(sc.transform(Xb)) == yb).mean())


rows = []
if stage == "filter":
    X, _, y, _ = R.split()
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=43).split(X, y), 1):
        Xa, Xb, ya, yb = X.iloc[a], X.iloc[b], y.iloc[a], y.iloc[b]
        for tail in (0, 0.1, 0.5, 1.0, 2.5):
            bd = bounds(Xa, tail)
            keep = R.pct_mask(Xa, bd)
            rows.append({"fold": k, "tail_pct": tail, "removed_pct": 100 * (~keep).mean(),
                         "acc": fit_score(Xa[keep], ya[keep], clip(Xb, bd), yb)})
    d = pd.DataFrame(rows)
    s = d.groupby("tail_pct").agg(removed_pct=("removed_pct", "mean"), acc_mean=("acc", "mean"),
                                  acc_sd=("acc", "std")).reset_index()
    s.to_csv(R.out("filter_sensitivity_cv.csv"), index=False)
    print(s.to_string())
else:
    keep = R.pct_mask(R.X, R.pct_fit(R.X))
    Xg, yg = R.X[keep], R.y[keep]
    for s in [42] + list(range(1, 30)):
        D = R.prep(*[t for i in (0,) for t in (lambda q: (q[0], q[2], q[1], q[3]))(
            train_test_split(R.X, R.y, test_size=0.2, stratify=R.y, random_state=s))])
        m = R.make_model("XGBoost", P).fit(D["Xtr"], D["ytr"])
        ok = float((m.predict(D["Xev"]) == D["yev"]).mean())
        a, b, ya, yb = train_test_split(Xg, yg, test_size=0.2, stratify=yg, random_state=s)
        sc = StandardScaler().fit(Xg)
        g = R.make_model("XGBoost", P).fit(sc.transform(a), ya)
        rows.append({"seed": s, "train_fitted": ok,
                     "global_fitted": float((g.predict(sc.transform(b)) == yb).mean())})
    d = pd.DataFrame(rows)
    d.to_csv(R.out("global_preprocessing_splits.csv"), index=False)
    df = 100 * (d.global_fitted - d.train_fitted)
    print(d.head(12).to_string()); print((100 * d.iloc[:, 1:]).agg(["mean", "std", "min", "max"]))
    print("mean diff", df.mean(), "se", df.std() / len(df) ** .5)
