"""Additional checks (no model is re-tuned):
(1) accuracy on test records with and without a near-identical training record
(2) prevalence shift caused by the domain rules
(3) TOST of the additional model families against CatBoost
(4) confident learning applied to all data before the split
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import benchmark as R
import audit as V

out = {}
# (1) near-identical shared records
D = V.primary()
d = R.df[R.RAW]
yall = R.df["cardio"].to_numpy()
ref = np.zeros(len(d), bool)
ref[D["ids_tr"]] = True
c = V.all_counts(d, yall, ref)
te = D["ids_ev"]
z = np.load(R.out("test_predictions.npz"), allow_pickle=True)
assert np.array_equal(z["ids"], te)
cb = (z["probs"][:, list(z["names"]).index("CatBoost")] >= 0.5).astype(int) == z["y"]
near = c["near"][te].sum(1) > 0
out["near_shared_n"] = int(near.sum())
out["acc_shared"] = cb[near].mean()
out["acc_not_shared"] = cb[~near].mean()

# (2) prevalence shift of the domain rules
raw = R.df_raw
keep = R.DOMAIN_KEEP.to_numpy()
out["prev_raw"] = raw["cardio"].mean()
out["prev_kept"] = raw["cardio"][keep].mean()
out["prev_removed"] = raw["cardio"][~keep].mean()
out["removed_frac"] = (~keep).mean()

# (3) TOST for additional families
vs = pd.read_csv(R.out("vs_catboost_primary.csv")).set_index("model")
for m in ("MLP", "LR + pairwise interactions", "Spline GAM (additive LR)", "LogReg (default)"):
    out[f"tost_{m}"] = vs.loc[m, "p_tost"]
    out[f"acc_{m}"] = vs.loc[m, "acc"]

# (4) confident learning on all data before the split (same procedure as stage_leak)
bp = R.load_params()
cbp = bp["CatBoost"]["params"]
Xall = R.X.to_numpy()
oof = np.zeros(len(yall))
for a, b in StratifiedKFold(5, shuffle=True, random_state=R.SEED).split(Xall, yall):
    oof[b] = R.make_model("CatBoost", cbp).fit(Xall[a], yall[a]).predict_proba(Xall[b])[:, 1]
Pm = np.column_stack([1 - oof, oof])
t = np.array([Pm[yall == j, j].mean() for j in (0, 1)])
above = Pm >= t
issue = above.any(1) & (np.where(above, Pm, -1).argmax(1) != yall)
k = ~issue
a, b, ya, yb = train_test_split(R.X[k], R.y[k], test_size=0.2, stratify=R.y[k], random_state=R.SEED)
P = R.prep(a, ya, b, yb)
m = R.make_model("CatBoost", cbp).fit(P["Xtr"], P["ytr"])
pv = m.predict_proba(P["Xev"])[:, 1]
ths = np.linspace(0.01, 0.99, 197)
accs = [accuracy_score(P["yev"], (pv >= th).astype(int)) for th in ths]
out.update(cl_removed=int(issue.sum()), cl_n_test=len(P["yev"]), cl_prev_test=P["yev"].mean(),
           cl_acc_05=accuracy_score(P["yev"], (pv >= 0.5).astype(int)), cl_auc=roc_auc_score(P["yev"], pv),
           cl_best_acc=max(accs), cl_best_thr=ths[int(np.argmax(accs))],
           cl_frac_extreme=float(np.mean((pv < 0.1) | (pv > 0.9))))
for k_, v in out.items():
    print(f"{k_}: {v:.4f}" if isinstance(v, float) else f"{k_}: {v}")
pd.Series(out).to_csv(R.out("additional_checks.csv"))
