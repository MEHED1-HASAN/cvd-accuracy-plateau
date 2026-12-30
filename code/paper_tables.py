"""
Print Tables I-IV of the paper from the stored files in results/.
The dataset is not needed.

Usage: python code/paper_tables.py
"""
import json
import os

import pandas as pd

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def rd(name, **kw):
    return pd.read_csv(os.path.join(RES, name), **kw)


def show(title, rows, cols):
    print(f"\n{title}")
    print(pd.DataFrame(rows, columns=cols).to_string(index=False))


def table1():
    te, cv, ca, rs = (rd(f).set_index("model") for f in
                      ("test_metrics.csv", "cv_results.csv", "calibration.csv", "repeat_summary.csv"))
    with open(os.path.join(RES, "bayes_best_params.json")) as f:
        tuned = json.load(f)
    rows = []
    for m in te.index:
        t, c, k, r = te.loc[m], cv.loc[m], ca.loc[m], rs.loc[m]
        auc = next((v for key, v in tuned.get(m, {}).items() if "auc" in key.lower()), None)
        rows.append([m, "--" if auc is None else f"{auc:.4f}", f"{100 * c.acc_mean:.2f} ({100 * c.acc_sd:.2f})",
                     f"{c.auc_mean:.4f}", *(f"{100 * t[x]:.2f}" for x in ("acc", "precision", "recall", "specificity", "f1")),
                     f"{t.auc:.4f}", f"{k.brier:.4f}", f"{k.cal_slope:.3f}", f"{k.cal_intercept:+.3f}",
                     f"{100 * r.acc_mean:.2f} ({100 * r.acc_sd:.2f})"])
    show("Table I", rows, ["Model", "Tuning AUC", "CV acc (SD)", "CV AUC", "Acc", "Prec", "Sens", "Spec", "F1",
                           "AUC", "Brier", "Slope", "Intercept", "Ten splits (SD)"])


def table2():
    rows = []
    g, v, d, r = (rd(f) for f in ("grid_vs_catboost.csv", "vs_catboost_primary.csv",
                                  "cv_selected_depth_test.csv", "robust_results.csv"))
    for x in g.itertuples():
        rows.append([x.model.replace("grid", "small"), x.acc, x.delta_vs_cb_pp, x.p_mcnemar_vs_cb])
    extra = ("MLP", "LR + pairwise interactions", "Spline GAM (additive LR)")
    for x in v[v.model.str.contains("default") | v.model.isin(extra)].itertuples():
        rows.append([x.model, x.acc, x.delta_pp, x.p_mcnemar])
    for x in d.itertuples():
        rows.append([x.model, x.acc, x.delta_vs_cb_pp, x.p_mcnemar])
    for x in r.iloc[1:].itertuples():
        rows.append([x.method, x.acc, x.delta_acc_vs_baseline_pp, x.mcnemar_p_vs_baseline])
    show("Table II", [[a, f"{100 * b:.2f}", f"{c:+.2f}", f"{p:.3g}"] for a, b, c, p in rows],
         ["Setting", "Acc", "Delta (pp)", "p"])


def table3():
    n_test = int(rd("leakage_scenarios.csv").n_test.iloc[0])
    nulls = rd("conflict_nulls.csv").set_index("rule").obs_conflict_pct
    rows = []

    def cells(n, errors):
        return [f"{n:,}", f"{100 * (1 - errors / n):.1f}", f"{100 * errors / n_test:.1f}"]

    for x in rd("tolerance_sensitivity.csv").itertuples():
        rows.append([f"Near-identical, {x.tolerance}", f"{x.conflict_pct_all:.1f}",
                     *cells(x.test_own_n, round(x.test_own_n * (1 - x.cb_acc_own))),
                     *cells(x.test_lf_n, round(x.test_lf_n * (1 - x.cb_acc_lf)))])
    own, free = rd("tiers_own_label.csv"), rd("tiers_label_free.csv")
    for k, rule in ((2, "At least 10 of 11"), (1, "At least 9 of 11")):
        rows.append([rule, f"{nulls[rule]:.1f}", *cells(own.n[k:].sum(), own.errors[k:].sum()),
                     *cells(free.n[k:].sum(), free.errors[k:].sum())])
    show("Table III (gain in pp)", rows, ["Rule", "All (%)", "Own n", "Own acc", "Own gain", "Free n", "Free acc", "Free gain"])


def table4():
    s, c = rd("leakage_scenarios.csv"), rd("leakage_controls.csv")
    ref = s.acc.iloc[0]
    control = {}
    for label, prefix in (("Near-identical", "Control: 6298"), ("10-of-11", "Control: 20678"),
                          ("Confident learning", "Control: 10292")):
        control[label] = c[c.scenario.str.startswith(prefix)].acc.iloc[0]
    rows = []
    for x in pd.concat([s.iloc[:1], c.iloc[:1], s.iloc[1:]]).itertuples():
        rc = next((v for k, v in control.items() if x.scenario.startswith(k)), None)
        rows.append([x.scenario, f"{x.n_test:,}", f"{100 * x.acc:.2f}", f"{100 * (x.acc - ref):+.2f}",
                     "--" if rc is None else f"{100 * (x.acc - rc):+.2f}"])
    show("Table IV", rows, ["Protocol", "n scored", "Acc", "Delta (pp)", "Delta vs random removal (pp)"])


if __name__ == "__main__":
    for t in (table1, table2, table3, table4):
        t()
