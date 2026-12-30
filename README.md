# Explaining the Accuracy Plateau of a Public Cardiovascular Disease Dataset

Code, stored results, and supplementary material for the paper

> M. Hasan and M. Samsuzzaman, "Explaining the Accuracy Plateau of a Public Cardiovascular Disease Dataset: A Label-Ambiguity and Leakage Analysis," ICEEICT 2027.

Tuned classifiers level off at about 73% accuracy on this 70,000-record dataset. The code measures how stable that plateau is, how much of the remaining error lies in near-identical records with conflicting outcomes, and how far common protocol errors inflate accuracy.

## Contents

| Path | Contents |
|---|---|
| `code/benchmark.py` | Cleaning, split, tuning, cross-validation, held-out evaluation |
| `code/audit.py` | Label-conflict audit, replicate splits, noise injection, protocol errors, calibration |
| `code/sensitivity_checks.py` | Sensitivity to the percentile filter |
| `code/additional_checks.py` | Shared records, prevalence shift, equivalence tests, confident learning before the split |
| `code/baseline_search.py` | Small baseline search and its comparison with tuned CatBoost |
| `code/paper_tables.py` | Prints Tables I-IV of the paper from the stored results |
| `code/figures.py` | Figures of the paper and supplement |
| `results/` | Stored outputs, selected hyperparameters, predictions, tuning history, and run logs |
| `figures/` | Figures as PDF |
| `supplementary.pdf` | Tables S1-S22 and Figs. S1-S3 |

## Setup

The results were produced with Python 3.11.9.

```
pip install -r requirements.txt
```

Download `cardio_train.csv` from [Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) into `data/`.

## Running

```
python code/baseline_search.py search
python code/benchmark.py all
python code/audit.py all
python code/baseline_search.py compare
python code/additional_checks.py
python code/sensitivity_checks.py filter
python code/sensitivity_checks.py global
python code/figures.py
python code/paper_tables.py
```

The scripts write to `results/` and `figures/` and overwrite the stored files. To keep the stored files, work on a copy of the repository. Hyperparameter tuning took about 3.4 hours on an AMD Ryzen 5 5500U. Single stages can be run by name, for example `python code/audit.py calib`; each script lists its stages at the top. `figures.py` and `paper_tables.py` need only the stored results, not the dataset.

Random seeds are fixed, but the number of CPU threads can change the boosting models slightly. With 3 threads instead of the default, accuracies changed by at most about 0.2 percentage points in our check. The stored results used the default setting on a 6-core CPU.

## Where the reported numbers are

| Paper or supplement | File in `results/` |
|---|---|
| Table I | `test_metrics.csv`, `cv_results.csv`, `calibration.csv`, `repeat_summary.csv` |
| Table II | `vs_catboost_primary.csv`, `grid_vs_catboost.csv`, `robust_results.csv`, `cv_selected_depth_test.csv` |
| Table III | `conflict_nulls.csv`, `tolerance_sensitivity.csv`, `tiers_own_label.csv`, `tiers_label_free.csv` |
| Table IV | `leakage_scenarios.csv`, `leakage_controls.csv` |
| Tables S1, S2 | `dataset_description.csv`, `removal_audit_effect_sizes.csv` |
| Table S4 | `bayes_best_params.json`, `tuning_gain.csv`, `tuning_trials.csv` |
| Tables S5, S6 | `pairs_full.csv`, `repeat_summary.csv` |
| Tables S7-S10 | `conflict_nulls.csv`, `tolerance_sensitivity.csv`, `tiers_own_label.csv`, `tiers_label_free.csv` |
| Tables S11, S12 | `dup_audit.csv`, `dup_free_accuracy.csv` |
| Tables S13, S14 | `leakage_scenarios.csv`, `leakage_controls.csv`, `unfiltered_performance.csv` |
| Table S15 | `calibration.csv`, `confusion_matrices.csv` |
| Tables S16-S18 | `cv_capacity.csv`, `cv_learning_curve.csv`, `runtimes.csv` |
| Table S20 | `noise_injection_summary.csv` |
| Tables S21, S22 | `filter_sensitivity_cv.csv`, `global_preprocessing_splits.csv` |

## Notes on interpretation

- The test split is reused for the secondary analyses, which are exploratory (Section III-D of the paper).
- Values derived from label conflicts, including the files named `ceiling_*`, depend on the matching rule. They are not estimates of the Bayes error.
- `capacity_results.csv` and `learning_curve*.csv` are scored on the test split and are diagnostic only. The paper reports the cross-validated versions (`cv_capacity.csv`, `cv_learning_curve.csv`).
- The findings apply to this dataset only and are not evidence of clinical utility.
