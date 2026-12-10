# S4. Machine-learning results

Models were trained on Sheet1 of the revised dataset ([`../S1_solubility_data/`](../S1_solubility_data/); 16 drugs,
407 points) and tested on the 24 Everolimus points as an external compound.

- **Models**: 13 regression models plus a top-3 ensemble.
- **Inputs**: T, P, CO2 density, molecular weight, melting point, and the Hansen parameters dD, dP, dH.
- **Target**: log10 of the mole-fraction solubility.

| File | Content |
| --- | --- |
| `ML_report.html` | Full ML report: findings, data revision, methods, all validations, Everolimus prediction, feature importance, applicability domain. Download it and open it in a web browser. |
| `main_run/` | Hyper-parameters tuned on random 5-fold CV (the main run) |
| `group_tuned_run/` | Hyper-parameters tuned on compound-grouped folds (GroupKFold), which rewards prediction for unseen drugs |

Each run folder contains:

- `ML_results.xlsx`: all tables. The sheets, by topic:

  | Topic | Sheets |
  | --- | --- |
  | Validation | Metrics_holdout, Metrics_repeatedCV, Stats_tests, Metrics_LOCO, LOCO_per_compound |
  | Everolimus prediction | External_metrics, External_predictions, External_PI90 |
  | Feature importance | FI_native, FI_permutation, FI_SHAP_mean_abs, FI_dropcolumn_LOCO, FI_consensus |
  | Applicability domain | AD_ranges, AD_nearest_compounds, AD_leverage_external |
- `figures/`: all figures, PNG 300 dpi.
- `summary.json`: numbers used in the report.
- `run_log.txt`: log of the run.

`main_run/` also contains:

- `semi_empirical_correlations.xlsx`: Chrastil, Mendez-Santiago-Teja, Bartle, Keshmiri and Sodeifian fits per drug.
- `figures_paper/`: figures in the style of Sodeifian et al. (2026).
