# Supplementary data: solubility of Everolimus in supercritical CO2 (molecular dynamics and machine learning)

This repository holds the supplementary data for a study of the solubility of Everolimus
(C53H83NO14, 958.22 g/mol, PubChem CID 6442177) in supercritical CO2 at 308.15–338.15 K and 12–27 MPa.
The computational part has two approaches:

- **Molecular dynamics (MD)** with alchemical free-energy calculations, following Behjati Rad et al. [1]. It gives the
  solvation free energy of Everolimus at 24 states, the solubility through Eq. (5) of [1], and the solvation structure.
- **Machine learning (ML)**: 13 regression models and a top-3 ensemble, trained on measured solubilities of 16 other
  drugs in scCO2 and tested on Everolimus as an unseen compound.

The paper citation will be added on publication.

## Contents

| Item | Location |
| --- | --- |
| Extended methods and MD results (Tables 1–2, Figures 1–10) | [`Supplementary_Methods_and_MD_Results.docx`](Supplementary_Methods_and_MD_Results.docx) |
| **S1** Solubility dataset (16 drugs + Everolimus), original and revised | [`S1_solubility_data/`](S1_solubility_data/) |
| **S2** Everolimus OPLS-AA force field: Tables S1–S4, Figures S1–S2, GROMACS topology, structures | [`S2_force_field/`](S2_force_field/) |
| **S3** MD results: free energies, CO2 density, structure, solubility, all figures, report | [`S3_MD_results/`](S3_MD_results/) |
| **S4** ML results: validation, Everolimus prediction, feature importance, applicability domain, report | [`S4_ML_results/`](S4_ML_results/) |
| Code to reproduce the MD and ML results | [`code/`](code/) |

Each folder has its own README listing its files.

**Reports.** The two HTML reports give the full results with all tables and figures:
[`S3_MD_results/MD_report.html`](S3_MD_results/MD_report.html) and
[`S4_ML_results/ML_report.html`](S4_ML_results/ML_report.html). GitHub shows HTML files as source code, so download
them and open them in a web browser.

## Main results

**MD** (OPLS-AA force field built as in [1], EPM2 CO2, 1 Everolimus + 512 CO2, 24 states)

- The solvation free energy ranges from -88.1 kJ/mol (338.15 K, 12 MPa) to -148.2 kJ/mol (308.15 K, 18 MPa).
  About 76 % of it is Lennard-Jones (dispersion). It follows the CO2 density, and becomes 8.3 kJ/mol less negative per
  10 K at equal density.
- Precision: BAR error 0.6–0.8 kJ/mol. BAR, MBAR and TI agree within 2.2 kJ/mol.
- CO2 forms a continuous shell around the molecule (39–63 CO2 molecules in the first shell). The shell is densest at
  the 2-hydroxyethyl tail, the methoxy groups and the carbonyl oxygens.
- Solubility from Eq. (5) with a fitted sublimation pressure has an AARD of 371 % against the measurements
  (median 99 %). The simulated solubility rises much more steeply with pressure than measured. The Poynting term for a
  molecule this large, and the CO2 model near the critical point, explain most of the gap.
- A first run with GAFF2 / AM1-BCC charges gave a solvation free energy 8.8 kJ/mol more negative on average, with the
  same trends.

**ML** (16 training drugs, 407 points; Everolimus as external test)

- On a random hold-out, interpolation within known compounds is excellent: Gaussian Process R² = 0.991 on log10 y,
  AARD 13.7 %.
- A compound the models have never seen is much harder. Leave-one-compound-out gives R² = -0.46 and AARD 443 %
  for the best model (Extra Trees).
- For Everolimus the closest model is CatBoost: RMSE 0.39 log units, AARD 138 %, 46 % of points within a factor of 2.
  With hyper-parameters tuned on compound-grouped folds, AdaBoost reaches AARD 47 %.
- Everolimus lies outside the training domain: its molecular weight and Hansen dH are well above every training drug.
  So the ML prediction is an extrapolation.

## Software

| Task | Software |
| --- | --- |
| Quantum chemistry | ORCA 6.1.1 |
| OPLS-AA atom types and Lennard-Jones parameters | LigParGen |
| Equilibration and CO2 density | GROMACS 2024.5 |
| Alchemical windows | OpenMM 8.6.1 |
| Free-energy estimators | pymbar 4.2.0 |
| Structural analysis | MDTraj 1.11.1 |
| CO2 equation of state | CoolProp |
| Machine learning | scikit-learn, CatBoost, XGBoost, LightGBM, SHAP, Optuna |

Versions are listed in section 1 of the methods document. The environments are defined in
[`code/md/hpc/environment.yml`](code/md/hpc/environment.yml) (MD) and
[`code/ml/requirements.txt`](code/ml/requirements.txt) (ML, exact versions).

## Not included

These were left out because of their size. They are available from the authors on request.

- Raw MD output: trajectories and per-window energies, about 470 MB for OPLS-AA and 480 MB for GAFF2.
- The large ORCA output files: the full-molecule optimisation and frequency runs, about 20 MB. Included are the
  inputs, the optimised geometry, the Hessian, the CHELPG output and all torsion-scan outputs.
- Cached ML models, about 140 MB. Re-running the ML pipeline rebuilds them in about 20 minutes.

## Reference

[1] H. Behjati Rad, J. Karimi Sabet, F. Varaminian, Determination of valsartan solubility in supercritical carbon
dioxide: experimental measurement and molecular dynamics simulation, J. Mol. Liq. 294 (2019) 111636.
https://doi.org/10.1016/j.molliq.2019.111636
