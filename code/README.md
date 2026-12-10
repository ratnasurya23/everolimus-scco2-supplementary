# Code

- [`md/`](md/): MD pipeline, from the structure to the force field, the simulations, the analysis and the report.
- [`ml/`](ml/): ML pipeline, from the dataset revision to the models, the validation and the report.

The data folders `S1`–`S4` hold the published outputs. Re-running the code writes new outputs inside `code/`, unless
you point it at the data folders as described below.

## MD (`md/`)

| Folder | Content |
| --- | --- |
| `build/` | Starting structure of Everolimus |
| `forcefield/` | GROMACS topology used in the MD (OPLS-AA Everolimus, EPM2 CO2); same files as `S2_force_field/gromacs_topology/` |
| `forcefield_gaff2/` | Topology of the first (GAFF2) run |
| `param_opls/` | OPLS-AA parametrisation (details below) |
| `scripts/` | Pipeline, numbered in the order of use (list below) |
| `hpc/` | SLURM job scripts (BRIN HPC), conda environment (`environment.yml`, `setup_env.sh`) and instructions (`README_HPC.md`) |

`param_opls/` holds:

- the LigParGen output (`ligpargen/`);
- the ORCA inputs, optimised geometry, Hessian and CHELPG output (`orca/full/`);
- the fragment torsion-scan inputs and geometries (`orca/scans/`), with their outputs in `orca/scans_out.tar.gz`;
- the Seminario and torsion fits;
- the charge-test data (`charge_fit/`).

The scripts:

| Script | Step | Where it runs |
| --- | --- | --- |
| `01_build_everolimus.py` | 3-D structure (RDKit) | Local |
| `09_opls_prep.py` | LigParGen mapping, capped fragments, ORCA inputs | Local |
| `hpc/jobA_orca.slurm` | B3LYP/6-311G optimisation, Hessian, CHELPG, 216 scan points | HPC |
| `10_seminario.py` | Bond and angle constants from the Hessian | Local |
| `11_torsion_fit.py` | Fit of the 9 dihedrals (first run `tar xzf orca/scans_out.tar.gz` inside `param_opls/`) | Local |
| `12_build_opls_itp.py` | Final topology | Local |
| `13_charge_fit.py` / `hpc/jobB_charge_fit.slurm` | Density test of the charges | HPC |
| `03_run_md.py` / `hpc/run_all.slurm` | 24 states: GROMACS equilibration, pure CO2, 19 OpenMM lambda windows | HPC; raw output in `runs/`, not included |
| `04_analyze.py` | BAR/MBAR/TI, structure, RDF, SDF | Writes `results/` |
| `05_figures.py` | Figures | Local |
| `06a_psat_estimates.py` | Theoretical sublimation pressure (needs ugropy 3.2.6) | Local |
| `06_solubility.py` | Solubility against experiment | Local |
| `06b_excel_calculator.py` | Excel calculator sheet | Local |
| `08_sdf_render.py` | SDF pictures (PyMOL) | Local |
| `14_param_tables.py` | Tables S1–S4, Figures S1–S2, GAFF2 comparison | Local |
| `07_report.py` | `report.html` | Local |

`02_parametrize.sh` builds the GAFF2 parameters of the first run. To redo that run, set `EVR_FORCEFIELD=gaff2`.

**Paths.**

- **Settings**: all are in `scripts/config.py`.
- **Results**: written to `md/results/` by default. To work on the published results instead, for example to re-run
  steps 05–08 and 14 without the raw trajectories, set `MD_RESULTS` to the `S3_MD_results` folder:

  ```bash
  cd code/md/scripts
  MD_RESULTS=../../../S3_MD_results python 06_solubility.py
  ```

- **Inputs from other folders**: the measured solubilities are read from `S1_solubility_data/`. The GAFF2 comparison
  reads `S3_MD_results/gaff2_first_run/`; set `MD_RESULTS_GAFF2` to use another folder.
- **HPC jobs**: submit them from the `code/md` folder, for example `sbatch hpc/run_all.slurm`. The job scripts say
  "MD_everolimus folder", which was this folder's original name.

## ML (`ml/`)

Use Python 3.12 with the versions in `requirements.txt`.

```bash
cd code/ml
pip install -r requirements.txt
python make_revised_excel.py      # rebuilds S1_solubility_data/results_10mey_dataset_revised.xlsx from the original .xls (needs LibreOffice)
./run.sh                          # main run, about 20 minutes  -> code/ml/results/
./run.sh --tuning group           # compound-grouped tuning     -> code/ml/results_group_tuned/
python paper_figures.py           # semi-empirical correlations and paper-style figures (after run.sh)
python make_report.py             # report.html
```

The published outputs of these runs are in `S4_ML_results/`:

- `main_run/` comes from `results/`;
- `group_tuned_run/` comes from `results_group_tuned/`;
- `ML_report.html` comes from `report.html`.

`run.sh` uses the OpenMP runtime bundled with scikit-learn on macOS when Homebrew's libomp is missing.
