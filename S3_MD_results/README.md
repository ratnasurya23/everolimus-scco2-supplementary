# S3. Molecular dynamics results

The system is 1 Everolimus molecule in 512 EPM2 CO2 molecules, at 308.15, 318.15, 328.15 and 338.15 K and
12, 15, 18, 21, 24 and 27 MPa (24 states). The free energy of solvation comes from BAR over 19 lambda windows, split into
electrostatic and Lennard-Jones parts.

## Files

| File | Content |
| --- | --- |
| `MD_report.html` | Full MD report: findings, method compared with the reference paper, force field, all tables and figures. Download it and open it in a web browser. |
| `MD_results.xlsx` | All numbers (sheets listed below) |
| `figures/` | All figures, PNG 300 dpi (mapping below) |
| `sdf_grids/sdf_<state>.npz` | 3-D CO2 density grids around Everolimus (spatial distribution functions), one per state. Arrays `gC`, `gO`: CO2 carbon and oxygen density relative to bulk, on a 64³ grid of 0.05 nm voxels. `edges_nm`: grid edges. `solute_xyz_nm`, `elements`, `names`, `bonds`: the reference Everolimus structure. |
| `sdf_shell_density_120bar.csv` | CO2 density next to Everolimus relative to bulk, at 12 MPa |
| `Psat_estimates.json` | Inputs of the theoretical sublimation pressures, with sources |
| `summary.json` | Run summary and the MBAR overlap matrices |
| `gaff2_first_run/` | First run with GAFF2 / AM1-BCC charges and the same protocol: `MD_results.xlsx`, `summary.json`, `report_gaff2.html` |

## Sheets of `MD_results.xlsx`

| Sheet | Content |
| --- | --- |
| README | Settings and definitions |
| Free_energy | dG_solv, dG_ele, dG_LJ by BAR, MBAR and TI per state (Table 1 of the methods document) |
| CO2_density | EPM2 CO2 density against the Span-Wagner equation of state |
| Convergence | dG_solv against simulation time, forward and reverse |
| dUdlambda_TI, BAR_per_interval | Free-energy details per lambda window |
| Structure | CO2 in the first shell, radius of gyration, SASA, contacts, interaction energies, RDF peaks |
| RDF | Site-site radial distribution functions |
| CO2_contacts_per_atom | CO2 around each Everolimus atom |
| Solubility_vs_experiment | Eq. (5) solubility against the measured values (Table 2 of the methods document) |
| Eq5_calculator | The solubility calculation with live Excel formulas. Yellow cells are inputs, including your own sublimation pressure. |
| Table4_paper_format, Table4_Psat_structure, Table4_Psat_paper_method | The comparison in the layout of Table 4 of the reference paper, with fitted and theoretical sublimation pressures |
| Psat_methods, Sublimation_pressure, Solubility_fit | Every sublimation-pressure estimate and the solubility error each gives |
| Paper_check_valsartan | The reference paper's Table 4 rebuilt from its Table 5 |
| Isotherm_shape | Change of dG_solv with pressure: needed by the data against the MD |
| Table_S1_bonds … Charge_fit | Force-field parameters, same as [`../S2_force_field/`](../S2_force_field/) |
| GAFF2_vs_OPLS | dG per state from both force fields |

## Figures of the methods document

| Figure | File in `figures/` |
| --- | --- |
| 1. dG_solv against pressure and CO2 density | `fig03_dGsolv.png` |
| 2. Electrostatic and Lennard-Jones parts | `fig04_dG_ele_LJ.png` |
| 3. Convergence (forward and reverse) | `fig02_convergence.png` (all states: `fig02b_convergence_all.png`) |
| 4. EPM2 CO2 density | `fig06_co2_density.png` |
| 5. Spatial distribution function | `fig05_sdf.png` (all temperatures: `fig05b_sdf_all_temperatures.png`) |
| 6. Radial distribution functions | `fig09_rdf.png` |
| 7. CO2 contacts per atom | `fig10_contact_map.png` |
| 8. Solubility against experiment | `fig13_solubility_vs_experiment.png` (parity: `fig14_solubility_parity.png`) |
| 9. dG change needed by the data against the MD | `fig15_dG_change_needed_vs_MD.png` |
| 10. OPLS-AA against GAFF2 | `fig19_gaff2_vs_opls.png` |
| S1, S2 | `fig17_torsion_profiles.png`, `fig18_charge_fit.png` |

Other figures:

| Topic | Files |
| --- | --- |
| Structure | `fig01_structure.png` |
| Interaction energy | `fig07_interaction_energy.png` |
| Solvation shell | `fig08_solvation_shell.png` |
| Enhancement factor | `fig11_enhancement.png` |
| Diagnostics | `fig12_diagnostics.png` |
| Sublimation-pressure methods | `fig16_Psat_methods.png` |
| Table 4 analogues | `table04*.png` |
