# S2. Force field of Everolimus (OPLS-AA, built as in the reference paper)

The parameters were derived as follows:

- **Atom types and Lennard-Jones parameters**: OPLS-AA, from LigParGen.
- **Bonds and angles**: from the B3LYP/6-311G Hessian of the optimised molecule, by the Seminario method.
- **Dihedrals**: nine exocyclic dihedrals were fitted to B3LYP/6-311G scans of capped fragments.
- **Partial charges**: CHELPG, symmetrised over topologically equivalent atoms.

CO2 is the EPM2 model with the parameters of Table 2 of the reference paper. The derivation is described in
sections 2–4 of [`../Supplementary_Methods_and_MD_Results.docx`](../Supplementary_Methods_and_MD_Results.docx).

| File | Content |
| --- | --- |
| `Everolimus_OPLS-AA_parameters.xlsx` | README sheet; **Table S1** 154 bonds (k_b, r0); **Table S2** 291 angles (k_theta, theta0); **Table S3** 9 fitted dihedrals (Ryckaert-Bellemans and Fourier coefficients, RMSE); **Table S4** 151 charges (CHELPG, symmetrised; LigParGen and GAFF2 alongside), with OPLS-AA sigma and epsilon; `Torsion_scans` (216 B3LYP scan points with MM energies); `Charge_fit` (density test of the charges) |
| `Figure_S1_torsion_profiles.png` | B3LYP and OPLS-AA torsion profiles of the 9 fitted dihedrals |
| `Figure_S2_charge_fit.png` | Density test of the charges against the predicted solid density |
| `gromacs_topology/` | GROMACS files used in the MD: `EVR.itp`, `EVR_atomtypes.itp`, `EVR.gro` (Everolimus) and `co2_epm2.itp`, `co2_epm2_atomtypes.itp`, `co2.gro` (EPM2 CO2). Use `[ defaults ] 1 3 yes 0.5 0.5` (geometric combining rule, 1-4 scaled by 0.5). |
| `structure/everolimus.sdf`, `everolimus.pdb` | Starting 3-D structure (RDKit, from PubChem CID 6442177), in the atom order of the topology |
| `structure/everolimus_B3LYP_6-311G_optimised.xyz` | B3LYP/6-311G optimised geometry, from which the bond and angle parameters were taken |

The quantum-chemistry inputs and outputs are in
[`code/md/param_opls/`](../code/md/param_opls/):

- the ORCA inputs;
- the Hessian;
- the CHELPG output;
- the torsion-scan inputs, geometries and outputs (`orca/scans_out.tar.gz`);
- the LigParGen output.
