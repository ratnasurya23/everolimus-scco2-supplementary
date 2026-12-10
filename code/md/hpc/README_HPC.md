# Everolimus in scCO2 — running the MD on BRIN HPC

Everolimus + 512 EPM2 CO2, 24 state points (308.15 / 318.15 / 328.15 / 338.15 K × 120–270 bar),
solvation free energy (BAR, split into electrostatic + Lennard-Jones) as in Behjati Rad et al.,
J. Mol. Liq. 294 (2019) 111636, plus CO2 density, RDFs, coordination numbers, SDF and interaction energies.

One SLURM array task = one state point, about 41 ns of simulation on one GPU (19 λ windows).
Expected wall time per task: about 30–60 min on a modern NVIDIA GPU (A100/V100), up to about 2 h on older cards.
If 24 GPUs are free at once, everything finishes in about 1 h.

## 1. Upload and unpack

```bash
scp MD_everolimus_hpc.tar.gz <username>@<brin-hpc-login>:~/
ssh <username>@<brin-hpc-login>
tar xzf MD_everolimus_hpc.tar.gz
cd MD_everolimus
```

## 2. Create the software environment (once, about 10–20 min)

```bash
bash hpc/setup_env.sh
```

This installs OpenMM (CUDA), GROMACS 2024, pymbar, mdtraj and CoolProp from conda-forge into `MD_everolimus/env`.
If the cluster has a conda module, load it first (for example `module load miniconda`); otherwise the script fetches micromamba.

## 3. Set the partition and test the GPU

```bash
sinfo -s        # look for the GPU partition name
```

Edit the `#SBATCH --partition=` line (and `--account=` if BRIN needs one) in `hpc/run_states_gpu.slurm`
and `hpc/run_analysis.slurm`. Then test:

```bash
srun -p <gpu-partition> --gres=gpu:1 -t 00:10:00 env/bin/python -m openmm.testInstallation
```

The output must list **CUDA** as successful. If CUDA fails and `nvidia-smi` shows a CUDA 11.x driver,
change `cuda-version=12` to `cuda-version=11.8` in `hpc/environment.yml`, delete `env/` and run step 2 again.

## 4. Submit

```bash
mkdir -p logs
jid=$(sbatch --parsable hpc/run_states_gpu.slurm)
sbatch --dependency=afterany:$jid hpc/run_analysis.slurm
```

No GPU partition? Use `hpc/run_states_cpu.slurm` instead. It is much slower: allow about 2 days per state, 24 cores each.

## 5. Monitor

```bash
squeue -u $USER
tail logs/state_0.out
cat runs/progress_*.log | tail
```

Every finished step leaves a `.done` file. If a task fails or hits the time limit, resubmit only those states
(finished windows are skipped):

```bash
sbatch --array=3,17 hpc/run_states_gpu.slurm
```

## 6. Bring the results back

After the analysis job (`logs/analysis.out` ends with "wrote ... MD_results.xlsx"):

```bash
tar czf evr_md_output.tar.gz --exclude='*.cpt' --exclude='*.trr' --exclude='*.tpr' results runs
```

Copy `evr_md_output.tar.gz` (about 0.5–1 GB) to the laptop and unpack it inside
`Bantu Bu Ratna/MD_everolimus/`. The figures and the report are made from there.

## What is simulated (per state point)

| Step | Engine | Settings |
|---|---|---|
| Box | GROMACS | 1 Everolimus + 512 CO2, cubic, PBC |
| Minimisation | GROMACS | steepest descent → L-BFGS, Fmax < 100 kJ/mol/nm |
| Equilibration | GROMACS | NVT 100 ps → NPT 1 ns (sd thermostat τ 2 ps, C-rescale τ 2 ps) |
| Pure CO2 density | GROMACS | 512 CO2, NPT 1 ns (checks EPM2 against the Span–Wagner EOS) |
| 19 λ windows | OpenMM | each: L-BFGS → NVT 100 ps → NPT 1 ns → 1 ns production (2 ns for λ = 0) |

PME, 1.2 nm cut-offs, dispersion correction, 2 fs time step (bonds to H and C=O of CO2 constrained).
λ windows: charges switched off in 6 windows, then Lennard-Jones in 13 (soft-core α = 0.5).
Only the Everolimus–CO2 interactions are switched off; Everolimus's internal interactions stay unchanged.
OpenMM is used for the windows because Everolimus (about 2.5 nm long) is longer than the 1.2 nm cut-off,
and GROMACS refuses to keep the internal interactions of such a molecule unchanged with PME
("perturbed excluded pairs beyond the cut-off").
