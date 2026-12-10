"""Shared settings for the Everolimus / scCO2 molecular-dynamics study.

Protocol follows Behjati Rad et al., J. Mol. Liq. 294 (2019) 111636 (valsartan in scCO2):
1 solute + 512 EPM2 CO2, PME with 1.2 nm cut-offs, 0.12 nm Fourier spacing, Langevin (sd) thermostat tau 2 ps,
barostat tau 2 ps, steepest descent + L-BFGS minimisation, NVT then NPT equilibration, BAR free energy of solvation
split into electrostatic and Lennard-Jones parts.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"

# Force field of the solute. "opls": OPLS-AA as in the paper (LigParGen atom types and LJ; bonds/angles from the
# B3LYP/6-311G Hessian; 9 dihedrals fitted to B3LYP scans; charges from CHELPG refined by Nelder-Mead against the
# density), files in forcefield/. "gaff2": the first run (GAFF2 / AM1-BCC), files in forcefield_gaff2/.
FORCEFIELD = os.environ.get("EVR_FORCEFIELD", "opls")
FF = Path(os.environ.get("EVR_FF_DIR", ROOT / ("forcefield" if FORCEFIELD == "opls" else "forcefield_gaff2")))
# [ defaults ]: OPLS-AA = geometric sigma and epsilon (comb-rule 3), 1-4 scaled by 0.5 / 0.5 (the EPM2 C-O cross
# term then becomes 0.2892 nm / 47.59 K, exactly the paper's Table 2); GAFF2 = Lorentz-Berthelot, 0.5 / 0.8333.
COMB_RULE, FUDGE_LJ, FUDGE_QQ = (3, 0.5, 0.5) if FORCEFIELD == "opls" else (2, 0.5, 0.8333)
DEFAULTS_LINE = f"1        {COMB_RULE}         yes       {FUDGE_LJ}     {FUDGE_QQ}"
FF_LABEL = "OPLS-AA (paper route)" if FORCEFIELD == "opls" else "GAFF2 / AM1-BCC"
RUNS = Path(os.environ.get("MD_RUNS", ROOT / "runs"))
RESULTS = Path(os.environ.get("MD_RESULTS", ROOT / "results"))
SDF = RESULTS / "sdf_grids"                       # 3-D CO2 density grids (sdf_<state>.npz)

TEMPS = [308.15, 318.15, 328.15, 338.15]          # K  (Bu Ratna: 308, 318, 328, 338 K)
PRESS_MPA = [12.0, 15.0, 18.0, 21.0, 24.0, 27.0]   # MPa = 120-270 bar (Bu Ratna's grid)
N_CO2 = 512
SOLUTE = "EVR"
MW_SOLUTE = 958.22                                  # g/mol, C53H83NO14
MW_CO2 = 44.0095

# lambda schedule: lambda = 0 fully coupled, 1 fully decoupled (paper's convention)
COUL = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
VDW = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
COUL_LAMBDAS = COUL + [1.0] * len(VDW)
VDW_LAMBDAS = [0.0] * len(COUL) + VDW
N_WIN = len(COUL_LAMBDAS)
N_COUL = len(COUL)            # states 0..N_COUL-1 switch charges off; N_COUL-1..end switch LJ off


def state_name(T, P):
    return f"T{T:.2f}_P{P:g}"


def eos(T, P_mpa):
    """CO2 density (kg/m3) and isothermal compressibility (1/bar) from the Span-Wagner EOS (CoolProp)."""
    import CoolProp.CoolProp as CP
    rho = CP.PropsSI("D", "T", T, "P", P_mpa * 1e6, "CO2")
    kT = CP.PropsSI("isothermal_compressibility", "T", T, "P", P_mpa * 1e6, "CO2") * 1e5
    return rho, kT
