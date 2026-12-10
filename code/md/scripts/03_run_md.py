#!/usr/bin/env python
"""Run the Everolimus + 512 CO2 simulations.

For every (T, P) state point:
  eq/    GROMACS, CPU: box build -> steepest descent + L-BFGS -> NVT 100 ps -> NPT 1 ns (lambda = 0)
  co2/   GROMACS, CPU: pure CO2 (512 EPM2), NPT 1 ns -> simulated CO2 density for the EOS comparison
  lamXX/ OpenMM, GPU (CUDA on the HPC, OpenCL on a Mac): one alchemical window each (see omm_window.py):
         minimisation -> NVT 100 ps -> NPT 1 ns -> 1 ns production (2 ns for lambda = 0), as in the paper

Equilibrations run on the CPU in parallel with the lambda windows on the GPU. Finished steps leave a .done
file, so the script can be stopped and restarted.

Usage:
  python 03_run_md.py                          # temperatures x pressures from config.py
  python 03_run_md.py --press 12 15 18 21 24 27  # custom pressures (MPa)
  python 03_run_md.py --state-index 5 --platform CUDA --gpu-workers 4 --eq-threads 8   # one state (SLURM array)
  python 03_run_md.py --status
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

HERE = Path(__file__).resolve().parent
GMX = os.environ.get("GMX") or shutil.which("gmx") or shutil.which("gmx_mpi") or "gmx"
EQ_THREADS = 1
ENV = dict(os.environ, GMX_MAXBACKUP="-1", OMP_NUM_THREADS="1")
# Near-critical CO2 is up to ~0.02 /bar compressible; using that as the C-rescale coupling constant makes the box
# rescale by >1 % per step from normal pressure fluctuations of a 1700-atom box and the run blows up. The coupling
# value only sets the relaxation rate (the NPT ensemble is exact for any value), so it is capped.
KT_MAX = 1e-3  # 1/bar
LOCK = threading.Lock()
LOG = None
SLOTS: "queue.Queue[int | None]" = queue.Queue()  # GPU device index per running window


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    with LOCK:
        print(line, flush=True)
        if LOG:
            with open(LOG, "a") as fh:
                fh.write(line + "\n")


def sh(cmd, cwd, stdin=None, logfile=None):
    r = subprocess.run(cmd, cwd=cwd, env=ENV, input=stdin, text=True, capture_output=True)
    if logfile:
        Path(logfile).write_text(r.stdout[-20000:] + "\n" + r.stderr[-20000:])
    if r.returncode != 0:
        (Path(cwd) / "error.log").write_text(" ".join(map(str, cmd)) + "\n\n" + r.stdout[-5000:] + "\n" + r.stderr[-20000:])
        raise RuntimeError(f"failed in {cwd}: {Path(str(cmd[1])).name} {cmd[2] if len(cmd) > 2 else ''} (see error.log)")
    return r


# ----------------------------------------------------------------------------------------------- GROMACS eq
COMMON = """cutoff-scheme   = Verlet
pbc             = xyz
coulombtype     = PME
rcoulomb        = 1.2
vdwtype         = Cut-off
rvdw            = 1.2
DispCorr        = EnerPres
fourierspacing  = 0.12
pme-order       = 4
ewald-rtol      = 1e-5
"""


def mdp_em(integrator):
    return f"""define          = -DFLEXIBLE -DCO2_FLEXIBLE
integrator      = {integrator}
emtol           = 100.0
nsteps          = {5000 if integrator == 'steep' else 3000}
constraints     = none
{COMMON}"""


def mdp_md(T, P_bar, kT, ps, dt, *, npt, gen_vel):
    s = f"""integrator      = sd
dt              = {dt}
nsteps          = {int(round(ps / dt))}
tc-grps         = System
tau-t           = 2.0
ref-t           = {T}
ld-seed         = -1
constraints     = h-bonds
constraint-algorithm = lincs
lincs-order     = 6
nstcalcenergy   = 100
nstenergy       = 500
nstlog          = 5000
nstxout-compressed = 0
gen-vel         = {'yes' if gen_vel else 'no'}
gen-temp        = {T}
gen-seed        = -1
continuation    = {'no' if gen_vel else 'yes'}
{COMMON}"""
    if npt:
        s += f"""pcoupl          = C-rescale
pcoupltype      = isotropic
tau-p           = 2.0
ref-p           = {P_bar}
compressibility = {min(kT, KT_MAX):.4e}
"""
    return s


def topol(n_co2):
    return f"""; Everolimus ({C.FF_LABEL}) + CO2 (EPM2)
[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
{C.DEFAULTS_LINE}

#include "{C.FF}/EVR_atomtypes.itp"
#include "{C.FF}/co2_epm2_atomtypes.itp"
#include "{C.FF}/EVR.itp"
#include "{C.FF}/co2_epm2.itp"

[ system ]
Everolimus in supercritical CO2

[ molecules ]
{C.SOLUTE}   1
CO2   {n_co2}
"""


def grompp_run(d: Path, name, mdp, conf, extra=None):
    (d / f"{name}.mdp").write_text(mdp)
    cmd = [GMX, "grompp", "-f", f"{name}.mdp", "-c", conf, "-p", "topol.top", "-o", f"{name}.tpr", "-maxwarn", "2"]
    sh(cmd + (extra or []), d)
    cmd = [GMX, "mdrun", "-deffnm", name, "-ntomp", str(EQ_THREADS), "-pin", "off"]
    if not GMX.endswith("_mpi"):
        cmd += ["-ntmpi", "1"]
    sh(cmd, d)


def build_box(d: Path, T, P, n_co2):
    rho, _ = C.eos(T, P)
    # start at ~75 % of the EOS density (random insertion near liquid density fails); NPT compresses it
    vol_nm3 = (n_co2 * C.MW_CO2 + C.MW_SOLUTE) / 6.02214076e23 / (0.75 * rho * 1e3) * 1e27
    L = vol_nm3 ** (1 / 3)
    sh([GMX, "editconf", "-f", str(C.FF / "EVR.gro"), "-o", "solute_box.gro", "-box", f"{L:.4f}", "-c"], d)
    sh([GMX, "insert-molecules", "-f", "solute_box.gro", "-ci", str(C.FF / "co2.gro"), "-nmol", str(n_co2),
        "-try", "2000", "-scale", "0.45", "-seed", "1", "-o", "start.gro"], d)
    got = sum(1 for line in (d / "start.gro").read_text().splitlines()[2:-1]
              if line[5:10].strip() == "CO2" and line[10:15].strip() == "C")
    if got != n_co2:
        raise RuntimeError(f"only {got} CO2 inserted in {d}")


def run_eq(T, P, a):
    d = C.RUNS / C.state_name(T, P) / "eq"
    if (d / ".done").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _, kT = C.eos(T, P)
    (d / "topol.top").write_text(topol(a.nco2))
    build_box(d, T, P, a.nco2)
    grompp_run(d, "em1", mdp_em("steep"), "start.gro")
    grompp_run(d, "em2", mdp_em("l-bfgs"), "em1.gro")
    grompp_run(d, "nvt", mdp_md(T, P * 10, kT, a.eq_nvt, 0.002, npt=False, gen_vel=True), "em2.gro")
    grompp_run(d, "npt", mdp_md(T, P * 10, kT, a.eq_npt, 0.002, npt=True, gen_vel=False), "nvt.gro", extra=["-t", "nvt.cpt"])
    for f in d.glob("*.trr"):
        f.unlink()
    (d / ".done").write_text(f"{time.time() - t0:.0f}")
    log(f"eq   {C.state_name(T, P)} done in {(time.time() - t0) / 60:.1f} min")


def run_pure_co2(T, P, a):
    """Pure EPM2 CO2 at (T, P): validates the CO2 model density against the Span-Wagner EOS (paper Table 4)."""
    d = C.RUNS / C.state_name(T, P) / "co2"
    if (d / ".done").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    rho, kT = C.eos(T, P)
    L = ((a.nco2 * C.MW_CO2) / 6.02214076e23 / (0.75 * rho * 1e3) * 1e27) ** (1 / 3)
    (d / "topol.top").write_text(topol(a.nco2).replace(f"{C.SOLUTE}   1\n", ""))
    sh([GMX, "insert-molecules", "-ci", str(C.FF / "co2.gro"), "-nmol", str(a.nco2), "-box", f"{L:.4f}",
        "-try", "2000", "-scale", "0.45", "-seed", "2", "-o", "start.gro"], d)
    grompp_run(d, "em", mdp_em("steep"), "start.gro")
    grompp_run(d, "nvt", mdp_md(T, P * 10, kT, 50.0, 0.002, npt=False, gen_vel=True), "em.gro")
    grompp_run(d, "npt", mdp_md(T, P * 10, kT, a.co2_npt, 0.002, npt=True, gen_vel=False), "nvt.gro", extra=["-t", "nvt.cpt"])
    r = subprocess.run([GMX, "energy", "-f", "npt.edr", "-o", "density.xvg", "-b", str(a.co2_npt * 0.2)],
                       cwd=d, env=ENV, input="Density\n\n", text=True, capture_output=True)
    (d / "density.txt").write_text(r.stdout[-3000:])
    for f in d.glob("*.trr"):
        f.unlink()
    (d / ".done").write_text("ok")


# ----------------------------------------------------------------------------------------------- OpenMM windows
def run_window(T, P, k, a):
    d = C.RUNS / C.state_name(T, P) / f"lam{k:02d}"
    if (d / ".done").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [sys.executable, str(HERE / "omm_window.py"), "--T", str(T), "--P", str(P), "--k", str(k),
           "--nvt", str(a.win_nvt), "--eq", str(a.win_eq), "--prod", str(a.win_prod), "--prod0", str(a.win_prod0),
           "--sample", str(a.sample), "--platform", a.platform]
    dev = SLOTS.get()
    try:
        sh(cmd + ([] if dev is None else ["--device", str(dev)]), d, logfile=d / "window.log")
    finally:
        SLOTS.put(dev)
    log(f"win  {C.state_name(T, P)} lam{k:02d} done in {(time.time() - t0) / 60:.1f} min (gpu {dev})")


def status(states, a):
    tot = done = 0.0
    for T, P in states:
        base = C.RUNS / C.state_name(T, P)
        w_eq = a.eq_nvt + a.eq_npt
        w = a.win_nvt + a.win_eq
        tot += w_eq + (C.N_WIN - 1) * (w + a.win_prod) + w + a.win_prod0
        done += w_eq * (base / "eq" / ".done").exists()
        for k in range(C.N_WIN):
            if (base / f"lam{k:02d}" / ".done").exists():
                done += w + (a.win_prod0 if k == 0 else a.win_prod)
    return done, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temps", type=float, nargs="+", default=C.TEMPS)
    ap.add_argument("--press", type=float, nargs="+", default=C.PRESS_MPA, help="pressures in MPa")
    ap.add_argument("--nco2", type=int, default=C.N_CO2)
    ap.add_argument("--eq-nvt", type=float, default=100.0, help="ps")
    ap.add_argument("--eq-npt", type=float, default=1000.0, help="ps")
    ap.add_argument("--co2-npt", type=float, default=1000.0, help="ps, pure-CO2 density run")
    ap.add_argument("--win-nvt", type=float, default=100.0, help="ps per window")
    ap.add_argument("--win-eq", type=float, default=1000.0, help="ps NPT equilibration per window")
    ap.add_argument("--win-prod", type=float, default=1000.0, help="ps production per window")
    ap.add_argument("--win-prod0", type=float, default=2000.0, help="ps, fully coupled window (structure)")
    ap.add_argument("--sample", type=float, default=1.0, help="ps between energy samples")
    ap.add_argument("--state-index", type=int, default=None, help="run only this state of the T x P grid (0-based)")
    ap.add_argument("--eq-threads", type=int, default=1, help="OpenMP threads per GROMACS run")
    ap.add_argument("--cpu-workers", type=int, default=2)
    ap.add_argument("--gpu-workers", type=int, default=4, help="windows running at the same time (in total)")
    ap.add_argument("--ngpu", type=int, default=None,
                    help="GPUs to spread the windows over (default: from CUDA_VISIBLE_DEVICES, else 1)")
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--no-co2", action="store_true", help="skip the pure-CO2 density runs")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--long-first", action="store_true", help="start the lambda = 0 windows of equilibrated states first")
    a = ap.parse_args()
    global EQ_THREADS
    EQ_THREADS = a.eq_threads
    ENV["OMP_NUM_THREADS"] = str(a.eq_threads)

    global LOG
    C.RUNS.mkdir(parents=True, exist_ok=True)
    LOG = C.RUNS / "progress.log"
    if a.ngpu is None:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        a.ngpu = len([x for x in vis.split(",") if x.strip()]) or 1
    for i in range(a.gpu_workers):
        SLOTS.put(i % a.ngpu if a.platform in ("CUDA", "OpenCL") else None)
    states = [(T, P) for T in a.temps for P in a.press]
    if a.state_index is not None:
        states = [states[a.state_index]]
        LOG = C.RUNS / f"progress_{C.state_name(*states[0])}.log"
    if a.status:
        d, t = status(states, a)
        print(f"{d / 1000:.1f} / {t / 1000:.1f} ns simulated ({100 * d / t:.1f} %)")
        return
    (C.RUNS / "settings.txt").write_text(repr(vars(a)) + "\n")
    log(f"start: {len(states)} states x {C.N_WIN} windows, {a.gpu_workers} windows at a time on {a.ngpu} GPU(s)")

    failures = []
    with ThreadPoolExecutor(a.cpu_workers) as cpu, ThreadPoolExecutor(a.gpu_workers) as gpu:
        eq_f = {cpu.submit(run_eq, T, P, a): (T, P) for T, P in states}
        co2_f = [] if a.no_co2 else [cpu.submit(run_pure_co2, T, P, a) for T, P in states]
        win_f = {}
        if a.long_first:   # restart: the fully coupled windows (2x longer) go first, so they do not finish last
            for T, P in states:
                if (C.RUNS / C.state_name(T, P) / "eq" / ".done").exists():
                    win_f[gpu.submit(run_window, T, P, 0, a)] = (T, P, 0)
        for f in as_completed(eq_f):
            T, P = eq_f[f]
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                failures.append(str(e))
                log(f"FAILED eq {C.state_name(T, P)}: {e}")
                continue
            for k in range(C.N_WIN):
                if (T, P, k) not in win_f.values():
                    win_f[gpu.submit(run_window, T, P, k, a)] = (T, P, k)
        for f in as_completed(win_f):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                failures.append(str(e))
                log(f"FAILED window {win_f[f]}: {e}")
            d, t = status(states, a)
            log(f"progress {100 * d / t:.1f} %")
        for f in co2_f:
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                failures.append(str(e))
                log(f"FAILED pure CO2: {e}")
    log(f"finished, {len(failures)} failures")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
