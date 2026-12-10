"""Nelder-Mead optimisation of the Everolimus partial charges against the solid density (paper section 3.2.3).

Paper (valsartan): B3LYP/6-311G charges as the initial guess, Nelder-Mead coupled with GROMACS, target function =
difference between simulated and experimental density; 103 molecules, every loop energy minimisation then NPT at
1 bar and 25 C; final check 1 ns NVT + 20 ns NPT.

Here (Everolimus, run on the HPC as job B):
  - target 1.18 g/cm3 (ACD/Labs prediction, the only published value; no measured density exists)
  - amorphous box of 46 molecules (6,946 atoms; the paper's box had ~6,300): insert-molecules in a large box,
    EM, NVT 600 K, NPT 600 K / 1000 bar (compression), annealing to 298.15 K, NPT 298.15 K / 1 bar
  - variables: one charge per symmetry class of atoms (116 classes; topologically equivalent atoms share a charge),
    starting from CHELPG, net charge kept at 0 by removing the mean, |change| <= 0.2 e per class
  - one evaluation: EM + 200 ps NPT (298.15 K, 1 bar) from the equilibrated box, density = mean of the last 100 ps
  - target function (rho - 1.18)^2; Nelder-Mead with the 4 candidate points of each step (reflection, expansion,
    outside and inside contraction) run side by side on 16 cores each; the initial simplex is CHELPG + 0.05 e
    on one class at a time
  - stops when |rho - 1.18| is below the evaluation noise (standard deviation of 4 repeats at the CHELPG charges),
    or at the time limit; the best point is kept
  - final check as in the paper: 1 ns NVT + 20 ns NPT with the best charges
Evaluations are cached (param_opls/charge_fit/cache.json), so a resubmitted job replays the same path and goes on.

Output: param_opls/charge_fit/result.json, history.csv, final/*.edr
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import config as C
import opls_build as B
import opls_itp as oi

OUT = C.ROOT / "param_opls" / "charge_fit"
GMX = os.environ.get("GMX") or shutil.which("gmx") or "gmx"
ENV = {k: v for k, v in dict(os.environ, GMX_MAXBACKUP="-1").items() if k != "OMP_NUM_THREADS"}
TARGET = 1.18          # g/cm3
N_MOL = 46
T_ROOM = 298.15
STEP0 = 0.05           # e, initial simplex
MAX_DQ = 0.20          # e, bound on the change of a class charge
FF_DIR = C.ROOT / "forcefield"
TIME_SCALE = 1.0       # < 1 only for a quick local test of the machinery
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
constraints     = h-bonds
"""


def sh(cmd, cwd, stdin=None):
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=ENV, input=stdin, text=True, capture_output=True)
    if r.returncode:
        (Path(cwd) / "error.log").write_text(" ".join(map(str, cmd)) + "\n" + r.stdout[-4000:] + r.stderr[-8000:])
        raise RuntimeError(f"{cmd[1]} failed in {cwd}")
    return r


def mdp_md(T, P, ps, *, npt=True, gen_vel=True, anneal=None, seed=1, dt=0.002, nstenergy=500):
    s = COMMON + f"""integrator = sd
dt = {dt}
nsteps = {int(round(ps * TIME_SCALE / dt))}
nstenergy = {nstenergy}
nstcalcenergy = 100
nstxout-compressed = 0
tc-grps = System
tau_t = 2.0
ref_t = {T}
gen_vel = {"yes" if gen_vel else "no"}
gen_temp = {T}
gen_seed = {seed}
continuation = {"no" if gen_vel else "yes"}
"""
    if npt:
        s += f"pcoupl = C-rescale\ntau_p = 2.0\nref_p = {P}\ncompressibility = 4.5e-5\n"
    if anneal:
        s += (f"annealing = single\nannealing-npoints = 2\nannealing-time = 0 {anneal[2] * TIME_SCALE}\n"
              f"annealing-temp = {anneal[0]} {anneal[1]}\n")
    return s


MDP_EM = COMMON.replace("constraints     = h-bonds\n", "") + "integrator = steep\nnsteps = 5000\nemtol = 500\n"


def topology(itp_name="EVR.itp", ff=None):
    ff = ff or FF_DIR
    return (f"[ defaults ]\n{C.DEFAULTS_LINE}\n\n#include \"{ff / 'EVR_atomtypes.itp'}\"\n#include \"{itp_name}\"\n\n"
            f"[ system ]\namorphous Everolimus\n\n[ molecules ]\n{C.SOLUTE} {N_MOL}\n")


def run(d, name, mdp, conf, threads, single_rank=False):
    """grompp + mdrun. Side-by-side evaluations use one rank with `threads` OpenMP threads; the box and the final
    check use ranks of 8 OpenMP threads (64 cores -> 8 ranks: with 64 single-thread ranks GROMACS asks for 56
    domains, which a ~4 nm box cannot hold). No pinning (the SLURM core set need not start at core 0).
    A stage whose .gro exists is complete (mdrun writes it only at the end) and is skipped on a restart."""
    if (d / f"{name}.gro").exists():
        return
    (d / f"{name}.mdp").write_text(mdp)
    sh([GMX, "grompp", "-f", f"{name}.mdp", "-c", conf, "-p", "topol.top", "-o", f"{name}.tpr", "-maxwarn", "3"], d)
    cmd = [GMX, "mdrun", "-deffnm", name, "-pin", "off"]
    omp = min(8, threads)
    cmd += ["-ntmpi", "1", "-ntomp", str(threads)] if single_rank else ["-ntmpi", str(max(1, threads // omp)),
                                                                         "-ntomp", str(omp)]
    sh(cmd, d)


def density(d, name, begin_ps):
    r = sh([GMX, "energy", "-f", f"{name}.edr", "-o", f"{name}_rho.xvg", "-b", str(begin_ps * TIME_SCALE)], d,
           stdin="Density\n0\n")
    rho = np.array([float(l.split()[1]) for l in (d / f"{name}_rho.xvg").read_text().splitlines()
                    if l and l[0] not in "#@"])
    return rho.mean() / 1000.0, rho


def build_box(threads):
    d = OUT / "box"
    if (d / "eq_room.gro").exists():
        return d / "eq_room.gro"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(FF_DIR / "EVR.itp", d / "EVR.itp")
    (d / "topol.top").write_text(topology())
    if not (d / "start.gro").exists():
        sh([GMX, "insert-molecules", "-ci", FF_DIR / "EVR.gro", "-nmol", N_MOL, "-box", "8", "8", "8",
            "-try", "500", "-seed", "2026", "-o", "start.gro"], d)
    n = int((d / "start.gro").read_text().splitlines()[1])
    assert n == N_MOL * 151, f"only {n // 151} molecules inserted"
    run(d, "em", MDP_EM, "start.gro", threads)
    run(d, "nvt_hot", mdp_md(600, 1, 100, npt=False), "em.gro", threads)
    run(d, "npt_compress", mdp_md(600, 1000, 1000, gen_vel=False), "nvt_hot.gro", threads)
    run(d, "npt_anneal", mdp_md(T_ROOM, 1000, 1000, gen_vel=False, anneal=(600, T_ROOM, 1000)), "npt_compress.gro",
        threads)
    run(d, "eq_room", mdp_md(T_ROOM, 1, 1000, gen_vel=False), "npt_anneal.gro", threads)
    rho, _ = density(d, "eq_room", 500)
    print(f"[box] {N_MOL} molecules, density after equilibration {rho:.4f} g/cm3  {time.ctime()}", flush=True)
    return d / "eq_room.gro"


class Fit:
    def __init__(self, box_gro, slots, threads):
        self.box, self.slots, self.threads = box_gro, slots, threads
        self.top = B.assemble(seminario=True, torsions=True, charges="chelpg")
        self.q0 = np.array([a["charge"] for a in self.top["atoms"]])
        self.classes = B.symmetry_classes()
        self.cache_file = OUT / "cache.json"
        self.cache = json.load(open(self.cache_file)) if self.cache_file.exists() else {}
        self.n_eval = 0
        self.free = list(range(slots))

    def charges(self, x):
        q = self.q0.copy()
        for c, dx in zip(self.classes, np.clip(x, -MAX_DQ, MAX_DQ)):
            q[c] += dx
        return q - q.mean()

    def key(self, x, seed):
        return hashlib.sha1((np.round(np.clip(x, -MAX_DQ, MAX_DQ), 6).tobytes() + bytes([seed]))).hexdigest()[:16]

    def evaluate(self, x, slot, seed=1):
        k = self.key(x, seed)
        if k in self.cache:
            return self.cache[k]["rho"]
        d = OUT / "evals" / k
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        top = json.loads(json.dumps(self.top))
        for a, q in zip(top["atoms"], self.charges(x)):
            a["charge"] = float(q)
        for sec in ("bonds", "angles", "propers", "impropers"):
            for t in top[sec]:
                t["idx"] = tuple(t["idx"])
        top["pairs"] = [tuple(p) for p in top["pairs"]]
        oi.write_itp(top, d / "EVR.itp", C.SOLUTE, B.atom_names(), C.SOLUTE, "charge-fit candidate")
        (d / "topol.top").write_text(topology())
        t0 = time.time()
        run(d, "em", MDP_EM, self.box, self.threads, single_rank=True)
        run(d, "npt", mdp_md(T_ROOM, 1, 200, seed=seed), "em.gro", self.threads, single_rank=True)
        rho, _ = density(d, "npt", 100)
        self.cache[k] = dict(rho=rho, x=list(map(float, x)), seed=seed, wall_s=time.time() - t0, time=time.ctime())
        for f in d.glob("*"):
            if f.suffix not in (".log", ".mdp"):
                f.unlink()
        return rho

    def batch(self, xs, seed=1):
        """Evaluate points side by side, one slot (16 cores) each."""
        res = [None] * len(xs)
        with ThreadPoolExecutor(self.slots) as ex:
            for start in range(0, len(xs), self.slots):
                futs = {ex.submit(self.evaluate, x, s, seed): i
                        for s, (i, x) in enumerate(list(enumerate(xs))[start:start + self.slots])}
                for f, i in futs.items():
                    res[i] = f.result()
        json.dump(self.cache, open(self.cache_file, "w"))
        self.n_eval += len(xs)
        return res


def nelder_mead(fit, x0, noise, deadline, log):
    n = len(x0)
    simplex = [np.array(x0, float)] + [np.array(x0, float) + STEP0 * np.eye(n)[i] for i in range(n)]
    rhos = fit.batch(simplex)
    f = lambda r: (r - TARGET) ** 2   # noqa: E731
    vals = [f(r) for r in rhos]
    for x, r in zip(simplex, rhos):
        log(x, r, "simplex")
    it = 0
    while time.time() < deadline:
        o = np.argsort(vals)
        simplex = [simplex[i] for i in o]
        vals = [vals[i] for i in o]
        rhos = [rhos[i] for i in o]
        if np.sqrt(vals[0]) <= noise:
            return simplex[0], rhos[0], f"converged: |rho - target| {np.sqrt(vals[0]):.4f} <= noise {noise:.4f}"
        c = np.mean(simplex[:-1], axis=0)
        w = simplex[-1]
        cand = [c + (c - w), c + 2 * (c - w), c + 0.5 * (c - w), c - 0.5 * (c - w)]   # R, E, OC, IC
        rr = fit.batch(cand)
        fr = [f(r) for r in rr]
        for x, r, lab in zip(cand, rr, ("reflect", "expand", "contract_out", "contract_in")):
            log(x, r, lab)
        if fr[0] < vals[0]:
            k = 1 if fr[1] < fr[0] else 0
        elif fr[0] < vals[-2]:
            k = 0
        elif fr[0] < vals[-1]:
            k = 2 if fr[2] <= fr[0] else 0
        else:
            k = 3 if fr[3] < vals[-1] else None
        if k is not None:
            simplex[-1], vals[-1], rhos[-1] = cand[k], fr[k], rr[k]
        else:   # shrink towards the best point
            new = [simplex[0] + 0.5 * (x - simplex[0]) for x in simplex[1:]]
            rn = fit.batch(new)
            for x, r in zip(new, rn):
                log(x, r, "shrink")
            simplex[1:], rhos[1:], vals[1:] = new, rn, [f(r) for r in rn]
        it += 1
    i = int(np.argmin(vals))
    return simplex[i], rhos[i], f"time limit after {it} iterations"


def final_check(q, threads):
    d = OUT / "final"
    tag = hashlib.sha1(np.round(np.asarray(q), 6).tobytes()).hexdigest()
    if (d / "charges.sha1").exists() and (d / "charges.sha1").read_text() != tag:
        shutil.rmtree(d)                       # finished stages belong to other charges
    d.mkdir(parents=True, exist_ok=True)
    (d / "charges.sha1").write_text(tag)
    top = B.assemble(seminario=True, torsions=True, charges=q)
    oi.write_itp(top, d / "EVR.itp", C.SOLUTE, B.atom_names(), C.SOLUTE, "best charges of the Nelder-Mead fit")
    (d / "topol.top").write_text(topology())
    box = OUT / "box" / "eq_room.gro"
    run(d, "em", MDP_EM, box, threads)
    run(d, "nvt1", mdp_md(T_ROOM, 1, 1000, npt=False), "em.gro", threads)
    run(d, "npt20", mdp_md(T_ROOM, 1, 20000, gen_vel=False, nstenergy=5000), "nvt1.gro", threads)
    rho, series = density(d, "npt20", 10000)
    blocks = np.array([b.mean() for b in np.array_split(series, 5)]) / 1000.0
    return rho, blocks.std(ddof=1) / np.sqrt(len(blocks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--nm-hours", type=float, default=13.0, help="wall time for the Nelder-Mead loop")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    box = build_box(a.threads)
    fit = Fit(box, a.slots, a.threads // a.slots)
    n = len(fit.classes)
    x0 = np.zeros(n)
    with ThreadPoolExecutor(a.slots) as ex:
        reps = list(ex.map(lambda s: fit.evaluate(x0, s, seed=s + 1), range(a.slots)))
    json.dump(fit.cache, open(fit.cache_file, "w"))
    noise = float(np.std(reps, ddof=1))
    print(f"[noise] CHELPG charges, {len(reps)} repeats: rho = {np.mean(reps):.4f} +- {noise:.4f} g/cm3 "
          f"(target {TARGET})  {time.ctime()}", flush=True)
    hist = open(OUT / "history.csv", "w", newline="")
    w = csv.writer(hist)
    w.writerow(["eval", "step", "density_gcm3", "abs_dev", "max_abs_dq_e", "time"])
    count = [0]

    def log(x, r, lab):
        count[0] += 1
        w.writerow([count[0], lab, f"{r:.5f}", f"{abs(r - TARGET):.5f}", f"{np.abs(x).max():.4f}", time.ctime()])
        hist.flush()

    deadline = t_start + a.nm_hours * 3600
    if abs(np.mean(reps) - TARGET) <= noise:
        xbest, rbest, why = x0, float(np.mean(reps)), "CHELPG charges already within the noise of the target"
    else:
        xbest, rbest, why = nelder_mead(fit, x0, noise, deadline, log)
    hist.close()
    print(f"[NM] {why}; best density {rbest:.4f} after {fit.n_eval} evaluations  {time.ctime()}", flush=True)
    q = fit.charges(xbest)
    rho_f, err_f = final_check(q, a.threads)
    print(f"[final] 1 ns NVT + 20 ns NPT: density {rho_f:.4f} +- {err_f:.4f} g/cm3  {time.ctime()}", flush=True)
    json.dump(dict(target_density=TARGET, n_molecules=N_MOL, n_classes=n, noise=noise, chelpg_repeats=reps,
                   best_density=rbest, stop=why, n_evaluations=fit.n_eval, final_density=rho_f,
                   final_density_err=err_f, charges=list(map(float, q)), chelpg=list(map(float, fit.q0)),
                   class_changes=list(map(float, np.clip(xbest, -MAX_DQ, MAX_DQ)))),
              open(OUT / "result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
