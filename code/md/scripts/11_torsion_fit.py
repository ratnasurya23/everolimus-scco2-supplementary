"""Dihedral force constants from B3LYP/6-311G torsion scans of fragments (paper section 3.2.2, Table S3, Fig. 3).

For each of the 9 exocyclic dihedrals, 24 constrained optimisations of an H-capped fragment (job A,
param_opls/orca/scans/<label>/pNN.out) give E_QM(phi). The MM energy of the same fragment at the same geometries,
E_MM0(phi), is computed with OpenMM from the parent OPLS topology (LigParGen + Seminario bonds/angles + CHELPG charges)
with the scanned dihedral term switched off. A Ryckaert-Bellemans series (GROMACS funct 3, C0..C5: the six-term
cosine series of the paper) is fitted by weighted least squares to E_QM - E_MM0; C0 is set so that the term's
minimum is 0. Weights exp(-E_QM / KT_FIT), KT_FIT = 10 kJ/mol (about 4 RT at 300 K): the other rotatable dihedrals
of each fragment are held at their parent values, so some angles push the rotating group into steric clashes or
intramolecular hydrogen bonds that the point-charge model over- or under-estimates by tens of kJ/mol; unweighted,
those inaccessible points dominate the fit and spoil the low-energy region the simulation samples.
RMSEs: over the accessible points (E_QM <= E_ACC = 25 kJ/mol) and over all points; MM curves are shifted onto the
QM points by their mean offset over the accessible points.

Fragment topology: the parent's terms among kept atoms; each cap H takes the parameters of a hydrogen already on
the same carbon (generic OPLS C-H values when there is none) and an equal share of the charge that keeps the
fragment neutral; 1-4 pairs from the fragment's own bonds.

Output: param_opls/torsion_fit.json, param_opls/torsion_fit.csv, param_opls/torsion_profiles.png
"""
import csv
import json
import re
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

import config as C
import opls_build as B
import opls_itp as oi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

P = C.ROOT / "param_opls"
SC = P / "orca" / "scans"
EH = 2625.4996394799
MIN_POINTS = 18
KT_FIT = 10.0       # kJ/mol, Boltzmann-like fit weights exp(-E_QM / KT_FIT)
E_ACC = 25.0        # kJ/mol above the scan minimum: "accessible" points for the RMSE


def read_point(label, p):
    out = SC / label / f"p{p:02d}.out"
    if not out.exists():
        return None
    t = out.read_text(errors="ignore")
    if "ORCA TERMINATED NORMALLY" not in t or "THE OPTIMIZATION HAS CONVERGED" not in t:
        return None
    e = float(re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", t)[-1])
    blk = t.split("CARTESIAN COORDINATES (ANGSTROEM)")[-1].split("\n")[2:]
    X = []
    for line in blk:
        f = line.split()
        if len(f) != 4:
            break
        X.append([float(v) for v in f[1:]])
    return e * EH, np.array(X) / 10.0


def dihedral_deg(X, q):
    p0, p1, p2, p3 = (X[i] for i in q)
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def fragment_topology(parent, meta):
    kept = meta["parent_atoms"]
    nk = len(kept)
    idx = {p: i for i, p in enumerate(kept)}
    removed_by = {}
    for n, cp in enumerate(meta["caps"]):
        removed_by.setdefault(cp["removed"], []).append((cp["kept"], nk + n))
    nbr = {i: set() for i in range(len(parent["atoms"]))}
    for b in parent["bonds"]:
        i, j = b["idx"]
        nbr[i].add(j)
        nbr[j].add(i)
    hyd = {i for i, a in enumerate(parent["atoms"]) if a["mass"] < 2.0}

    def sibling(a, b):
        hs = sorted(h for h in nbr[a] if h in hyd and h != b)
        return hs[0] if hs else None

    find = {sec: {} for sec in ("bonds", "angles", "propers", "impropers")}
    for sec in find:
        for t in parent[sec]:
            find[sec][t["idx"]] = t
            find[sec][t["idx"][::-1]] = t

    frag = {"atomtypes": parent["atomtypes"], "atoms": [], "bonds": [], "angles": [], "propers": [],
            "impropers": [], "pairs": []}
    hc_type = next(a["type"] for i, a in enumerate(parent["atoms"])
                   if i in hyd and any(parent["atoms"][j]["mass"] > 11 for j in nbr[i]))
    for p in kept:
        frag["atoms"].append(dict(parent["atoms"][p]))
    for cp in meta["caps"]:
        s = sibling(cp["kept"], cp["removed"])
        frag["atoms"].append(dict(type=parent["atoms"][s]["type"] if s is not None else hc_type, name="HX",
                                  charge=0.0, mass=1.008))
    qk = sum(a["charge"] for a in frag["atoms"][:nk])
    for n in range(len(meta["caps"])):
        frag["atoms"][nk + n]["charge"] = -qk / len(meta["caps"])

    for sec in ("bonds", "angles", "propers", "impropers"):
        for t in parent[sec]:
            new, swap = [], None
            for x in t["idx"]:
                if x in idx:
                    new.append(idx[x])
                elif x in removed_by and len(removed_by[x]) == 1 and swap is None and removed_by[x][0][0] in t["idx"]:
                    a, c = removed_by[x][0]
                    new.append(c)
                    swap = (x, a)
                else:
                    new = None
                    break
            if new is None:
                continue
            t2 = dict(t, idx=tuple(new))
            if swap is not None:
                b, a = swap
                s = sibling(a, b)
                src = None
                if s is not None:
                    src = find[sec].get(tuple(s if x == b else x for x in t["idx"]))
                sp3 = len(nbr[a]) == 4
                if src is not None:
                    t2 = dict(src, idx=tuple(new))
                elif sec == "bonds":
                    t2.update(b0=0.1090, kb=284512.0)
                elif sec == "angles":
                    t2.update(th0=109.5 if sp3 else 120.0, kth=313.8 if sp3 else 292.88)
                elif sec == "propers":
                    t2.update(funct=3, par=[0.6276, 1.8828, 0.0, -2.5104, 0.0, 0.0] if sp3 else [0.0] * 6)
            frag[sec].append(t2)
    n = len(frag["atoms"])
    adj = [set() for _ in range(n)]
    for b in frag["bonds"]:
        i, j = b["idx"]
        adj[i].add(j)
        adj[j].add(i)
    for i in range(n):                                   # 1-4 pairs from the fragment graph
        d = {i: 0}
        front = [i]
        for step in (1, 2, 3):
            front = [y for x in front for y in adj[x] if y not in d]
            for y in front:
                d[y] = step
        frag["pairs"] += [(i, j) for j, s in d.items() if s == 3 and j > i]
    return frag


def mm_energies(frag, geoms, zero_dihedral=None, rb=None):
    f = json.loads(json.dumps(frag))
    for d in f["propers"]:
        d["idx"] = tuple(d["idx"])
    if zero_dihedral is not None:
        q = tuple(zero_dihedral)
        hit = [d for d in f["propers"] if d["idx"] in (q, q[::-1])]
        if hit:
            hit[0]["par"] = list(rb) if rb is not None else [0.0] * 6
            hit[0]["funct"] = 3
        elif rb is not None:
            f["propers"].append(dict(idx=q, funct=3, par=list(rb)))
    w = Path(tempfile.mkdtemp(prefix="frag_"))
    oi.write_atomtypes(f, w / "at.itp", "fragment")
    oi.write_itp(f, w / "frag.itp", "FRG", [f"A{i}" for i in range(len(f["atoms"]))], "FRG", "fragment")
    (w / "frag.top").write_text(f"[ defaults ]\n1 3 yes 0.5 0.5\n#include \"at.itp\"\n#include \"frag.itp\"\n"
                                "[ system ]\nfragment\n[ molecules ]\nFRG 1\n")
    top = app.GromacsTopFile(str(w / "frag.top"))
    system = top.createSystem(nonbondedMethod=app.NoCutoff)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    E = []
    for X in geoms:
        ctx.setPositions(X * u.nanometer)
        E.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    return np.array(E)


def rb_energy(rb, phi_deg):
    c = np.cos(np.radians(phi_deg) - np.pi)
    return sum(rb[n] * c ** n for n in range(6))


def main():
    meta = json.load(open(P / "fragments.json"))
    parent = B.assemble(seminario=True, torsions=False, charges="chelpg")
    results = []
    for m in meta:
        pts = [(p, read_point(m["label"], p)) for p in range(24)]
        pts = [(p, r) for p, r in pts if r is not None]
        if len(pts) < MIN_POINTS:
            print(f"  {m['label']:13s} only {len(pts)} converged points - skipped")
            continue
        fq = m["fragment_dihedral"]
        geoms = [r[1] for _, r in pts]
        assert len(geoms[0]) == m["n_atoms"], (m["label"], len(geoms[0]))
        phi = np.array([dihedral_deg(X, fq) for X in geoms])
        eqm = np.array([r[0] for _, r in pts])
        eqm -= eqm.min()
        frag = fragment_topology(parent, m)
        emm0 = mm_energies(frag, geoms, zero_dihedral=fq)
        emm_lpg = mm_energies(frag, geoms)
        y = eqm - emm0
        psi = np.radians(phi) - np.pi
        A = np.column_stack([np.ones_like(psi)] + [np.cos(psi) ** n for n in range(1, 6)])
        sw = np.sqrt(np.exp(-eqm / KT_FIT))
        coef = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        use = eqm <= E_ACC
        grid = np.arange(-180.0, 180.0, 0.5)
        rb = [0.0] + list(coef[1:])
        rb[0] = -float(rb_energy(rb, grid).min())
        emm_fit = emm0 + rb_energy(rb, phi)

        def rmse(e, sel=None):
            sel = use if sel is None else sel
            d = (e - e[use].mean()) - (eqm - eqm[use].mean())
            return float(np.sqrt(np.mean(d[sel] ** 2)))

        def align(e):
            return e - (e[use] - eqm[use]).mean()

        lpg_term = [d["par"] for d in frag["propers"] if tuple(d["idx"]) in (tuple(fq), tuple(fq[::-1]))]
        results.append(dict(label=m["label"], parent_dihedral=m["parent_dihedral"], elements=m["elements"],
                            n_points=len(pts), n_accessible=int(use.sum()), kT_fit=KT_FIT, E_acc=E_ACC,
                            accessible=use.tolist(), rb=rb, rb_ligpargen=lpg_term[0] if lpg_term else None,
                            rmse_ligpargen=rmse(emm_lpg), rmse_fit=rmse(emm_fit),
                            rmse_all_ligpargen=rmse(emm_lpg, np.ones_like(use)),
                            rmse_all_fit=rmse(emm_fit, np.ones_like(use)),
                            phi=phi.tolist(), E_QM=eqm.tolist(), E_MM0=align(emm0).tolist(),
                            E_MM_ligpargen=align(emm_lpg).tolist(), E_MM_fit=align(emm_fit).tolist()))
        print(f"  {m['label']:13s} {len(pts):2d} points ({use.sum():2d} <= {E_ACC:.0f} kJ/mol)  RMSE vs B3LYP there: "
              f"LigParGen {rmse(emm_lpg):5.2f} -> fitted {rmse(emm_fit):5.2f} kJ/mol (all points "
              f"{rmse(emm_lpg, np.ones_like(use)):5.2f} -> {rmse(emm_fit, np.ones_like(use)):5.2f})   "
              f"RB C0..C5 = {' '.join(f'{c:8.3f}' for c in rb)}")
    json.dump(results, open(P / "torsion_fit.json", "w"), indent=1)
    with open(P / "torsion_fit.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dihedral", "atoms (1-based)", "elements", "C0", "C1", "C2", "C3", "C4", "C5",
                    "RMSE_accessible_LigParGen_kJmol", "RMSE_accessible_fit_kJmol", "RMSE_all_LigParGen_kJmol",
                    "RMSE_all_fit_kJmol", "points", "points_accessible"])
        for r in results:
            w.writerow([r["label"], "-".join(str(x + 1) for x in r["parent_dihedral"]), "-".join(r["elements"])]
                       + [f"{c:.5f}" for c in r["rb"]]
                       + [f"{r[k]:.2f}" for k in ("rmse_ligpargen", "rmse_fit", "rmse_all_ligpargen", "rmse_all_fit")]
                       + [r["n_points"], r["n_accessible"]])
    if results:
        n = len(results)
        fig, axs = plt.subplots((n + 2) // 3, 3, figsize=(11, 3.1 * ((n + 2) // 3)), squeeze=False)
        for ax, r in zip(axs.flat, results):
            o = np.argsort(r["phi"])
            ph = np.array(r["phi"])[o]
            ax.plot(ph, np.array(r["E_QM"])[o], "o", ms=4, color="#1f4e9c", label="B3LYP/6-311G")
            ax.axhline(r["E_acc"], color="0.8", lw=0.8, zorder=0)
            ax.plot(ph, np.array(r["E_MM_fit"])[o], "-", color="#c0392b", label="OPLS-AA, fitted")
            ax.plot(ph, np.array(r["E_MM_ligpargen"])[o], ":", color="0.45", label="OPLS-AA, LigParGen dihedral term")
            ax.set_title(f"{r['label']} ({'-'.join(r['elements'])})", fontsize=9)
            ax.set_xlim(-180, 180)
            ax.set_xticks(range(-180, 181, 90))
            ax.set_xlabel("dihedral (deg)", fontsize=8)
            ax.set_ylabel("E (kJ/mol)", fontsize=8)
        for ax in list(axs.flat)[n:]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(P / "torsion_profiles.png", dpi=150)
    print(f"{len(results)} dihedrals fitted -> {P / 'torsion_fit.json'}")


if __name__ == "__main__":
    main()
