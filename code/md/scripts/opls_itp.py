"""Read and write the GROMACS .itp subset used for the OPLS-AA Everolimus topology.

The layout is LigParGen's: [ atomtypes ] with a bond-type column, [ atoms ], [ bonds ] (funct 1), [ angles ]
(funct 1), proper dihedrals as Ryckaert-Bellemans (funct 3, C0..C5 in kJ/mol), improper dihedrals as periodic
impropers (funct 4: phase, k, multiplicity), and [ pairs ]. Atom indices are kept 0-based in memory.
"""
import re


def parse_itp(path):
    top = {k: [] for k in ("atomtypes", "atoms", "bonds", "angles", "propers", "impropers", "pairs")}
    sec, n_dih = None, 0
    for raw in open(path):
        line = raw.split(";")[0].strip()
        if not line:
            continue
        m = re.match(r"\[\s*(\w+)\s*\]", line)
        if m:
            name = m.group(1).lower()
            if name == "dihedrals":
                n_dih += 1
                sec = "propers" if n_dih == 1 else "impropers"
            else:
                sec = name
            continue
        f = line.split()
        if sec == "atomtypes":
            top["atomtypes"].append(dict(name=f[0], btype=f[1], mass=float(f[2]), sigma=float(f[5]), eps=float(f[6])))
        elif sec == "atoms":
            top["atoms"].append(dict(type=f[1], name=f[4], charge=float(f[6]), mass=float(f[7])))
        elif sec == "bonds":
            top["bonds"].append(dict(idx=(int(f[0]) - 1, int(f[1]) - 1), b0=float(f[3]), kb=float(f[4])))
        elif sec == "angles":
            top["angles"].append(dict(idx=tuple(int(x) - 1 for x in f[:3]), th0=float(f[4]), kth=float(f[5])))
        elif sec in ("propers", "impropers"):
            top[sec].append(dict(idx=tuple(int(x) - 1 for x in f[:4]), funct=int(f[4]),
                                 par=[float(x) for x in f[5:]]))
        elif sec == "pairs":
            top["pairs"].append(tuple(int(x) - 1 for x in f[:2]))
    return top


def reindex(top, new_of_old):
    """Return a copy of `top` with atoms renumbered: new index = new_of_old[old index]."""
    n = len(top["atoms"])
    old_of_new = [None] * n
    for old, new in enumerate(new_of_old):
        old_of_new[new] = old
    out = {"atomtypes": [dict(t) for t in top["atomtypes"]],
           "atoms": [dict(top["atoms"][old_of_new[i]]) for i in range(n)]}
    for sec in ("bonds", "angles", "propers", "impropers"):
        out[sec] = [dict(t, idx=tuple(new_of_old[a] for a in t["idx"])) for t in top[sec]]
    out["pairs"] = [tuple(new_of_old[a] for a in p) for p in top["pairs"]]
    return out


def write_atomtypes(top, path, header):
    with open(path, "w") as fh:
        fh.write(f"; {header}\n[ atomtypes ]\n; name  bond_type   mass     charge ptype   sigma(nm)     epsilon(kJ/mol)\n")
        for t in top["atomtypes"]:
            fh.write(f"  {t['name']:<10s} {t['btype']:<3s} {t['mass']:9.4f}  0.000  A  {t['sigma']:.5E}  {t['eps']:.5E}\n")


def write_itp(top, path, molname, atomnames, resname, header):
    L = [f"; {h}" for h in header.splitlines()] + ["", "[ moleculetype ]", "; name  nrexcl", f"  {molname}  3", "",
                                                    "[ atoms ]",
                                                    ";   nr  type        resnr res   atom   cgnr    charge     mass"]
    for i, a in enumerate(top["atoms"]):
        L.append(f"  {i + 1:4d}  {a['type']:<10s}  1  {resname:<4s}  {atomnames[i]:<5s} {i + 1:4d} {a['charge']:10.6f} {a['mass']:9.4f}")
    L += ["", "[ bonds ]", ";  ai    aj funct   b0 (nm)      kb (kJ/mol/nm2)"]
    for b in top["bonds"]:
        i, j = b["idx"]
        L.append(f"  {i + 1:4d}  {j + 1:4d}  1  {b['b0']:9.5f}  {b['kb']:12.3f}")
    L += ["", "[ angles ]", ";  ai    aj    ak funct  theta0 (deg)  k (kJ/mol/rad2)"]
    for a in top["angles"]:
        i, j, k = a["idx"]
        L.append(f"  {i + 1:4d}  {j + 1:4d}  {k + 1:4d}  1  {a['th0']:9.3f}  {a['kth']:10.3f}")
    L += ["", "[ dihedrals ]", "; proper, Ryckaert-Bellemans  C0 .. C5 (kJ/mol)"]
    for d in top["propers"]:
        L.append("  " + "  ".join(f"{x + 1:4d}" for x in d["idx"]) + f"  {d['funct']}  " + "  ".join(f"{p:10.5f}" for p in d["par"]))
    L += ["", "[ dihedrals ]", "; improper, periodic  phase (deg)  k (kJ/mol)  multiplicity"]
    for d in top["impropers"]:
        ph, k, mult = d["par"][:3]
        L.append("  " + "  ".join(f"{x + 1:4d}" for x in d["idx"]) + f"  {d['funct']}  {ph:8.3f}  {k:9.3f}  {int(mult)}")
    L += ["", "[ pairs ]", ";  ai    aj funct"]
    for i, j in top["pairs"]:
        L.append(f"  {i + 1:4d}  {j + 1:4d}  1")
    open(path, "w").write("\n".join(L) + "\n")
