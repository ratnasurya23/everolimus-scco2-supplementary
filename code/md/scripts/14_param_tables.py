"""OPLS-AA parameters of Everolimus as tables (paper Tables S1-S4) and figures, for the workbook and the report.

Sheets written to results/MD_results.xlsx (run after 04/06/06b, then recalculate the workbook):
  Table_S1_bonds       r0, k_b of all bonds: B3LYP/6-311G Hessian, Seminario, symmetry-averaged (used) + LigParGen
  Table_S2_angles      theta0, k_theta of all angles: modified Seminario, symmetry-averaged (used) + LigParGen
  Table_S3_dihedrals   the 9 fitted dihedrals: Ryckaert-Bellemans C0..C5, the same as a Fourier series, RMSEs
  Table_S4_charges     CHELPG (raw, symmetrised = used); LigParGen and GAFF2/AM1-BCC for comparison
  Torsion_scans        E_QM and E_MM of all 216 scan points
  Charge_fit           density test of the charges (job B stopped after the Nelder-Mead start; CHELPG kept)
  GAFF2_vs_OPLS        dG_solv, dG_ele, dG_LJ of both force fields (once this run's results are OPLS)
Energy conventions: GROMACS, E = 1/2 k (x - x0)^2 (kJ/mol, nm, rad); the kcal columns use E = k (x - x0)^2
(AMBER/OPLS papers), i.e. k_kcal = k_GROMACS / 2 / 4.184 (/100 for nm^-2 -> A^-2).
Figures (results/figures): fig17_torsion_profiles, fig18_charge_fit, fig19_gaff2_vs_opls.

Usage: python 14_param_tables.py [--book path.xlsx] [--figdir dir]
"""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import opls_build as B
import opls_itp as oi

_spec = importlib.util.spec_from_file_location("figs", Path(__file__).with_name("05_figures.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)          # paper-style matplotlib settings and colours of the other figures
plt = F.plt

P = C.ROOT / "param_opls"
GAFF = Path(os.environ.get("MD_RESULTS_GAFF2", C.ROOT.parents[1] / "S3_MD_results" / "gaff2_first_run"))
KCAL = 4.184
TARGET_RHO, N_MOL_BOX, TEST_STEP, MAX_DQ = 1.18, 46, 0.05, 0.20   # as in 13_charge_fit.py


def key(*idx):
    return idx if idx[0] <= idx[-1] else idx[::-1]


def load():
    top = oi.parse_itp(C.ROOT / "forcefield" / "EVR.itp")
    lpg = oi.parse_itp(P / "EVR_lpg.itp")
    amap = {int(r["sdf_index0"]): r for r in csv.DictReader(open(P / "ligpargen_map.csv"))}
    return top, lpg, amap


def table_s1(top, lpg, amap):
    names = [a["name"] for a in top["atoms"]]
    lb = {key(*b["idx"]): b for b in lpg["bonds"]}
    sem = {key(r.atom_i - 1, r.atom_j - 1): r for r in pd.read_csv(P / "seminario_bonds.csv").itertuples()}
    rows = []
    for b in top["bonds"]:
        i, j = b["idx"]
        s, l = sem[key(i, j)], lb[key(i, j)]
        rows.append({
            "atom i": i + 1, "atom j": j + 1, "names": f"{names[i]}-{names[j]}",
            "OPLS bond types": f"{amap[i]['bond_type']}-{amap[j]['bond_type']}",
            "r0 (nm)": round(b["b0"], 5), "r0 (A)": round(10 * b["b0"], 4),
            "k_b (kJ mol-1 nm-2), E = 1/2 k (r - r0)^2": round(b["kb"], 1),
            "k_b (kcal mol-1 A-2), E = k (r - r0)^2": round(b["kb"] / 2 / KCAL / 100, 1),
            "equivalent bonds averaged": int(s.n_equivalent),
            "r0 this bond (nm)": s.r0_nm, "k_b this bond (kJ mol-1 nm-2)": s.kb_kJmol_nm2,
            "r0 LigParGen (nm)": l["b0"], "k_b LigParGen (kJ mol-1 nm-2)": l["kb"],
            "k_b / LigParGen": round(b["kb"] / l["kb"], 3)})
    return pd.DataFrame(rows)


def table_s2(top, lpg, amap):
    names = [a["name"] for a in top["atoms"]]
    la = {key(*a["idx"]): a for a in lpg["angles"]}
    sem = {key(r.atom_i - 1, r.atom_j - 1, r.atom_k - 1): r for r in pd.read_csv(P / "seminario_angles.csv").itertuples()}
    rows = []
    for a in top["angles"]:
        i, j, k = a["idx"]
        s, l = sem[key(i, j, k)], la[key(i, j, k)]
        rows.append({
            "atom i": i + 1, "atom j": j + 1, "atom k": k + 1, "names": f"{names[i]}-{names[j]}-{names[k]}",
            "OPLS bond types": f"{amap[i]['bond_type']}-{amap[j]['bond_type']}-{amap[k]['bond_type']}",
            "theta0 (deg)": round(a["th0"], 3),
            "k_theta (kJ mol-1 rad-2), E = 1/2 k (theta - theta0)^2": round(a["kth"], 2),
            "k_theta (kcal mol-1 rad-2), E = k (theta - theta0)^2": round(a["kth"] / 2 / KCAL, 2),
            "equivalent angles averaged": int(s.n_equivalent),
            "theta0 this angle (deg)": s.theta0_deg, "k_theta this angle (kJ mol-1 rad-2)": s.ktheta_kJmol_rad2,
            "k_theta original Seminario 1996 (kJ mol-1 rad-2)": s.ktheta_original_seminario_avg,
            "theta0 LigParGen (deg)": l["th0"], "k_theta LigParGen (kJ mol-1 rad-2)": l["kth"],
            "k_theta / LigParGen": round(a["kth"] / l["kth"], 3)})
    return pd.DataFrame(rows)


def rb_to_fourier(rb):
    """RB series in psi = phi - 180 deg -> sum_n F_n cos(n phi), n = 0..5 (exact for a 5th-order polynomial)."""
    phi = np.radians(np.arange(0.0, 360.0, 1.0))
    e = sum(c * (-np.cos(phi)) ** n for n, c in enumerate(rb))
    A = np.column_stack([np.cos(n * phi) for n in range(6)])
    return np.linalg.lstsq(A, e, rcond=None)[0]


def table_s3(top, amap):
    names = [a["name"] for a in top["atoms"]]
    rows = []
    for t in json.load(open(P / "torsion_fit.json")):
        q = t["parent_dihedral"]
        g = np.radians(np.arange(-180.0, 180.0, 1.0)) - np.pi
        e = sum(c * np.cos(g) ** n for n, c in enumerate(t["rb"]))
        row = {"dihedral": t["label"], "atoms": "-".join(str(x + 1) for x in q),
               "names": "-".join(names[x] for x in q), "elements": "-".join(t["elements"]),
               "OPLS bond types": "-".join(amap[x]["bond_type"] for x in q)}
        row.update({f"C{n} (kJ mol-1)": round(c, 4) for n, c in enumerate(t["rb"])})
        row.update({f"F{n} cos({n} phi) (kJ mol-1)": round(f, 4) for n, f in enumerate(rb_to_fourier(t["rb"]))})
        row.update({"term range (kJ mol-1)": round(float(e.max() - e.min()), 2),
                    "LigParGen C0..C5": " ".join(f"{c:.3f}" for c in (t["rb_ligpargen"] or [])),
                    "scan points": t["n_points"], f"points <= {t['E_acc']:.0f} kJ/mol": t["n_accessible"],
                    "RMSE accessible, LigParGen term": round(t["rmse_ligpargen"], 2),
                    "RMSE accessible, fitted": round(t["rmse_fit"], 2),
                    "RMSE all points, LigParGen term": round(t["rmse_all_ligpargen"], 2),
                    "RMSE all points, fitted": round(t["rmse_all_fit"], 2)})
        rows.append(row)
    return pd.DataFrame(rows)


def torsion_scans():
    rows = []
    for t in json.load(open(P / "torsion_fit.json")):
        for k in range(t["n_points"]):
            rows.append({"dihedral": t["label"], "phi (deg)": round(t["phi"][k], 2), "E_QM B3LYP/6-311G": t["E_QM"][k],
                         "E_MM without the term": t["E_MM0"][k], "E_MM LigParGen term": t["E_MM_ligpargen"][k],
                         "E_MM fitted term": t["E_MM_fit"][k], f"E_QM <= {t['E_acc']:.0f} kJ/mol": t["accessible"][k]})
    return pd.DataFrame(rows).sort_values(["dihedral", "phi (deg)"])


def table_s4(top, lpg, amap):
    raw = B.read_chelpg()
    sym = B.symmetrise(raw)
    cls = {i: n + 1 for n, c in enumerate(B.symmetry_classes()) for i in c}
    gaff = oi.parse_itp(C.ROOT / "forcefield_gaff2" / "EVR.itp")["atoms"]
    rows = []
    for i, a in enumerate(top["atoms"]):
        rows.append({"atom": i + 1, "name": a["name"], "element": amap[i]["element"], "OPLS type": a["type"],
                     "bond type": amap[i]["bond_type"], "symmetry class": cls[i],
                     "CHELPG B3LYP/6-311G": round(raw[i], 4), "CHELPG symmetrised": round(sym[i], 4),
                     "final (used in the MD)": round(a["charge"], 4),
                     "final - CHELPG symmetrised": round(a["charge"] - sym[i], 4),
                     "LigParGen 1.14*CM1A-LBCC": round(lpg["atoms"][i]["charge"], 4),
                     "GAFF2 AM1-BCC": round(gaff[i]["charge"], 4),
                     "sigma (nm)": float(amap[i]["sigma_nm"]), "epsilon (kJ mol-1)": float(amap[i]["epsilon_kJmol"])})
    df = pd.DataFrame(rows)
    note = "final = symmetrised CHELPG (density refinement tested and not adopted, see Charge_fit)"
    return df, note


def charge_test(top, amap):
    """Job B was stopped after the Nelder-Mead start (one class +0.05 e per point, CHELPG kept): density sensitivities."""
    f = P / "charge_fit" / "cache.json"
    if not f.exists():
        return None
    cache = list(json.load(open(f)).values())
    classes = B.symmetry_classes()
    sym = B.symmetrise(B.read_chelpg())
    base = [v["rho"] for v in cache if not any(v["x"])]
    rho0, noise = float(np.mean(base)), float(np.std(base, ddof=1))
    sd_diff = noise * np.sqrt(1 + 1 / len(base))
    rows = []
    for v in cache:
        x = np.array(v["x"])
        nz = np.flatnonzero(x)
        if len(nz) != 1 or abs(x[nz[0]] - TEST_STEP) > 1e-9 or v.get("seed", 1) != 1:
            continue
        c = int(nz[0])
        at = classes[c]
        rows.append({"symmetry class": c + 1, "atoms": " ".join(str(i + 1) for i in at),
                     "names": " ".join(top["atoms"][i]["name"] for i in at),
                     "element": amap[at[0]]["element"], "atoms in class": len(at),
                     "CHELPG symmetrised (e)": round(float(sym[at[0]]), 4),
                     "density, class +0.05 e (g/cm3)": round(v["rho"], 5),
                     "change vs CHELPG (g/cm3)": round(v["rho"] - rho0, 5),
                     "d rho / d q (g/cm3 per e)": round((v["rho"] - rho0) / TEST_STEP, 4),
                     "change / noise SD": round((v["rho"] - rho0) / sd_diff, 2)})
    per = pd.DataFrame(rows).sort_values("symmetry class").reset_index(drop=True)
    sig = per[per["change / noise SD"].abs() > 3]
    dens = np.r_[base[:1], per["density, class +0.05 e (g/cm3)"].values]
    lin = float((sig["d rho / d q (g/cm3 per e)"].abs() * MAX_DQ).sum())
    summ = pd.DataFrame({"item": [
        "target density (g/cm3), ACD/Labs prediction +/- 0.1 (no measured value)", "molecules in the box",
        "charge classes (variables)", "density at CHELPG, mean of 4 x 200 ps NPT (g/cm3)",
        "noise: SD of the 4 repeats (g/cm3)", "points of the initial simplex evaluated",
        "density range of the simplex (g/cm3)", "largest change from one class +0.05 e (g/cm3)",
        "change needed to reach the target (g/cm3)", "classes with |change| > 3 noise SD",
        "linear estimate: those classes all at the 0.2 e bound (g/cm3)", "decision"],
        "value": [TARGET_RHO, N_MOL_BOX, len(classes), round(rho0, 4), round(noise, 4), len(dens),
                  f"{dens.min():.4f} - {dens.max():.4f}",
                  round(float(per["change vs CHELPG (g/cm3)"].abs().max()), 4), round(TARGET_RHO - rho0, 4),
                  len(sig), f"+{lin:.3f} (a {TARGET_RHO - rho0:.3f} / "
                  f"{per['change vs CHELPG (g/cm3)'].abs().max():.3f} = "
                  f"{(TARGET_RHO - rho0) / per['change vs CHELPG (g/cm3)'].abs().max():.0f}-fold extrapolation)",
                  "fit stopped after the simplex (7 Dec 2026); symmetrised CHELPG charges used in all MD"]})
    return dict(summary=summ, per_class=per, rho0=rho0, noise=noise, sd_diff=sd_diff, densities=dens)


def gaff2_vs_opls():
    if not (GAFF / "MD_results.xlsx").exists() or not (C.RESULTS / "summary.json").exists():
        return None
    if json.load(open(C.RESULTS / "summary.json")).get("forcefield") != "opls":
        return None
    cols = ["T_K", "P_MPa", "rho_EOS_kmol_m3", "BAR_dG_solv", "BAR_err_solv", "BAR_dG_ele", "BAR_dG_LJ"]
    g = pd.read_excel(GAFF / "MD_results.xlsx", sheet_name="Free_energy")[cols]
    o = pd.read_excel(C.RESULTS / "MD_results.xlsx", sheet_name="Free_energy")[cols]
    m = o.merge(g, on=["T_K", "P_MPa", "rho_EOS_kmol_m3"], suffixes=("_OPLS", "_GAFF2"))
    for k in ("solv", "ele", "LJ"):
        m[f"OPLS - GAFF2 dG_{k}"] = m[f"BAR_dG_{k}_OPLS"] - m[f"BAR_dG_{k}_GAFF2"]
    return m


def fig17(figdir):
    data = json.load(open(P / "torsion_fit.json"))
    fig, axs = plt.subplots(3, 3, figsize=(10, 8.4))
    for ax, t in zip(axs.flat, data):
        o = np.argsort(t["phi"])
        ph = np.array(t["phi"])[o]
        ax.axhspan(-1e3, t["E_acc"], color="#f4f8fd", zorder=0)
        ax.plot(ph, np.array(t["E_MM_ligpargen"])[o], ":", lw=1.4, color=F.MUTED, label="OPLS-AA, LigParGen term")
        ax.plot(ph, np.array(t["E_MM_fit"])[o], "-", lw=1.8, color=F.RED, label="OPLS-AA, fitted term")
        ax.plot(ph, np.array(t["E_QM"])[o], "o", ms=4, color=F.BLUE, label="B3LYP/6-311G")
        lo = min(min(t["E_QM"]), min(t["E_MM_fit"]))
        ax.set_ylim(lo - 4, max(t["E_QM"]) * 1.25 + 5)
        ax.set_xlim(-180, 180)
        ax.set_xticks(range(-180, 181, 90))
        ax.set_title(f"{t['label']}  ({'-'.join(t['elements'])}, atoms "
                     f"{'-'.join(str(x + 1) for x in t['parent_dihedral'])})", fontsize=8.5)
        ax.text(0.98, 0.97, f"RMSE < {t['E_acc']:.0f}: LigParGen {t['rmse_ligpargen']:.1f}, fit {t['rmse_fit']:.1f}",
                transform=ax.transAxes, fontsize=7, va="top", ha="right", color=F.INK2,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    for ax in axs[-1]:
        ax.set_xlabel("dihedral angle (deg)")
    for ax in axs[:, 0]:
        ax.set_ylabel(f"E ({F.KJ})")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "fig17_torsion_profiles.png")
    plt.close(fig)


def fig18(t, figdir):
    per = t["per_class"].sort_values("change vs CHELPG (g/cm3)").reset_index(drop=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw=dict(width_ratios=[1, 2]))
    rng = np.random.default_rng(1)
    a1.axhspan(TARGET_RHO - 0.1, TARGET_RHO + 0.1, color="#e3eefc", zorder=0)
    a1.axhline(TARGET_RHO, color=F.BLUE, lw=1.2)
    a1.plot(rng.uniform(-0.25, 0.25, len(t["densities"])), t["densities"], "o", ms=2.5, color=F.MUTED)
    a1.text(-0.55, TARGET_RHO + 0.006, f"target {TARGET_RHO} (ACD/Labs prediction ± 0.1)", fontsize=7.5,
            color=F.BLUE, va="bottom")
    a1.text(-0.55, t["rho0"] + 0.009, f"{len(t['densities'])} simplex points, CHELPG {t['rho0']:.3f}", fontsize=7.5,
            color=F.INK2, va="bottom")
    a1.set_xlim(-0.6, 0.6)
    a1.set_xticks([])
    a1.set_ylim(1.0, 1.3)
    a1.set_ylabel("density (g cm$^{-3}$)")
    a1.set_title("density of the amorphous solid (298 K)")
    y = per["change vs CHELPG (g/cm3)"].values * 1e3
    sig = np.abs(per["change / noise SD"].values) > 3
    a2.axhspan(-3e3 * t["sd_diff"], 3e3 * t["sd_diff"], color="#eef1f5", zorder=0, label="± 3 noise SD")
    a2.bar(np.arange(len(y)), y, width=0.8, color=np.where(sig, F.RED, F.MUTED))
    a2.set_xlabel("charge class (sorted)")
    a2.set_ylabel("Δρ (10$^{-3}$ g cm$^{-3}$)")
    need = (TARGET_RHO - t["rho0"]) * 1e3
    a2.set_title(f"effect of +0.05 e on one class (needed: +{need:.0f} × 10$^{{-3}}$)")
    a2.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "fig18_charge_fit.png")
    plt.close(fig)


def fig19(m, figdir):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
    for ax, k, title in zip(axs, ("solv", "ele", "LJ"), ("ΔG$_{solv}$", "ΔG$_{ele}$", "ΔG$_{LJ}$")):
        for T, d in m.groupby("T_K"):
            d = d.sort_values("P_MPa")
            c = F.t_color(T)
            ax.plot(d.P_MPa * 10, d[f"BAR_dG_{k}_OPLS"], "-o", ms=3.5, color=c, label=f"{T:.2f} K, OPLS-AA")
            ax.plot(d.P_MPa * 10, d[f"BAR_dG_{k}_GAFF2"], "--s", ms=3, lw=1.2, color=c, mfc="white",
                    label=f"{T:.2f} K, GAFF2")
        ax.set_title(title)
        ax.set_xlabel("P (bar)")
    axs[0].set_ylabel(f"ΔG ({F.KJ})")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(figdir / "fig19_gaff2_vs_opls.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default=str(C.RESULTS / "MD_results.xlsx"))
    ap.add_argument("--figdir", default=str(C.RESULTS / "figures"))
    a = ap.parse_args()
    figdir = Path(a.figdir)
    top, lpg, amap = load()
    s1, s2, s3 = table_s1(top, lpg, amap), table_s2(top, lpg, amap), table_s3(top, amap)
    s4, note4 = table_s4(top, lpg, amap)
    sheets = {"Table_S1_bonds": s1, "Table_S2_angles": s2, "Table_S3_dihedrals": s3, "Table_S4_charges": s4,
              "Torsion_scans": torsion_scans()}
    fig17(figdir)
    test = charge_test(top, amap)
    if test is not None:
        sheets["Charge_fit"] = test["summary"]           # summary block, then the per-class table below it
        fig18(test, figdir)
    comp = gaff2_vs_opls()
    if comp is not None:
        sheets["GAFF2_vs_OPLS"] = comp
        fig19(comp, figdir)
    with pd.ExcelWriter(a.book, mode="a", if_sheet_exists="replace") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
    if test is not None:                                  # second pass: "replace" would wipe the summary block
        with pd.ExcelWriter(a.book, mode="a", if_sheet_exists="overlay") as xw:
            test["per_class"].to_excel(xw, sheet_name="Charge_fit", index=False, startrow=len(test["summary"]) + 2)
    print(f"wrote {', '.join(sheets)} to {a.book}; {note4}")
    print(f"  S1: {len(s1)} bonds, k_b/LigParGen median {s1['k_b / LigParGen'].median():.2f}; "
          f"S2: {len(s2)} angles, k_theta/LigParGen median {s2['k_theta / LigParGen'].median():.2f}; "
          f"S3: {len(s3)} dihedrals; S4: {len(s4)} charges")


if __name__ == "__main__":
    main()
