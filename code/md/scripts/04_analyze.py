#!/usr/bin/env python
"""Extract all results of the Everolimus / scCO2 simulations.

Free energy of solvation (per state point, runs/<state>/lamXX/samples.npz):
  BAR over adjacent lambda windows (the paper's method, gmx bar equivalent), MBAR and TI as cross-checks;
  dG_solv = dG_ele + dG_LJ (paper's sign convention: negative = favourable); convergence of dG with
  simulation time (paper Fig. 5); MBAR overlap matrix (sampling diagnostic).
Thermodynamics: CO2 density of the EPM2 model (pure-CO2 runs) vs Span-Wagner EOS; solubility relation of the
  paper, Eq. (5): y2 = Psat exp(v_s (P - Psat)/RT) / (rho kB T exp(dG_solv/RT)).
Structure (fully coupled window lam00): solute-CO2 Coulomb and LJ interaction energies, site-site RDFs and
  coordination numbers, number of CO2 in the first solvation shell, OH...O=C=O contacts, CO2 contact frequency
  per solute atom, radius of gyration, SASA, intramolecular H-bonds, spatial distribution function of CO2.

Writes results/MD_results.xlsx, results/summary.json, results/sdf_<state>.npz.
Usage: python 04_analyze.py [--temps ...] [--press ...] [--skip-structure]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import logging  # noqa: E402
logging.getLogger("pymbar").setLevel(logging.ERROR)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

warnings.filterwarnings("ignore")
R = 8.314462618e-3  # kJ/mol/K
_trapz = getattr(np, "trapezoid", None) or np.trapz
KB = 1.380649e-23
NA = 6.02214076e23


# ------------------------------------------------------------------------------------------------ free energy
def load_windows(T, P):
    base = C.RUNS / C.state_name(T, P)
    out = []
    for k in range(C.N_WIN):
        f = base / f"lam{k:02d}" / "samples.npz"
        if not f.exists():
            return None
        out.append(dict(np.load(f)))
    return out


def stat_ineff(x):
    from pymbar import timeseries
    try:
        return max(1.0, timeseries.statistical_inefficiency(x))
    except Exception:  # noqa: BLE001
        return 1.0


def subsample(win, k, frac=(0.0, 1.0)):
    """Reduced potentials of window k (n x K), decorrelated with the dE statistical inefficiency."""
    from pymbar import timeseries
    u = win[k]["U_kJmol"] / (R * win[k]["T"])
    n = len(u)
    u = u[int(frac[0] * n): max(int(frac[1] * n), int(frac[0] * n) + 2)]
    kk = k + 1 if k + 1 < u.shape[1] else k - 1
    g = stat_ineff(u[:, kk] - u[:, k])
    idx = timeseries.subsample_correlated_data(np.arange(len(u)), g=g)
    return u[idx], g


def estimate(win, T, frac=(0.0, 1.0), do_mbar=True):
    from pymbar import MBAR
    from pymbar.other_estimators import bar
    kt = R * T
    subs = [subsample(win, k, frac) for k in range(C.N_WIN)]
    us = [s[0] for s in subs]
    # BAR on adjacent pairs
    adj, adj_err = [], []
    for k in range(C.N_WIN - 1):
        wf = us[k][:, k + 1] - us[k][:, k]
        wr = us[k + 1][:, k] - us[k + 1][:, k + 1]
        r = bar(wf, wr, compute_uncertainty=True)
        adj.append(r["Delta_f"] * kt)
        adj_err.append(r["dDelta_f"] * kt)
    adj, adj_err = np.array(adj), np.array(adj_err)
    nc = C.N_COUL - 1
    res = {"BAR": dict(dG_ele=-adj[:nc].sum(), dG_LJ=-adj[nc:].sum(),
                       err_ele=np.sqrt((adj_err[:nc] ** 2).sum()), err_LJ=np.sqrt((adj_err[nc:] ** 2).sum()))}
    res["BAR"]["dG_solv"] = res["BAR"]["dG_ele"] + res["BAR"]["dG_LJ"]
    res["BAR"]["err_solv"] = np.hypot(res["BAR"]["err_ele"], res["BAR"]["err_LJ"])
    res["adjacent"] = (adj, adj_err)
    res["g"] = [s[1] for s in subs]
    res["n_eff"] = [len(x) for x in us]
    if do_mbar:
        u_kn = np.concatenate(us, axis=0).T
        N_k = np.array([len(x) for x in us])
        try:
            m = MBAR(u_kn, N_k, solver_protocol="robust")
            r = m.compute_free_energy_differences()
            f, df = r["Delta_f"], r["dDelta_f"]
            res["MBAR"] = dict(dG_ele=-f[0, nc] * kt, dG_LJ=-f[nc, -1] * kt, dG_solv=-f[0, -1] * kt,
                               err_ele=df[0, nc] * kt, err_LJ=df[nc, -1] * kt, err_solv=df[0, -1] * kt)
            res["overlap"] = m.compute_overlap()["matrix"]
        except Exception as e:  # noqa: BLE001
            print("   MBAR failed:", e)
    return res


def ti(win, T):
    rows = []
    for k in range(C.N_WIN):
        d = win[k]["dUdl"]
        rows.append(dict(window=k, coul_lambda=C.COUL_LAMBDAS[k], vdw_lambda=C.VDW_LAMBDAS[k],
                         dUdl_coul=d[:, 0].mean(), dUdl_coul_sd=d[:, 0].std(),
                         dUdl_vdw=d[:, 1].mean(), dUdl_vdw_sd=d[:, 1].std()))
    df = pd.DataFrame(rows)
    nc = C.N_COUL
    ele = _trapz(df.dUdl_coul[:nc], df.coul_lambda[:nc])
    lj = _trapz(df.dUdl_vdw[nc - 1:], df.vdw_lambda[nc - 1:])
    return df, dict(dG_ele=-ele, dG_LJ=-lj, dG_solv=-(ele + lj))


# ------------------------------------------------------------------------------------------------ structure
def structure(T, P):
    import mdtraj as md

    d = C.RUNS / C.state_name(T, P) / "lam00"
    if not (d / "traj.dcd").exists():
        return None
    t = md.load(str(d / "traj.dcd"), top=str(d / "final.pdb"))
    top = t.topology
    sol = top.select(f"resname {C.SOLUTE}")
    heavy = top.select(f"resname {C.SOLUTE} and not element H")
    cC = top.select("resname CO2 and name C")
    cO = top.select("resname CO2 and (name O1 or name O2)")
    t.image_molecules(inplace=True, anchor_molecules=[set(top.atom(i) for i in sol)], make_whole=True)

    bonded = {i: set() for i in sol}
    for b in top.bonds:
        i, j = b.atom1.index, b.atom2.index
        if i in bonded and j in bonded:
            bonded[i].add(j)
            bonded[j].add(i)
    el = {i: top.atom(i).element.symbol for i in sol}
    O = [i for i in sol if el[i] == "O"]
    OH_O = [i for i in O if any(el[j] == "H" for j in bonded[i])]
    OH_H = [j for i in OH_O for j in bonded[i] if el[j] == "H"]
    CO_O = [i for i in O if len(bonded[i]) == 1]                   # carbonyl O (C=O)
    ETH_O = [i for i in O if len(bonded[i]) == 2 and i not in OH_O]  # ether / ester / methoxy O
    Cs = [i for i in sol if el[i] == "C"]
    groups = {"O (all)": (O, cC), "O=C (carbonyl)": (CO_O, cC), "O-H (hydroxyl)": (OH_O, cC),
              "C-O-C (ether/ester)": (ETH_O, cC), "H(O-H) ... O(CO2)": (OH_H, cO), "C (solute)": (Cs, cC)}
    vol = t.unitcell_volumes.mean()
    rho_C = len(cC) / vol
    rdfs, cn = {}, {}
    for name, (a1, a2) in groups.items():
        pairs = t.topology.select_pairs(np.array(a1), np.array(a2))
        r, g = md.compute_rdf(t, pairs, r_range=(0.0, 1.5), bin_width=0.01)
        # md.compute_rdf normalises by the number of pairs -> site-site g(r)
        rdfs[name] = (r, g)
        m = (r > 0.22) & (r < 0.65)          # first solvation peak
        i_pk = int(np.argmax(np.where(m, g, -1)))
        win_ = (r > r[i_pk]) & (r < r[i_pk] + 0.35)
        i_min = int(np.where(win_)[0][np.argmin(g[win_])]) if win_.any() else i_pk
        dens = rho_C * (2 if "O(CO2)" in name else 1)
        dr = r[1] - r[0]
        cnum = 4 * np.pi * dens * np.sum((g * r ** 2)[: i_min + 1]) * dr
        cn[name] = dict(r_peak_nm=r[i_pk], g_peak=g[i_pk], r_min_nm=r[i_min], CN=cnum)

    # first-shell CO2 (C within 0.55 nm of any solute heavy atom), contacts per solute atom, OH...O(CO2)
    nb = md.compute_neighbors(t, 0.55, heavy, haystack_indices=cC)
    shell = np.array([len(x) for x in nb])
    pairs = t.topology.select_pairs(heavy, cC)
    dist = md.compute_distances(t, pairs)
    dd = dist.reshape(t.n_frames, len(heavy), len(cC))
    contact = (dd < 0.55).any(axis=2).mean(axis=0)          # fraction of frames with any CO2 C within 0.55 nm
    n_close = (dd < 0.45).sum(axis=2).mean(axis=0)          # mean number of CO2 C within 0.45 nm (exposure)
    pr = t.topology.select_pairs(np.array(OH_H), cO)
    ohc = (md.compute_distances(t, pr) < 0.26).sum(axis=1)
    rg = md.compute_rg(t.atom_slice(sol))
    sasa = md.shrake_rupley(t.atom_slice(sol), mode="residue").sum(axis=1)
    hb = md.wernet_nilsson(t.atom_slice(sol))
    nhb = np.array([len(x) for x in hb])

    # SDF: superpose on the solute heavy atoms of frame 0, histogram CO2 C / O in the solute frame
    t.superpose(t, 0, atom_indices=heavy)
    com = t.xyz[:, heavy].mean(axis=1, keepdims=True)
    edges = np.arange(-1.6, 1.6001, 0.05)
    xc = (t.xyz[:, cC] - com).reshape(-1, 3)
    xo = (t.xyz[:, cO] - com).reshape(-1, 3)
    HC = np.histogramdd(xc, bins=(edges,) * 3)[0]
    HO = np.histogramdd(xo, bins=(edges,) * 3)[0]
    vox = 0.05 ** 3
    gC = HC / t.n_frames / vox / rho_C
    gO = HO / t.n_frames / vox / (2 * rho_C)
    rmsd = md.rmsd(t, t, 0, atom_indices=heavy)
    C.SDF.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.SDF / f"sdf_{C.state_name(T, P)}.npz", gC=gC, gO=gO, edges_nm=edges,
                        solute_xyz_nm=t.xyz[0, sol] - com[0, 0], elements=np.array([el[i] for i in sol]),
                        names=np.array([top.atom(i).name for i in sol]),
                        bonds=np.array([[b.atom1.index, b.atom2.index] for b in top.bonds
                                        if b.atom1.index in bonded and b.atom2.index in bonded]),
                        contact_heavy=contact, n_close_heavy=n_close, heavy_idx=heavy)
    return dict(rdf=rdfs, cn=cn, shell=(shell.mean(), shell.std()), Rg=(rg.mean(), rg.std()),
                SASA=(sasa.mean(), sasa.std()), OH_CO2=(ohc.mean(), ohc.std()), intra_hb=(nhb.mean(), nhb.std()),
                rmsd=(rmsd.mean(), rmsd.max()), frames=t.n_frames,
                contact=pd.DataFrame(dict(atom_index=heavy, atom=[top.atom(i).name for i in heavy],
                                          element=[el[i] for i in heavy], contact_frequency=contact,
                                          mean_CO2_within_045nm=n_close)))


def co2_density(T, P):
    f = C.RUNS / C.state_name(T, P) / "co2" / "density.txt"
    if not f.exists():
        return np.nan, np.nan
    m = re.search(r"Density\s+([-\d.eE+]+)\s+([-\d.eE+]+)", f.read_text())
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temps", type=float, nargs="+", default=C.TEMPS)
    ap.add_argument("--press", type=float, nargs="+", default=C.PRESS_MPA)
    ap.add_argument("--skip-structure", action="store_true")
    ap.add_argument("--rho-solid", type=float, default=1.18, help="g/cm3, for the solid molar volume in Eq. (5)")
    a = ap.parse_args()
    C.RESULTS.mkdir(exist_ok=True)
    vs = C.MW_SOLUTE / a.rho_solid * 1e-6  # m3/mol

    fe_rows, conv_rows, ti_rows, adj_rows, dens_rows, str_rows, rdf_rows, cont_rows = [], [], [], [], [], [], [], []
    overlap = {}
    for T in a.temps:
        for P in a.press:
            name = C.state_name(T, P)
            rho_eos, _ = C.eos(T, P)
            rho_md, rho_err = co2_density(T, P)
            dens_rows.append(dict(T_K=T, P_MPa=P, P_bar=P * 10, rho_EOS_kg_m3=rho_eos, rho_EOS_kmol_m3=rho_eos / C.MW_CO2,
                                  rho_EPM2_kg_m3=rho_md, rho_EPM2_err=rho_err, rho_EPM2_kmol_m3=rho_md / C.MW_CO2,
                                  dev_pct=100 * (rho_md - rho_eos) / rho_eos))
            win = load_windows(T, P)
            if win is None:
                print(name, ": windows incomplete, skipped")
                continue
            print(name, flush=True)
            est = estimate(win, T)
            row = dict(T_K=T, P_MPa=P, P_bar=P * 10, rho_EOS_kmol_m3=rho_eos / C.MW_CO2)
            for e in ("BAR", "MBAR"):
                for k, v in est.get(e, {}).items():
                    row[f"{e}_{k}"] = v
            tdf, tres = ti(win, T)
            for k, v in tres.items():
                row[f"TI_{k}"] = v
            tdf.insert(0, "P_MPa", P)
            tdf.insert(0, "T_K", T)
            ti_rows.append(tdf)
            # solute-CO2 interaction energies in the fully coupled state
            U0 = win[0]["U_kJmol"]
            row["E_int_coul"] = float(np.mean(U0[:, 0] - U0[:, C.N_COUL - 1]))
            row["E_int_LJ"] = float(np.mean(win[0]["E_LJ_solute_CO2"]))
            row["E_int_total"] = row["E_int_coul"] + row["E_int_LJ"]
            row["box_volume_nm3"] = float(np.mean(win[0]["volume_nm3"]))
            # Eq. (5): y2/Psat and enhancement factor E = y2 P / Psat (Psat of Everolimus not known)
            dG = row["BAR_dG_solv"] * 1e3 / NA
            rho_num = rho_eos / (C.MW_CO2 * 1e-3) * NA
            poy = np.exp(vs * P * 1e6 / (R * 1e3 * T))
            y_over_psat = poy / (rho_num * KB * T * np.exp(dG / (KB * T)))
            row["Poynting"] = poy
            row["y2_over_Psat_per_Pa"] = y_over_psat
            row["log10_enhancement_E"] = np.log10(y_over_psat * P * 1e6)
            row["min_n_eff"] = int(min(est["n_eff"]))
            row["max_stat_ineff"] = float(max(est["g"]))
            if "overlap" in est:
                ov = est["overlap"]
                row["min_adjacent_overlap"] = float(min(ov[i, i + 1] for i in range(C.N_WIN - 1)))
                overlap[name] = ov.tolist()
            fe_rows.append(row)
            adj, adj_err = est["adjacent"]
            adj_rows.append(pd.DataFrame(dict(T_K=T, P_MPa=P, interval=[f"{i}->{i + 1}" for i in range(C.N_WIN - 1)],
                                              lambda_from=[f"({C.COUL_LAMBDAS[i]:g}, {C.VDW_LAMBDAS[i]:g})" for i in range(C.N_WIN - 1)],
                                              lambda_to=[f"({C.COUL_LAMBDAS[i + 1]:g}, {C.VDW_LAMBDAS[i + 1]:g})" for i in range(C.N_WIN - 1)],
                                              dG_decouple_kJmol=adj, err_kJmol=adj_err)))
            # convergence with simulation time (forward, as the paper's Fig. 5) and reverse
            tmax = float(win[1]["time_ps"][-1])
            for frac in np.linspace(0.1, 1.0, 10):
                f = estimate(win, T, (0.0, frac), do_mbar=False)["BAR"]
                r_ = estimate(win, T, (1.0 - frac, 1.0), do_mbar=False)["BAR"]
                conv_rows.append(dict(T_K=T, P_MPa=P, time_ps=frac * tmax, fraction=frac,
                                      forward_dG_solv=f["dG_solv"], forward_dG_ele=f["dG_ele"], forward_dG_LJ=f["dG_LJ"],
                                      forward_err=f["err_solv"], reverse_dG_solv=r_["dG_solv"], reverse_err=r_["err_solv"]))
            if not a.skip_structure:
                s = structure(T, P)
                if s:
                    srow = dict(T_K=T, P_MPa=P, first_shell_CO2=s["shell"][0], first_shell_CO2_sd=s["shell"][1],
                                Rg_nm=s["Rg"][0], Rg_sd=s["Rg"][1], SASA_nm2=s["SASA"][0], SASA_sd=s["SASA"][1],
                                OH_to_OCO2_contacts=s["OH_CO2"][0], intra_Hbonds=s["intra_hb"][0],
                                solute_rmsd_mean_nm=s["rmsd"][0], frames=s["frames"])
                    for k, v in s["cn"].items():
                        srow[f"CN {k}"] = v["CN"]
                        srow[f"r_peak {k} (nm)"] = v["r_peak_nm"]
                        srow[f"g_peak {k}"] = v["g_peak"]
                    str_rows.append(srow)
                    for k, (rr, g) in s["rdf"].items():
                        rdf_rows.append(pd.DataFrame(dict(T_K=T, P_MPa=P, pair=k, r_nm=rr, g_r=g)))
                    cdf = s["contact"]
                    cdf.insert(0, "P_MPa", P)
                    cdf.insert(0, "T_K", T)
                    cont_rows.append(cdf)

    fe = pd.DataFrame(fe_rows)
    dens = pd.DataFrame(dens_rows)
    readme = pd.DataFrame({"item": [
        "Solute", "Solvent", "Engines", "Solute force field", "CO2 model", "Electrostatics / LJ", "Thermostat / barostat",
        "Time step", "Lambda schedule", "Per-window protocol", "Free energy", "Sign convention", "Interaction energies",
        "Solubility, Eq. (5)", "Solid molar volume", "CO2 density"],
        "value": [
        "Everolimus (C53H83NO14, 958.22 g/mol), 1 molecule (PubChem CID 6442177)", f"{C.N_CO2} CO2",
        "GROMACS 2024 (box building, minimisation, NVT/NPT equilibration, pure CO2); OpenMM 8 (alchemical windows)",
        ("OPLS-AA (LigParGen atom types / LJ); bonds and angles from the B3LYP/6-311G Hessian (Seminario); 9 dihedrals "
         "fitted to B3LYP/6-311G fragment scans; CHELPG charges refined by Nelder-Mead against the density 1.18 g/cm3 "
         "(see sheets Table_S1..S4)") if C.FORCEFIELD == "opls" else
        "GAFF2, AM1-BCC charges (AmberTools antechamber, acpype)",
        ("EPM2 (Harris & Yung 1995), rigid, parameters of the paper's Table 2, geometric cross terms (OPLS rule; C-O "
         "0.2892 nm / 47.59 K = paper Table 2)") if C.FORCEFIELD == "opls" else
        "EPM2 (Harris & Yung 1995), parameters of the paper's Table 2, Lorentz-Berthelot cross terms",
        "PME, 1.2 nm cut-offs, 0.12 nm Fourier spacing (GROMACS), long-range dispersion correction",
        "Langevin, time constant 2 ps / C-rescale (GROMACS) and Monte-Carlo barostat (OpenMM)",
        "2 fs, bonds to hydrogen and the CO2 C=O bonds constrained",
        f"{C.N_WIN} windows: {C.N_COUL} electrostatic (charges off) then {C.N_WIN - C.N_COUL} Lennard-Jones (Beutler soft-core, alpha 0.5)",
        "L-BFGS minimisation, NVT 100 ps, NPT equilibration, NPT production (see runs/settings)",
        "BAR over adjacent windows (paper); MBAR and TI cross-checks; samples decorrelated (pymbar)",
        "dG_solv = G(in CO2) - G(ideal gas); negative = favourable; dG_solv = dG_ele + dG_LJ",
        "fully coupled window: E_int_coul and E_int_LJ = solute-CO2 interaction energies (kJ/mol)",
        "y2 = Psat exp(v_s (P-Psat)/RT) / (rho kB T exp(dG_solv/RT)); Psat of Everolimus is unknown, so y2/Psat and the enhancement factor E = y2 P / Psat are reported",
        f"v_s = MW / {a.rho_solid} g/cm3 = {vs:.3e} m3/mol",
        "rho_EPM2 from 1 ns NPT of 512 pure CO2; rho_EOS from Span-Wagner (CoolProp)"]})
    with pd.ExcelWriter(C.RESULTS / "MD_results.xlsx") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        fe.to_excel(xw, sheet_name="Free_energy", index=False)
        dens.to_excel(xw, sheet_name="CO2_density", index=False)
        if conv_rows:
            pd.DataFrame(conv_rows).to_excel(xw, sheet_name="Convergence", index=False)
        if ti_rows:
            pd.concat(ti_rows).to_excel(xw, sheet_name="dUdlambda_TI", index=False)
        if adj_rows:
            pd.concat(adj_rows).to_excel(xw, sheet_name="BAR_per_interval", index=False)
        if str_rows:
            pd.DataFrame(str_rows).to_excel(xw, sheet_name="Structure", index=False)
        if rdf_rows:
            pd.concat(rdf_rows).to_excel(xw, sheet_name="RDF", index=False)
        if cont_rows:
            pd.concat(cont_rows).to_excel(xw, sheet_name="CO2_contacts_per_atom", index=False)
    (C.RESULTS / "summary.json").write_text(json.dumps(dict(n_states=len(fe), overlap=overlap, forcefield=C.FORCEFIELD), default=float))
    print("wrote", C.RESULTS / "MD_results.xlsx", "states:", len(fe))


if __name__ == "__main__":
    main()
