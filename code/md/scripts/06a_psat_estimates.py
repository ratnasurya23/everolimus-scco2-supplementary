#!/usr/bin/env python
"""Theoretical (not fitted) sublimation pressure of Everolimus, for Eq. (5) of Behjati Rad et al. (2019).

Two routes, as asked by Bu Ratna (1 Dec 2026):

(S) From the structure only.
    Group contribution GC+ (Hukkerikar et al. 2012 parameters, Marrero-Gani groups; as tabulated in ugropy 3.2.6,
    model "Abdulelah-Gani") gives the normal boiling point Tb, the enthalpy of vaporization at 298 K and the enthalpy of
    fusion. With the measured melting point (Tm = 381 K, Bu Ratna), the sublimation pressure follows from the
    thermodynamic cycle solid -> (subcooled) liquid -> vapour, integrated from the normal boiling point:
        ln(Psat / 101325 Pa) = -(dHvap/R)(1/T - 1/Tb) - (dHfus/R)(1/T - 1/Tm)          (T < Tm)
    i.e. Clausius-Clapeyron with dHsub = dHvap + dHfus.  Sensitivity: Mackay et al. (1982) equation with the same Tb,
        ln(PL/atm) = -(4.4 + ln Tb)[1.803(Tb/T - 1) - 0.803 ln(Tb/T)],  ln(Ps/PL) = -6.8(Tm/T - 1),
    and other predicted boiling points (EPA CompTox: ACD/Labs, EPI Suite, TEST).

(P) Same as the paper.
    The paper took a vapour pressure at 25 °C from the supplier (1.06e-19 mmHg for valsartan) and used Clausius-Clapeyron
    for the other temperatures. That number is the ACD/Labs Percepta prediction (EPA CompTox lists exactly 1.06e-19 mmHg for
    valsartan). For Everolimus ACD/Labs reports 0.0 mmHg (below its reporting limit), so the only numeric database value
    is EPA's OPERA 2.6 prediction, 7.24e-9 mmHg at 25 °C. dHsub for Clausius-Clapeyron is not given in the paper; here
    dHsub = dHvap + dHfus from GC+ (above).
    Check: the paper's Table 4 is reproduced from its Table 5 with v_s = 363 cm3/mol, Psat(25 °C) = 1.4e-17 Pa and
    dHsub = 137 kJ/mol (back-calculated here, sheet Paper_check_valsartan).

Writes results/Psat_estimates.json (read by 06_solubility.py). Needs ugropy (pip install ugropy==3.2.6) and RDKit.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

warnings.filterwarnings("ignore")
R = 8.314462618
MMHG = 133.322368
SMILES = ("C[C@@H]1CC[C@H]2C[C@@H](/C(=C/C=C/C=C/[C@H](C[C@H](C(=O)[C@@H]([C@@H](/C(=C/[C@H](C(=O)C[C@H](OC(=O)"
          "[C@@H]3CCCCN3C(=O)C(=O)[C@@]1(O2)O)[C@H](C)C[C@@H]4CC[C@H]([C@@H](C4)OC)OCCO)C)/C)O)OC)C)C)/C)OC")  # PubChem 6442177
TM_EXP = 381.0  # K, Bu Ratna (predict sheet correction, 30 Nov 2026)

# EPA CompTox Chemicals Dashboard, predicted properties (retrieved 1 Dec 2026)
COMPTOX = {
    "Everolimus": {"dtxsid": "DTXSID0040599",
                   "VP_25C_mmHg": {"ACD/Labs Percepta 2023.1.2": 0.0, "OPERA 2.6": 7.244359600749891e-09},
                   "Tb_C": {"OPERA 2.6": 463.0, "TEST": 913.293, "ACD/Labs Percepta 2023.1.2": 998.748,
                            "EPI Suite": 1133.54}},
    "Valsartan": {"dtxsid": "DTXSID6023735",
                  "VP_25C_mmHg": {"ACD/Labs Percepta 2023.1.2": 1.06e-19, "OPERA 2.6": 4.1686938347033463e-10},
                  "Tb_C": {"OPERA 2.6": 337.0, "ACD/Labs Percepta 2023.1.2": 684.932}},
}
COMPTOX_URL = "https://comptox.epa.gov/dashboard/chemical/properties/{}"

# Behjati Rad et al. 2019, Table 4 (P MPa, rho kmol/m3, 1e6 y_sim) and Table 5 (dG_solv kJ/mol), valsartan
PAPER = [(308.15, 12, 16.40, 3.17, 2.82, -102.709), (308.15, 16, 18.40, 3.68, 4.55, -102.778),
         (308.15, 20, 19.60, 3.99, 5.52, -101.985), (308.15, 24, 20.50, 4.74, 6.25, -100.965),
         (318.15, 12, 13.70, 3.87, 3.40, -101.840), (318.15, 16, 16.50, 5.31, 5.90, -102.336),
         (318.15, 20, 18.10, 6.15, 7.37, -101.719), (318.15, 24, 19.30, 7.92, 8.18, -100.712),
         (328.15, 12, 10.70, 4.84, 4.19, -100.848), (328.15, 16, 14.50, 6.45, 6.94, -101.598),
         (328.15, 20, 16.60, 8.30, 8.97, -101.215), (328.15, 24, 18.00, 10.76, 10.37, -100.382)]


def gc_plus(smiles):
    """GC+ (Hukkerikar et al. 2012) Tb, Tm, dHvap(298 K), dHfus from the ugropy Abdulelah-Gani tables."""
    from ugropy import Groups
    from ugropy.models.abdulelah_gani_mod import abdulelah_gani as AG
    pc, pb = AG.properties_contributions, AG.properties_biases
    a = Groups(smiles, "smiles").agani
    v = a.ml_vector.ravel()
    s = {p: float(np.dot(pc[p].values.astype(float), v)) for p in ("Tb", "Tm", "Hv", "Hfus")}
    groups = {**a.primary.subgroups, **a.secondary.subgroups, **a.tertiary.subgroups}
    return dict(Tb_K=float(pb["Tb"].loc["b1"] * np.log(s["Tb"])), Tm_GC_K=float(pb["Tm"].loc["b1"] * np.log(s["Tm"])),
                dHvap298_kJmol=float(s["Hv"] + pb["Hv"].loc["b1"]), dHfus_kJmol=float(s["Hfus"] + pb["Hfus"].loc["b1"]),
                groups=groups)


def paper_check():
    """Back-calculate v_s, Psat(T) and dHsub that reproduce the paper's Table 4 from its Table 5 (valsartan)."""
    a = np.array(PAPER)
    T, P, rho, yexp, ysim, dG = a.T
    P, rho, ysim, dG = P * 1e6, rho * 1e3, ysim * 1e-6, dG * 1e3
    L = np.log(ysim) + np.log(rho * R * T) + dG / (R * T)
    Ts = np.unique(T)
    X = np.c_[np.array([(T == t).astype(float) for t in Ts]).T, P / (R * T)]
    coef, *_ = np.linalg.lstsq(X, L, rcond=None)
    lnps, vs = coef[:-1], coef[-1]
    ps298 = COMPTOX["Valsartan"]["VP_25C_mmHg"]["ACD/Labs Percepta 2023.1.2"] * MMHG
    b = np.polyfit(np.r_[1 / 298.15, 1 / Ts], np.r_[np.log(ps298), lnps], 1)
    dH = -b[0] * R
    # rebuild their Table 4 with these three numbers
    psat = ps298 * np.exp(-dH / R * (1 / T - 1 / 298.15))
    yrec = psat * np.exp(vs * P / (R * T)) / (rho * R * T * np.exp(dG / (R * T)))
    rows = [dict(T_K=float(t), P_MPa=float(p / 1e6), rho_kmol_m3=float(r / 1e3), y_exp_1e6=float(ye),
                 y_sim_paper_1e6=float(ys * 1e6), y_rebuilt_1e6=float(yr * 1e6), dG_kJmol=float(g / 1e3))
            for t, p, r, ye, ys, yr, g in zip(T, P, rho, yexp, ysim, yrec, dG)]
    return dict(vs_cm3mol=float(vs * 1e6), Psat_298_Pa=float(ps298), dHsub_kJmol=float(dH / 1e3),
                Psat_T_Pa={f"{t:.2f}": float(np.exp(lp)) for t, lp in zip(Ts, lnps)},
                max_dev_pct=float(np.max(np.abs(yrec / ysim - 1)) * 100), rows=rows)


def main():
    gc = gc_plus(SMILES)
    print("GC+ Everolimus:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in gc.items() if k != "groups"})
    chk = paper_check()
    print(f"paper check (valsartan): v_s {chk['vs_cm3mol']:.0f} cm3/mol, dHsub {chk['dHsub_kJmol']:.1f} kJ/mol, "
          f"Table 4 rebuilt within {chk['max_dev_pct']:.2f} %")
    out = dict(
        compound="Everolimus", smiles=SMILES, Tm_exp_K=TM_EXP, gc_plus=gc,
        gc_plus_source=("Hukkerikar AS, Sarup B, Ten Kate A, Abildskov J, Sin G, Gani R (2012) Group-contribution+ (GC+) "
                        "based estimation of properties of pure components: improved property estimation and uncertainty "
                        "analysis. Fluid Phase Equilib 321:25-43, doi:10.1016/j.fluid.2012.02.010 (functional forms); "
                        "group tables and fragmentation from ugropy 3.2.6, model 'Abdulelah-Gani' = Alshehri AS, Tula AK, "
                        "You F, Gani R (2022) Next generation pure component property estimation models. AIChE J "
                        "68:e17469, doi:10.1002/aic.17469"),
        mackay_source=("Mackay D, Bobra A, Chan DW, Shiu WY (1982) Vapor pressure correlations for low-volatility "
                       "environmental chemicals. Environ Sci Technol 16:645-649, doi:10.1021/es00104a004"),
        comptox=COMPTOX, comptox_url={k: COMPTOX_URL.format(v["dtxsid"]) for k, v in COMPTOX.items()},
        paper_method=dict(VP_25C_source="OPERA 2.6 (EPA CompTox); ACD/Labs, the paper's source, gives 0.0 mmHg",
                          VP_25C_Pa=COMPTOX["Everolimus"]["VP_25C_mmHg"]["OPERA 2.6"] * MMHG,
                          dHsub_kJmol=gc["dHvap298_kJmol"] + gc["dHfus_kJmol"],
                          dHsub_source="GC+ dHvap(298 K) + dHfus (the paper does not give its value)"),
        paper_check_valsartan=chk)
    p = C.RESULTS / "Psat_estimates.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
