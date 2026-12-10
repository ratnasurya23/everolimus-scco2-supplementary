#!/usr/bin/env python
"""Sheet 'Eq5_calculator' in results/MD_results.xlsx: the Table 4 calculation with live Excel formulas.

Everything in the other sheets is a fixed value written by Python. This sheet repeats the solubility calculation of
06_solubility.py with Excel formulas, so the reader can check every step and change the inputs (yellow cells):
  Eq. (5)  y2 = Psat exp(vs P / RT) / (rho R T exp(dG_solv / RT))        (Psat << P)
  A  Psat fitted to the measured points: ln Psat = A - B/T, A and B by LINEST
  S  Psat from the structure (GC+ group contribution, measured Tm)
  P  Psat as in the paper (database value at 25 °C + Clausius-Clapeyron)
  U  the reader's own Psat at 25 °C and dHsub
Fixed inputs per condition: T, P, CO2 density (Span-Wagner), dG_solv (MD, BAR) and the measured y2.

Run after 06a_psat_estimates.py and 06_solubility.py. The formulas have no stored results until the file is opened in
Excel (set to recalculate on load) or recalculated with LibreOffice.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

S06 = importlib.import_module("06_solubility")
BOOK = C.RESULTS / "MD_results.xlsx"
SHEET = "Eq5_calculator"
FONT = "Calibri"
BLUE, BLACK, GREY = "0000FF", "000000", "595959"
YELLOW = PatternFill("solid", fgColor="FFFF00")
HEAD = PatternFill("solid", fgColor="DCE6F0")
SECT = PatternFill("solid", fgColor="F2F2F2")
THIN = Side(style="thin", color="BFBFBF")
SCI, F3, F2, F1 = "0.000E+00", "0.000", "0.00", "0.0"


def main():
    d = pd.read_excel(BOOK, sheet_name="Solubility_vs_experiment").sort_values(["T_K", "P_MPa"]).reset_index(drop=True)
    est = json.loads(S06.PSAT_EST.read_text())
    g, pm = est["gc_plus"], est["paper_method"]
    fit = pd.read_excel(BOOK, sheet_name="Sublimation_pressure")
    dHs_A = float(fit.dH_sub_kJmol_A.iloc[0])
    psat298_A = float(pd.read_excel(BOOK, sheet_name="Psat_methods").set_index("key").loc["A", "Psat_298K_Pa"])

    wb = load_workbook(BOOK)
    if SHEET in wb.sheetnames:
        del wb[SHEET]
    ws = wb.create_sheet(SHEET, index=1)

    def put(cell, value, fmt=None, color=BLACK, bold=False, fill=None, size=11, italic=False, wrap=False):
        c = ws[cell]
        c.value = value
        c.font = Font(name=FONT, size=size, bold=bold, italic=italic, color=color)
        if fmt:
            c.number_format = fmt
        if fill:
            c.fill = fill
        if wrap:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        return c

    put("A1", "Eq. (5) calculator: solubility of Everolimus from the MD free energy (live Excel formulas)", bold=True, size=13)
    put("A2", "How to use: yellow cells (blue numbers) are inputs. Change any of them and every formula below updates. "
              "Black numbers are formulas. Columns A-E of the table are fixed values (conditions, MD result, measurement).",
        color=GREY)
    put("A3", "Eq. (5) of Behjati Rad et al. (2019): y2 = Psat · exp(vs·P/RT) / (ρ·R·T · exp(ΔGsolv/RT)),  "
              "with P − Psat ≈ P because Psat is tiny.", color=GREY)

    # ------------------------------------------------------------------ inputs (rows 5-26)
    def section(row, text):
        for col in "ABCD":
            ws[f"{col}{row}"].fill = SECT
        put(f"A{row}", text, bold=True, fill=SECT)

    def inp(row, label, value, unit, note, fmt=F3, is_input=True):
        put(f"A{row}", label)
        put(f"B{row}", value, fmt, BLUE if is_input else BLACK, fill=YELLOW if is_input else None)
        put(f"C{row}", unit, color=GREY)
        put(f"D{row}", note, color=GREY)

    for col, h in zip("ABCD", ["Input", "Value", "Unit", "Note / source"]):
        put(f"{col}5", h, bold=True, fill=HEAD)
    inp(6, "R", S06.R, "J mol⁻¹ K⁻¹", "gas constant", "0.000000000")
    inp(7, "MW", C.MW_SOLUTE, "g mol⁻¹", "Everolimus, C53H83NO14", F2)
    inp(8, "Solid density", S06.RHO_SOLID, "g cm⁻³", "ACD/Labs prediction, +- 0.1 (no published value); the paper used 1.20 for valsartan", F2)
    inp(9, "vs, molar volume of the solid", "=B7/B8*1E-6", "m³ mol⁻¹", "MW divided by the solid density", "0.000000E+00", is_input=False)

    T0, T1 = 30, 30 + len(d) - 1          # data rows
    rI, rJ = f"I{T0}:I{T1}", f"J{T0}:J{T1}"
    section(11, "A: Psat fitted to the measured points, ln Psat = A − B/T (Clausius–Clapeyron, 2 parameters)")
    inp(12, "A", f"=INDEX(LINEST({rI},{rJ}),1,2)", "–", "intercept of column I against column J (all 24 points)",
        "0.0000", is_input=False)
    inp(13, "B", f"=-INDEX(LINEST({rI},{rJ}),1,1)", "K", "minus the slope of column I against column J", "0.0",
        is_input=False)
    inp(14, "ΔHsub implied by the fit", "=B13*B6/1000", "kJ mol⁻¹", "B times R", F1, is_input=False)
    section(15, "S: Psat from the structure, ln(Psat/101325 Pa) = −(ΔHvap/R)(1/T − 1/Tb) − (ΔHfus/R)(1/T − 1/Tm)")
    inp(16, "Tb, normal boiling point", g["Tb_K"], "K", "group contribution GC+ (Hukkerikar et al. 2012), "
        "scripts/06a_psat_estimates.py", F2)
    inp(17, "ΔHvap", g["dHvap298_kJmol"], "kJ mol⁻¹", "GC+, at 298 K", F2)
    inp(18, "ΔHfus", g["dHfus_kJmol"], "kJ mol⁻¹", "GC+", F2)
    inp(19, "Tm", est["Tm_exp_K"], "K", "measured (Bu Ratna)", F2)
    section(20, "P: Psat as in the paper, Psat(T) = Psat(25 °C) · exp[−(ΔHsub/R)(1/T − 1/298.15)]")
    inp(21, "Psat at 25 °C", pm["VP_25C_Pa"] / 133.322368, "mmHg", "OPERA 2.6 prediction (EPA CompTox); ACD/Labs, the "
        "paper's source, gives 0.0 mmHg for Everolimus", "0.000E+00")
    inp(22, "Psat at 25 °C", "=B21*133.322368", "Pa", "1 mmHg = 133.322368 Pa", "0.000E+00", is_input=False)
    inp(23, "ΔHsub", "=B17+B18", "kJ mol⁻¹", "ΔHvap + ΔHfus (GC+); the paper does not state its value "
        "(its valsartan table implies 137)", F1, is_input=False)
    section(24, "U: your own Psat, Psat(T) = Psat(25 °C) · exp[−(ΔHsub/R)(1/T − 1/298.15)]")
    inp(25, "Psat at 25 °C", psat298_A, "Pa", "start value = model A at 298.15 K; replace with your own", "0.000E+00")
    inp(26, "ΔHsub", dHs_A, "kJ mol⁻¹", "start value = model A; replace with your own", F1)

    # ------------------------------------------------------------------ table (rows 28-)
    put("A28", "Per condition. Columns A–E: fixed values (T, P, CO2 density from the Span–Wagner EOS and ΔGsolv from "
               "sheet Solubility_vs_experiment; y2 measured from Bu Ratna's predict sheet).", color=GREY)
    heads = ["T (K)", "P (MPa)", "ρ CO2 (kmol m⁻³)", "ΔGsolv MD (kJ mol⁻¹)", "y2 measured",
             "exp(vs·P/RT)", "ρRT·exp(ΔG/RT) (Pa)", "y2/Psat (Pa⁻¹)", "ln Psat needed by the point", "1/T (K⁻¹)",
             "Psat A (Pa)", "y2 sim A", "ARD A (%)", "Psat S (Pa)", "y2 sim S", "ARD S (%)",
             "Psat P (Pa)", "y2 sim P", "ARD P (%)", "Psat U (Pa)", "y2 sim U", "ARD U (%)",
             "10⁵ y2 measured", "10⁵ y2 sim A"]
    cols = [chr(ord("A") + i) for i in range(len(heads))]
    for c, h in zip(cols, heads):
        put(f"{c}29", h, bold=True, fill=HEAD, wrap=True)
        ws[f"{c}29"].border = Border(bottom=THIN)
    R = "$B$6"
    for i, r in d.iterrows():
        n = T0 + i
        put(f"A{n}", float(r.T_K), F2, BLUE)
        put(f"B{n}", float(r.P_MPa), F1, BLUE)
        put(f"C{n}", float(r.rho_EOS_kmol_m3), "0.0000", BLUE)
        put(f"D{n}", float(r.BAR_dG_solv), F3, BLUE)
        put(f"E{n}", float(r.y_exp), SCI, BLUE)
        put(f"F{n}", f"=EXP($B$9*B{n}*1E6/({R}*A{n}))", SCI)
        put(f"G{n}", f"=C{n}*1000*{R}*A{n}*EXP(D{n}*1000/({R}*A{n}))", SCI)
        put(f"H{n}", f"=F{n}/G{n}", SCI)
        put(f"I{n}", f"=LN(E{n}/H{n})", F3)
        put(f"J{n}", f"=1/A{n}", "0.0000000")
        put(f"K{n}", f"=EXP($B$12-$B$13/A{n})", SCI)
        put(f"L{n}", f"=K{n}*H{n}", SCI)
        put(f"M{n}", f"=ABS(L{n}-E{n})/E{n}*100", F1)
        put(f"N{n}", f"=101325*EXP(-$B$17*1000/{R}*(1/A{n}-1/$B$16)-$B$18*1000/{R}*(1/A{n}-1/$B$19))", SCI)
        put(f"O{n}", f"=N{n}*H{n}", SCI)
        put(f"P{n}", f"=ABS(O{n}-E{n})/E{n}*100", F1)
        put(f"Q{n}", f"=$B$22*EXP(-$B$23*1000/{R}*(1/A{n}-1/298.15))", SCI)
        put(f"R{n}", f"=Q{n}*H{n}", SCI)
        put(f"S{n}", f"=ABS(R{n}-E{n})/E{n}*100", SCI)
        put(f"T{n}", f"=$B$25*EXP(-$B$26*1000/{R}*(1/A{n}-1/298.15))", SCI)
        put(f"U{n}", f"=T{n}*H{n}", SCI)
        put(f"V{n}", f"=ABS(U{n}-E{n})/E{n}*100", F1)
        put(f"W{n}", f"=E{n}*1E5", F2)
        put(f"X{n}", f"=L{n}*1E5", F2)
    s0 = T1 + 2
    put(f"A{s0}", "AARD (%)", bold=True)
    put(f"A{s0 + 1}", "Points within a factor 2 (%)", bold=True)
    put(f"A{s0 + 2}", "Mean log10(y2 sim / y2 measured)", bold=True)
    for ysim, ard in (("L", "M"), ("O", "P"), ("R", "S"), ("U", "V")):
        ys, ye = f"{ysim}{T0}:{ysim}{T1}", f"E{T0}:E{T1}"
        put(f"{ard}{s0}", f"=AVERAGE({ard}{T0}:{ard}{T1})", F1 if ard in "MPV" else SCI, bold=True)
        put(f"{ard}{s0 + 1}", f"=SUMPRODUCT(({ys}/{ye}<2)*({ye}/{ys}<2))/COUNT({ye})*100", F1, bold=True)
        put(f"{ard}{s0 + 2}", f"=SUMPRODUCT(LOG10({ys}/{ye}))/COUNT({ye})", "+0.00;-0.00", bold=True)
    put(f"A{s0 + 4}", "Model A should reproduce sheet Table4_paper_format and Solubility_fit (AARD 490 %). Changing only "
                      "the Psat inputs moves each isotherm up or down by a constant factor; the change of y2 with pressure "
                      "comes from the MD (column D) and the pressure factor (column F).", color=GREY)

    widths = {"A": 30, "B": 16, "C": 14, "D": 16}
    for c in cols:
        ws.column_dimensions[c].width = widths.get(c, 13)
    ws.row_dimensions[29].height = 45
    for row in range(6, 27):
        ws[f"D{row}"].alignment = Alignment(wrap_text=False)
    ws["B12"].comment = Comment("LINEST of ln Psat (needed) against 1/T: Excel returns {slope, intercept}.", "MD study")
    wb.calculation.fullCalcOnLoad = True
    wb.save(BOOK)
    print(f"wrote sheet {SHEET} ({len(d)} conditions) in {BOOK.name}")


if __name__ == "__main__":
    main()
