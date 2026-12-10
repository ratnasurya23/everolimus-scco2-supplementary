#!/usr/bin/env python
"""
Creates ../../S1_solubility_data/results_10mey_dataset_revised.xlsx from the original ../../S1_solubility_data/results_10mey_dataset.xls.

The original file is never modified. Every changed cell in the revised file is filled yellow and carries a
comment with the original value; the sheet "Change_log" lists every change (and every issue deliberately
left unchanged) with its reason, source and confidence.

Usage:  python make_revised_excel.py        (needs LibreOffice `soffice` for the .xls -> .xlsx conversion)
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "S1_solubility_data" / "results_10mey_dataset.xls"
DST = HERE.parents[1] / "S1_solubility_data" / "results_10mey_dataset_revised.xlsx"
YELLOW = PatternFill("solid", fgColor="FFFF00")
GREEN = PatternFill("solid", fgColor="C6EFCE")
AUTHOR = "Data revision"

# Column letters (identical layout in Sheet1 and data for the first six columns)
COL = {"T": "A", "P": "B", "y": "C", "MW": "D", "Tm": "E", "rho": "F", "dD": "G", "dP": "H", "dH": "I"}

# ---------------------------------------------------------------------------------------------------------
# 1. Cell corrections.  (sheets, excel_row, column, new value, compound, reason, source, confidence)
# ---------------------------------------------------------------------------------------------------------
ESO_TP = {  # Excel row: (T, P) re-assigned from the CO2 density (Span-Wagner EOS / NIST WebBook)
    90: (308.2, 270), 91: (318.2, 120), 92: (318.2, 150), 93: (318.2, 180), 94: (318.2, 210),
    95: (318.2, 240), 96: (318.2, 270), 97: (328.2, 120), 98: (328.2, 150), 99: (328.2, 180),
    100: (328.2, 210), 101: (328.2, 240), 102: (328.2, 270), 103: (338.2, 120), 104: (338.2, 150),
}
EOS_SRC = "CO2 density in the row matches Span-Wagner EOS (NIST WebBook) at the new T,P to 0.01 kg/m3"
BOTH = ("Sheet1", "data")
CHANGES = []
for r, (t, p) in ESO_TP.items():
    CHANGES.append((BOTH, r, "T", t, "Esomeprazole", "T/P labels shifted (6 pressures typed as 5)", EOS_SRC, "High"))
    CHANGES.append((BOTH, r, "P", p, "Esomeprazole", "T/P labels shifted (6 pressures typed as 5)", EOS_SRC, "High"))
# Esomeprazole: the sheet held solubility in g/L x 1e-5, not mole fraction. Published mole fractions
# (Sodeifian, Derakhsheshpour, Sajadian, J. Supercrit. Fluids 154 (2019) 104606, doi:10.1016/j.supflu.2019.104606;
# per-point values from Sheikhshoaei & Sodeifian, Sci. Rep. 15:40287 (2025) Supplementary Table S1; 338.2 K/120 bar
# from the 2019 abstract). Converting these y with the sheet's densities reproduces every sheet value x1e5 within 1%.
ESO_SRC = ("Sodeifian et al., J. Supercrit. Fluids 154 (2019) 104606 (doi:10.1016/j.supflu.2019.104606); "
           "per-point y from Sheikhshoaei & Sodeifian, Sci. Rep. 15:40287 (2025), Suppl. Table S1")
ESO_Y = {(308.2, 120): 1.21e-4, (308.2, 150): 2.91e-4, (308.2, 180): 4.03e-4, (308.2, 210): 4.70e-4,
         (308.2, 240): 5.29e-4, (308.2, 270): 5.99e-4, (318.2, 120): 0.90e-4, (318.2, 150): 2.45e-4,
         (318.2, 180): 3.81e-4, (318.2, 210): 4.48e-4, (318.2, 240): 5.78e-4, (318.2, 270): 7.01e-4,
         (328.2, 120): 0.40e-4, (328.2, 150): 2.26e-4, (328.2, 180): 3.69e-4, (328.2, 210): 4.32e-4,
         (328.2, 240): 6.29e-4, (328.2, 270): 8.01e-4, (338.2, 120): 1.11e-5, (338.2, 150): 1.30e-4,
         (338.2, 180): 3.43e-4, (338.2, 210): 4.25e-4, (338.2, 240): 6.98e-4, (338.2, 270): 9.10e-4}
ESO_TM = 428.15
ESO_RHO_EOS = {(338.2, 150): 553.24, (338.2, 180): 649.67, (338.2, 210): 708.47, (338.2, 240): 750.13,
               (338.2, 270): 782.37}  # Span-Wagner EOS (NIST), 2 decimals like the rest of the block
for r in range(85, 105):
    t, p = ESO_TP.get(r, (None, None))
    if t is None:
        t, p = {85: (308.2, 120), 86: (308.2, 150), 87: (308.2, 180), 88: (308.2, 210), 89: (308.2, 240)}[r]
    CHANGES.append((BOTH, r, "y", ESO_Y[(t, p)], "Esomeprazole",
                    "Column held solubility in g/L x 1e-5, not mole fraction; replaced by the published mole fraction",
                    ESO_SRC, "High"))
    CHANGES.append((BOTH, r, "Tm", ESO_TM, "Esomeprazole", "Melting point 527 K matches no form; 428.15 K (155 C) "
                    "is the value used with this dataset in the scCO2 literature",
                    "Bahrami et al., Sci. Rep. 15:5192 (2025), Table 1 (PMC11822099); DrugBank 155 C", "Medium"))
CHANGES.append((BOTH, 104, "rho", 553.24, "Esomeprazole", "Row is 338.2 K/150 bar (S = 0.57 g/L); density "
                "649.67 (= 180 bar) was attached by mistake", "Span-Wagner EOS (NIST) at 338.2 K, 150 bar", "High"))
for r in range(50, 70):
    CHANGES.append((BOTH, r, "Tm", 457.3, "Letrozole", "Melting point typo 657.3 -> 457.3 K (= 184.15 C)",
                    "PubChem CID 3902 / Merck Index: mp 181-185 C (454-458 K)", "High"))
for r in range(105, 133):
    CHANGES.append((BOTH, r, "MW", 422.49, "Fludrocortisone acetate", "Molecular weight typo (digits swapped)",
                    "C23H31FO6 = 422.49 g/mol (PubChem CID 225609; also sheet results1)", "High"))
for r in range(133, 161):
    CHANGES.append((BOTH, r, "MW", 531.43, "Ketoconazole", "Molecular weight rounded (531.0)",
                    "C26H28Cl2N4O4 = 531.43 g/mol (PubChem CID 47576; also sheet results1)", "High"))
for r in range(197, 225):
    CHANGES.append((BOTH, r, "Tm", 540.15, "Lenalidomide",
                    "Melting point 560.8 K (287.7 C) is 19-23 K above all literature values; set to 267 C",
                    "Cayman CofA 14643: 267-269 C (dec); ChemicalBook: 265-268 C", "Medium"))
# predict sheet: the compound is Everolimus (Bu Ratna's corrected sheet, received 30 Nov 2026). The original sheet
# carried paclitaxel's MW (853.91) and Tm (489.15 K); solubility values and Hansen parameters were unchanged by her.
EVR_SRC = ("Bu Ratna's corrected predict sheet (results_10mey_dataset.xls, 30 Nov 2026): MW 958.224, Tm 381 K; "
           "C53H83NO14 = 958.22 g/mol (PubChem CID 6442177)")
for r in range(2, 26):
    CHANGES.append((("predict",), r, "MW", 958.22, "Everolimus",
                    "Compound is Everolimus; 853.91 g/mol was paclitaxel's molecular weight", EVR_SRC, "High"))
    CHANGES.append((("predict",), r, "Tm", 381.0, "Everolimus",
                    "Compound is Everolimus; 489.15 K was paclitaxel's melting point", EVR_SRC, "High"))

# Issues reviewed but deliberately NOT changed (need Bu Ratna's source)
NOT_CHANGED = [
    ("Sheet1/data", "E225:E252", "Metoprolol", "Tm 375 K matches no form (base ~323 K, tartrate 392-395 K, "
     "succinate 408-412 K)", "Kept: the measured form is unknown"),
    ("Sheet1/data", "E105:E132", "Fludrocortisone acetate", "Tm 483.4 K below stable form 506-507 K "
     "(metastable melt 478-481 K)", "Kept: may be the polymorph actually measured"),
    ("Sheet1", "G2:I49", "Imatinib mesylate, Sorafenib tosylate", "MW/Tm are the salt; Hansen parameters "
     "(results1) were computed for the free base", "Kept: Hansen values for the salts must be recomputed"),
]


NAMES_BY_MW = {589.71: "Imatinib mesylate", 637.03: "Sorafenib tosylate", 285.30: "Letrozole", 392.46: "Dexamethasone",
               345.42: "Esomeprazole", 422.49: "Fludrocortisone acetate", 531.43: "Ketoconazole",
               256.09: "Lamotrigine", 259.26: "Lenalidomide", 267.36: "Metoprolol", 586.19: "Montelukast",
               276.31: "Sulfabenzamide", 287.36: "Galantamine", 434.50: "Triamcinolone acetonide",
               382.89: "Loratadine", 151.25: "Amantadine"}
MW_2DEC = {392.5: 392.46, 345.417: 345.42, 259.25: 259.26, 586.2: 586.19, 287.359: 287.36, 382.88: 382.89}
HEAD_S1 = ["T (K)", "P (bar)", "Solubility, y (mole fraction)", "Molecular weight (g/mol)", "Melting point (K)",
           "CO2 density (kg/m3)", "Hansen dD (MPa^0.5)", "Hansen dP (MPa^0.5)", "Hansen dH (MPa^0.5)"]
NUMFMT = ["0.0", "0.0", "0.000E+00", "0.00", "0.00", "0.00", "0.0000", "0.0000", "0.0000"]


def last_row(ws):
    r = ws.max_row
    while r > 1 and ws.cell(r, 1).value is None:
        r -= 1
    return r


def tidy(wb, log):
    """Consistency pass: densities, MW decimals, precision, headers, compound names, stray cells, formats."""
    from CoolProp.CoolProp import PropsSI

    def mark(ws, cell, old, new, cmpd, col, reason, src, conf="High"):
        cell.value = new
        cell.fill = YELLOW
        cell.comment = Comment(f"Original value: {old}\n{reason}\nSource: {src}", AUTHOR, width=320, height=110)
        log.append({"Sheet": ws.title, "Cell": cell.coordinate, "Compound": cmpd, "Column": col,
                    "Original value": old, "New value": new, "Reason": reason, "Source": src,
                    "Confidence": conf, "Status": "Changed"})

    for sname in ("Sheet1", "data", "predict"):
        ws = wb[sname]
        n = last_row(ws)
        for r in range(2, n + 1):
            T, P, mw = ws.cell(r, 1).value, ws.cell(r, 2).value, ws.cell(r, 4).value
            cmpd = "Everolimus" if sname == "predict" else NAMES_BY_MW.get(MW_2DEC.get(mw, mw), "?")
            # densities from one reference equation
            rho = round(PropsSI("D", "T", float(T), "P", float(P) * 1e5, "CO2"), 2)
            c = ws.cell(r, 6)
            if c.value is not None and abs(float(c.value) - rho) > 0.005:
                mark(ws, c, c.value, rho, cmpd, "rho", "Density made consistent: Span-Wagner EOS at the row's T and P, "
                     "2 decimals (was rounded or from another source)", "NIST WebBook / CoolProp (Span-Wagner 1996)")
            # molecular weight to 2 decimals
            if sname != "predict" and mw in MW_2DEC:
                mark(ws, ws.cell(r, 4), mw, MW_2DEC[mw], cmpd, "MW", "Molecular weight standardised to 2 decimals",
                     "Molecular formula (sheet results1)")
            # excess digits from unit conversion
            if sname != "predict" and cmpd in ("Imatinib mesylate", "Sorafenib tosylate"):
                c = ws.cell(r, 3)
                v = float(f"{float(c.value):.4g}")
                if v != c.value:
                    mark(ws, c, c.value, v, cmpd, "y", "Rounded to 4 significant figures (10-11 digits came from a unit "
                         "conversion)", "Formatting only; change < 0.05%")
            if sname == "Sheet1":
                ws.cell(r, 10, NAMES_BY_MW.get(ws.cell(r, 4).value, "?")).font = Font(name="Times New Roman", size=11)
        # Triamcinolone acetonide: identical Hansen values in both sub-blocks
        if sname == "Sheet1":
            rows = [r for r in range(2, n + 1) if ws.cell(r, 4).value == 434.5]
            ref = [ws.cell(rows[0], k).value for k in (7, 8, 9)]
            for r in rows:
                for k, v in zip((7, 8, 9), ref):
                    if ws.cell(r, k).value != v:
                        ws.cell(r, k).value = v  # floating-point noise (1e-14); not highlighted
            log.append({"Sheet": "Sheet1", "Cell": f"G{rows[0]}:I{rows[-1]}", "Compound": "Triamcinolone acetonide",
                        "Column": "Hansen", "Original value": "values differed at the 14th digit",
                        "New value": "identical in all 24 rows", "Reason": "Floating-point noise removed",
                        "Source": "sheet results1", "Confidence": "High", "Status": "Changed"})
        # headers, stray cells, formats, freeze panes
        if sname in ("Sheet1", "predict"):
            for k, h in enumerate(HEAD_S1, start=1):
                ws.cell(1, k).value = h
        else:
            for k, h in enumerate(HEAD_S1[:6], start=1):
                ws.cell(1, k).value = h
        if sname == "Sheet1":
            ws.cell(1, 10, "Compound")
            ws.cell(1, 10).font = Font(name="Times New Roman", size=11)
        for row in ws.iter_rows(min_row=n + 1):
            for c in row:
                if isinstance(c.value, str) and not c.value.strip():
                    c.value = None
        for r in range(2, n + 1):
            for k, f in enumerate(NUMFMT[: (6 if sname == "data" else 9)], start=1):
                ws.cell(r, k).number_format = f
        ws.freeze_panes = "A2"
        log.append({"Sheet": sname, "Cell": "row 1", "Compound": "", "Column": "headers", "Original value": "",
                    "New value": "; ".join(HEAD_S1[: (6 if sname == "data" else 9)]),
                    "Reason": "Column names with units; the pressure column and Hansen dP no longer share the name 'P'"
                              + ("; Compound column (J) added" if sname == "Sheet1" else ""),
                    "Source": "", "Confidence": "", "Status": "Changed"})
    # data sheet: compound labels at the first row of each block (correct spelling, no hidden characters)
    ws = wb["data"]
    n = last_row(ws)
    for r in range(1, n + 1):
        for k in (8, 9):
            v = ws.cell(r, k).value
            if isinstance(v, str) and not v.startswith("="):
                ws.cell(r, k).value = None
    ws.cell(1, 8, "Compound (first row of each block)")
    prev = None
    for r in range(2, n + 1):
        nm = NAMES_BY_MW.get(ws.cell(r, 4).value)
        if nm != prev:
            ws.cell(r, 8, nm).font = Font(name="Times New Roman", size=11, bold=True)
            prev = nm
    log.append({"Sheet": "data", "Cell": "column H", "Compound": "", "Column": "labels",
                "Original value": "13 labels, 2 compounds unlabelled, misspellings, hidden characters",
                "New value": "one correct label at the start of each of the 16 compound blocks",
                "Reason": "Label tidy-up", "Source": "", "Confidence": "", "Status": "Changed"})


def find_esomeprazole_extra_rows():
    """Rows missing from the sheet but published in the original paper (filled in when the source is found)."""
    return [{"T": 338.2, "P": p, "y": ESO_Y[(338.2, p)], "rho": ESO_RHO_EOS[(338.2, p)],
             "source": ESO_SRC + "; density: Span-Wagner EOS (NIST)"} for p in (180, 210, 240, 270)]


def main():
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["soffice", "--headless", "--convert-to", "xlsx", "--outdir", str(tmp), str(SRC)],
                   check=True, capture_output=True)
    wb = load_workbook(tmp / (SRC.stem + ".xlsx"))
    s1, dsh = wb["Sheet1"], wb["data"]

    # sanity checks: we are editing the rows we think we are
    assert s1["D90"].value == 345.417 and s1["F90"].value == 912.88, "unexpected Esomeprazole layout"
    assert s1["D280"].value == 586.2 and s1["D281"].value == 276.31, "unexpected Montelukast layout"
    assert s1["E50"].value == 657.3 and s1["D50"].value == 285.3, "unexpected Letrozole layout"
    assert s1["D105"].value == 442.9 and s1["D197"].value == 259.25, "unexpected layout"
    pr = wb["predict"]
    assert pr["D2"].value == 853.91 and pr["E2"].value == 489.15 and pr["A25"].value == 338, "unexpected predict layout"

    changes = list(CHANGES)
    for c in ("dD", "dP", "dH"):
        changes.append((("Sheet1",), 280, c, s1[f"{COL[c]}279"].value, "Montelukast",
                        "Row carried Sulfabenzamide's Hansen parameters (fill-down error)",
                        "Other 27 Montelukast rows and sheet results1", "High"))

    log = []
    for sheets, r, c, new, cmpd, reason, src, conf in changes:
        for sname in sheets:
            ws = wb[sname]
            cell = ws[f"{COL[c]}{r}"]
            old = cell.value
            if old == new:
                continue
            cell.value = new
            cell.fill = YELLOW
            cell.comment = Comment(f"Original value: {old}\n{reason}\nSource: {src}", AUTHOR, width=320, height=110)
            log.append({"Sheet": sname, "Cell": cell.coordinate, "Compound": cmpd, "Column": c,
                        "Original value": old, "New value": new, "Reason": reason, "Source": src,
                        "Confidence": conf, "Status": "Changed"})

    # missing rows (inserted directly after the Esomeprazole block, row 104)
    extra = find_esomeprazole_extra_rows()
    if extra:
        hansen = [s1[f"{COL[c]}85"].value for c in ("dD", "dP", "dH")]
        for sname in BOTH:
            ws = wb[sname]
            ws.insert_rows(105, amount=len(extra))
            for i, row in enumerate(extra):
                rr = 105 + i
                vals = [row["T"], row["P"], row["y"], 345.417, ESO_TM, row["rho"]] + (hansen if sname == "Sheet1" else [])
                for j, v in enumerate(vals, start=1):
                    cell = ws.cell(rr, j, v)
                    cell.font = Font(name="Times New Roman", size=11)
                    cell.fill = GREEN
                ws.cell(rr, 1).comment = Comment(f"Row added: missing from the original sheet.\nSource: {row['source']}",
                                                 AUTHOR, width=320, height=90)
                log.append({"Sheet": sname, "Cell": f"A{rr}:{get_column_letter(len(vals))}{rr}",
                            "Compound": "Esomeprazole", "Column": "row",
                            "Original value": "(missing)", "New value": f"T={row['T']}, P={row['P']}, y={row['y']}",
                            "Reason": "Data point missing from the sheet", "Source": row["source"],
                            "Confidence": "High", "Status": "Added"})
        # shift logged cell references below the insertion point
        for e in log:
            if e["Status"] == "Changed":
                col = "".join(ch for ch in e["Cell"] if ch.isalpha())
                num = int("".join(ch for ch in e["Cell"] if ch.isdigit()))
                if num >= 105:
                    e["Cell"] = f"{col}{num + len(extra)}"

    tidy(wb, log)

    for sh, rng, cmpd, issue, decision in NOT_CHANGED:
        log.append({"Sheet": sh, "Cell": rng, "Compound": cmpd, "Column": "", "Original value": "", "New value": "",
                    "Reason": issue, "Source": "see audit doc", "Confidence": "", "Status": decision})

    # Change_log sheet
    if "Change_log" in wb.sheetnames:
        del wb["Change_log"]
    ws = wb.create_sheet("Change_log", 0)
    head = ["Status", "Sheet", "Cell", "Compound", "Column", "Original value", "New value", "Reason", "Source",
            "Confidence"]
    ws.append(["Revision of results_10mey_dataset.xls. Yellow cells = corrected value (comment shows the "
               "original); green rows = added data. The original file is unchanged."])
    ws.append([])
    ws.append(head)
    for e in log:
        ws.append([e[h] for h in head])
    bold = Font(name="Arial", size=10, bold=True)
    for c in ws[3]:
        c.font = bold
        c.fill = PatternFill("solid", fgColor="D9D9D9")
    ws["A1"].font = Font(name="Arial", size=10, italic=True)
    for row in ws.iter_rows(min_row=4):
        for c in row:
            c.font = Font(name="Arial", size=10)
            c.alignment = Alignment(vertical="top", wrap_text=c.column_letter in ("H", "I", "A"))
    widths = {"A": 30, "B": 11, "C": 12, "D": 24, "E": 8, "F": 16, "G": 16, "H": 60, "I": 60, "J": 11}
    for k, v in widths.items():
        ws.column_dimensions[k].width = v
    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A3:J{ws.max_row}"

    wb.save(DST)
    shutil.rmtree(tmp, ignore_errors=True)
    n_changed = sum(1 for e in log if e["Status"] == "Changed")
    n_added = sum(1 for e in log if e["Status"] == "Added")
    print(f"saved {DST.name}: {n_changed} cells changed, {n_added} rows added, "
          f"{len(NOT_CHANGED)} issues logged as not changed")


if __name__ == "__main__":
    main()
