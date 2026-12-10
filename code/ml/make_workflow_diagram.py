#!/usr/bin/env python
"""Left-to-right flowchart of the machine-learning workflow.

Writes results/figures/00_ml_workflow.{png,pdf,svg}. Counts are read from results/summary.json.
Usage:  python make_workflow_diagram.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = RES / "figures"
S = json.loads((RES / "summary.json").read_text())
n, nc, ne = S["n_train"], S["n_compounds"], S["n_ext"]

INK, INK2 = "#0b0b0b", "#3d3c39"
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white"})

fig = plt.figure(figsize=(17, 5.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(-2.2, 33)
ax.axis("off")

BW, BH = 11.4, 6.4  # box width / height


def box(cx, cy, title, fc, tc="white", caption=None, cap_above=False, sub=None):
    ax.add_patch(FancyBboxPatch((cx - BW / 2, cy - BH / 2), BW, BH, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=fc, ec="#1f1f1d", lw=1.1))
    ax.text(cx, cy + (0.9 if sub else 0), title, ha="center", va="center", fontsize=12.5, color=tc, linespacing=1.25)
    if sub:
        ax.text(cx, cy - 1.9, sub, ha="center", va="center", fontsize=9.2, color=tc, linespacing=1.25)
    if caption:
        y = cy + BH / 2 + 0.7 if cap_above else cy - BH / 2 - 0.7
        ax.text(cx, y, caption, ha="center", va="bottom" if cap_above else "top", fontsize=9.6, color=INK2,
                linespacing=1.35)
    return dict(l=cx - BW / 2, r=cx + BW / 2, t=cy + BH / 2, b=cy - BH / 2, cx=cx, cy=cy)


def arrow(p0, p1, dotted=False):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=17, lw=1.8, color=INK,
                                 linestyle=(0, (2, 3)) if dotted else "-", shrinkA=0, shrinkB=0))


def poly_arrow(pts):
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=INK, lw=1.8, solid_capstyle="butt", solid_joinstyle="miter")
    arrow(pts[-2], pts[-1])


ymid = 15.5
A = box(8, 26, "Data collection", "#86b6ef", INK, f"{nc} drugs from published studies:\nMW, Tm, Hansen δD, δP, δH",
        cap_above=True)
B = box(8, 5.5, "Drug solubility\ndata", "#1baf7a", "white", f"{n} points: T, P, ρ(CO₂), solubility y")
C = box(25, ymid, "Feature construction", "#e34948", "white", sub="8 inputs: T, P, ρ, MW, Tm,\nδD, δP, δH  ·  target log₁₀ y")
D = box(40.5, ymid, "Data\npreprocessing", "#eda100", INK,
        "Cleaning and revision\nStandardisation\nTrain/test split: 80/20\nCross-validation: 5-fold")
E = box(56, ymid, "Models\ntraining", "#6250d6", "white",
        "13 models: CatBoost, AdaBoost,\nRandom Forest, XGBoost, …\nOptuna tuning")
F = box(72, 27, "Interpretation\nmodel", "#eda100", INK, None)
ax.text(F["r"] + 0.8, F["cy"], "SHAP, feature\nimportance, PDP", ha="left", va="center", fontsize=9.6, color=INK2,
        linespacing=1.35)
G = box(72, ymid, "Models\nevaluation", "#2a78d6", "white",
        "R², MSE, MAE, RMSE, AARD\nHold-out, CV, leave-one-\ncompound-out")
H = box(89, ymid, "Solubility\nprediction", "#008300", "white",
        f"External drug ({ne} points)\ncompared with experiment")

arrow((A["cx"], A["b"]), (B["cx"], B["t"]), dotted=True)
poly_arrow([(A["r"], A["cy"]), (C["cx"], A["cy"]), (C["cx"], C["t"])])
poly_arrow([(B["r"], B["cy"]), (C["cx"], B["cy"]), (C["cx"], C["b"])])
arrow((C["r"], ymid), (D["l"], ymid))
arrow((D["r"], ymid), (E["l"], ymid))
arrow((E["r"], ymid), (G["l"], ymid))
poly_arrow([(E["cx"], E["t"]), (E["cx"], F["cy"]), (F["l"], F["cy"])])
arrow((G["r"], ymid), (H["l"], ymid))

FIG.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(FIG / f"00_ml_workflow.{ext}")
print("saved", FIG / "00_ml_workflow.png")
