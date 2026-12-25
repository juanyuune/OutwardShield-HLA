#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r11_fig1_intro_concept_vector.py
Deterministically renders Figure 1 (Introduction Overall Concept & Problem Significance)
as a 100% true-vector, selectable-text publication schematic (.pdf + editable .svg + 600-DPI .png)
at exact 1:1 single-column print width (6.24 in x 5.62 in; 158.5 mm x 142.8 mm):
  - Zero in-figure title banner; bold lowercase panel labels a, b, c, d; zero section (§) tags
  - Crisp sharp hairline rectangles & flat fills (zero rounded badges, clipart, gradients, shadows)
  - Every text element >= 7.15 pt at 158.5 mm print width (exceeding 6.5 pt minimum)
  - Monotonically separated grayscale luminances & distinct marker shapes (squares vs circles)
  - Panel d presents conceptual bidirectional dissociation arrows under within-study conditioning.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, Arc

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
})

ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
FIGS = ROOT / "figures"
PREVIEW_DIR = os.environ.get("OUTWARDSHIELD_PREVIEW_DIR", "")

# Monotonically separated grayscale luminances (L = 0.027 -> 0.108 -> 0.198 -> 0.383)
NAVY = "#142F4C"
RUST = "#A63618"
TEAL = "#0E8A7D"
OCHRE = "#D99B26"
OCHRE_INK = "#7C4A03"
SLATE = "#475569"
INK = "#0F172A"
MUTED = "#64748B"
RULE = "#CBD5E1"
TINT_NAVY = "#F4F7FA"
TINT_TEAL = "#F0FAF8"
TINT_RUST = "#FDF3F1"
TINT_OCHRE = "#FEF9EE"
TINT_GRAY = "#F8FAFC"


def sbox(ax, x, y, w, h, fc="white", ec=RULE, lw=0.75, top_bar=None, left_bar=None):
    """Crisp sharp Nature/ACS technical rectangle with optional flat accent rule."""
    rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(rect)
    if top_bar is not None:
        ax.add_patch(Rectangle((x, y + h - 0.018), w, 0.018, facecolor=top_bar, edgecolor="none"))
    if left_bar is not None:
        ax.add_patch(Rectangle((x, y), 0.012, h, facecolor=left_bar, edgecolor="none"))
    return rect


def build_fig1() -> None:
    fig = plt.figure(figsize=(6.24, 5.62), facecolor="white")

    # 3-tier portrait layout: Panel a (top), Panels b & c (middle 2-col), Panel d (bottom)
    ax_a = fig.add_axes([0.02, 0.680, 0.96, 0.310])
    ax_b = fig.add_axes([0.02, 0.348, 0.465, 0.308])
    ax_c = fig.add_axes([0.515, 0.348, 0.465, 0.308])
    ax_d = fig.add_axes([0.02, 0.018, 0.96, 0.305])

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ==================== PANEL a: Two-Stage Biophysical Cascade ====================
    ax_a.text(0.004, 0.968, "a", fontsize=11.5, fontweight="bold", color=INK, va="top")
    ax_a.text(0.038, 0.960, "Two-stage HLA-I biophysical cascade and post-presentation bottleneck",
              fontsize=8.7, fontweight="bold", color=INK, va="top")

    # Left biophysical schematic frame (x: 0.008..0.585)
    sbox(ax_a, 0.008, 0.025, 0.577, 0.855, fc="white", ec=RULE, lw=0.75)

    # APC lipid bilayer strip at bottom
    ax_a.add_patch(Rectangle((0.030, 0.112), 0.530, 0.044, facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.6))
    for lx in np.linspace(0.045, 0.545, 22):
        ax_a.add_patch(Circle((lx, 0.156), 0.0065, facecolor="#94A3B8", edgecolor="none"))
    ax_a.text(0.295, 0.045, "APC plasma membrane", fontsize=7.25, color=SLATE, ha="center", va="bottom")

    # HLA-I groove cross-section shifted left (-0.018 -> x: 0.067..0.492, center = 0.280)
    groove_pts = [
        (0.067, 0.156), (0.067, 0.428), (0.127, 0.428), (0.137, 0.248), (0.187, 0.248),
        (0.197, 0.395), (0.363, 0.395), (0.373, 0.248), (0.423, 0.248), (0.433, 0.428),
        (0.492, 0.428), (0.492, 0.156)
    ]
    ax_a.add_patch(Polygon(groove_pts, closed=True, facecolor="#E6EEF6", edgecolor=NAVY, lw=0.95))
    ax_a.text(0.162, 0.200, "Pocket B", fontsize=7.2, color=NAVY, ha="center", va="center")
    ax_a.text(0.398, 0.200, "Pocket F", fontsize=7.2, color=NAVY, ha="center", va="center")
    ax_a.text(0.280, 0.312, "HLA-I groove", fontsize=7.35, fontweight="bold", color=NAVY, ha="center", va="center")

    # Peptide backbone & side-chain beads with widened P3..P7 arch neck
    pep_xy = [
        (0.106, 0.462, SLATE),
        (0.162, 0.285, NAVY),
        (0.196, 0.478, SLATE),
        (0.238, 0.568, TEAL),
        (0.280, 0.618, RUST),
        (0.322, 0.578, TEAL),
        (0.364, 0.488, TEAL),
        (0.398, 0.285, NAVY),
    ]
    ax_a.plot([p[0] for p in pep_xy], [p[1] for p in pep_xy], color=INK, lw=1.25, zorder=3)
    ax_a.add_patch(Arc((0.296, 0.545), 0.195, 0.215, angle=0, theta1=12, theta2=168,
                       color=TEAL, lw=0.95, ls="--"))
    for x, y, col in pep_xy:
        ax_a.add_patch(Circle((x, y), 0.016, facecolor=col, edgecolor="white", lw=0.65, zorder=4))

    # Anchor labels placed inside the open left/right groove shoulders with hairline ticks (zero V-strut clash!)
    ax_a.text(0.097, 0.310, "P2", fontsize=7.25, fontweight="bold", color=NAVY, ha="center", va="center")
    ax_a.plot([0.116, 0.145], [0.304, 0.290], color=NAVY, lw=0.65)
    ax_a.text(0.462, 0.310, "P\u03a9", fontsize=7.25, fontweight="bold", color=NAVY, ha="center", va="center")
    ax_a.plot([0.415, 0.443], [0.290, 0.304], color=NAVY, lw=0.65)

    # 2-line central bulge label cleanly inside the widened 0.196..0.364 span
    ax_a.text(0.280, 0.468, "Central bulge\n(P4\u2013P\u03a9-1)", fontsize=7.15, fontweight="bold",
              color=TEAL, ha="center", va="center", linespacing=1.12)

    # Outward SASA callout shifted left to x=0.408 so right margin to x=0.585 is >4.5 mm
    ax_a.text(0.408, 0.640, "Outward SASA /\nWT\u2192Mut or PTM", fontsize=7.15, color=RUST,
              ha="left", va="center", linespacing=1.18)
    ax_a.plot([0.296, 0.402], [0.620, 0.640], color=RUST, lw=0.75)

    # Incoming CD8+ TCR CDR loops at top (shifted left to center x=0.280)
    sbox(ax_a, 0.165, 0.770, 0.235, 0.084, fc=TINT_TEAL, ec=TEAL, lw=0.85)
    ax_a.text(0.282, 0.812, "CD8+ TCR (CDR\u03b1 / CDR\u03b2)", fontsize=7.3, fontweight="bold",
              color=TEAL, ha="center", va="center")
    ax_a.add_patch(Arc((0.240, 0.770), 0.066, 0.12, angle=0, theta1=180, theta2=360, color=TEAL, lw=1.15))
    ax_a.add_patch(Arc((0.325, 0.770), 0.066, 0.12, angle=0, theta1=180, theta2=360, color=TEAL, lw=1.15))

    # Stage 1 & Stage 2 labels positioned cleanly inside frame (y=0.555 & y=0.758)
    ax_a.text(0.020, 0.555, "Stage 1:\nGroove\npresentation", fontsize=7.15, fontweight="bold",
              color=NAVY, va="center", linespacing=1.10)
    ax_a.text(0.020, 0.758, "Stage 2:\nOutward TCR\nrecognition", fontsize=7.15, fontweight="bold",
              color=TEAL, va="center", linespacing=1.10)

    # Right conceptual framing panels in Panel a (x: 0.605..0.992)
    sbox(ax_a, 0.605, 0.475, 0.387, 0.405, fc=TINT_NAVY, ec=NAVY, lw=0.75, left_bar=NAVY)
    ax_a.text(0.632, 0.808, "Post-presentation bottleneck", fontsize=7.8, fontweight="bold", color=NAVY)
    ax_a.text(0.632, 0.622, "Most presented peptides\ndo not trigger a\nT-cell response.",
              fontsize=7.4, color=INK, va="center", linespacing=1.20)

    sbox(ax_a, 0.605, 0.025, 0.387, 0.410, fc=TINT_OCHRE, ec=OCHRE, lw=0.75, left_bar=OCHRE)
    ax_a.text(0.632, 0.365, "Central biophysical question", fontsize=7.8, fontweight="bold", color=OCHRE_INK)
    ax_a.text(0.632, 0.180, "Do outward SASA, mutation chemistry,\nor proteome dissimilarity add transferable\nskill beyond presentation strength?",
              fontsize=7.35, color=INK, va="center", linespacing=1.18)

    # ==================== PANEL b: Investigator-Gated Selection ====================
    ax_b.text(0.008, 0.968, "b", fontsize=11.5, fontweight="bold", color=INK, va="top")
    ax_b.text(0.082, 0.960, "Binder selection by experimental\nevidence versus by predicted score",
              fontsize=8.3, fontweight="bold", color=INK, va="top", linespacing=1.16)

    sbox(ax_b, 0.03, 0.648, 0.94, 0.132, fc=TINT_NAVY, ec=NAVY, lw=0.75)
    ax_b.text(0.50, 0.714, "Public HLA-I T-cell assays (n = 10,879)",
              fontsize=7.6, fontweight="bold", color=NAVY, ha="center", va="center")

    # Left branch: Wet-lab verified binders
    ax_b.annotate("", xy=(0.26, 0.584), xytext=(0.37, 0.648),
                  arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.95))
    sbox(ax_b, 0.03, 0.212, 0.45, 0.368, fc=TINT_TEAL, ec=TEAL, lw=0.8)
    ax_b.text(0.255, 0.558, "Experimentally verified\nbinders (n = 6,176)", fontsize=7.4, fontweight="bold",
              color=TEAL, ha="center", va="top", linespacing=1.10)
    ax_b.text(0.255, 0.330, "Multimer+, Elution+,\nor IC50 \u2264 500 nM\n(Higher T-cell+ rate)",
              fontsize=7.15, color=INK, ha="center", va="center", linespacing=1.10)

    # Right branch: Unverified assays
    ax_b.annotate("", xy=(0.74, 0.584), xytext=(0.63, 0.648),
                  arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.95))
    sbox(ax_b, 0.52, 0.212, 0.45, 0.368, fc=TINT_GRAY, ec=SLATE, lw=0.75)
    ax_b.text(0.745, 0.558, "Unverified assays\n(n = 4,703)", fontsize=7.4, fontweight="bold",
              color=SLATE, ha="center", va="top", linespacing=1.10)
    ax_b.text(0.745, 0.330, "No direct experimental\nbinder confirmation\n(Lower T-cell+ rate)",
              fontsize=7.15, color=MUTED, ha="center", va="center", linespacing=1.10)

    sbox(ax_b, 0.03, 0.018, 0.94, 0.170, fc=TINT_RUST, ec=RUST, lw=0.75, left_bar=RUST)
    ax_b.text(0.51, 0.103, "Condition on verified binders only; avoid in silico\npredictor gating that compresses presentation SD",
              fontsize=7.2, color=INK, ha="center", va="center", linespacing=1.16)

    # ==================== PANEL c: Cross-Study Prevalence Shortcut ====================
    ax_c.text(0.008, 0.968, "c", fontsize=11.5, fontweight="bold", color=INK, va="top")
    ax_c.text(0.082, 0.960, "Schematic: pooled prevalence\u2013\ndissimilarity association",
              fontsize=8.3, fontweight="bold", color=INK, va="top", linespacing=1.16)

    ox, oy, aw, ah = 0.17, 0.17, 0.78, 0.61
    ax_c.plot([ox, ox + aw], [oy, oy], color=INK, lw=0.85)
    ax_c.plot([ox, ox], [oy, oy + ah], color=INK, lw=0.85)
    ax_c.text(ox + aw / 2, 0.045, "Proteome dissimilarity (self \u2192 viral)", fontsize=7.4, fontweight="bold", color=INK, ha="center")
    ax_c.text(0.042, oy + ah / 2, "Study T-cell+ positivity rate", fontsize=7.4, fontweight="bold", color=INK,
              ha="center", va="center", rotation=90)
    ax_c.text(ox + 0.015, oy - 0.055, "Low", fontsize=7.15, color=MUTED)
    ax_c.text(ox + aw - 0.085, oy - 0.055, "High", fontsize=7.15, color=MUTED)
    ax_c.text(ox - 0.025, oy + 0.015, "Low", fontsize=7.15, color=MUTED, ha="right")
    ax_c.text(ox - 0.025, oy + ah - 0.045, "High", fontsize=7.15, color=MUTED, ha="right")

    # Lower-left cluster: Large human self & tumour screens (Navy squares)
    sq_pts = [(0.235, 0.225), (0.275, 0.265), (0.305, 0.215), (0.255, 0.300), (0.330, 0.250), (0.295, 0.198)]
    for sx, sy in sq_pts:
        ax_c.plot(sx, sy, marker="s", markersize=5.0, color=NAVY, markeredgecolor="white", markeredgewidth=0.5)
    ax_c.text(0.455, 0.278, "Large human self\n& tumour screens\n(low positivity rate)",
              fontsize=7.15, fontweight="bold", color=NAVY, va="center", linespacing=1.08)

    # Upper-right cluster: Focused viral cohorts (Rust circles)
    ci_pts = [(0.745, 0.655), (0.795, 0.715), (0.835, 0.625), (0.775, 0.590), (0.865, 0.735), (0.885, 0.675)]
    for cx, cy in ci_pts:
        ax_c.plot(cx, cy, marker="o", markersize=5.4, color=RUST, markeredgecolor="white", markeredgewidth=0.5)
    ax_c.text(0.505, 0.705, "Focused viral\nepitope studies\n(high positivity rate)",
              fontsize=7.15, fontweight="bold", color=RUST, ha="center", va="center", linespacing=1.12)

    # Dashed shortcut trend arrow + horizontal callout
    ax_c.annotate("", xy=(0.825, 0.670), xytext=(0.285, 0.260),
                  arrowprops=dict(arrowstyle="-|>", color=OCHRE_INK, lw=1.25, ls="--"))
    ax_c.text(0.655, 0.452, "Pooled dissimilarity\u2013\npositivity association", fontsize=7.15, fontweight="bold",
              color=OCHRE_INK, ha="left", va="center", linespacing=1.10)
    ax_c.plot([0.575, 0.646], [0.480, 0.455], color=OCHRE_INK, lw=0.7)

    # ==================== PANEL d: Four Safeguards & Bidirectional Dissociation ====================
    ax_d.text(0.004, 0.968, "d", fontsize=11.5, fontweight="bold", color=INK, va="top")
    ax_d.text(0.038, 0.960, "Methodological safeguards and the shift under within-study conditioning",
              fontsize=8.7, fontweight="bold", color=INK, va="top")

    # Left: 4 crisp sharp safeguard strips (x: 0.008..0.526)
    safeguards = [
        ("1", "Experimentally verified binders only (n = 6,176)", NAVY, TINT_NAVY),
        ("2", "Disjoint held-out studies & 1:1 mutant–WT pairs", TEAL, TINT_TEAL),
        ("3", "Same-row paired study-cluster bootstrap & ROC power", SLATE, TINT_GRAY),
        ("4", "Study-intercept decoupled Brier-skill calibration", OCHRE, TINT_OCHRE),
    ]
    for idx, (num, txt, col, bg) in enumerate(safeguards):
        yy = 0.675 - idx * 0.208
        sbox(ax_d, 0.008, yy, 0.518, 0.172, fc=bg, ec=col, lw=0.75)
        ax_d.add_patch(Rectangle((0.008, yy), 0.038, 0.172, facecolor=col, edgecolor="none"))
        num_col = INK if col == OCHRE else "white"
        ax_d.text(0.027, yy + 0.086, num, fontsize=7.8, fontweight="bold", color=num_col, ha="center", va="center")
        ax_d.text(0.060, yy + 0.086, txt, fontsize=7.3, fontweight="bold", color=INK, va="center")

    # Right: Pure conceptual bidirectional dissociation arrows (ZERO empirical Table 1 line plot!)
    sbox(ax_d, 0.550, 0.025, 0.442, 0.832, fc="white", ec=RULE, lw=0.75)
    ax_d.text(0.771, 0.798, "Shift on identical assay rows", fontsize=7.65, fontweight="bold",
              color=INK, ha="center")
    ax_d.text(0.771, 0.722, "(Cross-study pooling  \u2192  Within-study conditioning)",
              fontsize=7.15, color=SLATE, ha="center")

    y_pool = 0.465
    y_null = 0.215
    ax_d.plot([0.575, 0.968], [y_pool, y_pool], color="#94A3B8", lw=0.75, ls="--")
    ax_d.plot([0.575, 0.968], [y_null, y_null], color=MUTED, lw=0.85, ls=":")
    ax_d.text(0.966, 0.095, "Random-chance baseline (no skill)", fontsize=7.15, color=MUTED, ha="right", va="center")

    # Left opposite arrow: Quantitative presentation rises (clean gap before top circle)
    x_pres = 0.665
    ax_d.plot(x_pres, y_pool, marker="o", markersize=5.8, color=TEAL, zorder=4)
    ax_d.annotate("", xy=(x_pres, 0.638), xytext=(x_pres, y_pool + 0.024),
                  arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.0, mutation_scale=12.5))
    ax_d.plot(x_pres, 0.665, marker="o", markersize=6.2, color=TEAL, zorder=4)
    ax_d.text(x_pres, 0.340, "Quantitative\npresentation\n(rises)", fontsize=7.2, fontweight="bold",
              color=TEAL, ha="center", va="center", linespacing=1.08)

    # Right opposite arrow: Organism foreignness proxy collapses (clean gap before bottom square)
    x_forg = 0.875
    ax_d.plot(x_forg, y_pool, marker="s", markersize=5.6, color=RUST, zorder=4)
    ax_d.annotate("", xy=(x_forg, y_null + 0.028), xytext=(x_forg, y_pool - 0.024),
                  arrowprops=dict(arrowstyle="-|>", color=RUST, lw=2.0, ls="--", mutation_scale=12.5))
    ax_d.plot(x_forg, y_null, marker="s", markersize=5.8, color=RUST, zorder=4)
    ax_d.text(x_forg, 0.592, "Proteome\ndissimilarity\n(collapses)", fontsize=7.2, fontweight="bold",
              color=RUST, ha="center", va="center", linespacing=1.08)

    ax_d.text(0.770, y_pool + 0.024, "Pooled level", fontsize=7.15, color=SLATE, ha="center")

    FIGS.mkdir(parents=True, exist_ok=True)
    targets = [FIGS / "fig1_intro_concept_overview"]
    if PREVIEW_DIR and Path(PREVIEW_DIR).exists():
        targets.append(Path(PREVIEW_DIR) / "fig1_intro_concept_overview")
    for out_base in targets:
        fig.savefig(out_base.with_suffix(".pdf"), format="pdf")
        fig.savefig(out_base.with_suffix(".svg"), format="svg")
        fig.savefig(out_base.with_suffix(".png"), format="png", dpi=600)
    plt.close(fig)
    print("[OK] Rendered polished true-vector Figure 1 (.pdf, .svg, 600-DPI .png)")


if __name__ == "__main__":
    build_fig1()
