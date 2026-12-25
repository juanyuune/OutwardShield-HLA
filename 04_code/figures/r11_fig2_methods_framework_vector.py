#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r11_fig2_methods_framework_vector.py
Deterministically renders Figure 2 (Methods Architectural Framework)
as a 100% true-vector, selectable-text publication schematic (.pdf + editable .svg + 600-DPI .png)
at exact 1:1 single-column print width (6.24 in x 5.35 in; 158.5 mm x 135.9 mm):
  - Zero in-figure title banner; bold lowercase panel labels a, b, c, d; zero section (§) tags
  - Exact verified counts: 325 clusters & 5 study_id-disjoint folds in DEV_5FOLD_CV
  - Monotonically separated grayscale luminances across all 4 stage accents:
      Stage I Navy #142F4C (L = 0.027), Stage II Rust #A63618 (L = 0.108),
      Stage III Teal #0E8A7D (L = 0.198), Stage IV Ochre #D99B26 (L = 0.383)
  - Focuses visual geometry on the joint (publication, 8-mer) graph split + dashed Frozen Boundary
    and the four-tier same-row conditioning & intercept-decoupled calibration ladder.
  - Every text element >= 7.15 pt at 158.5 mm print width (exceeding 6.5 pt minimum).
"""
from __future__ import annotations

import os
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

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

# Four stage accents with monotonically separated relative luminance L (0.027 -> 0.108 -> 0.198 -> 0.383)
C_S1 = "#142F4C"        # Stage I:   Deep Navy  (L = 0.027)
C_S2 = "#A63618"        # Stage II:  Terracotta (L = 0.108)
C_S3 = "#0E8A7D"        # Stage III: Cyan-Teal  (L = 0.198)
C_S4 = "#D99B26"        # Stage IV:  Warm Ochre (L = 0.383)
OCHRE_INK = "#7C4A03"
INK = "#0F172A"
SLATE = "#475569"
MUTED = "#64748B"
RULE = "#CBD5E1"
BG_S1 = "#F4F7FA"
BG_S2 = "#FDF3F1"
BG_S3 = "#F0FAF8"
BG_S4 = "#FEF9EE"
BG_NEUT = "#F8FAFC"


def sbox(ax, x, y, w, h, fc="white", ec=RULE, lw=0.75, top_bar=None, left_bar=None):
    rect = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(rect)
    if top_bar is not None:
        ax.add_patch(Rectangle((x, y + h - 0.022), w, 0.022, facecolor=top_bar, edgecolor="none"))
    if left_bar is not None:
        ax.add_patch(Rectangle((x, y), 0.013, h, facecolor=left_bar, edgecolor="none"))
    return rect


def build_fig2() -> None:
    fig = plt.figure(figsize=(6.24, 5.35), facecolor="white")

    # ~1:1 square architectural layout:
    ax_a = fig.add_axes([0.02, 0.775, 0.96, 0.210])
    ax_b = fig.add_axes([0.02, 0.382, 0.565, 0.375])
    ax_c = fig.add_axes([0.605, 0.382, 0.375, 0.375])
    ax_d = fig.add_axes([0.02, 0.018, 0.96, 0.345])

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ==================== PANEL a: Stage I Multi-Stream Empirical Curation ====================
    ax_a.text(0.004, 0.96, "a", fontsize=11.5, fontweight="bold", color=INK, va="top")
    ax_a.text(0.038, 0.95, "Traceable multi-stream curation and predictor-independent experimental binder gate",
              fontsize=8.6, fontweight="bold", color=C_S1, va="top")

    streams = [
        (0.005, 0.240, "HLA-I T-cell assays", "10,879 assays \u2192 binder gate\n6,176 binders (4,858 unique)"),
        (0.257, 0.240, "1:1 Missense pairs", "6,742 UniProt WT\u2013Mut pairs\n(d_H = 1; 234 studies)"),
        (0.509, 0.238, "3D Crystal benchmark", "538 pMHC-I (5,050 res.)\n+ 150 TCR\u2013pMHC-I crystals"),
        (0.759, 0.236, "Within-PMID PTM pairs", "11,257 WT-vs-PTM pairs\n(11,124 bind + 133 T-cell)"),
    ]
    for sx, sw, title, body in streams:
        sbox(ax_a, sx, 0.08, sw, 0.70, fc=BG_S1, ec=C_S1, lw=0.75, top_bar=C_S1)
        ax_a.text(sx + sw / 2, 0.62, title, fontsize=7.4, fontweight="bold", color=C_S1, ha="center", va="center")
        ax_a.text(sx + sw / 2, 0.31, body, fontsize=7.15, color=INK, ha="center", va="center", linespacing=1.20)

    # ==================== PANEL b: Stage II Joint Graph Split & Frozen Boundary ====================
    ax_b.text(0.006, 0.980, "b", fontsize=11.5, fontweight="bold", color=INK, va="top")
    ax_b.text(0.062, 0.972, "Joint (publication, 8-mer) graph split\nand frozen held-out boundary",
              fontsize=8.35, fontweight="bold", color=C_S2, va="top", linespacing=1.15)

    sbox(ax_b, 0.006, 0.025, 0.985, 0.805, fc="white", ec=RULE, lw=0.75)

    # Top mini schematic of joint graph edges (clean margins on right legend, open band below!)
    sbox(ax_b, 0.025, 0.642, 0.947, 0.165, fc=BG_S2, ec=C_S2, lw=0.75)
    ax_b.text(0.042, 0.724, "Connected components\non bipartite graph:", fontsize=7.2, fontweight="bold",
              color=C_S2, va="center", linespacing=1.15)
    gnodes = [(0.415, 0.760), (0.495, 0.760), (0.455, 0.688), (0.565, 0.752), (0.630, 0.694)]
    ax_b.plot([0.415, 0.495], [0.760, 0.760], color=C_S2, lw=1.1)
    ax_b.plot([0.415, 0.455], [0.760, 0.688], color=C_S2, lw=1.1)
    ax_b.plot([0.495, 0.455], [0.760, 0.688], color=SLATE, lw=1.0, ls="--")
    ax_b.plot([0.565, 0.630], [0.752, 0.694], color=C_S2, lw=1.1)
    for gx, gy in gnodes:
        ax_b.add_patch(Circle((gx, gy), 0.0135, facecolor="white", edgecolor=C_S2, lw=1.0, zorder=4))

    # Crisp vector legend segments well inside x=0.972
    ax_b.plot([0.675, 0.715], [0.755, 0.755], color=C_S2, lw=1.2)
    ax_b.text(0.726, 0.755, "Shared PMID", fontsize=7.15, color=C_S2, va="center")
    ax_b.plot([0.675, 0.715], [0.692, 0.692], color=SLATE, lw=1.1, ls="--")
    ax_b.text(0.726, 0.692, "Shared 8-mer", fontsize=7.15, color=SLATE, va="center")

    # Left partition: DEV_5FOLD_CV (exact verified numbers: n = 5,407; 325 clusters; 5 folds!)
    sbox(ax_b, 0.025, 0.052, 0.425, 0.475, fc=BG_NEUT, ec=C_S1, lw=0.8, top_bar=C_S1)
    ax_b.text(0.2375, 0.445, "DEV_5FOLD_CV", fontsize=7.55, fontweight="bold", color=C_S1, ha="center")
    ax_b.text(0.2375, 0.352, "n = 5,407 rows\n325 study clusters", fontsize=7.3, fontweight="bold",
              color=INK, ha="center", va="center", linespacing=1.18)
    for fi in range(5):
        fx = 0.048 + fi * 0.077
        ax_b.add_patch(Rectangle((fx, 0.172), 0.067, 0.085, facecolor="white", edgecolor=C_S1, lw=0.75))
        ax_b.text(fx + 0.0335, 0.2145, f"F{fi+1}", fontsize=7.15, fontweight="bold", color=C_S1, ha="center", va="center")
    ax_b.text(0.2375, 0.105, "5 study_id-disjoint CV folds", fontsize=7.15, color=SLATE, ha="center")

    # Vertical dashed FROZEN BOUNDARY in the center gap (x = 0.485, y = 0.045..0.556)
    ax_b.plot([0.485, 0.485], [0.045, 0.556], color=C_S2, lw=1.45, ls="--")
    ax_b.text(0.485, 0.566, "Frozen boundary", fontsize=7.2, fontweight="bold", color=C_S2,
              ha="center", va="bottom")

    # Right partition: HELD_OUT_STUDY_FROZEN (widened to w=0.452 with clean padding)
    sbox(ax_b, 0.520, 0.052, 0.452, 0.475, fc=BG_S2, ec=C_S2, lw=0.85, top_bar=C_S2)
    ax_b.text(0.746, 0.445, "HELD_OUT_STUDY_FROZEN", fontsize=7.15, fontweight="bold", color=C_S2, ha="center")
    ax_b.text(0.746, 0.330, "n = 769 rows\n167 disjoint components", fontsize=7.3, fontweight="bold",
              color=INK, ha="center", va="center", linespacing=1.20)
    ax_b.text(0.746, 0.150, "0% PMID & 0% 8-mer overlap\nFrozen held-out evaluation",
              fontsize=7.15, color=C_S2, ha="center", va="center", linespacing=1.20)

    # ==================== PANEL c: Stage III Unsupervised Crystal Stage-A ====================
    ax_c.text(0.008, 0.980, "c", fontsize=11.5, fontweight="bold", color=INK, va="top")
    ax_c.text(0.092, 0.972, "Crystal-trained\nStage-A & frozen modelling",
              fontsize=8.35, fontweight="bold", color=C_S3, va="top", linespacing=1.15)

    sbox(ax_c, 0.01, 0.025, 0.98, 0.805, fc="white", ec=RULE, lw=0.75)

    sbox(ax_c, 0.05, 0.625, 0.90, 0.170, fc=BG_S3, ec=C_S3, lw=0.8, left_bar=C_S3)
    ax_c.text(0.515, 0.710, "538 pMHC-I crystals (0 T-cell labels)\n31-D peptide  \u00d7  30-D HLA groove",
              fontsize=7.2, fontweight="bold", color=INK, ha="center", va="center", linespacing=1.20)

    ax_c.annotate("", xy=(0.50, 0.530), xytext=(0.50, 0.625),
                  arrowprops=dict(arrowstyle="-|>", color=C_S3, lw=1.0))

    sbox(ax_c, 0.05, 0.340, 0.90, 0.185, fc=BG_NEUT, ec=C_S3, lw=0.8)
    ax_c.text(0.50, 0.432, "4-head cross-attention + 1D conv\n(d_hid = 24; 6,625 params; frozen e_i)",
              fontsize=7.15, fontweight="bold", color=C_S3, ha="center", va="center", linespacing=1.20)

    ax_c.annotate("", xy=(0.50, 0.245), xytext=(0.50, 0.340),
                  arrowprops=dict(arrowstyle="-|>", color=C_S3, lw=1.0))

    sbox(ax_c, 0.05, 0.060, 0.90, 0.180, fc=BG_S3, ec=C_S3, lw=0.8)
    ax_c.text(0.50, 0.150, "Nine-step additive model series\n& 5-fold OOF paired-peptide audit",
              fontsize=7.15, color=INK, ha="center", va="center", linespacing=1.20)

    # ==================== PANEL d: Stage IV Four-Tier Conditioning & Calibration ====================
    ax_d.text(0.004, 0.975, "d", fontsize=11.5, fontweight="bold", color=INK, va="top")
    ax_d.text(0.038, 0.968, "Same-row four-tier conditioning staircase and study-intercept decoupled calibration",
              fontsize=8.6, fontweight="bold", color=OCHRE_INK, va="top")

    # Left: Nested 4-tier conditioning staircase with dedicated left channel for downward arrow
    sbox(ax_d, 0.006, 0.04, 0.582, 0.82, fc="white", ec=RULE, lw=0.75)
    tiers = [
        (0.045, 0.665, 0.529, "Tier 1: Pooled", "Confounded by cross-study positivity rate & organism mix", BG_NEUT, SLATE),
        (0.060, 0.470, 0.514, "Tier 2: Within-(class, HLA)", "Removes cross-allele frequency imbalance", BG_S1, C_S1),
        (0.075, 0.275, 0.499, "Tier 3: Within-study same-row", "Identical rows (K = 13 & 29); compares within studies", BG_S3, C_S3),
        (0.090, 0.080, 0.484, "Tier 4: Within-(study, HLA)", "Fixed study & allele (K = 33, n = 1,593; pure peptide)", BG_S4, C_S4),
    ]
    for tx, ty, tw, t_head, t_sub, t_bg, t_col in tiers:
        sbox(ax_d, tx, ty, tw, 0.168, fc=t_bg, ec=t_col, lw=0.8, left_bar=t_col)
        head_col = OCHRE_INK if t_col == C_S4 else t_col
        ax_d.text(tx + 0.023, ty + 0.115, t_head, fontsize=7.35, fontweight="bold", color=head_col, va="center")
        ax_d.text(tx + 0.023, ty + 0.048, t_sub, fontsize=7.15, color=INK, va="center")

    # Clean dedicated left channel (x = 0.025) spanning all 4 tiers
    ax_d.annotate("", xy=(0.025, 0.088), xytext=(0.025, 0.825),
                  arrowprops=dict(arrowstyle="-|>", color=OCHRE_INK, lw=1.15))

    # Right: Intercept-decoupled calibration & statistical safeguards (x: 0.605..0.994)
    sbox(ax_d, 0.605, 0.475, 0.388, 0.385, fc=BG_S4, ec=C_S4, lw=0.8, top_bar=C_S4)
    ax_d.text(0.799, 0.770, "Study-intercept decoupled calibration", fontsize=7.5, fontweight="bold",
              color=OCHRE_INK, ha="center")
    ax_d.text(0.799, 0.648, "logit P(y = 1 | x, s) = \u03b1_s + \u03b2_dev z(x)",
              fontsize=7.4, fontweight="bold", color=INK, ha="center")
    ax_d.text(0.799, 0.538, "Separates study prevalence (\u03b1_s) from\nfrozen epitope skill (\u03b2_dev) via BSS",
              fontsize=7.15, color=SLATE, ha="center", va="center", linespacing=1.18)

    sbox(ax_d, 0.605, 0.040, 0.388, 0.395, fc=BG_NEUT, ec=C_S1, lw=0.75, left_bar=C_S1)
    ax_d.text(0.630, 0.365, "Statistical & fragility safeguards", fontsize=7.5, fontweight="bold", color=C_S1)
    ax_d.text(0.630, 0.188, "\u2022 10,000\u00d7 paired study-cluster bootstrap\n\u2022 Per-study consistency & ROC power\n\u2022 Stratified CMH PTM fragility test",
              fontsize=7.15, color=INK, va="center", linespacing=1.24)

    FIGS.mkdir(parents=True, exist_ok=True)
    targets = [FIGS / "fig2_methods_framework_architecture"]
    if PREVIEW_DIR and Path(PREVIEW_DIR).exists():
        targets.append(Path(PREVIEW_DIR) / "fig2_methods_framework_architecture")
    for out_base in targets:
        fig.savefig(out_base.with_suffix(".pdf"), format="pdf")
        fig.savefig(out_base.with_suffix(".svg"), format="svg")
        fig.savefig(out_base.with_suffix(".png"), format="png", dpi=600)
    plt.close(fig)
    print("[OK] Rendered polished true-vector Figure 2 (.pdf, .svg, 600-DPI .png)")


if __name__ == "__main__":
    build_fig2()
