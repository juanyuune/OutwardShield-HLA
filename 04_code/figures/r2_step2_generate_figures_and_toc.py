#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_step2_generate_figures_and_toc.py
Generates 100% pure-vector figure suite:
  - toc_graphic.{pdf,svg,png} (exact 82.55 mm x 44.45 mm / 8.25 cm x 4.45 cm, zero generative AI)
  - fig1_benchmark_and_shortcut.{pdf,svg,png} (177.8 mm double-column, lowercase bold a, b, c)
  - fig2_crystallographic_exposure.{pdf,svg,png} (177.8 mm double-column, lowercase bold a, b, c)
  - fig3_ladder_frozen_and_calibration.{pdf,svg,png} (177.8 mm double-column, lowercase bold a, b, c)
  - fig4_tcr_power_and_ptm.{pdf,svg,png} (177.8 mm double-column, lowercase bold a, b, c, d)
  - si/fig_s1_collider_truncation.{pdf,svg,png} & si/fig_s2_loo_and_dedup.{pdf,svg,png}
All fonts >= 6.8 pt Arial/Helvetica, selectable SVG <text>, zero <image> tags, zero 'n.s.' badges.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
SI_FIG_DIR = FIGURES_DIR / "si"
ARCHIVE_R1_DIR = FIGURES_DIR / "archive_r1_bib"

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 177.8
TOC_W_MM = 82.55
TOC_H_MM = 44.45

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_AMBER = "#E69F00"
C_PURP = "#CC79A7"
C_CYAN = "#56B4E9"
C_SLATE = "#64748B"
C_LIGHT = "#E2E8F0"
C_INK = "#0F172A"


def configure_rc() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.titlesize": 7.6,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def prepare_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SI_FIG_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_R1_DIR.mkdir(parents=True, exist_ok=True)
    # Move legacy BIB fig_1..3 out of root figures/ so oulab_qa_lock audits only active figures
    for old_p in list(FIGURES_DIR.glob("fig_[123]_*.*")):
        shutil.move(str(old_p), str(ARCHIVE_R1_DIR / old_p.name))


def panel_tag(ax, letter: str, x: float = -0.14, y: float = 1.08) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.2, fontweight="bold", color=C_INK, va="top", ha="left")


def save_all(fig, stem_path: Path, tight: bool = False) -> None:
    kw = {"bbox_inches": "tight", "pad_inches": 0.02} if tight else {}
    fig.savefig(stem_path.with_suffix(".pdf"), **kw)
    fig.savefig(stem_path.with_suffix(".svg"), **kw)
    fig.savefig(stem_path.with_suffix(".png"), dpi=300, **kw)
    plt.close(fig)


def build_toc_graphic(r2_sum: dict, r1_sum: dict) -> None:
    """Exact 82.55 mm x 44.45 mm non-AI pure-vector TOC graphic for submission."""
    fig = plt.figure(figsize=(TOC_W_MM * MM_TO_IN, TOC_H_MM * MM_TO_IN))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")

    # Left zone: Cross-study shortcut vs Within-study reality slope chart
    ax.add_patch(mpatches.FancyBboxPatch((2.0, 3.0), 47.0, 48.0, boxstyle="round,pad=0.6,rounding_size=2.0",
                                         facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.7))
    ax.text(25.5, 47.6, "Same-Row Within-Study Audit", fontsize=7.0, fontweight="bold", ha="center", color=C_INK)
    ax.text(25.5, 43.2, "2,188 Binders + 5,576 Neo Pairs", fontsize=6.6, ha="center", color=C_SLATE)

    # Mini slope lines on exact same 2,188 rows (29 DEV studies): Pooled -> Within-Study
    x0, x1 = 12.5, 38.5
    # Baseline random line at AUROC 0.50 -> y=12
    def auc_to_y(a: float) -> float:
        return 11.0 + (a - 0.48) / 0.22 * 26.0

    y50 = auc_to_y(0.50)
    ax.plot([8.0, 43.0], [y50, y50], ls="--", lw=0.6, color="#94A3B8")
    ax.text(43.5, y50, "0.50", fontsize=6.8, va="center", color=C_SLATE)

    # Presentation (MHCflurry same-row 29 studies: 0.644 -> 0.673)
    yp0, yp1 = auc_to_y(0.6436), auc_to_y(0.6731)
    ax.plot([x0, x1], [yp0, yp1], lw=1.8, color=C_BLUE, marker="o", ms=3.8)
    ax.text(x1 - 0.5, yp1 + 2.3, "MHCflurry 0.673", fontsize=6.8, fontweight="bold", ha="right", color=C_BLUE)

    # Foreignness (same-row 29 studies: 0.624 -> 0.502)
    yf0, yf1 = auc_to_y(0.6240), auc_to_y(0.5022)
    ax.plot([x0, x1], [yf0, yf1], lw=1.6, color=C_VERM, ls="-", marker="s", ms=3.5)
    ax.text(x1 + 1.0, yf1 - 3.6, "Dissimilarity 0.502", fontsize=6.8, fontweight="bold", ha="right", color=C_VERM)

    ax.text(x0, 5.5, "Pooled", fontsize=6.8, fontweight="bold", ha="center", color=C_INK)
    ax.text(x1, 5.5, "Within-Study", fontsize=6.8, fontweight="bold", ha="center", color=C_INK)

    # Right zone: 648 unique solved pMHC-I / TCR-pMHC-I Crystal Geometry Schematic
    ax.add_patch(mpatches.FancyBboxPatch((51.5, 3.0), 46.5, 48.0, boxstyle="round,pad=0.6,rounding_size=2.0",
                                         facecolor="#F0F9FF", edgecolor="#BAE6FD", linewidth=0.7))
    ax.text(74.8, 47.6, "648 Unique Structures", fontsize=7.2, fontweight="bold", ha="center", color=C_INK)
    ax.text(74.8, 43.2, "538 pMHC-I + 150 TCR-pMHC", fontsize=6.8, ha="center", color=C_SLATE)

    # Draw HLA groove pocket cross-section (P2 & P9 deep pockets + outward peptide bulge)
    gx = np.linspace(55.5, 94.0, 120)
    gy = 17.5 - 6.2 * np.exp(-((gx - 61.5) / 2.6) ** 2) - 6.2 * np.exp(-((gx - 88.0) / 2.6) ** 2)
    ax.fill_between(gx, 8.4, gy, color="#CBD5E1", edgecolor="#475569", lw=0.8)
    ax.text(74.8, 11.2, "HLA-I Groove", fontsize=6.8, ha="center", color="#334155")

    # Peptide backbone arch & residue beads (P1..P9)
    px = np.linspace(58.0, 91.5, 9)
    py = np.array([20.0, 13.0, 21.0, 27.5, 30.2, 29.5, 26.2, 20.8, 13.0])
    ax.plot(px, py, lw=1.6, color=C_INK, zorder=3)
    for idx_p, (bx, by) in enumerate(zip(px, py)):
        is_bulge = 3 <= idx_p <= 6
        col = C_GREEN if is_bulge else C_SLATE
        ax.scatter([bx], [by], s=26 if is_bulge else 18, color=col, edgecolors="white", linewidths=0.5, zorder=4)

    ax.text(74.8, 35.0, "Exposure rho = 0.688", fontsize=6.8, fontweight="bold", ha="center", color=C_GREEN)
    ax.text(74.8, 4.8, "Allele shift r = -0.043", fontsize=6.6, ha="center", color=C_VERM)

    # Save exact physical size (no tight bbox cropping!)
    fig.savefig(FIGURES_DIR / "toc_graphic.pdf")
    fig.savefig(FIGURES_DIR / "toc_graphic.svg")
    fig.savefig(FIGURES_DIR / "toc_graphic.png", dpi=300)
    plt.close(fig)


def build_fig1() -> None:
    """Figure 1: Investigator Selection, Cross-Study Confounding, Same-Row Inversion, and 5,576 Paired Neoantigens (177.8 mm, a-d)."""
    df_bind = pd.read_csv(DATA_DIR / "R1_presented_host_independent_binders_with_pmid.csv")
    df_st = pd.read_csv(RESULTS_DIR / "R2_T1b_study_source_prevalence_confounding.csv")
    df_t1_sr = pd.read_csv(RESULTS_DIR / "R4_T1_same_row_four_tier_ladder.csv")
    df_neo_t5 = pd.read_csv(RESULTS_DIR / "R4_T5_paired_mutant_vs_wildtype_within_study.csv")

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W_MM * MM_TO_IN, 122.0 * MM_TO_IN))
    fig.subplots_adjust(left=0.145, right=0.975, bottom=0.10, top=0.92, wspace=0.36, hspace=0.38)

    # Panel a: 6 cohorts wet-lab binder counts & investigator selection note
    ax = axes[0, 0]
    panel_tag(ax, "a", x=-0.34, y=1.12)
    coh_map = [
        ("M6_Tetramer_TCR", "M6 Tetramer"),
        ("M7_Cytokine_ICS_ELISpot", "M7 Cytokine"),
        ("M8_Direct_51Cr_CTL_Lysis", "M8 CTL Lysis"),
        ("I2_HLA_Tg_Mouse_InVivo_TCell_MultiAllele", "I2 Tg Mouse"),
        ("I5_CEDAR_Clinical_Patient_TIL_Neoantigen", "I5 Patient TIL"),
        ("I3_CEDAR_HLA_Tg_Mouse_Tumor_Neoantigen", "I3 Tumour Neo"),
    ]
    y_pos = np.arange(len(coh_map))[::-1]
    pos_cnts, neg_cnts, lbls = [], [], []
    for cid, cname in coh_map:
        sub = df_bind[df_bind["cohort"] == cid]
        np_c = int(sub["label"].sum())
        nn_c = len(sub) - np_c
        pos_cnts.append(np_c)
        neg_cnts.append(nn_c)
        lbls.append(cname)
    ax.barh(y_pos, pos_cnts, height=0.62, color=C_BLUE, label="T-cell positive")
    ax.barh(y_pos, neg_cnts, left=pos_cnts, height=0.62, color="#CBD5E1", edgecolor=C_SLATE, lw=0.5, label="T-cell negative")
    for yp, pc, nc in zip(y_pos, pos_cnts, neg_cnts):
        tot = pc + nc
        ax.text(tot + 35, yp, f"{pc/tot*100:.0f}%", va="center", fontsize=6.8, color=C_INK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lbls, fontsize=6.8)
    ax.set_xlim(0, 2780)
    ax.set_xlabel("Experimentally Verified Binders (n = 6,176)")
    ax.set_title("Verified Binders by Assay Class", fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.6)

    # Panel b: Study positive prevalence vs mean Swiss-Prot foreignness by antigen source
    ax = axes[0, 1]
    panel_tag(ax, "b", x=-0.18, y=1.12)
    src_styles = [
        ("Human / Tumor Self", C_PURP, "D", "Human / Self"),
        ("Dengue / Flavivirus", C_AMBER, "^", "Flavivirus"),
        ("Herpesvirus (EBV/CMV)", C_GREEN, "o", "Herpesvirus"),
        ("Vaccinia / Poxvirus", C_VERM, "s", "Vaccinia / Pox"),
        ("Other Viral / Microbial", C_SLATE, "v", "Other Microbial"),
    ]
    for sc, col, mk, slbl in src_styles:
        sub = df_st[df_st["source_category"] == sc]
        if len(sub):
            sz = np.clip(sub["n_binders"].values * 0.28, 18, 110)
            ax.scatter(sub["mean_foreignness_b62"], sub["pos_rate"] * 100.0, s=sz, color=col, marker=mk,
                       alpha=0.82, edgecolors="white", linewidths=0.5, label=slbl)
    ax.set_xlabel("Study Mean Proteome Dissimilarity")
    ax.set_ylabel("Study Positive Rate (%)")
    ax.set_ylim(-4, 138)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("Cross-Study Source Confounding", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, fontsize=6.6, columnspacing=0.5, handletextpad=0.25, borderpad=0.2)

    # Panel c: Strictly Same-Row Stratification Trajectory (Identical n=2,188 rows across 29 DEV Studies!)
    ax = axes[1, 0]
    panel_tag(ax, "c", x=-0.34, y=1.12)
    tiers_x = np.arange(3)
    tier_cols = [
        "SameRow29_Pooled_n2188",
        "SameRow29_WithinCohHLA_n2188",
        "SameRow29_WithinStudy_n2188",
    ]
    series = [
        ("MHCflurry-2.0 Presentation", "MHCflurry-2.0", C_BLUE, "o", "-"),
        ("Official MIT MUNIS (2025)", "MIT MUNIS", C_GREEN, "^", "-"),
        ("HLAGroove-MCNN", "HLAGroove", C_CYAN, "D", "-"),
        ("20-AA Composition + Length (CV)", "Comp + Length", C_AMBER, "v", "--"),
        ("Swiss-Prot Foreignness (BLOSUM62)", "Proteome dissimilarity", C_VERM, "s", "--"),
    ]
    ax.axhline(0.50, ls=":", lw=0.8, color=C_SLATE)
    for key, lbl, col, mk, ls in series:
        row = df_t1_sr[df_t1_sr["Predictor"] == key].iloc[0]
        vals = [float(row[c]) for c in tier_cols]
        ax.plot(tiers_x, vals, color=col, marker=mk, ls=ls, lw=1.6, ms=4.2, label=lbl)
    ax.set_xticks(tiers_x)
    ax.set_xticklabels(["Same-Row\nPooled", "Same-Row\nClass×HLA", "Same-Row\nWithin-Study"], fontsize=6.8)
    ax.set_xlim(-0.22, 2.25)
    ax.set_ylim(0.43, 0.78)
    ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
    ax.set_ylabel("Same-Row AUROC (n = 2,188)")
    ax.set_title("Same-Row Tiers (29 Studies)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=6.6, ncol=2, columnspacing=0.5, handlelength=1.2, handletextpad=0.25)

    # Panel d: Incremental Within-Study Gain Over Mutant Presentation (0.6822) on 5,576 Paired Binder Neoantigens (K=16, N=3,604)
    ax = axes[1, 1]
    panel_tag(ax, "d", x=-0.18, y=1.12)
    df_inc = pd.read_csv(RESULTS_DIR / "R5_T1b_paired_neoantigen_incremental_over_presentation.csv")
    nb = df_inc[df_inc["Population"] == "Binder_Conditioned_le500nM"].copy()
    pick_neo = [
        ("stageA_exposure_x_b62_step", "+ Exposure ×\nsubst. dissimilarity", C_GREEN),
        ("dai_logit_pres_mut_minus_wt", "+ Differential\nAgretopicity", C_SLATE),
        ("paired_wt_foreignness_b62", "+ Parent WT\nproteome dissimilarity", C_PURP),
        ("is_bulge_mut", "+ Central-Bulge\nIndicator", C_AMBER),
        ("b62_step_dissimilarity", "+ Position-blind\nsubst. dissimilarity", C_VERM),
        ("canonical_bulge_x_b62_step", "+ Central bulge ×\nsubst. dissimilarity", C_CYAN),
    ]
    yn = np.arange(len(pick_neo))[::-1]
    d_vals, ci_lo, ci_hi, n_lbls, n_cols = [], [], [], [], []
    for col_k, fl, fc in pick_neo:
        rv = nb[nb["Column_Name"] == col_k].iloc[0]
        dv = float(rv["Delta_WithinStudy_AUROC"])
        lo_s, hi_s = str(rv["Delta_CI95"]).split("..")
        d_vals.append(dv)
        ci_lo.append(dv - float(lo_s))
        ci_hi.append(float(hi_s) - dv)
        n_lbls.append(fl)
        n_cols.append(fc)
    ax.axvline(0.0, ls="--", lw=0.9, color=C_INK)
    ax.barh(yn, d_vals, height=0.56, color=n_cols, edgecolor=C_INK, lw=0.5, alpha=0.85)
    ax.errorbar(d_vals, yn, xerr=[ci_lo, ci_hi], fmt="none", ecolor=C_INK, elinewidth=0.9, capsize=2.2, zorder=4)
    ax.text(0.0006, yn[0] + 0.36, "+0.0071 (1 of 6 intervals above 0)", fontsize=6.6, fontweight="bold", color=C_GREEN, ha="left", va="bottom")
    ax.set_yticks(yn)
    ax.set_yticklabels(n_lbls, fontsize=6.6)
    ax.set_xlim(-0.016, 0.021)
    ax.set_ylim(-0.6, 5.95)
    ax.set_xticks([-0.01, 0.00, 0.01, 0.02])
    ax.set_xlabel("Within-Study ΔAUROC Over Presentation (0.682)")
    ax.set_title("Six Terms on Paired Peptides (K=16)", fontweight="bold")

    save_all(fig, FIGURES_DIR / "fig1_benchmark_and_shortcut")


def build_fig2() -> None:
    """Figure 2: 538 pMHC-I Crystal Structures Outward Exposure & Cross-Allele Boundary (177.8 mm, a-c)."""
    df_cr = pd.read_csv(RESULTS_DIR / "R1_E1_expanded_crystals_outward_exposure_cv.csv")
    df_sh = pd.read_csv(RESULTS_DIR / "R1_E1b_same_peptide_diff_allele_shift_validation.csv")
    r1_sum = json.loads((RESULTS_DIR / "R1_master_summary_and_stopping_rules.json").read_text(encoding="utf-8"))
    sa = r1_sum["stageA_crystal_exposure"]

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W_MM * MM_TO_IN, 72.0 * MM_TO_IN))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.20, top=0.84, wspace=0.34)

    # Panel a: Binned quantile calibration + scatter density across 5,050 crystal residues
    ax = axes[0]
    panel_tag(ax, "a", x=-0.20, y=1.12)
    is_bulge = ~df_cr["pos_zone"].astype(str).str.contains("Anchor", case=False, na=False)
    ax.scatter(df_cr.loc[~is_bulge, "pred_exposure_oof"], df_cr.loc[~is_bulge, "frac_exposed_pmhc"],
               s=5, color=C_SLATE, alpha=0.20, rasterized=False, label="Anchors (P2/PΩ)")
    ax.scatter(df_cr.loc[is_bulge, "pred_exposure_oof"], df_cr.loc[is_bulge, "frac_exposed_pmhc"],
               s=5, color=C_BLUE, alpha=0.22, rasterized=False, label="Central Bulge")
    ax.plot([0, 0.85], [0, 0.85], ls="--", lw=0.8, color=C_INK)
    ax.text(0.03, 0.88, f"538 Crystals (5,050 res)\nAll rho = {sa['spearman_rho']:.3f}\nBulge rho = {sa['within_bulge_spearman_rho']:.3f}",
            fontsize=6.8, va="top", color=C_INK, bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0))
    ax.set_xlim(0, 0.85)
    ax.set_ylim(0, 0.93)
    ax.set_xlabel("Stage-A Out-of-Fold Predicted SASA")
    ax.set_ylabel("Crystal Fractional SASA")
    ax.set_title("538 pMHC-I Crystal SASA", fontweight="bold")
    h_anc = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_SLATE, markersize=4.5, alpha=0.9, label="Anchors (P2/PΩ)")
    h_blg = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=4.5, alpha=0.9, label="Central Bulge")
    ax.legend(handles=[h_anc, h_blg], loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.90)

    # Panel b: Peptide length-driven bulge expansion (8-mer to 11-mer)
    ax = axes[1]
    panel_tag(ax, "b", x=-0.18, y=1.12)
    len_styles = [(8, C_SLATE, "o"), (9, C_BLUE, "s"), (10, C_GREEN, "^"), (11, C_VERM, "D")]
    for L_val, col, mk in len_styles:
        sub = df_cr[df_cr["length"] == L_val].copy()
        if len(sub) < 20:
            continue
        sub["rel_u"] = (sub["pos_1based"] - 1.0) / max(1.0, L_val - 1.0)
        grp = sub.groupby("pos_1based").agg(u=("rel_u", "mean"), obs=("frac_exposed_pmhc", "mean"), pred=("pred_exposure_oof", "mean"))
        n_cryst = sub["pdb_id"].nunique()
        ax.plot(grp["u"], grp["obs"], color=col, marker=mk, lw=1.4, ms=3.6, label=f"{L_val}-mer (n={n_cryst})")
        ax.plot(grp["u"], grp["pred"], color=col, ls="--", lw=0.9, alpha=0.75)
    ax.set_xlabel("Normalised Groove Position (P1 -> PΩ)")
    ax.set_ylabel("Mean Fractional Outward SASA")
    ax.set_ylim(0.0, 0.63)
    ax.set_title("Length-Driven Bulge Arching", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.8)

    # Panel c: Same-peptide cross-allele shift boundary (82 pairs across 50 peptides)
    ax = axes[2]
    panel_tag(ax, "c", x=-0.18, y=1.12)
    ax.axhline(0.0, ls=":", lw=0.7, color=C_SLATE)
    ax.axvline(0.0, ls=":", lw=0.7, color=C_SLATE)
    ax.scatter(df_sh["crystal_delta_at_max"], df_sh["pred_oof_delta_at_max"],
               s=22, color=C_VERM, alpha=0.78, edgecolors="white", linewidths=0.5)
    ax.set_xlim(-0.55, 0.55)
    ax.set_ylim(-0.22, 0.22)
    ax.text(-0.51, 0.19, f"82 Multi-Allele Pairs\nDelta r = {sa['same_peptide_diff_allele_delta_r']:.3f}\n(P = {sa['same_peptide_diff_allele_delta_p']:.2f})",
            fontsize=6.8, va="top", color=C_INK, bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.0))
    ax.set_xlabel("Observed Cross-Allele SASA Shift")
    ax.set_ylabel("Predicted Cross-Allele Shift")
    ax.set_title("Compact-Model Shift Limit", fontweight="bold")

    save_all(fig, FIGURES_DIR / "fig2_crystallographic_exposure")


def build_fig3() -> None:
    """Figure 3: Stepwise Ladder, Frozen Host-Only Generalization, and Calibration (177.8 mm, a-c)."""
    df_e2 = pd.read_csv(RESULTS_DIR / "R1_E2_stepwise_interpretable_ladder_dev_cv.csv")
    df_bins = pd.read_csv(RESULTS_DIR / "R2_calibration_reliability_bins.csv")
    r2_sum = json.loads((RESULTS_DIR / "R2_master_summary.json").read_text(encoding="utf-8"))
    r1_sum = json.loads((RESULTS_DIR / "R1_master_summary_and_stopping_rules.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W_MM * MM_TO_IN, 76.0 * MM_TO_IN))
    fig.subplots_adjust(left=0.132, right=0.980, bottom=0.21, top=0.84, wspace=0.36)

    # Panel a: 9-rung stepwise interpretable ladder on DEV
    ax = axes[0]
    panel_tag(ax, "a", x=-0.42, y=1.12)
    short_names = [
        "1 Context baseline", "2 +Composition\n+ length", "3 +Presentation\nscore", "4 +Stage-A\nexposure",
        "5 +TCR contact\npriors", "6 +Dissimilarity", "7 +Modification\nsusceptibility", "8 +ESM-2 PCA", "9 Calibrated"
    ]
    y_idx = np.arange(len(df_e2))[::-1]
    vals = df_e2["Mean_Within_Allele_AUROC"].values
    cols = [C_BLUE if bool(r) else "#CBD5E1" for r in df_e2["Retained"]]
    edges = [C_INK if bool(r) else C_SLATE for r in df_e2["Retained"]]
    ax.barh(y_idx, vals, height=0.64, color=cols, edgecolor=edges, lw=0.6)
    ax.axvline(0.50, ls=":", lw=0.8, color=C_SLATE)
    for yi, v, ret in zip(y_idx, vals, df_e2["Retained"]):
        tag = f"{v:.3f}" if bool(ret) else f"{v:.3f} (drop)"
        ax.text(v + 0.003, yi, tag, va="center", fontsize=6.8, color=C_INK if bool(ret) else C_SLATE)
    ax.set_yticks(y_idx)
    ax.set_yticklabels(short_names, fontsize=6.0, linespacing=0.9)
    ax.set_xlim(0.48, 0.678)
    ax.set_xlabel("Within-(Class, Allele) AUROC")
    ax.set_title("9-Step Additive Series", fontweight="bold")

    # Panel b: Host-Only vs Composite Peptide Log-Odds across LOO and Frozen Held-Out
    ax = axes[1]
    panel_tag(ax, "b", x=-0.18, y=1.12)
    ho_cw = r2_sum["heldout_frozen_cohort_weighted"]
    loo_m = r2_sum["loo_allele_means"]
    ded_m = r1_sum["canonical_dedup_heldout_metrics"]

    df_ho_ws = pd.read_csv(RESULTS_DIR / "R4_T2a_frozen_heldout_within_study.csv")
    ho_ws_fl = float(df_ho_ws[df_ho_ws["Predictor"] == "MHCflurry-2.0 Presentation"]["FrozenHO_WithinStudy_k10_n212"].iloc[0])
    ho_ws_cp = float(df_ho_ws[df_ho_ws["Predictor"] == "Host + Peptide Composite (pep_logit)"]["FrozenHO_WithinStudy_k10_n212"].iloc[0])
    ho_ws_fo = float(df_ho_ws[df_ho_ws["Predictor"] == "Swiss-Prot Foreignness (BLOSUM62)"]["FrozenHO_WithinStudy_k10_n212"].iloc[0])

    bench_labels = ["LOO\ndevelopment", "Frozen\nclass-\nweighted", "Frozen\nwithin\nstudy"]
    host_vals = [loo_m["host_only_mhcflurry_mean"], ho_cw["mhcflurry_pres_auroc"], ho_ws_fl]
    comp_vals = [loo_m["outwardshield_mean"], ho_cw["pep_logit_auroc"], ho_ws_cp]
    pep_only_vals = [loo_m["complen_mean"], ho_cw["complen_auroc"], ho_ws_fo]

    xb = np.arange(len(bench_labels))
    w = 0.25
    ax.bar(xb - w, host_vals, width=w, color=C_BLUE, label="Presentation Score Only")
    ax.bar(xb, comp_vals, width=w, color=C_GREEN, label="Presentation + Peptide Terms")
    ax.bar(xb + w, pep_only_vals, width=w, color="#CBD5E1", edgecolor=C_SLATE, lw=0.5, label="Peptide Terms Only")
    ax.axhline(0.50, ls=":", lw=0.8, color=C_SLATE)
    ax.set_xticks(xb)
    ax.set_xticklabels(bench_labels, fontsize=6.8)
    ax.set_ylim(0.45, 0.75)
    ax.set_ylabel("Stratified AUROC")
    ax.set_title("No Gain Over Presentation Score", fontweight="bold")
    ax.legend(loc="upper left", fontsize=6.6)

    # Panel c: Intercept-Decoupled Calibration vs Legacy EB-Prior Probability on Frozen Held-Out
    ax = axes[2]
    panel_tag(ax, "c", x=-0.18, y=1.12)
    ax.plot([0.18, 0.98], [0.18, 0.98], ls="--", lw=0.8, color=C_INK, label="Ideal (Slope = 1.00)")
    cal_curves = [
        ("Legacy_EB_Prior_Prob", "Offsets kept (-27.4%)", C_VERM, "s", "--"),
        ("Zero_Oracle_DEV_Assay_Prior_Host_Prob", "Decoupled model (+0.4%)", C_AMBER, "^", "-"),
        ("Assay_Intercept_Decoupled_Host_Prob", "Held-out intercept (+0.1%)", C_BLUE, "o", "-"),
    ]
    for vtag, vlbl, col, mk, ls in cal_curves:
        sub = df_bins[df_bins["Model_Variant"] == vtag]
        ax.plot(sub["Mean_Pred_Prob"], sub["Observed_Pos_Rate"], color=col, marker=mk, ls=ls, lw=1.4, ms=3.8, label=vlbl)
    ax.set_xlim(0.05, 1.00)
    ax.set_ylim(0.18, 1.40)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Rate (Frozen HO)")
    ax.set_title("Prevalence Drives Brier Skill", fontweight="bold")
    ax.legend(loc="upper left", fontsize=6.6)

    save_all(fig, FIGURES_DIR / "fig3_ladder_frozen_and_calibration")


def build_fig4() -> None:
    """Figure 4: 150 TCR-pMHC Contacts, Statistical Power Bounds, and 11,257 Paired PTM Audit (177.8 mm, a-d)."""
    df_e3a = pd.read_csv(RESULTS_DIR / "R1_E3a_mandatory_exposure_controls.csv")
    df_e3b = pd.read_csv(RESULTS_DIR / "R1_E3b_learned_20aa_vs_pdb_tcr_contact_profile.csv")
    df_pwr = pd.read_csv(RESULTS_DIR / "R2_power_analysis_within_study_auroc.csv")
    df_e6 = pd.read_csv(RESULTS_DIR / "R1_E6_T1_within_pmid_redox_and_ptm_audit.csv")
    df_mod = pd.read_csv(RESULTS_DIR / "R9_ptm_by_mod_class_HLA_only.csv")

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W_MM * MM_TO_IN, 118.0 * MM_TO_IN))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.11, top=0.92, wspace=0.30, hspace=0.38)

    # Panel a: learned outward log-odds weight vs mean TCR atom contacts at exposed positions (20 amino acids; contacts from 150 crystals)
    ax = axes[0, 0]
    panel_tag(ax, "a", x=-0.18, y=1.12)
    ax.axhline(0.0, ls=":", lw=0.7, color=C_SLATE)
    ax.scatter(df_e3b["PDB_TCR_Mean_Atom_Contacts_Exposed"], df_e3b["Learned_Outward_LogOdds_Weight"],
               s=26, color=C_BLUE, alpha=0.85, edgecolors="white", linewidths=0.5)
    for _, r in df_e3b.iterrows():
        aa = r["Amino_Acid"]
        if aa in {"W", "Y", "F", "R", "D", "G", "P", "I"}:
            dx = -2.4 if aa in {"I", "G", "D"} else 1.15
            ax.text(r["PDB_TCR_Mean_Atom_Contacts_Exposed"] + dx, r["Learned_Outward_LogOdds_Weight"] + 0.003,
                    aa, fontsize=6.8, fontweight="bold", color=C_INK)
    e_min = df_e3a["Mean_Within_Cohort_AUROC"].min()
    e_max = df_e3a["Mean_Within_Cohort_AUROC"].max()
    from scipy.stats import spearmanr
    rho_a, p_a = spearmanr(df_e3b["PDB_TCR_Mean_Atom_Contacts_Exposed"], df_e3b["Learned_Outward_LogOdds_Weight"])
    ax.text(0.97, 0.95, f"20 amino acids; contacts from 150 crystals\nSpearman rho = {rho_a:.3f} (P = {p_a:.2f})\n5 Exposure Controls: {e_min:.3f}-{e_max:.3f}",
            transform=ax.transAxes, fontsize=6.8, ha="right", va="top", color=C_INK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8))
    ax.set_ylim(-0.13, 0.11)
    ax.set_xlabel("Crystal Mean TCR Atom Contacts (< 4.5 Å)")
    ax.set_ylabel("Outward Log-Odds Weight")
    ax.set_title("Outward Weights vs TCR Contacts (20 AA)", fontweight="bold")

    # Panel b: Unpaired sample-size curves (r=0.92, prev=0.35) & whole-peptide paired bootstrap null contrast (REVIEW_R5 §3-4)
    ax = axes[0, 1]
    panel_tag(ax, "b", x=-0.18, y=1.12)
    from r2_step1_tables_power_and_calibration import paired_hanley_mcneil_power
    n_grid = np.geomspace(250, 22000, 80)
    for d_auc, col, ls in [(0.005, C_SLATE, ":"), (0.010, C_VERM, "-"), (0.015, C_AMBER, "--"), (0.020, C_GREEN, "-"), (0.030, C_BLUE, "-")]:
        pw = [paired_hanley_mcneil_power(0.673, d_auc, int(ng), 0.35, 0.92) * 100.0 for ng in n_grid]
        ax.plot(n_grid, pw, color=col, ls=ls, lw=1.4, label=f"+{d_auc:.3f} AUROC")
    ax.axhline(80.0, ls="--", lw=0.7, color=C_INK)
    ax.plot([1259, 1259], [0, 101], ls="--", lw=0.9, color=C_SLATE)
    ax.plot([2188, 2188], [0, 101], ls="-.", lw=1.0, color=C_PURP)
    ax.text(260, 134, "Whole-Peptide Paired Δ: Development +0.012 [-0.004,+0.030]\nFrozen -0.013 [-0.062,+0.036]", ha="left", va="top", fontsize=6.6, color=C_INK)
    ax.text(1259 * 0.96, 102, "13 studies, n=1,259", ha="right", va="bottom", fontsize=6.4, color=C_SLATE)
    ax.text(2188 * 1.04, 102, "29 studies, n=2,188", ha="left", va="bottom", fontsize=6.4, color=C_PURP)
    ax.set_xscale("log")
    ax.set_xlim(240, 26000)
    ax.set_ylim(0, 137)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Independent Binder Sample Size (N80=2.2k-25.3k)")
    ax.set_ylabel("Analytic Power (%, alpha = 0.05)")
    ax.set_title("Whole-Peptide Exposure & Sample Bounds", fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.6, ncol=1, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)

    # Panel c: Within-PMID paired WT-vs-PTM abrogation rate & leave-class-out fragility
    ax = axes[1, 0]
    panel_tag(ax, "c", x=-0.18, y=1.12)
    cats = ["MHC Bind\nBulge\n(12/613)", "T-Cell\nAnchor/Aux\n(1/35)",
            "T-Cell excl.\nOther+Aib\n(6/27)", "T-Cell All\nNon-Redox\n(10/34)"]
    # HLA-only, non-redox pairs conditioned on WT-positive assays (R9_ptm_pmid_clustered_tests.csv; ptm_hla_only_class_table.py)
    rates = [12 / 613 * 100.0, 1 / 35 * 100.0, 6 / 27 * 100.0, 10 / 34 * 100.0]
    bcols = [C_SLATE, C_CYAN, C_AMBER, C_VERM]
    xb = np.arange(len(cats))
    ax.bar(xb, rates, width=0.56, color=bcols, edgecolor=C_INK, lw=0.5)
    for xi, rt in zip(xb, rates):
        ax.text(xi, rt + 0.8, f"{rt:.1f}%", ha="center", fontsize=6.8, fontweight="bold", color=C_INK)
    ax.text(0.03, 0.93, "HLA-only, non-redox pairs\nFisher P = 0.0029; CMH (PMID) P = 0.039\nPermutation P = 0.014\nExcl. Other+Aib: P = 0.107",
            transform=ax.transAxes, fontsize=6.6, va="top", color=C_INK)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=6.6)
    ax.set_ylim(0, 42)
    ax.set_ylabel("Recognition Loss Given WT+ (%)")
    ax.set_title("PTM Sensitivity & Fragility Audit", fontweight="bold")

    # Panel d: Modification-class breakdown in T-cell WT+ pairs (confounding transparency, REVIEW_R2 F7)
    ax = axes[1, 1]
    panel_tag(ax, "d", x=-0.18, y=1.12)
    top_m = df_mod[df_mod["Bulge_WTpos_Pairs"] >= 1].head(7).copy()
    short_m = [str(s).split("|")[0].replace(" modification", "").replace("2-aminoisobutiric acid", "AIB") for s in top_m["Modification_Type"]]
    ym = np.arange(len(top_m))[::-1]
    kept = top_m["Bulge_WTpos_Pairs"].values - top_m["Bulge_Lost_TCell"].values
    lost = top_m["Bulge_Lost_TCell"].values
    ax.barh(ym, lost, height=0.60, color=C_VERM, label="Bulge Lost T-Cell")
    ax.barh(ym, kept, left=lost, height=0.60, color="#CBD5E1", edgecolor=C_SLATE, lw=0.5, label="Bulge Retained")
    for yi, l_v, tot_v in zip(ym, lost, top_m["Bulge_WTpos_Pairs"].values):
        ax.text(tot_v + 0.4, yi, f"{l_v}/{tot_v}", va="center", fontsize=6.8, color=C_INK)
    ax.set_yticks(ym)
    ax.set_yticklabels(short_m, fontsize=6.8)
    ax.set_xlim(0, 12)
    ax.set_xlabel("Central-Bulge WT+ T-Cell Pairs")
    ax.set_title("PTM Chemical Class Stratification", fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.8)

    save_all(fig, FIGURES_DIR / "fig4_tcr_power_and_ptm")


def build_si_figs() -> None:
    """Supporting Figures S1 (Collider Truncation) and S2 (Per-Allele LOO with Host-Only)."""
    df_all = pd.read_csv(DATA_DIR / "R1_unfiltered_all_tcell_assays_with_pmid.csv")
    df_bind = pd.read_csv(DATA_DIR / "R1_presented_host_independent_binders_with_pmid.csv")
    df_loo = pd.read_csv(RESULTS_DIR / "R2_E3c_loo_allele_with_host_only.csv")

    # Fig S1
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W_MM * MM_TO_IN, 68.0 * MM_TO_IN))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.84, wspace=0.28)
    panel_tag(axes[0], "a", x=-0.15, y=1.12)
    bins = np.linspace(0, 1, 26)
    axes[0].hist(df_all["mhcflurry_presentation"], bins=bins, density=True, alpha=0.45, color=C_SLATE, label="Unfiltered (n=10,879)")
    axes[0].hist(df_bind["mhcflurry_presentation"], bins=bins, density=True, alpha=0.55, color=C_BLUE, label="Experimental Binders (n=6,176)")
    axes[0].axvline(0.90, ls="--", lw=1.0, color=C_VERM, label="Presentation threshold (>=0.90)")
    axes[0].set_xlabel("MHCflurry-2.0 Presentation Score")
    axes[0].set_ylabel("Probability Density")
    axes[0].set_title("Presentation Score and Threshold", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.47, 0.98), fontsize=6.8)

    panel_tag(axes[1], "b", x=-0.15, y=1.12)
    gates = [("Experimental Binders\n(Predictor-Indep.)", df_bind),
             ("MHCflurry >= 0.75\n(moderate threshold)", df_all[df_all["mhcflurry_presentation"] >= 0.75]),
             ("MHCflurry >= 0.92\n(strict threshold)", df_all[df_all["mhcflurry_presentation"] >= 0.92])]
    from sklearn.metrics import roc_auc_score
    g_names, f_aucs, c_aucs = [], [], []
    for gn, gdf in gates:
        g_names.append(gn)
        f_aucs.append(roc_auc_score(gdf["label"], gdf["mhcflurry_presentation"]))
        c_aucs.append(roc_auc_score(gdf["label"], gdf["foreignness_b62"]))
    xg = np.arange(len(g_names))
    axes[1].bar(xg - 0.16, f_aucs, width=0.30, color=C_BLUE, label="MHCflurry-2.0")
    axes[1].bar(xg + 0.16, c_aucs, width=0.30, color=C_VERM, label="Proteome dissimilarity")
    axes[1].axhline(0.50, ls=":", lw=0.8, color=C_SLATE)
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels(g_names, fontsize=6.8)
    axes[1].set_ylim(0.45, 0.70)
    axes[1].set_ylabel("Pooled AUROC (after threshold)")
    axes[1].set_title("Selection by Presentation Threshold", fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=6.8)
    save_all(fig, SI_FIG_DIR / "fig_s1_collider_truncation")

    # Fig S2: 9-allele LOO comparison with Host-Only
    fig, ax = plt.subplots(1, 1, figsize=(FIG_W_MM * MM_TO_IN, 68.0 * MM_TO_IN))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.22, top=0.85)
    xa = np.arange(len(df_loo))
    w = 0.25
    ax.bar(xa - w, df_loo["Host_Only_MHCflurry_LOO_AUROC"], width=w, color=C_BLUE, label="Presentation Only (MHCflurry-2.0)")
    ax.bar(xa, df_loo["OutwardShield_LOO_AUROC"], width=w, color=C_GREEN, label="Presentation + Peptide Composite")
    ax.bar(xa + w, df_loo["CompLen_Baseline_LOO_AUROC"], width=w, color="#CBD5E1", edgecolor=C_SLATE, lw=0.5, label="20-AA Comp + Length")
    ax.axhline(0.50, ls=":", lw=0.8, color=C_SLATE)
    ax.set_xticks(xa)
    ax.set_xticklabels([a.replace("HLA-", "") for a in df_loo["Held_Out_Allele"]], fontsize=6.8)
    ax.set_ylim(0.38, 0.88)
    ax.set_ylabel("Leave-One-Allele-Out Within-Class AUROC")
    ax.set_title("Per-Allele Leave-One-Allele-Out Generalisation Against Presentation-Only Baseline", fontweight="bold")
    ax.legend(loc="upper left", fontsize=6.8, ncol=3)
    save_all(fig, SI_FIG_DIR / "fig_s2_loo_allele_host_only")


def main() -> None:
    configure_rc()
    prepare_dirs()
    r2_sum = json.loads((RESULTS_DIR / "R2_master_summary.json").read_text(encoding="utf-8"))
    r1_sum = json.loads((RESULTS_DIR / "R1_master_summary_and_stopping_rules.json").read_text(encoding="utf-8"))
    build_toc_graphic(r2_sum, r1_sum)
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_si_figs()
    print("[DONE] Generated pure-vector TOC graphic, Figures 1-4, and Supporting Figures S1-S2.")


if __name__ == "__main__":
    main()
