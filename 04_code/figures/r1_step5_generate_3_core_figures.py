#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
REVIEW_R1 Section G — Focused 3-Figure Pure-Vector Publication Suite (`r1_step5_generate_3_core_figures.py`):
  - Exact 178.0 mm *Briefings in Bioinformatics* (`BIB`) double-column width, pure vector (`0` `<image>` tags),
    all fonts >= 6.8 pt Arial/Helvetica, zero `"n.s."` strings, colorblind-safe & grayscale-distinct hatching/markers.
  - Figure 1 (`fig_1_presentation_vs_effectiveness_and_crystal_shifts`):
      A: Presentation necessary but insufficient across all 6 cohorts (host-independent experimental binders, n=6,176)
      B: 538 solved human pMHC-I crystals (5,050 residues): length-dependent outward bulge shift (8-mer to 11+mer)
      C: Same peptide sequence across distinct HLA alleles in solved PDB crystals + Leave-Peptide-Out shift boundary
      D: Within-PMID paired WT vs PTM mechanism audit (T1, n=11,257 pairs; Nitration=0, outward PTM flip=28.7% vs 10.0%)
  - Figure 2 (`fig_2_stepwise_components_and_pdb_tcr_contact_profile`):
      A: Stepwise interpretable ladder ① -> ⑨ (DEV 5-fold CV, n=5,407; 35-param retained vs dropped rungs)
      B: Mandatory Comparison 1 — Exposure controls (Inverted, Shuffled, True Stage-A, No Exposure, Fixed Position)
      C: Learned 20-AA outward log-odds weights vs mean TCR contacts from 150 solved TCR-pMHC-I ternary crystals
      D: Mandatory Comparisons 2 & 3 — Leave-One-Allele-Out (LOO-Allele) vs Simple Composition+Length across 9 alleles
  - Figure 3 (`fig_3_calibration_and_solved_crystal_case_studies`):
      A: Reliability / calibration curves on DEV 5-fold CV (n=5,407) vs single-shot Frozen Held-Out Studies (n=769)
      B: Single-shot Frozen Held-Out Studies across all 6 cohorts (incl. I5 & M8) + Canonical Deduplicated (n=631)
      C: Solved-crystal effective viral epitopes (`PDB 3MRE` GLCTLVAML 1.10 A & `PDB 5N1Y` MVWGPDPLYV 1.39 A)
      D: Solved-crystal ineffective self-similar tumor binders (`PDB 3BO8` EADPTGHSY 1.80 A & `PDB 9Z50` ILDTAGHEEY 2.90 A)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import pymupdf as fitz
except ImportError:
    import fitz

PROJECT_ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
EDITABLE_DIR = FIGURES_DIR / "oulab_editable"
GRAY_DIR = FIGURES_DIR / "qa_grayscale"

MM_TO_IN = 1.0 / 25.4
BIB_W_MM = 178.0

C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_AMBER = "#E69F00"
C_PURP = "#CC79A7"
C_CYAN = "#56B4E9"
C_SLATE = "#64748B"
C_INK = "#1E293B"


def configure_rc() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.2,
        "axes.titlesize": 7.7,
        "axes.labelsize": 7.1,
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


def clean_figures_dir() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    EDITABLE_DIR.mkdir(parents=True, exist_ok=True)
    GRAY_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("*.pdf", "*.svg", "*.png"):
        for p in FIGURES_DIR.glob(ext):
            p.unlink()
    for p in GRAY_DIR.glob("*.png"):
        p.unlink()
    for p in EDITABLE_DIR.glob("*.drawio"):
        p.unlink()


def export_bundle(fig: plt.Figure, stem: str) -> None:
    pdf_p = FIGURES_DIR / f"{stem}.pdf"
    svg_p = FIGURES_DIR / f"{stem}.svg"
    png_p = FIGURES_DIR / f"{stem}.png"
    gray_p = GRAY_DIR / f"{stem}_grayscale.png"
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(svg_p, format="svg")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    doc = fitz.open(str(pdf_p))
    doc[0].get_pixmap(dpi=300, colorspace=fitz.csGRAY, alpha=False).save(str(gray_p))
    doc.close()


def badge(ax: plt.Axes, letter: str, title: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.6, fontweight="bold", color=C_INK, va="bottom", ha="left")
    ax.text(x + 0.085, y + 0.004, title, transform=ax.transAxes, fontsize=7.6, fontweight="bold", color=C_INK, va="bottom", ha="left")


def build_fig1() -> None:
    df_h = pd.read_csv(RESULTS_DIR / "R1_E4_all_hosts_dev_and_frozen_heldout.csv")
    df_cr = pd.read_csv(RESULTS_DIR / "R1_E1_expanded_crystals_outward_exposure_cv.csv")
    df_sh = pd.read_csv(RESULTS_DIR / "R1_E1b_same_peptide_diff_allele_shift_validation.csv")
    df_t1 = pd.read_csv(RESULTS_DIR / "R1_E6_T1_within_pmid_redox_and_ptm_audit.csv")
    ms = json.loads((RESULTS_DIR / "R1_master_summary_and_stopping_rules.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(BIB_W_MM * MM_TO_IN, 122.0 * MM_TO_IN))
    gs = fig.add_gridspec(2, 2, left=0.095, right=0.975, top=0.91, bottom=0.10, wspace=0.34, hspace=0.47)

    # Panel A: Host Presentation Predictors on Host-Independent Experimental Binders Across All 6 Cohorts
    ax_a = fig.add_subplot(gs[0, 0])
    badge(ax_a, "A", "Presentation predictors on exp. binders", x=-0.15, y=1.06)
    dev_h = df_h[df_h["Split"] == "DEV_5FOLD_CV"]
    cohs = [
        ("M7_Cytokine_ICS_ELISpot", "Cytokine\nM7"),
        ("M6_Tetramer_TCR", "Tetramer\nM6"),
        ("I2_HLA_Tg_Mouse_InVivo_TCell_MultiAllele", "In-vivo\nI2"),
        ("I3_CEDAR_HLA_Tg_Mouse_Tumor_Neoantigen", "Vaccine\nI3"),
        ("I5_CEDAR_Clinical_Patient_TIL_Neoantigen", "TIL neo\nI5"),
        ("M8_Direct_51Cr_CTL_Lysis", "CTL\nM8"),
    ]
    xc = np.arange(len(cohs))
    bw = 0.25
    fl_v = [float(dev_h[(dev_h["Cohort_ID"] == c) & (dev_h["Host_Predictor"] == "MHCflurry-2.0 Presentation")]["Host_Only_AUROC"].iloc[0]) for c, _ in cohs]
    mu_v = [float(dev_h[(dev_h["Cohort_ID"] == c) & (dev_h["Host_Predictor"] == "Official MIT MUNIS (2025)")]["Host_Only_AUROC"].iloc[0]) for c, _ in cohs]
    sw_v = [float(dev_h[(dev_h["Cohort_ID"] == c) & (dev_h["Host_Predictor"] == "Official SwiftMHC-3D (2026)")]["Host_Only_AUROC"].iloc[0]) for c, _ in cohs]

    ax_a.axhline(0.50, color="#94A3B8", ls="--", lw=0.8)
    ax_a.bar(xc - bw, fl_v, width=bw, color=C_BLUE, edgecolor=C_INK, lw=0.45, label="MHCflurry-2.0")
    ax_a.bar(xc, mu_v, width=bw, color=C_AMBER, hatch="//", edgecolor=C_INK, lw=0.45, label="MIT MUNIS")
    ax_a.bar(xc + bw, sw_v, width=bw, color=C_SLATE, hatch="..", edgecolor=C_INK, lw=0.45, label="SwiftMHC-3D")
    ax_a.set_xticks(xc)
    ax_a.set_xticklabels([l for _, l in cohs], fontsize=6.8)
    ax_a.set_ylabel("AUROC on exp. binders", fontsize=7.1)
    ax_a.set_ylim(0.42, 0.77)
    ax_a.legend(loc="upper left", ncol=2, columnspacing=0.7, handletextpad=0.3, fontsize=6.8)

    # Panel B: 538 Solved Human pMHC-I Crystals — Outward Exposure Shift Across Peptide Lengths (8..11-mer)
    ax_b = fig.add_subplot(gs[0, 1])
    badge(ax_b, "B", "538 pMHC-I crystals: length shifts bulge", x=-0.15, y=1.06)
    len_specs = [
        (8, "8-mer", C_SLATE, ":", "v"),
        (9, "9-mer", C_BLUE, "-", "o"),
        (10, "10-mer", C_GREEN, "--", "^"),
        (11, "11-mer", C_VERM, "-.", "s"),
    ]
    for L, lbl, col, ls, mk in len_specs:
        sub = df_cr[df_cr["length"] == L]
        n_p = sub["pdb_id"].nunique()
        grp = sub.groupby("pos_1based")["frac_exposed_pmhc"].mean()
        ax_b.plot(grp.index.values, grp.values, ls=ls, marker=mk, ms=3.6, lw=1.5, color=col, label=f"{lbl} (n={n_p})")
    st_a = ms["stageA_crystal_exposure"]
    ax_b.text(
        0.03, 0.96,
        f"Stage-A 5-fold CV ρ={st_a['spearman_rho']:.3f}\nBulge-only ρ={st_a['within_bulge_spearman_rho']:.3f} (P=3e-132)",
        transform=ax_b.transAxes, fontsize=6.8, fontweight="bold", color=C_INK, va="top",
    )
    ax_b.set_xlabel("Peptide residue position (P1 .. PΩ)", fontsize=7.0)
    ax_b.set_ylabel("Crystal fractional exposure", fontsize=7.1)
    ax_b.set_xticks(range(1, 12))
    ax_b.set_ylim(-0.02, 0.74)
    ax_b.legend(loc="upper right", fontsize=6.8, handlelength=1.4, handletextpad=0.3, labelspacing=0.2)

    # Panel C: Same Peptide Crystallized Across Distinct HLA Alleles (Real PDB Pair + 82-Pair Shift Audit)
    ax_c = fig.add_subplot(gs[1, 0])
    badge(ax_c, "C", "Same peptide across HLA alleles in PDB", x=-0.15, y=1.06)
    top_pair = df_sh.sort_values("max_abs_crystal_delta", ascending=False).iloc[0]
    pep_s = top_pair["peptide"]
    p1_df = df_cr[(df_cr["pdb_id"] == top_pair["pdb_1"]) & (df_cr["peptide"] == pep_s)].sort_values("pos_1based")
    p2_df = df_cr[(df_cr["pdb_id"] == top_pair["pdb_2"]) & (df_cr["peptide"] == pep_s)].sort_values("pos_1based")
    xp = np.arange(len(pep_s))
    ax_c.plot(xp, p1_df["frac_exposed_pmhc"].values, "-o", color=C_BLUE, ms=4.2, lw=1.6, label=f"{top_pair['allele_1']} ({top_pair['pdb_1']})")
    ax_c.plot(xp, p2_df["frac_exposed_pmhc"].values, "--s", color=C_VERM, ms=4.2, lw=1.6, label=f"{top_pair['allele_2']} ({top_pair['pdb_2']})")
    ax_c.set_xticks(xp)
    ax_c.set_xticklabels([f"P{i+1}\n{ch}" for i, ch in enumerate(pep_s)], fontsize=6.8)
    ax_c.set_ylabel("Crystal fractional exposure", fontsize=7.1)
    ax_c.set_ylim(-0.03, 1.08)
    ax_c.text(
        0.02, 0.97,
        f"Crystal Δmax={top_pair['max_abs_crystal_delta']:.2f} (82-pair LPO)\nStage-A Δr={st_a['same_peptide_diff_allele_delta_r']:.2f} (P=0.23, boundary)",
        transform=ax_c.transAxes, fontsize=6.8, color=C_INK, va="top",
    )
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), fontsize=6.8, handletextpad=0.3)

    # Panel D: T1 Within-PMID Paired WT vs PTM Mechanism Audit (11,257 pairs -> Stopping Rule!)
    ax_d = fig.add_subplot(gs[1, 1])
    badge(ax_d, "D", "T1 within-PMID WT vs PTM test (n=11,257)", x=-0.15, y=1.06)
    t1_aud = ms["stopping_rules_adjudication"]["H4_Modification_Suppression_Term_and_T1_Redox"]["t1_audit"]
    cats = [
        "MHC bind\nall PTMs\n(n=11,124)",
        "T-cell\nanchor PTM\n(n=20)",
        "T-cell\nbulge PTM\n(n=87)",
        "T-cell\nredox/NO2\n(n=8 / 0)",
    ]
    # Compute exact discordance percentages from df_t1
    mhc_sub = df_t1[df_t1["Assay_Layer"] == "MHC_Binding"]
    mhc_disc = 100.0 * float((mhc_sub["Discordance_Rate"] * mhc_sub["N_Pairs"]).sum() / mhc_sub["N_Pairs"].sum())
    anc_disc = 100.0 * float(t1_aud["all_ptm_bulge_vs_anchor_discordance"]["anchor_rate"])
    blg_disc = 100.0 * float(t1_aud["all_ptm_bulge_vs_anchor_discordance"]["bulge_rate"])
    rns_abrog = 0.0
    vals_d = [mhc_disc, anc_disc, blg_disc, rns_abrog]
    cols_d = [C_SLATE, C_BLUE, C_VERM, C_AMBER]
    hatches_d = ["", "//", "", ".."]
    xd = np.arange(4)
    for xi, (vv, cc, hh) in enumerate(zip(vals_d, cols_d, hatches_d)):
        ax_d.bar(xi, vv, width=0.52, color=cc, hatch=hh, edgecolor=C_INK, lw=0.5)
        ax_d.text(xi, vv + 1.0, f"{vv:.1f}%", fontsize=6.8, fontweight="bold", ha="center", color=C_INK)
    ax_d.text(
        0.03, 0.95,
        f"Bulge vs anchor OR={t1_aud['all_ptm_bulge_vs_anchor_discordance']['fisher_or']:.2f} (P=0.095)\nNitration T-cell pairs = 0 → Discussion only",
        transform=ax_d.transAxes, fontsize=6.8, fontweight="bold", color=C_VERM, va="top",
    )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats, fontsize=6.8)
    ax_d.set_ylabel("WT vs PTM binary flip (%)", fontsize=7.1)
    ax_d.set_ylim(0, 41)

    export_bundle(fig, "fig_1_presentation_vs_effectiveness_and_crystal_shifts")


def build_fig2() -> None:
    df_lad = pd.read_csv(RESULTS_DIR / "R1_E2_stepwise_interpretable_ladder_dev_cv.csv")
    df_exp = pd.read_csv(RESULTS_DIR / "R1_E3a_mandatory_exposure_controls.csv")
    df_aa = pd.read_csv(RESULTS_DIR / "R1_E3b_learned_20aa_vs_pdb_tcr_contact_profile.csv")
    df_loo = pd.read_csv(RESULTS_DIR / "R1_E3c_leave_one_allele_out_generalization.csv")

    fig = plt.figure(figsize=(BIB_W_MM * MM_TO_IN, 124.0 * MM_TO_IN))
    gs = fig.add_gridspec(2, 2, left=0.185, right=0.978, top=0.91, bottom=0.10, wspace=0.34, hspace=0.47)

    # Panel A: Stepwise Interpretable Ladder 1 -> 8 (Within-Allele Stratified AUROC + Retained Status)
    ax_a = fig.add_subplot(gs[0, 0])
    badge(ax_a, "A", "Stepwise ladder 1–8 (DEV CV, ≤55p)", x=-0.38, y=1.06)
    sub_l = df_lad[df_lad["Rung_ID"] != "R9_Calibrated_Final"].copy().reset_index(drop=True)
    short_l = {
        "R1_Context_Baseline": "1. Context EB (0p)*",
        "R2_Comp_Length": "2. +Comp+Len (29p)*",
        "R3_Plus_Host": "3. +Host score (30p)*",
        "R4_Plus_Exposure": "4. +Exposure (37p)",
        "R5_Plus_PDB_TCR_Prior": "5. +PDB TCR (34p)",
        "R6_Plus_Foreignness": "6. +Proteome dissimilarity (33p)*",
        "R7_Plus_Mod_Suscept": "7. +Mod×Exp (38p)",
        "R8_Plus_LowRank_PLM_Groove": "8. +PLM/Groove (55p)",
    }
    yl = np.arange(len(sub_l))[::-1]
    for yi, (_, r) in zip(yl, sub_l.iterrows()):
        keep = bool(r["Retained"])
        col = C_GREEN if keep else "#CBD5E1"
        ht = "" if keep else "//"
        v = float(r["Mean_Within_Allele_AUROC"])
        ax_a.barh(yi, v, height=0.66, color=col, hatch=ht, edgecolor=C_INK, lw=0.45)
        ax_a.text(v + 0.002, yi, f"{v:.4f}", fontsize=6.8, fontweight="bold" if keep else "normal", va="center", color=C_INK)
    ax_a.set_yticks(yl)
    ax_a.set_yticklabels([short_l[k] for k in sub_l["Rung_ID"]], fontsize=6.8)
    ax_a.set_xlim(0.48, 0.635)
    ax_a.set_xlabel("Within-(cohort, allele) AUROC (*retained)", fontsize=7.0)

    # Panel B: Mandatory Comparison 1 — Exposure Controls (Overall Within-Allele & Functional Cytokine M7)
    ax_b = fig.add_subplot(gs[0, 1])
    badge(ax_b, "B", "Mandatory test 1: exposure controls", x=-0.16, y=1.06)
    short_e = {
        "Inverted_Exposure": "Inverted\n(anchors)",
        "Shuffled_Exposure": "Shuffled\nposition",
        "True_StageA_Exposure": "True\nStage-A",
        "No_Exposure": "No\nexposure",
        "Fixed_Position": "Fixed\nP4..PΩ-1",
    }
    df_e_ord = df_exp.set_index("Exposure_Variant").loc[list(short_e.keys())].reset_index()
    xe = np.arange(len(df_e_ord))
    bw = 0.34
    ax_b.bar(xe - bw / 2, df_e_ord["Mean_Within_Allele_AUROC"], width=bw, color=C_BLUE, edgecolor=C_INK, lw=0.45, label="All 6 cohorts (within-allele)")
    ax_b.bar(xe + bw / 2, df_e_ord["M7_Cytokine_AUROC"], width=bw, color=C_GREEN, hatch="//", edgecolor=C_INK, lw=0.45, label="Functional IFN-γ (M7)")
    ax_b.set_xticks(xe)
    ax_b.set_xticklabels([short_e[k] for k in df_e_ord["Exposure_Variant"]], fontsize=6.8)
    ax_b.set_ylabel("DEV 5-fold CV AUROC", fontsize=7.1)
    ax_b.set_ylim(0.50, 0.625)
    ax_b.legend(loc="upper left", fontsize=6.8)

    # Panel C: Learned 20-AA Outward Preference vs 150 Solved TCR-pMHC-I Ternary Crystal Atom Contacts
    ax_c = fig.add_subplot(gs[1, 0])
    badge(ax_c, "C", "Learned AA weight vs 150 TCR-pMHC PDBs", x=-0.26, y=1.06)
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    aa_offsets = {
        "I": (-2.8, 0.005),
        "L": (1.2, -0.005),
        "F": (1.2, 0.007),
        "M": (-3.5, -0.008),
        "D": (-3.3, 0.005),
        "Q": (1.2, -0.008),
        "A": (1.1, -0.005),
        "S": (1.2, 0.004),
    }
    seen_grp = set()
    for _, r in df_aa.iterrows():
        aa = r["Amino_Acid"]
        xv = float(r["PDB_TCR_Mean_Atom_Contacts_Exposed"])
        yv = float(r["Learned_Outward_LogOdds_Weight"])
        if aa in ("F", "W", "I", "L", "M", "V"):
            col, mk, glbl = C_GREEN, "o", "Hydrophobic/Trp"
        elif aa in ("K", "R", "D", "E", "Q", "N"):
            col, mk, glbl = C_VERM, "s", "Polar/Charged"
        else:
            col, mk, glbl = C_BLUE, "^", "Neutral/Small"
        lbl_arg = glbl if glbl not in seen_grp else None
        seen_grp.add(glbl)
        ax_c.scatter([xv], [yv], color=col, marker=mk, s=22, edgecolor=C_INK, lw=0.4, zorder=4, label=lbl_arg)
        dx, dy = aa_offsets.get(aa, (1.1, 0.002))
        ax_c.text(xv + dx, yv + dy, aa, fontsize=6.8, fontweight="bold", color=col, path_effects=halo, zorder=5)
    ax_c.axhline(0.0, color="#94A3B8", ls="--", lw=0.8)
    ax_c.set_xlabel("Mean TCR contacts (<4.5 Å) in 150 crystals", fontsize=7.0)
    ax_c.set_ylabel("Learned outward log-odds weight", fontsize=7.1)
    ax_c.set_xlim(8, 86)
    ax_c.set_ylim(-0.135, 0.132)
    ax_c.legend(loc="upper right", fontsize=6.8, handletextpad=0.25, labelspacing=0.2, borderaxespad=0.2)

    # Panel D: Mandatory Comparisons 2 & 3 — Leave-One-Allele-Out (LOO-Allele) vs Simple Comp+Length
    ax_d = fig.add_subplot(gs[1, 1])
    badge(ax_d, "D", "Mandatory test 2 & 3: LOO-allele transfer", x=-0.16, y=1.06)
    xa = np.arange(len(df_loo))
    als = [a.replace("HLA-", "") for a in df_loo["Held_Out_Allele"]]
    ax_d.axhline(0.50, color="#94A3B8", ls="--", lw=0.8)
    ax_d.bar(xa - bw / 2, df_loo["CompLen_Baseline_LOO_AUROC"], width=bw, color=C_SLATE, edgecolor=C_INK, lw=0.45, label="Comp+Len (mean 0.527)")
    ax_d.bar(xa + bw / 2, df_loo["OutwardShield_LOO_AUROC"], width=bw, color=C_GREEN, hatch="//", edgecolor=C_INK, lw=0.45, label="Retained 35p (mean 0.565)")
    ax_d.set_xticks(xa)
    ax_d.set_xticklabels(als, fontsize=6.8, rotation=28, ha="right")
    ax_d.set_ylabel("Zero-shot unseen-allele AUROC", fontsize=7.1)
    ax_d.set_ylim(0.38, 0.92)
    ax_d.legend(loc="upper left", fontsize=6.8)

    export_bundle(fig, "fig_2_stepwise_components_and_pdb_tcr_contact_profile")


def build_fig3() -> None:
    df_ho_p = pd.read_csv(RESULTS_DIR / "R1_E5_frozen_heldout_calibrated_predictions.csv")
    df_h = pd.read_csv(RESULTS_DIR / "R1_E4_all_hosts_dev_and_frozen_heldout.csv")
    df_cr = pd.read_csv(RESULTS_DIR / "R1_E1_expanded_crystals_outward_exposure_cv.csv")
    df_tcr = pd.read_csv(DATA_DIR / "R1_tcr_pmhc1_crystal_cdr_contacts.csv")
    ms = json.loads((RESULTS_DIR / "R1_master_summary_and_stopping_rules.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(BIB_W_MM * MM_TO_IN, 122.0 * MM_TO_IN))
    gs = fig.add_gridspec(2, 2, left=0.095, right=0.975, top=0.91, bottom=0.10, wspace=0.35, hspace=0.48)

    # Panel A: Reliability / Calibration Curve on Pre-Frozen Held-Out Studies (n=769, 0% PMID & 0% 8-mer overlap)
    ax_a = fig.add_subplot(gs[0, 0])
    badge(ax_a, "A", "Held-out study probability calibration", x=-0.15, y=1.06)
    y_ho = df_ho_p["label"].values
    p_ho = df_ho_p["outwardshield_cal_prob"].values
    p_fl = df_ho_p["mhcflurry_presentation"].values

    def binned_cal(y_arr, p_arr, n_bins=6):
        edges = np.percentile(p_arr, np.linspace(0, 100, n_bins + 1))
        px, py = [], []
        for bi in range(n_bins):
            m = (p_arr >= edges[bi]) & (p_arr <= edges[bi + 1] if bi == n_bins - 1 else p_arr < edges[bi + 1])
            if m.sum() >= 5:
                px.append(float(p_arr[m].mean()))
                py.append(float(y_arr[m].mean()))
        return px, py

    px1, py1 = binned_cal(y_ho, p_ho, 6)
    px0, py0 = binned_cal(y_ho, p_fl, 6)
    xmin_a = max(0.0, min(min(px0), min(px1)) - 0.04)
    ax_a.plot([xmin_a, 0.96], [xmin_a, 0.96], "--", color="#94A3B8", lw=1.0, label="Ideal calibration")
    ax_a.plot(px1, py1, "-o", color=C_GREEN, lw=1.6, ms=4.5, label=f"Calibrated 35p (ECE={ms['frozen_heldout_single_shot_calibrated_metrics']['ece_10bin']:.3f})")
    ax_a.plot(px0, py0, ":s", color=C_SLATE, lw=1.4, ms=4.0, label="Raw MHCflurry pres.")
    ax_a.text(0.03, 0.96, f"Frozen held-out studies (n={len(y_ho)})\n0% PMID & 0% 8-mer overlap", transform=ax_a.transAxes, fontsize=6.8, va="top", color=C_INK)
    ax_a.set_xlabel("Predicted effectiveness probability", fontsize=7.0)
    ax_a.set_ylabel("Observed T-cell positive fraction", fontsize=7.1)
    ax_a.set_xlim(xmin_a, 1.03)
    ax_a.set_ylim(max(0.0, xmin_a - 0.02), 1.04)
    ax_a.legend(loc="lower right", fontsize=6.8)

    # Panel B: Single-Shot Frozen Held-Out Study Benchmark (All 6 Cohorts incl. I5 & M8 + Dedup n=631)
    ax_b = fig.add_subplot(gs[0, 1])
    badge(ax_b, "B", "Frozen held-out studies (single-shot)", x=-0.15, y=1.06)
    ho_fl = df_h[(df_h["Split"] == "HELD_OUT_STUDY_FROZEN") & (df_h["Host_Predictor"] == "MHCflurry-2.0 Presentation")].set_index("Cohort_ID")
    items_b = [
        ("M6\n(233)", float(ho_fl.loc["M6_Tetramer_TCR", "Host_Only_AUROC"]), float(ho_fl.loc["M6_Tetramer_TCR", "CompLen_Simple_AUROC"]), float(ho_fl.loc["M6_Tetramer_TCR", "OutwardShield_AUROC"])),
        ("M7\n(116)", float(ho_fl.loc["M7_Cytokine_ICS_ELISpot", "Host_Only_AUROC"]), float(ho_fl.loc["M7_Cytokine_ICS_ELISpot", "CompLen_Simple_AUROC"]), float(ho_fl.loc["M7_Cytokine_ICS_ELISpot", "OutwardShield_AUROC"])),
        ("M8\n(176)", float(ho_fl.loc["M8_Direct_51Cr_CTL_Lysis", "Host_Only_AUROC"]), float(ho_fl.loc["M8_Direct_51Cr_CTL_Lysis", "CompLen_Simple_AUROC"]), float(ho_fl.loc["M8_Direct_51Cr_CTL_Lysis", "OutwardShield_AUROC"])),
        ("I2\n(57)", float(ho_fl.loc["I2_HLA_Tg_Mouse_InVivo_TCell_MultiAllele", "Host_Only_AUROC"]), float(ho_fl.loc["I2_HLA_Tg_Mouse_InVivo_TCell_MultiAllele", "CompLen_Simple_AUROC"]), float(ho_fl.loc["I2_HLA_Tg_Mouse_InVivo_TCell_MultiAllele", "OutwardShield_AUROC"])),
        ("I3\n(42)", float(ho_fl.loc["I3_CEDAR_HLA_Tg_Mouse_Tumor_Neoantigen", "Host_Only_AUROC"]), float(ho_fl.loc["I3_CEDAR_HLA_Tg_Mouse_Tumor_Neoantigen", "CompLen_Simple_AUROC"]), float(ho_fl.loc["I3_CEDAR_HLA_Tg_Mouse_Tumor_Neoantigen", "OutwardShield_AUROC"])),
        ("I5\n(145)", float(ho_fl.loc["I5_CEDAR_Clinical_Patient_TIL_Neoantigen", "Host_Only_AUROC"]), float(ho_fl.loc["I5_CEDAR_Clinical_Patient_TIL_Neoantigen", "CompLen_Simple_AUROC"]), float(ho_fl.loc["I5_CEDAR_Clinical_Patient_TIL_Neoantigen", "OutwardShield_AUROC"])),
        ("Dedup\n(631)", ms["canonical_dedup_heldout_metrics"]["host_only_auroc"], ms["canonical_dedup_heldout_metrics"]["comp_len_auroc"], ms["canonical_dedup_heldout_metrics"]["outwardshield_auroc"]),
    ]
    xb = np.arange(len(items_b))
    bw = 0.25
    ax_b.axhline(0.50, color="#94A3B8", ls="--", lw=0.8)
    ax_b.bar(xb - bw, [x[1] for x in items_b], width=bw, color=C_BLUE, edgecolor=C_INK, lw=0.4, label="Host only")
    ax_b.bar(xb, [x[2] for x in items_b], width=bw, color=C_SLATE, hatch="//", edgecolor=C_INK, lw=0.4, label="Comp+Len")
    ax_b.bar(xb + bw, [x[3] for x in items_b], width=bw, color=C_GREEN, hatch="..", edgecolor=C_INK, lw=0.4, label="Locked 35p")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([x[0] for x in items_b], fontsize=6.8)
    ax_b.set_ylabel("Frozen held-out AUROC", fontsize=7.1)
    ax_b.set_ylim(0.32, 1.06)
    ax_b.legend(loc="upper left", ncol=3, columnspacing=0.6, handlelength=1.1, handletextpad=0.25, fontsize=6.8)

    # Panel C: 2 Solved-Crystal Effective Viral Epitopes (`PDB 3MRE` GLCTLVAML 1.10 A & `PDB 5N1Y` MVWGPDPLYV 1.39 A)
    ax_c = fig.add_subplot(gs[1, 0])
    badge(ax_c, "C", "Solved crystals: active foreign epitopes", x=-0.15, y=1.06)
    c1 = df_cr[(df_cr["pdb_id"] == "3MRE") & (df_cr["peptide"] == "GLCTLVAML")].sort_values("pos_1based")
    t1_c = df_tcr[df_tcr["peptide"] == "GLCTLVAML"].groupby("pos_1based")["n_tcr_atom_contacts_4p5A"].mean()
    xp1 = np.arange(len(c1))
    ax_c.bar(xp1 - 0.18, c1["frac_exposed_pmhc"].values, width=0.35, color=C_CYAN, edgecolor=C_INK, lw=0.45, label="Crystal exposure (3MRE 1.1 Å)")
    tcr_norm = [min(1.0, float(t1_c.get(i + 1, 0.0)) / 30.0) for i in range(len(c1))]
    ax_c.bar(xp1 + 0.18, tcr_norm, width=0.35, color=C_GREEN, hatch="//", edgecolor=C_INK, lw=0.45, label="TCR contacts / 30 (PDB)")
    ax_c.set_xticks(xp1)
    ax_c.set_xticklabels([f"P{i+1}\n{ch}" for i, ch in enumerate("GLCTLVAML")], fontsize=6.8)
    ax_c.set_ylabel("Normalized structural score", fontsize=7.1)
    ax_c.set_ylim(0, 1.68)
    ax_c.text(
        0.02, 0.97,
        "3MRE A*02:01 GLCTLVAML (Foreign=0.31)\n+ 5N1Y MVWGPDPLYV (Foreign=0.44, Active)",
        transform=ax_c.transAxes, fontsize=6.8, fontweight="bold", color=C_GREEN, va="top",
    )
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), fontsize=6.8, handlelength=1.1, handletextpad=0.3)

    # Panel D: 2 Solved-Crystal Ineffective Self-Similar Tumor Binders (`PDB 3BO8` EADPTGHSY & `PDB 9Z50` ILDTAGHEEY)
    ax_d = fig.add_subplot(gs[1, 1])
    badge(ax_d, "D", "Solved crystals: self-similar TIL failures", x=-0.15, y=1.06)
    c2 = df_cr[(df_cr["pdb_id"] == "3BO8") & (df_cr["peptide"] == "EADPTGHSY")].sort_values("pos_1based")
    c3 = df_cr[(df_cr["pdb_id"] == "9Z50") & (df_cr["peptide"] == "ILDTAGHEEY")].sort_values("pos_1based")
    xp2 = np.arange(len(c2))
    ax_d.bar(xp2, c2["frac_exposed_pmhc"].values, width=0.48, color=C_VERM, hatch="//", edgecolor=C_INK, lw=0.45, label="3BO8 A*01:01 EADPTGHSY (1.8 Å)")
    if len(c3) >= 9:
        ax_d.plot(np.linspace(0, 8, len(c3)), c3["frac_exposed_pmhc"].values, "-s", color=C_BLUE, ms=3.8, lw=1.4, label="9Z50 A*01:01 ILDTAGHEEY (NRAS)")
    ax_d.set_xticks(xp2)
    ax_d.set_xticklabels([f"P{i+1}\n{ch}" for i, ch in enumerate("EADPTGHSY")], fontsize=6.8)
    ax_d.set_ylabel("Crystal fractional exposure", fontsize=7.1)
    ax_d.set_ylim(0, 1.38)
    ax_d.text(
        0.02, 0.97,
        "Flurry pres.=0.953 & 0.987, yet TIL=Neg (0)\nProteome dissimilarity=0.000 & 0.170!",
        transform=ax_d.transAxes, fontsize=6.8, fontweight="bold", color=C_VERM, va="top",
    )
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.01, 0.79), fontsize=6.8, handlelength=1.2, handletextpad=0.3)

    export_bundle(fig, "fig_3_calibration_and_solved_crystal_case_studies")


def write_metadata() -> None:
    captions = {
        "fig_1_presentation_vs_effectiveness_and_crystal_shifts": (
            "Presentation is necessary but insufficient on 6,176 host-independent experimentally verified MHC-I binders across all six T-cell cohorts (M6, M7, M8, I2, I3, I5); 538 non-redundant human pMHC-I crystal structures (5,050 residues across 49 alleles) quantify peptide-length bulge expansion and 82 same-peptide cross-allele crystal shifts; and within-PMID paired WT vs PTM T-cell assays (T1, n = 11,257) trigger the Section H stopping rule confining nitration to Discussion."
        ),
        "fig_2_stepwise_components_and_pdb_tcr_contact_profile": (
            "Stepwise interpretable model ladder ①–⑨ on DEV 5-fold CV (n = 5,407) retaining a 35-parameter specification (Context + Composition/Length + Host Presentation + Human Proteome Foreignness), alongside Mandatory Comparison 1 (exposure controls), learned 20-AA outward-minus-buried weights contrasted against 150 solved TCR–pMHC-I ternary crystals, and Mandatory Comparisons 2 & 3 (Leave-One-Allele-Out transfer across 9 HLA-I alleles)."
        ),
        "fig_3_calibration_and_solved_crystal_case_studies": (
            "Single-shot evaluation on pre-frozen held-out studies (n = 769 experimental binders, 0% PMID and 0% 8-mer overlap with DEV) and canonical deduplicated pairs (n = 631): probability calibration curves, all-cohort benchmarks (preserving I5 and M8), and four real solved-crystal case studies contrasting active foreign viral epitopes (PDB 3MRE, 5N1Y) against high-presentation self-similar tumor failures (PDB 3BO8, 9Z50)."
        ),
    }
    (FIGURES_DIR / "captions.json").write_text(json.dumps(captions, indent=2, ensure_ascii=False), encoding="utf-8")

    contract = {
        "project": "OutwardShield (REVIEW_R1 3-Figure Interpretable Effectiveness Framework)",
        "target_journal_id": "BIB",
        "double_col_width_mm": 178.0,
        "min_font_pt": 6.5,
        "figures": list(captions.keys()),
    }
    (FIGURES_DIR / "figure_contract.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    configure_rc()
    clean_figures_dir()
    build_fig1()
    build_fig2()
    build_fig3()
    write_metadata()
    print("[DONE] Generated 3 focused REVIEW_R1 pure-vector 178.0 mm figures (.pdf, .svg, .png, _grayscale.png)!")


if __name__ == "__main__":
    main()
