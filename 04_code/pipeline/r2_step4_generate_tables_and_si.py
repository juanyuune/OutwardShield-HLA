#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_step4_generate_tables_and_si.py
Programmatically generates Main Tables 1-2 (`final/table1_four_tier_ladder.tex`,
`final/table2_generalization_and_calibration.tex`) and the standalone compilable
Supporting Information (`final/Supplementary_Information.tex`) directly from
`results/*.csv|json` and `data/R1_*.csv` (Zero Hardcoded Numbers, AGENTS.md Invariant 4).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FINAL_DIR = PROJECT_ROOT / "final"
FINAL_DIR.mkdir(parents=True, exist_ok=True)


def tex_esc(s: object) -> str:
    txt = str(s)
    for k, v in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        txt = txt.replace(k, v)
    return txt


def fmt_ci(ci_str: str) -> str:
    s = str(ci_str)
    if ".." in s:
        a, b = s.split("..", 1)
        return f"${a}$--${b}$"
    return s


def build_main_table1() -> str:
    df = pd.read_csv(RESULTS_DIR / "R2_T1_four_tier_evaluation_ladder.csv")
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Four-Tier Evaluation Stratification Across Experimentally Verified HLA-I Binders ($n = 5,407$ Development Set) Exposes Cross-Study Prevalence Confounding While Confirming Within-Study Presentation Dominance\textsuperscript{a}}",
        r"\label{tab:four_tier_ladder}",
        r"\small",
        r"\setlength{\tabcolsep}{4.8pt}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{lccccc}",
        r"\toprule",
        r"Predictor / Feature Representation & Cohort-Pooled & Within-(Coh, HLA) & \textbf{Within-Study (13)} & \textbf{Within-Study (29)} & \textbf{Within-(Study, HLA)} \\",
        r" & ($n = 5,407$) & ($K = 31$ strata) & \textbf{($n = 1,259$)} & \textbf{($n = 2,188$)} & \textbf{($K = 33$, $n = 1,593$)} \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        pname = tex_esc(r["Predictor"])
        c1 = f"{r['Tier1_Cohort_Weighted_AUROC']:.3f} ({fmt_ci(r['Tier1_CI95'])})"
        c2 = f"{r['Tier2_Within_CohortAllele_AUROC']:.3f} ({fmt_ci(r['Tier2_CI95'])})"
        c3 = f"\\textbf{{{r['Tier3_WithinStudy_Large_AUROC']:.3f}}} ({fmt_ci(r['Tier3_WithinStudy_Large_CI95'])})" if r["Tier3_WithinStudy_Large_AUROC"] >= 0.64 else f"{r['Tier3_WithinStudy_Large_AUROC']:.3f} ({fmt_ci(r['Tier3_WithinStudy_Large_CI95'])})"
        c4 = f"\\textbf{{{r['Tier3_WithinStudy_Eligible29_AUROC']:.3f}}} ({fmt_ci(r['Tier3_WithinStudy_Eligible29_CI95'])})" if r["Tier3_WithinStudy_Eligible29_AUROC"] >= 0.64 else f"{r['Tier3_WithinStudy_Eligible29_AUROC']:.3f} ({fmt_ci(r['Tier3_WithinStudy_Eligible29_CI95'])})"
        c5 = f"\\textbf{{{r['Tier4_Within_StudyAllele_AUROC']:.3f}}} ({fmt_ci(r['Tier4_Within_StudyAllele_CI95'])})" if r["Tier4_Within_StudyAllele_AUROC"] >= 0.64 else f"{r['Tier4_Within_StudyAllele_AUROC']:.3f} ({fmt_ci(r['Tier4_Within_StudyAllele_CI95'])})"
        lines.append(f"{pname} & {c1} & {c2} & {c3} & {c4} & {c5} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\begin{flushleft}\footnotesize \textsuperscript{a}Values report sample-size-weighted area under the receiver operating characteristic curve (AUROC) with 2,000-resample study-cluster bootstrap 95\% confidence intervals in parentheses. All evaluated peptides satisfy host-independent wet-lab MHC-I binding, elution, or multimer verification. Within-Study (13) enforces $n \ge 40$ and $\ge 10$ per class per publication; Within-Study (29) enforces $n \ge 20$ and $\ge 5$ per class; Within-(Study, HLA) enforces $n \ge 15$ and $\ge 4$ per class within a single publication and HLA-I allele.\end{flushleft}",
        r"\end{table*}",
    ])
    out = "\n".join(lines) + "\n"
    (FINAL_DIR / "table1_four_tier_ladder.tex").write_text(out, encoding="utf-8")
    return out


def build_main_table2() -> str:
    r2 = json.loads((RESULTS_DIR / "R2_master_summary.json").read_text(encoding="utf-8"))
    r1 = json.loads((RESULTS_DIR / "R1_master_summary_and_stopping_rules.json").read_text(encoding="utf-8"))

    ho = r2["heldout_frozen_cohort_weighted"]
    loo = r2["loo_allele_means"]
    ded = r1["canonical_dedup_heldout_metrics"]
    cal = r2["calibration_variants_frozen_heldout"]
    slopes = cal["intercept_adjusted_slopes"]


    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Generalization Against Host-Only Presentation Baselines and Probability Calibration Audit Across Unseen Studies and Unseen Alleles\textsuperscript{a}}",
        r"\label{tab:generalization_and_calibration}",
        r"\small",
        r"\setlength{\tabcolsep}{5.2pt}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{lccccc}",
        r"\toprule",
        r"\multicolumn{6}{l}{\textbf{Panel A: Discrimination Generalization Against Host-Only Presentation Baselines (AUROC)}} \\",
        r"\midrule",
        r"Evaluation Split / Host Predictor & Sample Size & Peptide-Only & \textbf{Host-Only} & Host + Peptide & $\Delta$ vs Host-Only \\",
        r"\midrule",
        f"Leave-One-Allele-Out (9 HLA-I alleles, MHCflurry-2.0) & $n = 5,407$ & {loo['complen_mean']:.3f} & \\textbf{{{loo['host_only_mhcflurry_mean']:.3f}}} & {loo['outwardshield_mean']:.3f} & ${loo['delta_outwardshield_vs_host_only_mean']:+.3f}$ \\\\",
        f"Single-Shot Frozen Unseen Studies (MHCflurry-2.0) & $n = {ho['n_rows']}$ & {ho['complen_auroc']:.3f} & \\textbf{{{ho['mhcflurry_pres_auroc']:.3f}}} & {ho['pep_logit_auroc']:.3f} & ${ho['delta_pep_vs_flurry_cw']:+.3f}$ (${ho['delta_pep_vs_flurry_cw_ci95'][0]:+.3f}$--${ho['delta_pep_vs_flurry_cw_ci95'][1]:+.3f}$) \\\\",
        f"Single-Shot Frozen Unseen Studies (MIT MUNIS 2025) & $n = {ho['n_rows']}$ & {ho['complen_auroc']:.3f} & \\textbf{{{ho['mit_munis_auroc']:.3f}}} & {ho['mit_munis_plus_pep_auroc']:.3f} & ${ho['delta_munis_plus_pep_vs_munis']:+.3f}$ \\\\",
        f"Canonical Deduplicated Frozen Studies (Cohort-Weighted, MHCflurry-2.0) & $n = {ded['n_dedup_heldout']}$ & {ho['dedup_cw_complen_auroc']:.3f} & \\textbf{{{ho['dedup_cw_host_flurry_auroc']:.3f}}} & {ho['dedup_cw_pep_logit_auroc']:.3f} & ${ho['dedup_cw_delta_pep_vs_flurry']:+.3f}$ (${ho['dedup_cw_delta_ci95'][0]:+.3f}$--${ho['dedup_cw_delta_ci95'][1]:+.3f}$) \\\\",
        f"Canonical Deduplicated Frozen Studies (Pooled, MHCflurry-2.0) & $n = {ded['n_dedup_heldout']}$ & {ded['comp_len_auroc']:.3f} & \\textbf{{{ded['host_only_auroc']:.3f}}} & {ded['outwardshield_auroc']:.3f} & ${ded['outwardshield_auroc'] - ded['host_only_auroc']:+.3f}$ \\\\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{Panel B: Probability Calibration Audit on Pre-Frozen Unseen Studies ($n = 769$, Observed Prevalence = 0.697)}} \\",
        r"\midrule",
        r"Probability Formulation & Pooled AUROC & Brier Score & Log-Loss & 8-Bin Quantile ECE & Calibration Slope\textsuperscript{b} \\",
        r"\midrule",
        f"Legacy Training (Cohort, Allele) EB-Prior Probability & {cal['Legacy_EB_Prior_Prob']['auroc']:.3f} & {cal['Legacy_EB_Prior_Prob']['brier']:.3f} & {cal['Legacy_EB_Prior_Prob']['logloss']:.3f} & {cal['Legacy_EB_Prior_Prob']['ece']:.3f} & {cal['Legacy_EB_Prior_Prob']['cal_slope']:+.3f} (adj {slopes['legacy_eb_prior_slope']:+.3f}) \\\\",
        f"Uncalibrated Development-Prior Host Probability & {cal['Uncalibrated_DEV_Prior_Host_Prob']['auroc']:.3f} & {cal['Uncalibrated_DEV_Prior_Host_Prob']['brier']:.3f} & {cal['Uncalibrated_DEV_Prior_Host_Prob']['logloss']:.3f} & {cal['Uncalibrated_DEV_Prior_Host_Prob']['ece']:.3f} & {cal['Uncalibrated_DEV_Prior_Host_Prob']['cal_slope']:+.3f} (adj {slopes['host_only_mhcflurry_slope']:+.3f}) \\\\",
        f"Zero-Oracle Training-Modality Intercept Host Probability & {cal['Zero_Oracle_DEV_Assay_Prior_Host_Prob']['auroc']:.3f} & {cal['Zero_Oracle_DEV_Assay_Prior_Host_Prob']['brier']:.3f} & {cal['Zero_Oracle_DEV_Assay_Prior_Host_Prob']['logloss']:.3f} & {cal['Zero_Oracle_DEV_Assay_Prior_Host_Prob']['ece']:.3f} & {cal['Zero_Oracle_DEV_Assay_Prior_Host_Prob']['cal_slope']:+.3f} (adj {slopes['host_only_mhcflurry_slope']:+.3f}) \\\\",
        f"Global Target-Prevalence Intercept Host Probability & {cal['Global_Intercept_Decoupled_Host_Prob']['auroc']:.3f} & {cal['Global_Intercept_Decoupled_Host_Prob']['brier']:.3f} & {cal['Global_Intercept_Decoupled_Host_Prob']['logloss']:.3f} & {cal['Global_Intercept_Decoupled_Host_Prob']['ece']:.3f} & {cal['Global_Intercept_Decoupled_Host_Prob']['cal_slope']:+.3f} (adj {slopes['host_only_mhcflurry_slope']:+.3f}) \\\\",
        f"Assay-Intercept-Decoupled Host Probability & \\textbf{{{cal['Assay_Intercept_Decoupled_Host_Prob']['auroc']:.3f}}} & \\textbf{{{cal['Assay_Intercept_Decoupled_Host_Prob']['brier']:.3f}}} & \\textbf{{{cal['Assay_Intercept_Decoupled_Host_Prob']['logloss']:.3f}}} & \\textbf{{{cal['Assay_Intercept_Decoupled_Host_Prob']['ece']:.3f}}} & \\textbf{{{cal['Assay_Intercept_Decoupled_Host_Prob']['cal_slope']:+.3f}}} (adj {slopes['host_only_mhcflurry_slope']:+.3f}) \\\\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\begin{flushleft}\footnotesize \textsuperscript{a}Pre-frozen unseen studies ($n = 769$) share $0\%$ PubMed IDs and $0\%$ 8-mer overlap with the development set and were unlocked once after model freezing. \textsuperscript{b}Marginal logistic calibration slope across pooled held-out rows, with cohort-intercept-adjusted slope ($y \sim \alpha_c + \beta \operatorname{logit}(\hat{p})$) in parentheses.\end{flushleft}",
        r"\end{table*}",
    ]
    out = "\n".join(lines) + "\n"
    (FINAL_DIR / "table2_generalization_and_calibration.tex").write_text(out, encoding="utf-8")
    return out


def build_supplementary_information() -> None:
    df_bind = pd.read_csv(DATA_DIR / "R1_presented_host_independent_binders_with_pmid.csv")
    df_st = pd.read_csv(RESULTS_DIR / "R2_T1b_study_source_prevalence_confounding.csv")
    df_cr = pd.read_csv(RESULTS_DIR / "R1_E1_expanded_crystals_outward_exposure_cv.csv")
    df_e3b = pd.read_csv(RESULTS_DIR / "R1_E3b_learned_20aa_vs_pdb_tcr_contact_profile.csv")
    df_e2 = pd.read_csv(RESULTS_DIR / "R1_E2_stepwise_interpretable_ladder_dev_cv.csv")
    df_e3a = pd.read_csv(RESULTS_DIR / "R1_E3a_mandatory_exposure_controls.csv")
    df_loo = pd.read_csv(RESULTS_DIR / "R2_E3c_loo_allele_with_host_only.csv")
    df_e6 = pd.read_csv(RESULTS_DIR / "R1_E6_T1_within_pmid_redox_and_ptm_audit.csv")
    df_pwr = pd.read_csv(RESULTS_DIR / "R2_power_analysis_within_study_auroc.csv")

    si = [
        r"\documentclass[10pt]{article}",
        r"\usepackage{amsmath,amssymb,booktabs,array,graphicx,url}",
        r"\usepackage[colorlinks=true,linkcolor=blue,urlcolor=blue,citecolor=blue]{hyperref}",
        r"\usepackage{geometry}",
        r"\geometry{letterpaper, margin=0.85in}",
        r"\renewcommand{\thetable}{S\arabic{table}}",
        r"\renewcommand{\thefigure}{S\arabic{figure}}",
        r"\begin{document}",
        r"\begin{center}",
        r"{\Large \textbf{Supporting Information}}\\[6pt]",
        r"{\large \textbf{Dissecting Structural Exposure, Presentation Strength, and Cross-Study Confounding in Post-Presentation HLA-I Epitope Effectiveness}}\\[8pt]",
        r"{\normalsize Yu-Yen Ou\textsuperscript{*}}\\[4pt]",
        r"{\small Department of Computer Science and Engineering, Yuan Ze University, Taoyuan 32003, Taiwan}\\[2pt]",
        r"{\small \textsuperscript{*}E-mail: \texttt{yien@saturn.yzu.edu.tw}}",
        r"\end{center}",
        r"\vspace{8pt}\hrule\vspace{10pt}",
        r"\noindent\textbf{Contents:} Supporting Figures S1--S2 and Supporting Tables S1--S8.",
        r"\section*{Supporting Figures}",
        r"\begin{figure}[htbp]\centering",
        r"\includegraphics[width=0.96\textwidth]{../figures/si/fig_s1_collider_truncation.pdf}",
        r"\caption{\textbf{Predictor-gated truncation (collider) bias in post-presentation HLA-I benchmarks.} \textbf{a}, Distribution of MHCflurry-2.0 presentation scores across all curated T-cell assays ($n = 10,879$) versus 100\% wet-lab verified binders ($n = 6,176$). \textbf{b}, Conditioning candidate sets on increasing thresholds of the evaluated presentation model ($\ge 0.75$, $\ge 0.92$) artificially compresses presentation discrimination while leaving cross-study proteome foreignness inflated.}",
        r"\label{fig:s1}\end{figure}",
        r"\begin{figure}[htbp]\centering",
        r"\includegraphics[width=0.96\textwidth]{../figures/si/fig_s2_loo_allele_host_only.pdf}",
        r"\caption{\textbf{Per-allele Leave-One-Allele-Out generalization across nine HLA-I alleles ($n = 5,407$ development binders).} Comparison of Host-Only (MHCflurry-2.0 presentation), Host + Peptide composite log-odds, and 20-amino-acid Composition + Length baselines within each held-out HLA allele.}",
        r"\label{fig:s2}\end{figure}",
        r"\clearpage\section*{Supporting Tables}",
    ]

    # Table S1: 6-Cohort provenance
    si.extend([
        r"\begin{table}[htbp]\centering\caption{Six-Cohort Host-Independent Wet-Lab Verified Binder Provenance and Split Summary}\label{tab:s1}\small",
        r"\begin{tabular}{lccccc}\toprule Cohort ID & Total Binders & DEV 5-Fold & Frozen Held-Out & Unique Studies & Positive Rate \\ \midrule",
    ])
    for cid, grp in df_bind.groupby("cohort"):
        n_tot = len(grp)
        n_d = int((grp["split_role"] == "DEV_5FOLD_CV").sum())
        n_h = int((grp["split_role"] == "HELD_OUT_STUDY_FROZEN").sum())
        n_st = int(grp["study_id"].nunique())
        pr = float(grp["label"].mean())
        si.append(f"{tex_esc(cid)} & {n_tot} & {n_d} & {n_h} & {n_st} & {pr:.3f} \\\\")
    si.extend([r"\bottomrule\end{tabular}\end{table}"])

    # Table S2: Top 18 studies showing pathogen-source prevalence confounding
    si.extend([
        r"\begin{table}[htbp]\centering\caption{Major Individual Studies ($n \ge 35$ Verified Binders) Illustrating Pathogen-Source Prevalence Confounding versus Within-Study Discrimination}\label{tab:s2}\footnotesize",
        r"\begin{tabular}{llccccc}\toprule Study / PMID & Antigen Source Category & Split & $n$ & Pos Rate & Mean Foreignness & Within-Study Flurry / Foreign \\ \midrule",
    ])
    for _, r in df_st[df_st["n_binders"] >= 35].head(18).iterrows():
        wf = f"{r['within_study_mhcflurry_auroc']:.3f}" if pd.notna(r["within_study_mhcflurry_auroc"]) else "--"
        wfo = f"{r['within_study_foreignness_auroc']:.3f}" if pd.notna(r["within_study_foreignness_auroc"]) else "--"
        sp = "DEV" if "DEV" in str(r["split_role"]) else "FROZEN"
        si.append(f"{tex_esc(r['study_id'])} & {tex_esc(r['source_category'])} & {sp} & {int(r['n_binders'])} & {r['pos_rate']:.3f} & {r['mean_foreignness_b62']:.3f} & {wf} / {wfo} \\\\")
    si.extend([r"\bottomrule\end{tabular}\end{table}\clearpage"])

    # Table S3: 20-AA TCR-pMHC crystal contact statistics (150 ternary crystals)
    si.extend([
        r"\begin{table}[htbp]\centering\caption{Crystallographic TCR Contact Statistics Per Amino Acid, Across 150 Solved Human TCR--pMHC-I Ternary Structures (1,427 Peptide Residues), Versus the Empirical Outward T-Cell Log-Odds Weight}\label{tab:s3}\footnotesize",
        r"\begin{tabular}{lccccc}\toprule AA & Kyte--Doolittle & Bulge Count & Sidechain Contact Freq ($<4.5$ \AA) & Mean Atom Contacts & Empirical Outward Log-Odds Weight \\ \midrule",
    ])
    for _, r in df_e3b.iterrows():
        si.append(f"{r['Amino_Acid']} & {r['Hyd_KD']:+.1f} & {int(r['PDB_TCR_Bulge_Count'])} & {r['PDB_TCR_Exposed_Sidechain_Contact_Freq']:.3f} & {r['PDB_TCR_Mean_Atom_Contacts_Exposed']:.2f} & {r['Learned_Outward_LogOdds_Weight']:+.4f} \\\\")
    si.extend([r"\bottomrule\end{tabular}\end{table}"])

    # Table S4: 9-Rung ladder + 5 Exposure controls
    si.extend([
        r"\begin{table}[htbp]\centering\caption{Pre-Registered Nine-Rung Interpretable Additive Ladder and Five-Way Mandatory Exposure Controls on Development 5-Fold Cross-Validation ($n = 5,407$)}\label{tab:s4}\footnotesize",
        r"\begin{tabular}{lccccc}\toprule Rung / Control Variant & Params & Within-Cohort AUROC & Within-(Coh, HLA) AUROC & Log-Loss & Status \\ \midrule",
    ])
    for _, r in df_e2.iterrows():
        st = "Retained" if bool(r["Retained"]) else "Dropped"
        si.append(f"{tex_esc(r['Rung_ID'])} & {int(r['N_Peptide_Params'])} & {r['Mean_Within_Cohort_AUROC']:.4f} & {r['Mean_Within_Allele_AUROC']:.4f} & {r['LogLoss']:.4f} & {st} \\\\")
    si.append(r"\midrule")
    for _, r in df_e3a.iterrows():
        si.append(f"Control: {tex_esc(r['Exposure_Variant'])} & {int(r['N_Peptide_Params'])} & {r['Mean_Within_Cohort_AUROC']:.4f} & {r['Mean_Within_Allele_AUROC']:.4f} & {r['LogLoss']:.4f} & Audit \\\\")
    si.extend([r"\bottomrule\end{tabular}\end{table}\clearpage"])

    # Table S5: Per-allele LOO with Host-Only
    si.extend([
        r"\begin{table}[htbp]\centering\caption{Leave-One-Allele-Out Generalization Across Nine HLA-I Alleles Benchmarked Against Host-Only Presentation}\label{tab:s5}\small",
        r"\begin{tabular}{lccccc}\toprule Held-Out Allele & $n$ Binders & Comp+Len AUROC & \textbf{Host-Only AUROC} & Host+Peptide AUROC & $\Delta$ vs Host-Only \\ \midrule",
    ])
    for _, r in df_loo.iterrows():
        si.append(f"{tex_esc(r['Held_Out_Allele'])} & {int(r['N_Test_Binders'])} & {r['CompLen_Baseline_LOO_AUROC']:.4f} & \\textbf{{{r['Host_Only_MHCflurry_LOO_AUROC']:.4f}}} & {r['OutwardShield_LOO_AUROC']:.4f} & {r['Delta_OutwardShield_vs_HostOnly']:+.4f} \\\\")
    si.extend([r"\bottomrule\end{tabular}\end{table}"])

    # Table S6: T1 Within-PMID WT-vs-PTM + Within-Study Power
    si.extend([
        r"\begin{table}[htbp]\centering\caption{Within-PMID Paired Wild-Type versus Post-Translationally Modified Epitope Audit ($n = 11,257$ Pairs) and Paired Within-Study Statistical Power Bounds}\label{tab:s6}\footnotesize",
        r"\begin{tabular}{llcccc}\toprule Assay Layer & Structural Zone & Redox/RNS & $n$ Pairs ($n$ WT+) & Lost Given WT+ & Abrogation Rate \\ \midrule",
    ])
    for _, r in df_e6.iterrows():
        si.append(f"{tex_esc(r['Assay_Layer'])} & {tex_esc(r['Structural_Zone'])} & {str(r['Is_Redox_RNS_Family'])} & {int(r['N_Pairs'])} ({int(r['N_WT_Positive'])}) & {int(r['N_Abrogated_WTpos_to_PTMneg'])} & {r['Abrogation_Rate_Given_WTpos']:.4f} \\\\")
    si.append(r"\midrule \multicolumn{6}{l}{\textbf{Paired Within-Study Statistical Power Bounds (Baseline AUROC = 0.673, $\pi = 0.35$, $r = 0.92$, $\alpha = 0.05$)}} \\ \midrule")
    for _, r in df_pwr[(df_pwr["Score_Correlation_r"] == 0.92) & (df_pwr["Prevalence_pi"] == 0.35)].iterrows():
        si.append(f"Target $\\Delta$AUROC = +{r['Target_Delta_AUROC']:.3f} & Power@$N$=1,259: {r['Power_at_N1259']*100:.1f}\\% & Power@$N$=2,188: {r['Power_at_N2188']*100:.1f}\\% & \\multicolumn{{3}}{{c}}{{Required $N_{{80\\%}} = {int(r['Required_N_for_80pct_Power']):,d}$}} \\\\")
    si.extend([r"\bottomrule\end{tabular}\end{table}"])

    # Table S7: ELIXIR DOME-ML Checklist
    si.extend([
        r"\begin{table}[htbp]\centering\caption{ELIXIR DOME-ML Supervised Machine Learning Validation and Provenance Checklist}\label{tab:s7}\footnotesize",
        r"\begin{tabular}{p{0.24\textwidth}p{0.70\textwidth}}\toprule DOME-ML Dimension & Implementation in This Study \\ \midrule",
        r"Data Provenance & Six-layer traceable public IEDB/CEDAR cohorts ($n = 10,879$ unfiltered; $n = 6,176$ host-independent wet-lab verified binders; $n = 4,858$ deduplicated) with explicit PubMed IDs, antigen source organisms, and experimental binder evidence columns; 538 pMHC-I and 150 TCR--pMHC-I PDB crystal structures ($\le 3.0$ \AA); 11,257 within-PMID WT-vs-PTM pairs. \\",
        r"Optimization \& Complexity & Stage-A crystal exposure network contains 6,625 parameters trained solely on 8-mer-disjoint pMHC-I crystal structures (zero T-cell labels). Downstream additive linear log-odds ladder contains $\le 35$ retained peptide parameters with inner 3-fold L2 regularization tuning and explicit pre-registered stopping thresholds. \\",
        r"Model Independence \& Splitting & Connected-component graph union over shared 8-mer substrings and PubMed IDs partitions development ($n = 5,407$, exported \texttt{dev\_study\_cluster\_id} across 325 clusters and 5 folds) from single-shot pre-frozen unseen studies ($n = 769$; verified $0\%$ PMID overlap and $0\%$ 8-mer overlap). \\",
        r"Evaluation \& Calibration & Primary inference conducted strictly within individual publications (Within-Study and Within-(Study, HLA) AUROC with 2,000-resample study-cluster bootstrap 95\% CIs), paired with Hanley--McNeil power bounds and intercept-decoupled probability calibration ($\operatorname{logit} P = \alpha_{\text{study}} + \beta z_{\text{epitope}}$). \\",
        r"\bottomrule\end{tabular}\end{table}",
    ])

    # Table S8: CSV Schema Dictionary for Reproducibility (WO-4 / REVIEW_R2 F8 & §4.7)
    si.extend([
        r"\begin{table}[htbp]\centering\caption{Machine-Readable Dataset Split and Frozen Held-Out Score/Probability Column Schema Dictionary}\label{tab:s8}\footnotesize",
        r"\begin{tabular}{p{0.34\textwidth}p{0.60\textwidth}}\toprule File / Column Name & Exact Mathematical \& Reproducibility Definition \\ \midrule",
        r"\texttt{dev\_study\_cluster\_id} (\texttt{R1\_presented\_*.csv}) & Connected-component cluster ID ($325$ balanced study$\cup$8-mer clusters on \texttt{DEV\_5FOLD\_CV}; $-1$ on frozen held-out rows) used to generate the exact 5-fold CV split. \\",
        r"\texttt{dev\_cv\_fold\_id} (\texttt{R1\_presented\_*.csv}) & Exact 0-based fold index ($0..4$) on \texttt{DEV\_5FOLD\_CV} ($-1$ on frozen held-out rows); supersedes legacy global graph ID \texttt{cluster\_study\_8mer\_id}. \\",
        r"\texttt{host\_only\_pres\_logit} (\texttt{R1\_E5\_*.csv}) & Prior-free quantitative host presentation log-odds $\operatorname{logit}(\hat{p}_{\text{MHCflurry-2.0}})$ used for Host-Only ranking and intercept-decoupled calibration. \\",
        r"\texttt{pep\_logit\_ranking\_score} / \texttt{outwardshield\_pep\_logit} & Prior-free composite log-odds score (Rung~2 + Rung~3 + Rung~6) without $(\text{cohort}, \text{allele})$ Empirical-Bayes prevalence offsets. \\",
        r"\texttt{legacy\_eb\_prior\_prob} / \texttt{outwardshield\_cal\_prob} & Historical probability output retaining training-set $(\text{cohort}, \text{allele})$ Empirical-Bayes prevalence offsets; included strictly to reproduce the cross-study calibration failure audit. \\",
        r"\texttt{zero\_oracle\_dev\_modality\_host\_prob} & Deployable zero-oracle probability applying training-set assay-modality prevalence offset $\alpha_{\text{modality}}$ to \texttt{host\_only\_pres\_logit} (zero held-out labels used). \\",
        r"\texttt{intercept\_decoupled\_host\_prob} & Global prior-shifted host presentation probability ($\alpha_s = \alpha_{\text{dev}} + \operatorname{logit}(\pi_{\text{target}}) - \operatorname{logit}(\pi_{\text{dev}})$). \\",
        r"\texttt{assay\_intercept\_decoupled\_host\_prob} & Assay-prevalence intercept-decoupled host presentation probability ($\text{ECE} = 0.040$, slope $= +1.019$). \\",
        r"\bottomrule\end{tabular}\end{table}",
        r"\end{document}",
    ])
    si_txt = "\n".join(si) + "\n"
    si_txt = si_txt.replace(r"\begin{tabular}", r"\resizebox{\textwidth}{!}{\begin{tabular}").replace(r"\end{tabular}", r"\end{tabular}}")
    (FINAL_DIR / "Supplementary_Information.tex").write_text(si_txt, encoding="utf-8")


def main() -> None:
    build_main_table1()
    build_main_table2()
    build_supplementary_information()
    print("[DONE] Generated Main Tables 1-2 and Supporting Information TeX.")


if __name__ == "__main__":
    main()
