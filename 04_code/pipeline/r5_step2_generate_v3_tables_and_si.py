#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r5_step2_generate_v3_tables_and_si.py
Programmatically generates REVIEW_R5 compliant Main Tables 1-2 and Supporting Information
(`Tables S1-S9`, `Figures S1-S2`) directly from `results/R5_*`, `results/R4_*`, and `results/R2_*`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
RESULTS_DIR = PROJECT_ROOT / "results"
FINAL_DIR = PROJECT_ROOT / "final"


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


def build_v3_table1() -> None:
    sr = pd.read_csv(RESULTS_DIR / "R4_T1_same_row_four_tier_ladder.csv")
    inc = pd.read_csv(RESULTS_DIR / "R5_T1b_paired_neoantigen_incremental_over_presentation.csv")
    nb = inc[inc["Population"] == "Binder_Conditioned_le500nM"].reset_index(drop=True)
    na = inc[inc["Population"] == "All_Paired_Missense"].reset_index(drop=True)
    sa_all = na[na["Column_Name"] == "stageA_exposure_x_b62_step"].iloc[0]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Strictly Same-Row Multi-Tier Evaluation Across Experimentally Verified HLA-I Binders and Incremental Structural Addition Over Mutant Presentation on 1:1 Parent-UniProt-Paired Human Clinical Missense Neoantigens\textsuperscript{a}}",
        r"\label{tab:four_tier_ladder}",
        r"\small",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textbf{Panel A: Strictly Same-Row Stratification on Development Verified Binders (13 Large Studies, $n = 1,259$; 29 Studies, $n = 2,188$)}} \\",
        r"\midrule",
        r"Predictor / Representation & Full DEV Ref & Same-Row (13) & \textbf{Within-Study (13)} & Same-Row (29) & \textbf{Within-Study (29)} & \textbf{Within-(Study, HLA)} \\",
        r" & Coh-Wt ($n=5,407$) & Pooled ($n=1,259$) & \textbf{($K=13$, $n=1,259$)} & Pooled ($n=2,188$) & \textbf{($K=29$, $n=2,188$)} & \textbf{($K=33$, $n=1,593$)} \\",
        r"\midrule",
    ]
    for _, r in sr.iterrows():
        pn = tex_esc(r["Predictor"])
        f0 = f"{r['FullDEV_CohortWeighted_n5407']:.3f}"
        p13 = f"{r['SameRow13_Pooled_n1259']:.3f} ({fmt_ci(r['SameRow13_Pooled_CI95'])})"
        w13_v = r["SameRow13_WithinStudy_n1259"]
        w13 = (f"\\textbf{{{w13_v:.3f}}}" if w13_v >= 0.64 else f"{w13_v:.3f}") + f" ({fmt_ci(r['SameRow13_WithinStudy_CI95'])})"
        p29 = f"{r['SameRow29_Pooled_n2188']:.3f} ({fmt_ci(r['SameRow29_Pooled_CI95'])})"
        w29_v = r["SameRow29_WithinStudy_n2188"]
        w29 = (f"\\textbf{{{w29_v:.3f}}}" if w29_v >= 0.64 else f"{w29_v:.3f}") + f" ({fmt_ci(r['SameRow29_WithinStudy_CI95'])})"
        wsa_v = r["WithinStudyAllele_K33_n1593"]
        wsa = (f"\\textbf{{{wsa_v:.3f}}}" if wsa_v >= 0.64 else f"{wsa_v:.3f}") + f" ({fmt_ci(r['WithinStudyAllele_CI95'])})"
        lines.append(f"{pn} & {f0} & {p13} & {w13} & {p29} & {w29} & {wsa} \\\\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{7}{l}{\textbf{Panel B: Incremental Addition Over Mutant Presentation (WS = 0.682, Pooled = 0.606) on Binder-Conditioned Paired Neoantigens ($n=5,576$, $221$ PMIDs; $K=16$, $n=3,604$)}} \\",
        r"\midrule",
        r"Term Added to Mutant Presentation (5-Fold Study OOF) & Standalone WS & \textbf{Composite WS} & \textbf{Paired $\Delta$AUROC (95\% CI)} & \textbf{$P(\Delta\le 0)$ (Pos)} & Std Coef ($w_{\text{pres}}, w_{\text{feat}}$) & Pooled (Fold-Int $\to$ Decoupled) \\",
        r"\midrule",
    ])
    for _, rb in nb.iterrows():
        fn = (
            tex_esc(rb["Feature_Added_To_Mutant_Presentation"])
            .replace(r"P4..P\_{Omega-1}", r"$\text{P}4$--$\text{P}_{\Omega-1}$")
            .replace(" x ", r" $\times$ ")
            .replace("WT->Mut", r"WT$\to$Mut")
        )
        solo_s = f"{rb['Standalone_WithinStudy_AUROC']:.3f} ({fmt_ci(rb['Standalone_CI95'])})"
        comp_v = rb["PlusFeature_WithinStudy_AUROC"]
        d_v = rb["Delta_WithinStudy_AUROC"]
        p_v = rb["P_Delta_le_0"]
        is_sig = p_v < 0.01 and d_v > 0
        comp_s = f"\\textbf{{{comp_v:.3f}}}" if is_sig else f"{comp_v:.3f}"
        d_str = f"\\textbf{{{d_v:+.4f}}} ({fmt_ci(rb['Delta_CI95'])})" if is_sig else f"{d_v:+.4f} ({fmt_ci(rb['Delta_CI95'])})"
        p_str = (f"\\textbf{{<0.0001}} ({rb['Positive_Studies']})" if p_v == 0.0 else f"{p_v:.3f} ({rb['Positive_Studies']})")
        coef_s = f"${rb['Std_Coef_Presentation']:+.3f},\\ {rb['Std_Coef_Added_Feature']:+.3f}$"
        pool_s = f"{rb['Pooled_AUROC_With_Fold_Intercept']:.3f} $\\to$ {rb['Pooled_AUROC_Intercept_Decoupled']:.3f}"
        lines.append(f"+ {fn} & {solo_s} & {comp_s} & {d_str} & {p_str} & {coef_s} & {pool_s} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        f"\\begin{{flushleft}}\\footnotesize \\textsuperscript{{a}}Panel~A compares pooled versus within-study AUROC on the exact same rows within both the 13-study ($n = 1,259$) and 29-study ($n = 2,188$) development subsets alongside full development reference ($n = 5,407$). Panel~B evaluates 5-fold \\texttt{{study\\_id}}-grouped out-of-fold logistic additions onto mutant MHCflurry-2.0 presentation log-odds ($\\text{{WS}} = 0.6822$; mutant $-\\text{{IC}}_{{50}}$ alone $= 0.6865$) across binder-conditioned ($\\text{{IC}}_{{50}} \\le 500\\text{{ nM}}$ or multimer) $d_H = 1$ human missense neoantigens paired 1:1 with exact parent UniProt wild-type self-peptides ($10,000$-resample paired study-cluster bootstrap; leave-one-study-out range for \\texttt{{stageA\\_exposure\\_x\\_b62\\_step}}: $+0.0046$ to $+0.0092$; across all $n = 6,742$ pairs [$234$ PMIDs, $K = 19$, $n = 4,495$] including unpresented non-binders, mutant presentation achieves $\\text{{WS}} = 0.7108$ and adding \\texttt{{stageA\\_exposure\\_x\\_b62\\_step}} yields ${sa_all['PlusFeature_WithinStudy_AUROC']:.4f}$, $\\Delta = {sa_all['Delta_WithinStudy_AUROC']:+.4f}$).\\end{{flushleft}}",
        r"\end{table*}",
    ])
    (FINAL_DIR / "table1_four_tier_ladder.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_v3_table2() -> None:
    r2 = json.loads((RESULTS_DIR / "R2_master_summary.json").read_text(encoding="utf-8"))
    ho_ws = pd.read_csv(RESULTS_DIR / "R4_T2a_frozen_heldout_within_study.csv")
    cal_bss = pd.read_csv(RESULTS_DIR / "R4_T2b_calibration_brier_skill_and_oracle_audit.csv")

    ho = r2["heldout_frozen_cohort_weighted"]
    loo = r2["loo_allele_means"]
    ws_fl = ho_ws[ho_ws["Predictor"] == "MHCflurry-2.0 Presentation"].iloc[0]
    ws_mu = ho_ws[ho_ws["Predictor"] == "Official MIT MUNIS (2025)"].iloc[0]
    ws_fo = ho_ws[ho_ws["Predictor"] == "Swiss-Prot Foreignness (BLOSUM62)"].iloc[0]
    ws_cl = ho_ws[ho_ws["Predictor"] == "20-AA Composition + Length (CV)"].iloc[0]
    ws_cp = ho_ws[ho_ws["Predictor"] == "Host + Peptide Composite (pep_logit)"].iloc[0]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Out-of-Sample Generalization (Including Within-Study Frozen Evaluation) and Brier-Skill Probability Calibration Audit Against Peptide-Blind Constant-Prevalence Baselines\textsuperscript{a}}",
        r"\label{tab:generalization_and_calibration}",
        r"\small",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{lccccc}",
        r"\toprule",
        r"\multicolumn{6}{l}{\textbf{Panel A: Discrimination Generalization Across Pre-Frozen Unseen Studies and Unseen Alleles}} \\",
        r"\midrule",
        r"Out-of-Sample Split / Evaluation Stratum & Sample Size & Peptide / Foreign & \textbf{Host-Only} & Host + Peptide & $\Delta$ or Host CI \\",
        r"\midrule",
        f"Frozen Unseen Studies: \\textbf{{Within-Study}} ($k=6$, $n\\ge 15$, MHCflurry-2.0) & $n = 162$ & {ws_fo['FrozenHO_WithinStudy_k6_n162']:.3f} (Foreign) & \\textbf{{{ws_fl['FrozenHO_WithinStudy_k6_n162']:.3f}}} & {ws_cp['FrozenHO_WithinStudy_k6_n162']:.3f} & Host CI {fmt_ci(ws_fl['FrozenHO_WithinStudy_k6_CI95'])} \\\\",
        f"Frozen Unseen Studies: \\textbf{{Within-Study}} ($k=10$, $n\\ge 10$, MHCflurry-2.0) & $n = 212$ & {ws_fo['FrozenHO_WithinStudy_k10_n212']:.3f} (Foreign) & \\textbf{{{ws_fl['FrozenHO_WithinStudy_k10_n212']:.3f}}} & {ws_cp['FrozenHO_WithinStudy_k10_n212']:.3f} & Host CI {fmt_ci(ws_fl['FrozenHO_WithinStudy_k10_CI95'])} \\\\",
        f"Frozen Unseen Studies: \\textbf{{Within-Study}} ($k=10$, $n\\ge 10$, MIT MUNIS) & $n = 212$ & {ws_cl['FrozenHO_WithinStudy_k10_n212']:.3f} (Comp+Len) & \\textbf{{{ws_mu['FrozenHO_WithinStudy_k10_n212']:.3f}}} & -- & Host CI {fmt_ci(ws_mu['FrozenHO_WithinStudy_k10_CI95'])} \\\\",
        f"Frozen Unseen Studies: Cohort-Weighted (MHCflurry-2.0) & $n = {ho['n_rows']}$ & {ho['complen_auroc']:.3f} & \\textbf{{{ho['mhcflurry_pres_auroc']:.3f}}} & {ho['pep_logit_auroc']:.3f} & $\\Delta={ho['delta_pep_vs_flurry_cw']:+.3f}$ (${ho['delta_pep_vs_flurry_cw_ci95'][0]:+.3f}$--${ho['delta_pep_vs_flurry_cw_ci95'][1]:+.3f}$) \\\\",
        f"Frozen Unseen Studies: Cohort-Weighted (MIT MUNIS 2025) & $n = {ho['n_rows']}$ & {ho['complen_auroc']:.3f} & \\textbf{{{ho['mit_munis_auroc']:.3f}}} & {ho['mit_munis_plus_pep_auroc']:.3f} & $\\Delta={ho['delta_munis_plus_pep_vs_munis']:+.3f}$ \\\\",
        f"Canonical Deduplicated Frozen Studies (Cohort-Weighted, Flurry) & $n = {ho['n_dedup']}$ & {ho['dedup_cw_complen_auroc']:.3f} & \\textbf{{{ho['dedup_cw_host_flurry_auroc']:.3f}}} & {ho['dedup_cw_pep_logit_auroc']:.3f} & $\\Delta={ho['dedup_cw_delta_pep_vs_flurry']:+.3f}$ (${ho['dedup_cw_delta_ci95'][0]:+.3f}$--${ho['dedup_cw_delta_ci95'][1]:+.3f}$) \\\\",
        f"Leave-One-Allele-Out (9 HLA-I alleles, DEV, MHCflurry-2.0) & $n = 5,407$ & {loo['complen_mean']:.3f} & \\textbf{{{loo['host_only_mhcflurry_mean']:.3f}}} & {loo['outwardshield_mean']:.3f} & $\\Delta={loo['delta_outwardshield_vs_host_only_mean']:+.3f}$ (7/9 alleles $< 0$) \\\\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{Panel B: Frozen Unseen-Study Calibration Benchmarked Against Peptide-Blind Constant-Prevalence Baselines ($n = 769$)}} \\",
        r"\midrule",
        r"Probability Formulation (Pooled AUROC) & Prior / Oracle Status & Brier (Ref Const) & \textbf{Brier Skill (\%)} & 8-Bin ECE & Slope (Cohort-Adj) \\",
        r"\midrule",
    ]
    keep_forms = [
        "Legacy (Cohort, Allele) EB-Prior Composite",
        "Uncalibrated Development-Prior Host",
        "Constant: Training Modality Prevalence",
        "Zero-Oracle Modality-Intercept + Host",
        "Constant: Held-Out Global Prevalence",
        "Global-Intercept + Host",
        "Constant: Held-Out Assay Prevalence",
        "Assay-Intercept + Host",
    ]
    for fm in keep_forms:
        r = cal_bss[cal_bss["Formulation"] == fm].iloc[0]
        lines.append(
            f"{tex_esc(r['Formulation'])} ({r['Pooled_AUROC']:.3f}) & {tex_esc(r['Oracle_Status'])} & "
            f"{r['Brier_Score']:.4f} ({r['Reference_Constant_Brier']:.4f}) & "
            f"\\textbf{{{r['Brier_Skill_Score_pct']:+.2f}\\%}} & "
            f"{r['ECE_8bin']:.3f} & {r['Marginal_Slope']:+.3f} ({r['Cohort_Adjusted_Slope']:+.3f}) \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\begin{flushleft}\footnotesize \textsuperscript{a}Pre-frozen unseen studies ($n = 769$) share $0\%$ PubMed IDs and $0\%$ 8-mer overlap with \texttt{DEV\_5FOLD\_CV}. Panel~B reports pooled AUROC in parentheses alongside Brier Skill Score $\text{BSS} = 1 - \text{Brier}/\text{Brier}_{\text{const}}$ relative to the matched peptide-blind constant-prevalence baseline; notably, the peptide-blind \emph{Constant: Held-Out Assay Prevalence} baseline achieves pooled $\text{AUROC} = 0.672$ without inspecting sequence, directly demonstrating the prevalence shortcut.\end{flushleft}",
        r"\end{table*}",
    ])
    # Avoid \emph inside \footnotesize (lmroman8-italic is not in offline tectonic cache)
    out_t2 = "\n".join(lines).replace(r"\emph{Constant: Held-Out Assay Prevalence}", "Constant: Held-Out Assay Prevalence") + "\n"
    (FINAL_DIR / "table2_generalization_and_calibration.tex").write_text(out_t2, encoding="utf-8")


def build_v3_supplementary_information() -> None:
    sys.path.insert(0, str(PROJECT_ROOT / "code_and_weights"))
    import r2_step4_generate_tables_and_si as r2s4

    r2s4.build_supplementary_information()
    si_p = FINAL_DIR / "Supplementary_Information.tex"
    si_txt = si_p.read_text(encoding="utf-8")
    si_txt = si_txt.replace("Supporting Tables S1--S8.", "Supporting Tables S1--S9.")
    si_txt = si_txt.replace(
        "Predictor-gated truncation (collider) bias in post-presentation HLA-I benchmarks.",
        "Controlled predictor-gate score-variance compression versus investigator-gated binder selection.",
    )
    si_txt = si_txt.replace(
        "artificially compresses presentation discrimination",
        "compresses presentation score dispersion and pooled discrimination",
    )
    si_txt = si_txt.replace(
        "11,257 within-PMID WT-vs-PTM pairs.",
        "6,742 1:1 parent-UniProt-paired human clinical missense neoantigens (5,576 binder pairs across 221 PMIDs); 11,257 within-PMID WT-vs-PTM pairs.",
    )
    si_txt = si_txt.replace(
        r"Global prior-shifted host presentation probability ($\alpha_s = \alpha_{\text{dev}} + \operatorname{logit}(\pi_{\text{target}}) - \operatorname{logit}(\pi_{\text{dev}})$).",
        r"Global prior-shifted host presentation probability ($\alpha_s = \alpha_{\text{dev}} + \operatorname{logit}(\pi_{\text{target}}) - \operatorname{logit}(\pi_{\text{dev}})$; oracle held-out global prevalence upper bound).",
    )
    si_txt = si_txt.replace(
        r"Assay-prevalence intercept-decoupled host presentation probability ($\text{ECE} = 0.040$, slope $= +1.019$).",
        r"Assay-prevalence intercept-decoupled host presentation probability ($\text{ECE} = 0.040$, slope $= +1.019$; oracle held-out assay prevalence upper bound, $\text{BSS} = +0.14\%$).",
    )
    # Add explicit schema rows for `stageA_exposure_x_b62_step` and `R5_row_level_oof_exposure_controls_dev_and_heldout.csv` into Table S8!
    schema_extra = (
        r"\texttt{stageA\_exposure\_x\_b62\_step} (\texttt{R4\_paired\_*.csv}) & Product of frozen 5-fold Stage-A outward exposure at the mutated residue (\texttt{mut\_site\_stageA\_exposure}) and $\text{WT}\to\text{Mut}$ BLOSUM62 substitution dissimilarity (\texttt{b62\_step\_dissimilarity}); distinct from parent wild-type proteome foreignness (\texttt{paired\_wt\_foreignness\_b62}). \\"
        "\n"
        r"\texttt{canonical\_bulge\_x\_b62\_step} (\texttt{R4\_paired\_*.csv}) & Product of binary central-bulge indicator ($\text{P}4$--$\text{P}_{\Omega-1}$, \texttt{is\_bulge\_mut}) and \texttt{b62\_step\_dissimilarity}. \\"
        "\n"
        r"\texttt{r3\_no\_exposure\_pep\_logit}, \texttt{r4\_*\_pep\_logit} (\texttt{R5\_row\_level\_*.csv}) & Row-level 5-fold OOF (\texttt{DEV\_5FOLD\_CV}, $n=5,407$) and frozen held-out ($n=769$) prior-free log-odds scores for Rung~3, all four Rung~4 exposure controls, and Host + Exposure pairs. \\"
    )
    si_txt = si_txt.replace(
        r"\texttt{assay\_intercept\_decoupled\_host\_prob}",
        schema_extra + "\n" + r"\texttt{assay\_intercept\_decoupled\_host\_prob}",
    )

    r5 = json.loads((RESULTS_DIR / "R5_v3_master_summary.json").read_text(encoding="utf-8"))
    inv = r5["r4_investigator_selection_and_controlled_gate"]["investigator_selection"]
    cgt = r5["r4_investigator_selection_and_controlled_gate"]["controlled_predictor_gate_test"]
    ptm_f = r5["r4_ptm_cmh_and_fragility"]
    df_t4 = pd.read_csv(RESULTS_DIR / "R4_T4_ptm_cmh_and_cluster_fragility.csv")
    df_wp = pd.read_csv(RESULTS_DIR / "R5_T3_whole_peptide_paired_within_study_exposure_controls.csv")

    t9_lines = [
        r"\clearpage",
        r"\begin{table}[htbp]\centering\caption{Whole-Peptide Paired Within-Study Exposure Controls, Investigator-Gated Selection Audit, Controlled Predictor-Gate Test, and Stratified PTM Fragility Analysis}\label{tab:s9}\footnotesize",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{llcc}\toprule Audit Dimension / Paired Comparison & Empirical Statistic & Secondary Metric & Paired Bootstrap / Test \\ \midrule",
    ]
    keep_wp = [
        ("DEV_29_Studies (n>=20, >=5/class)", "R4 True Stage-A vs R3 No Exposure"),
        ("DEV_29_Studies (n>=20, >=5/class)", "R4 Fixed Position vs R3 No Exposure"),
        ("DEV_29_Studies (n>=20, >=5/class)", "R4 Shuffled Exposure vs R3 No Exposure"),
        ("DEV_29_Studies (n>=20, >=5/class)", "Host + True Stage-A vs Host-Only"),
        ("DEV_13_Large_Studies (n>=40, >=10/class)", "R4 True Stage-A vs R3 No Exposure"),
        ("HELD_OUT_FROZEN_k6 (n>=15, >=3/class)", "R4 True Stage-A vs R3 No Exposure"),
        ("HELD_OUT_FROZEN_k10 (n>=10, >=2/class)", "R4 True Stage-A vs R3 No Exposure"),
        ("HELD_OUT_FROZEN_k10 (n>=10, >=2/class)", "Host + True Stage-A vs Host-Only"),
    ]
    for sp_k, cp_k in keep_wp:
        rw = df_wp[(df_wp["Split_Stratum"] == sp_k) & (df_wp["Comparison"] == cp_k)].iloc[0]
        short_sp = sp_k.split(" (")[0].replace("_", " ")
        t9_lines.append(
            f"Whole-Peptide ({short_sp}): {tex_esc(cp_k)} & WS: {rw['Variant_WithinStudy_AUROC']:.3f} vs {rw['Baseline_WithinStudy_AUROC']:.3f} & "
            f"$\\Delta = {rw['Delta_WithinStudy_AUROC']:+.4f}$ ({rw['Positive_Studies']} pos) & "
            f"95\\% CI {fmt_ci(rw['Delta_CI95'])}, $P = {rw['P_TwoSided']:.3f}$ \\\\"
        )

    t9_lines.extend([
        r"\midrule",
        f"Investigator-Gated Binder Selection & Verified pos rate = {inv['verified_pos_rate']*100:.2f}\\% ($n={inv['verified_n']}$) & Unverified = {inv['unverified_pos_rate']*100:.2f}\\% ($n={inv['unverified_n']}$) & $\\text{{OR}}={inv['odds_ratio']:.3f}$, $P = 2.34\\times 10^{{-98}}$ \\\\",
        f"Controlled Predictor-Gate Test (DEV) & Retains {cgt['retained_pct']:.1f}\\% of verified binders & MUNIS SD: 0.317 $\\to$ 0.235 ({cgt['munis_sd_ungated']:.4f} $\\to$ {cgt['munis_sd_gated']:.4f}) & Within-Study Flurry: {cgt['within_study_flurry_ungated']:.3f} $\\to$ {cgt['within_study_flurry_gated']:.3f} \\\\",
        f"Empirical Exposure Score Correlation (DEV) & $r(\\text{{R3}}, \\text{{R4}}) = {r5['r4_investigator_selection_and_controlled_gate']['empirical_r_R3_vs_R4']:.4f}$ & $r(\\text{{Host}}, \\text{{R4}}) = {r5['r4_investigator_selection_and_controlled_gate']['empirical_r_HostOnly_vs_R4']:.4f}$ & Unpaired $N_{{80\\%}}$ grid ($\\Delta=0.005$--$0.010$): $2,223$--$25,253$ \\\\",
        f"PTM Stratified CMH \\& PMID-Cluster Bootstrap & CMH common $\\text{{OR}} = {ptm_f['cmh_common_or']:.2f}$ ($P = {ptm_f['cmh_p_value']:.4f}$) & Cluster $\\Delta$ CI: $+{ptm_f['pmid_cluster_bootstrap_rate_diff_ci95'][0]*100:.1f}\\%$--$+{ptm_f['pmid_cluster_bootstrap_rate_diff_ci95'][1]*100:.1f}\\%$ & PMID-cluster bootstrap $P = {ptm_f['pmid_cluster_bootstrap_p']:.3f}$ \\\\",
    ])
    for _, rf in df_t4.iterrows():
        or_s = f"{rf['Fisher_OR']:.2f}" if rf["Fisher_OR"] < 500 else "\\infty"
        t9_lines.append(
            f"PTM Fragility: {tex_esc(rf['Subset'])} & Bulge: {rf['Bulge_Lost_of_Total']} & Anchor+Aux: {rf['AnchorAux_Lost_of_Total']} ({int(rf['Unique_PMIDs'])} PMIDs) & $\\text{{OR}}={or_s}$, Fisher $P = {rf['Fisher_TwoSided_P']:.4f}$ \\\\"
        )
    t9_lines.extend([
        r"\bottomrule\end{tabular}}\end{table}",
        r"\end{document}",
    ])
    si_txt = si_txt.replace(r"\end{document}", "\n".join(t9_lines))
    si_p.write_text(si_txt, encoding="utf-8")


def main() -> None:
    build_v3_table1()
    build_v3_table2()
    build_v3_supplementary_information()
    print("[DONE] Generated v3 Main Tables 1-2 and Supporting Information (Tables S1-S9).")


if __name__ == "__main__":
    main()
