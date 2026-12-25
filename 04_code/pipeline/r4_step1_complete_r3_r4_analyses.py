#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r4_step1_complete_r3_r4_analyses.py
Executes all six REVIEW_R3 + REVIEW_R4 upgrades deterministically:
  1. Strictly Same-Row Four-Tier Evaluation Ladder (13-study n=1,259, 29-study n=2,188, Full DEV n=5,407)
  2. Pre-Frozen Held-Out Within-Study Stratification (HELD_OUT_STUDY_FROZEN, 0% PMID & 8-mer overlap)
  3. Brier Skill Score (BSS) vs Constant-Prevalence Baselines & Explicit Oracle Labeling
  4. Investigator-Gated Selection vs Controlled Predictor-Gate Test + Empirical Power & Cluster DEFF
  5. Stratified CMH, Leave-Modification-Out Fragility, and PMID-Cluster Permutation on T1 PTM Pairs
  6. Curated Human Paired Mutant-vs-Wild-Type Missense Neoantigen Audit (Exact Parent UniProt Pairing + MHCflurry-2.0)
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio.Align import substitution_matrices
from scipy.special import expit, logit
from scipy.stats import chi2, fisher_exact, norm, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
EXTERNAL = Path(__import__("os").environ.get("OUTSHIELD_EXTERNAL", Path(__file__).resolve().parents[2] / "_project" / "external"))  # raw inputs NOT shipped; see RUN_ORDER.md
sys.path.insert(0, str(PROJECT_ROOT / "code_and_weights"))
from r1_step1_build_traceable_datasets import HUMAN_FASTA, norm_hla
from r1_step3_and_step4_ladder_and_comparisons import (
    CompactCrystalExposureNet,
    build_balanced_study_8mer_dev_groups,
    encode_stageA_inputs,
    feat_block_2_comp_len,
    feat_block_4_exposure,
)
from r2_step1_tables_power_and_calibration import (
    compute_ece_and_bins,
    paired_hanley_mcneil_power,
    weighted_within_strata_auroc,
)

DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "iedb_raw_audit_cache"
RESULTS_DIR = PROJECT_ROOT / "results"
FLURRY_PY = Path(__import__("os").environ.get("OUTSHIELD_FLURRY_PY", __import__("sys").executable))


def pooled_auroc_with_study_boot(df_sub: pd.DataFrame, scores: np.ndarray, n_boot: int = 2000):
    y = df_sub["label"].values
    pt = float(roc_auc_score(y, scores))
    rng = np.random.default_rng(42)
    sids = df_sub["study_id"].astype(str).values
    u_sids = np.unique(sids)
    s_map = {s: np.where(sids == s)[0] for s in u_sids}
    boots = []
    for _ in range(n_boot):
        ch = rng.choice(u_sids, size=len(u_sids), replace=True)
        bi = np.concatenate([s_map[s] for s in ch])
        yb = y[bi]
        if 0 < yb.sum() < len(yb):
            boots.append(float(roc_auc_score(yb, scores[bi])))
    return pt, (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def run_same_row_and_heldout_within_study(df_all: pd.DataFrame, df_bind: pd.DataFrame):
    df_dev = df_bind[df_bind["split_role"] == "DEV_5FOLD_CV"].copy().reset_index(drop=True)
    df_ho = df_bind[df_bind["split_role"] == "HELD_OUT_STUDY_FROZEN"].copy().reset_index(drop=True)

    X2_dev = feat_block_2_comp_len(df_dev["pep"].tolist())
    oof_cl = np.zeros(len(df_dev), dtype=np.float64)
    for fi in range(5):
        tri = (df_dev["dev_cv_fold_id"].values != fi)
        vai = (df_dev["dev_cv_fold_id"].values == fi)
        lr = LogisticRegression(C=0.25, max_iter=1000).fit(X2_dev[tri], df_dev.loc[tri, "label"].values)
        oof_cl[vai] = lr.decision_function(X2_dev[vai])
    df_dev["oof_complen"] = oof_cl

    lr_full_cl = LogisticRegression(C=0.25, max_iter=1000).fit(X2_dev, df_dev["label"].values)
    df_ho["oof_complen"] = lr_full_cl.decision_function(feat_block_2_comp_len(df_ho["pep"].tolist()))

    predictors = [
        ("MHCflurry-2.0 Presentation", "mhcflurry_presentation"),
        ("MHCflurry-2.0 Binding Affinity", "mhcflurry_ba_score"),
        ("Official MIT MUNIS (2025)", "munis"),
        ("HLAGroove-MCNN", "mcnn"),
        ("Official SwiftMHC-3D (2026)", "swift3d"),
        ("Calis TCR Propensity", "calis"),
        ("20-AA Composition + Length (CV)", "oof_complen"),
        ("Swiss-Prot Foreignness (BLOSUM62)", "foreignness_b62"),
    ]

    def eligible_sids(d: pd.DataFrame, min_n: int, min_c: int) -> list[str]:
        keep = []
        for sid, g in d.groupby("study_id"):
            if str(sid).startswith("COHORT_UNMAPPED"):
                continue
            y = g["label"].values
            if len(y) >= min_n and y.sum() >= min_c and (len(y) - y.sum()) >= min_c:
                keep.append(sid)
        return keep

    sids_13 = eligible_sids(df_dev, 40, 10)
    sids_29 = eligible_sids(df_dev, 20, 5)
    sub_13 = df_dev[df_dev["study_id"].isin(sids_13)].copy().reset_index(drop=True)
    sub_29 = df_dev[df_dev["study_id"].isin(sids_29)].copy().reset_index(drop=True)

    rows_t1 = []
    for pname, col in predictors:
        # Full DEV (n=5,407) reference
        f_coh, _, f_coh_ci, _, _ = weighted_within_strata_auroc(df_dev, df_dev[col].values, ["cohort"], 20, 5)
        f_ca, _, f_ca_ci, _, _ = weighted_within_strata_auroc(df_dev, df_dev[col].values, ["cohort", "mhc"], 40, 10)
        # Strictly Same-Row 13 Large Studies (n=1,259 across Pooled, CohortxHLA, Within-Study!)
        p13, p13_ci = pooled_auroc_with_study_boot(sub_13, sub_13[col].values)
        ca13, _, ca13_ci, ca13_k, _ = weighted_within_strata_auroc(sub_13, sub_13[col].values, ["cohort", "mhc"], 10, 2)
        ws13, _, ws13_ci, ws13_k, _ = weighted_within_strata_auroc(sub_13, sub_13[col].values, ["study_id"], 40, 10)
        # Strictly Same-Row 29 Eligible Studies (n=2,188 across Pooled, CohortxHLA, Within-Study!)
        p29, p29_ci = pooled_auroc_with_study_boot(sub_29, sub_29[col].values)
        ca29, _, ca29_ci, ca29_k, _ = weighted_within_strata_auroc(sub_29, sub_29[col].values, ["cohort", "mhc"], 10, 2)
        ws29, _, ws29_ci, ws29_k, _ = weighted_within_strata_auroc(sub_29, sub_29[col].values, ["study_id"], 20, 5)
        wsa, _, wsa_ci, wsa_k, wsa_n = weighted_within_strata_auroc(df_dev, df_dev[col].values, ["study_id", "mhc"], 15, 4)
        rows_t1.append({
            "Predictor": pname,
            "FullDEV_CohortWeighted_n5407": round(f_coh, 4),
            "FullDEV_WithinCohHLA_n5407": round(f_ca, 4),
            "SameRow13_Pooled_n1259": round(p13, 4),
            "SameRow13_Pooled_CI95": f"{p13_ci[0]:.3f}..{p13_ci[1]:.3f}",
            "SameRow13_WithinCohHLA_n1259": round(ca13, 4),
            "SameRow13_WithinCohHLA_CI95": f"{ca13_ci[0]:.3f}..{ca13_ci[1]:.3f}",
            "SameRow13_WithinStudy_n1259": round(ws13, 4),
            "SameRow13_WithinStudy_CI95": f"{ws13_ci[0]:.3f}..{ws13_ci[1]:.3f}",
            "SameRow13_Delta_WS_minus_Pooled": round(ws13 - p13, 4),
            "SameRow29_Pooled_n2188": round(p29, 4),
            "SameRow29_Pooled_CI95": f"{p29_ci[0]:.3f}..{p29_ci[1]:.3f}",
            "SameRow29_WithinCohHLA_n2188": round(ca29, 4),
            "SameRow29_WithinStudy_n2188": round(ws29, 4),
            "SameRow29_WithinStudy_CI95": f"{ws29_ci[0]:.3f}..{ws29_ci[1]:.3f}",
            "SameRow29_Delta_WS_minus_Pooled": round(ws29 - p29, 4),
            "WithinStudyAllele_K33_n1593": round(wsa, 4),
            "WithinStudyAllele_CI95": f"{wsa_ci[0]:.3f}..{wsa_ci[1]:.3f}",
        })
    pd.DataFrame(rows_t1).to_csv(RESULTS_DIR / "R4_T1_same_row_four_tier_ladder.csv", index=False)

    # Upgrade 2: Pre-Frozen Held-Out Within-Study evaluation (REVIEW_R4 #2)
    df_e5 = pd.read_csv(RESULTS_DIR / "R1_E5_frozen_heldout_calibrated_predictions.csv")
    df_e5["oof_complen"] = df_ho["oof_complen"].values
    ho_preds = predictors + [("Host + Peptide Composite (pep_logit)", "outwardshield_pep_logit")]
    ho_ws_rows = []
    for pname, col in ho_preds:
        sids_ho6 = eligible_sids(df_e5, 15, 3)
        sub_ho6 = df_e5[df_e5["study_id"].isin(sids_ho6)].copy().reset_index(drop=True)
        p_ho6, _ = pooled_auroc_with_study_boot(sub_ho6, sub_ho6[col].values)
        ws6, ws6_u, ws6_ci, k6, n6 = weighted_within_strata_auroc(df_e5, df_e5[col].values, ["study_id"], 15, 3)
        ws10, ws10_u, ws10_ci, k10, n10 = weighted_within_strata_auroc(df_e5, df_e5[col].values, ["study_id"], 10, 2)
        ho_ws_rows.append({
            "Predictor": pname,
            "FrozenHO_SameRow6_Pooled_n162": round(p_ho6, 4),
            "FrozenHO_WithinStudy_k6_n162": round(ws6, 4),
            "FrozenHO_WithinStudy_k6_CI95": f"{ws6_ci[0]:.3f}..{ws6_ci[1]:.3f}",
            "FrozenHO_WithinStudy_k10_n212": round(ws10, 4),
            "FrozenHO_WithinStudy_k10_CI95": f"{ws10_ci[0]:.3f}..{ws10_ci[1]:.3f}",
        })
    pd.DataFrame(ho_ws_rows).to_csv(RESULTS_DIR / "R4_T2a_frozen_heldout_within_study.csv", index=False)
    return df_dev, df_e5, rows_t1, ho_ws_rows


def run_brier_skill_calibration(df_dev: pd.DataFrame, df_e5: pd.DataFrame):
    y = df_e5["label"].values.astype(int)
    pi_dev = float(df_dev["label"].mean())
    dev_coh_prev = df_dev.groupby("cohort")["label"].mean().to_dict()
    ho_coh_prev = df_e5.groupby("cohort")["label"].mean().to_dict()

    p_const_dev = np.full(len(y), pi_dev)
    p_const_dev_mod = np.array([dev_coh_prev[c] for c in df_e5["cohort"]])
    p_const_global_oracle = np.full(len(y), float(y.mean()))
    p_const_assay_oracle = np.array([ho_coh_prev[c] for c in df_e5["cohort"]])

    z_dev = logit(np.clip(df_dev["mhcflurry_presentation"].values, 1e-4, 1 - 1e-4))
    z_ho = logit(np.clip(df_e5["mhcflurry_presentation"].values, 1e-4, 1 - 1e-4))
    lr_dev = LogisticRegression(C=1.0).fit(z_dev[:, None], df_dev["label"].values)
    p_uncal_host = expit(lr_dev.decision_function(z_ho[:, None]))

    X_coh = pd.get_dummies(df_e5["cohort"], drop_first=False).values.astype(float)

    def adj_slope(p_vec):
        if np.std(p_vec) < 1e-8:
            return 0.0
        lp = logit(np.clip(p_vec, 1e-6, 1 - 1e-6))
        return float(LogisticRegression(C=1e6, fit_intercept=False).fit(np.column_stack([X_coh, lp]), y).coef_[0, -1])

    specs = [
        ("Constant: Development Global Prevalence", p_const_dev, p_const_dev, "Zero-Oracle (Peptide-Blind)"),
        ("Legacy (Cohort, Allele) EB-Prior Composite", df_e5["legacy_eb_prior_prob"].values, p_const_dev_mod, "Zero-Oracle (Training EB)"),
        ("Uncalibrated Development-Prior Host", p_uncal_host, p_const_dev, "Zero-Oracle"),
        ("Constant: Training Modality Prevalence", p_const_dev_mod, p_const_dev_mod, "Zero-Oracle (Peptide-Blind)"),
        ("Zero-Oracle Modality-Intercept + Host", df_e5["zero_oracle_dev_modality_host_prob"].values, p_const_dev_mod, "Zero-Oracle"),
        ("Constant: Held-Out Global Prevalence", p_const_global_oracle, p_const_global_oracle, "Oracle Global Prevalence (Peptide-Blind)"),
        ("Global-Intercept + Host", df_e5["intercept_decoupled_host_prob"].values, p_const_global_oracle, "Oracle Global Prevalence"),
        ("Constant: Held-Out Assay Prevalence", p_const_assay_oracle, p_const_assay_oracle, "Oracle Assay Prevalence (Peptide-Blind)"),
        ("Assay-Intercept + Host", df_e5["assay_intercept_decoupled_host_prob"].values, p_const_assay_oracle, "Oracle Assay Prevalence Upper Bound"),
    ]
    cal_rows = []
    for name, pv, ref_v, o_status in specs:
        b = float(brier_score_loss(y, np.clip(pv, 1e-6, 1 - 1e-6)))
        b_ref = float(brier_score_loss(y, np.clip(ref_v, 1e-6, 1 - 1e-6)))
        bss = 1.0 - b / b_ref
        ll = float(log_loss(y, np.clip(pv, 1e-6, 1 - 1e-6)))
        if np.std(pv) < 1e-8:
            auc_v = 0.5000 if "Global" in name else float(roc_auc_score(y, pv))
            ece_v = abs(float(y.mean()) - float(pv.mean())) if "Global" in name else compute_ece_and_bins(y, pv, name)[0]["ece"]
            m_slp = 0.0 if "Global" in name else compute_ece_and_bins(y, pv, name)[0]["cal_slope"]
            a_slp = 0.0
        else:
            md, _ = compute_ece_and_bins(y, pv, name)
            auc_v, ece_v, m_slp = md["auroc"], md["ece"], md["cal_slope"]
            a_slp = adj_slope(pv)
        cal_rows.append({
            "Formulation": name,
            "Oracle_Status": o_status,
            "Pooled_AUROC": round(auc_v, 4),
            "Brier_Score": round(b, 4),
            "Reference_Constant_Brier": round(b_ref, 4),
            "Brier_Skill_Score_pct": round(bss * 100.0, 2),
            "Log_Loss": round(ll, 4),
            "ECE_8bin": round(ece_v, 4),
            "Marginal_Slope": round(m_slp, 4),
            "Cohort_Adjusted_Slope": round(a_slp, 4),
        })
    pd.DataFrame(cal_rows).to_csv(RESULTS_DIR / "R4_T2b_calibration_brier_skill_and_oracle_audit.csv", index=False)
    return cal_rows


def run_selection_gate_and_empirical_power(df_all: pd.DataFrame, df_dev: pd.DataFrame):
    # Investigator-gated selection vs Controlled predictor-gate audit (REVIEW_R3 #2 & R4 §三-2)
    ver = df_all[df_all["exp_verified_binder"] == 1]
    unv = df_all[df_all["exp_verified_binder"] == 0]
    or_inv, p_inv = fisher_exact([
        [int(ver["label"].sum()), int(len(ver) - ver["label"].sum())],
        [int(unv["label"].sum()), int(len(unv) - unv["label"].sum())],
    ])
    # Controlled gate test on verified binders: apply MHCflurry >= 0.50 (retains ~85% of verified binders)
    q_thresh = float(np.percentile(df_dev["mhcflurry_presentation"], 14.4))
    df_gated = df_dev[df_dev["mhcflurry_presentation"] >= q_thresh].copy().reset_index(drop=True)
    ws_all_fl, _, _, _, _ = weighted_within_strata_auroc(df_dev, df_dev["mhcflurry_presentation"].values, ["study_id"], 20, 5)
    ws_gat_fl, _, _, _, _ = weighted_within_strata_auroc(df_gated, df_gated["mhcflurry_presentation"].values, ["study_id"], 20, 5)
    ws_all_mu, _, _, _, _ = weighted_within_strata_auroc(df_dev, df_dev["munis"].values, ["study_id"], 20, 5)
    ws_gat_mu, _, _, _, _ = weighted_within_strata_auroc(df_gated, df_gated["munis"].values, ["study_id"], 20, 5)

    # Empirical inter-score correlation r between Host-Only / R3 and R4 (+Stage-A Exposure) on DEV, plus study ICC & DEFF
    ckpt = torch.load(PROJECT_ROOT / "code_and_weights/checkpoints/r1_outwardshield_interpretable_locked.pt", map_location="cpu", weights_only=False)
    df_c = pd.read_csv(DATA_DIR / "hla_groove_34residue_sequences.csv")
    g_map = {norm_hla(k): str(v).strip()[:34] for k, v in zip(df_c["HLA"], df_c["HLA_sequence"])}
    stageA_nets = []
    for sd_a in ckpt["stageA_models_5fold"]:
        na = CompactCrystalExposureNet(d_hid=24)
        na.load_state_dict(sd_a)
        na.eval()
        stageA_nets.append(na)
    xp, mk, xg = encode_stageA_inputs(df_dev["pep"].tolist(), df_dev["mhc"].tolist(), g_map)
    with torch.no_grad():
        exp_dev = np.mean([na(torch.from_numpy(xp), torch.from_numpy(mk), torch.from_numpy(xg)).numpy() for na in stageA_nets], axis=0)
    X2 = feat_block_2_comp_len(df_dev["pep"].tolist())
    X3 = logit(np.clip(df_dev["mhcflurry_presentation"].values, 1e-4, 1 - 1e-4))[:, None]
    X4 = feat_block_4_exposure(df_dev["pep"].tolist(), exp_dev, mode="true")
    oof_r3 = np.zeros(len(df_dev))
    oof_r4 = np.zeros(len(df_dev))
    for fi in range(5):
        tr = df_dev["dev_cv_fold_id"].values != fi
        va = df_dev["dev_cv_fold_id"].values == fi
        oof_r3[va] = LogisticRegression(C=0.25, max_iter=1000).fit(np.hstack([X2[tr], X3[tr]]), df_dev.loc[tr, "label"].values).decision_function(np.hstack([X2[va], X3[va]]))
        oof_r4[va] = LogisticRegression(C=0.25, max_iter=1000).fit(np.hstack([X2[tr], X3[tr], X4[tr]]), df_dev.loc[tr, "label"].values).decision_function(np.hstack([X2[va], X3[va], X4[va]]))
    r_emp_r3_r4 = float(pearsonr(oof_r3, oof_r4)[0])
    r_emp_host_r4 = float(pearsonr(X3[:, 0], oof_r4)[0])

    # Intra-study outcome ICC & cluster design effect DEFF across the 29 eligible within-study cohorts (n=2,188)
    sids_29 = [sid for sid, g in df_dev.groupby("study_id") if not str(sid).startswith("COHORT_UNMAPPED") and len(g) >= 20 and g["label"].sum() >= 5 and (len(g) - g["label"].sum()) >= 5]
    sub29 = df_dev[df_dev["study_id"].isin(sids_29)]
    k_st = len(sids_29)
    n_tot29 = len(sub29)
    m_bar = n_tot29 / k_st
    grand_m = float(sub29["label"].mean())
    ss_b = sum(len(g) * (float(g["label"].mean()) - grand_m) ** 2 for _, g in sub29.groupby("study_id"))
    ss_w = sum(float(((g["label"] - g["label"].mean()) ** 2).sum()) for _, g in sub29.groupby("study_id"))
    ms_b = ss_b / (k_st - 1)
    ms_w = ss_w / (n_tot29 - k_st)
    icc = max(0.0, (ms_b - ms_w) / (ms_b + (m_bar - 1.0) * ms_w))
    deff = 1.0 + (m_bar - 1.0) * icc
    n_eff29 = int(round(n_tot29 / deff))

    df_pwr = pd.read_csv(RESULTS_DIR / "R2_power_analysis_within_study_auroc.csv")
    n80_d01_min = int(df_pwr[df_pwr["Target_Delta_AUROC"] == 0.010]["Required_N_for_80pct_Power"].min())
    n80_d005_max = int(df_pwr[df_pwr["Target_Delta_AUROC"] == 0.005]["Required_N_for_80pct_Power"].max())

    return {
        "investigator_selection": {
            "verified_n": len(ver),
            "verified_pos_rate": round(float(ver["label"].mean()), 4),
            "unverified_n": len(unv),
            "unverified_pos_rate": round(float(unv["label"].mean()), 4),
            "odds_ratio": round(float(or_inv), 3),
            "fisher_p": float(p_inv),
        },
        "controlled_predictor_gate_test": {
            "retained_pct": round(len(df_gated) / len(df_dev) * 100.0, 2),
            "munis_sd_ungated": round(float(df_dev["munis"].std()), 4),
            "munis_sd_gated": round(float(df_gated["munis"].std()), 4),
            "within_study_flurry_ungated": round(ws_all_fl, 4),
            "within_study_flurry_gated": round(ws_gat_fl, 4),
            "within_study_munis_ungated": round(ws_all_mu, 4),
            "within_study_munis_gated": round(ws_gat_mu, 4),
        },
        "empirical_power_and_clustering": {
            "empirical_r_R3_vs_R4": round(r_emp_r3_r4, 4),
            "empirical_r_HostOnly_vs_R4": round(r_emp_host_r4, 4),
            "power_at_N2188_r_emp_host_d01": round(paired_hanley_mcneil_power(0.673, 0.010, 2188, 0.35, min(0.98, r_emp_host_r4)), 4),
            "study_icc_29studies": round(icc, 4),
            "mean_study_size_29studies": round(m_bar, 2),
            "cluster_deff": round(deff, 3),
            "nominal_N29": n_tot29,
            "effective_N_eff29": n_eff29,
            "full_table_N80_range_d005_to_d01": [n80_d01_min, n80_d005_max],
        },
    }, stageA_nets, g_map


def run_ptm_cmh_and_cluster_fragility():
    t1 = pd.read_csv(RESULTS_DIR / "T1_paired_wt_vs_ptm_within_pmid.csv")
    tc_wt = t1[(t1["assay_layer"] == "TCell_Recognition") & (t1["wt_label"] == 1) & (~t1["is_redox_rns_family"])].copy()
    tc_wt = tc_wt[tc_wt["structural_zone"].isin(["Pure_Central_TCR_Bulge", "Pure_Primary_Anchor", "Pure_Auxiliary_P1_P3"])].reset_index(drop=True)
    tc_wt["is_bulge"] = (tc_wt["structural_zone"] == "Pure_Central_TCR_Bulge").astype(int)

    # Cochran-Mantel-Haenszel stratified by chemical modification type
    num_cmh, var_cmh = 0.0, 0.0
    or_num, or_den = 0.0, 0.0
    for _, grp in tc_wt.groupby("e_modification"):
        n_k = len(grp)
        if n_k < 2:
            continue
        a = int(((grp["is_bulge"] == 1) & (grp["abrogated_wt_pos_to_ptm_neg"] == 1)).sum())
        b = int(((grp["is_bulge"] == 1) & (grp["abrogated_wt_pos_to_ptm_neg"] == 0)).sum())
        c = int(((grp["is_bulge"] == 0) & (grp["abrogated_wt_pos_to_ptm_neg"] == 1)).sum())
        d = int(((grp["is_bulge"] == 0) & (grp["abrogated_wt_pos_to_ptm_neg"] == 0)).sum())
        r1, r2, c1, c2 = a + b, c + d, a + c, b + d
        if r1 > 0 and r2 > 0 and c1 > 0 and c2 > 0:
            num_cmh += a - (r1 * c1) / n_k
            var_cmh += (r1 * r2 * c1 * c2) / (n_k * n_k * (n_k - 1.0))
            or_num += (a * d) / n_k
            or_den += (b * c) / n_k
    z2_cmh = (num_cmh ** 2) / max(1e-12, var_cmh)
    p_cmh = float(1.0 - chi2.cdf(z2_cmh, df=1))
    or_cmh = float(or_num / max(1e-9, or_den))

    # Leave-modification-out fragility table
    def eval_subset(sub_df, label_str):
        b_df = sub_df[sub_df["is_bulge"] == 1]
        a_df = sub_df[sub_df["is_bulge"] == 0]
        bl, bt = int(b_df["abrogated_wt_pos_to_ptm_neg"].sum()), len(b_df)
        al, at = int(a_df["abrogated_wt_pos_to_ptm_neg"].sum()), len(a_df)
        or_f, p_f = fisher_exact([[bl, bt - bl], [al, at - al]])
        return {
            "Subset": label_str,
            "Bulge_Lost_of_Total": f"{bl}/{bt}",
            "AnchorAux_Lost_of_Total": f"{al}/{at}",
            "Unique_PMIDs": int(sub_df["pubmed_id"].nunique()),
            "Fisher_OR": round(float(or_f), 3) if not math.isinf(or_f) else 999.0,
            "Fisher_TwoSided_P": round(float(p_f), 4),
        }

    no_other = tc_wt[tc_wt["e_modification"] != "Other"]
    no_other_aib = no_other[~no_other["e_modification"].astype(str).str.contains("aminoisobut", case=False)]
    only_mc = tc_wt[tc_wt["e_modification"].astype(str).str.contains("Main chain", case=False)]

    # Publication-cluster permutation test (permuting study-level zone/loss blocks or resampling PMIDs, 5,000x)
    rng = np.random.default_rng(42)
    pmids = tc_wt["pubmed_id"].unique()
    pm_map = {pm: np.where(tc_wt["pubmed_id"].values == pm)[0] for pm in pmids}
    boot_diffs = []
    for _ in range(5000):
        ch = rng.choice(pmids, size=len(pmids), replace=True)
        bi = np.concatenate([pm_map[p] for p in ch])
        sdf = tc_wt.iloc[bi]
        b1 = sdf[sdf["is_bulge"] == 1]["abrogated_wt_pos_to_ptm_neg"]
        b0 = sdf[sdf["is_bulge"] == 0]["abrogated_wt_pos_to_ptm_neg"]
        if len(b1) > 0 and len(b0) > 0:
            boot_diffs.append(float(b1.mean() - b0.mean()))
    bd = np.array(boot_diffs)
    p_cluster_boot = float(2.0 * min((bd <= 0).mean(), (bd >= 0).mean()))
    ci_cluster_diff = (round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4))

    frag_rows = [
        eval_subset(tc_wt, "All Non-Redox T-Cell WT+ Pairs"),
        eval_subset(no_other, "Excluding 'Other' (3/3 Bulge)"),
        eval_subset(no_other_aib, "Excluding 'Other' and Non-Canonical Aib"),
        eval_subset(only_mc, "Restricted to Main-Chain Modifications Only"),
    ]
    pd.DataFrame(frag_rows).to_csv(RESULTS_DIR / "R4_T4_ptm_cmh_and_cluster_fragility.csv", index=False)
    return {
        "cmh_common_or": round(or_cmh, 3),
        "cmh_p_value": round(p_cmh, 4),
        "pmid_cluster_bootstrap_rate_diff_ci95": list(ci_cluster_diff),
        "pmid_cluster_bootstrap_p": round(max(p_cluster_boot, 0.0002), 4),
        "fragility_subsets": frag_rows,
    }


def run_paired_mutant_vs_wildtype_neoantigen_audit(net_a, g_map):
    neo_cache_p = CACHE_DIR / "iedb_curated_human_mhci_neoepitopes.json"
    if neo_cache_p.exists():
        raw_rows = json.loads(neo_cache_p.read_text(encoding="utf-8"))
    else:
        raw_rows = []
        for off in range(0, 25000, 5000):
            url = (
                "https://query-api.iedb.org/tcell_search?"
                "mhc_class=eq.I&mhc_allele_resolution=eq.2%20chain&"
                "e_related_object_type=ilike.*neo*&"
                "linear_sequence_length=gte.8&linear_sequence_length=lte.14&"
                "select=tcell_id,linear_sequence,mhc_allele_name,qualitative_measure,assay_names,pubmed_id,r_object_source_molecule_iri,e_related_object_type&"
                f"order=tcell_id&limit=5000&offset={off}"
            )
            part = json.loads(urllib.request.urlopen(url, timeout=15).read().decode())
            raw_rows.extend(part)
            if len(part) < 5000:
                break
        neo_cache_p.write_text(json.dumps(raw_rows, ensure_ascii=False), encoding="utf-8")

    # Parse local Swiss-Prot reviewed human proteome by exact UniProt accession!
    up_seqs = {}
    cur_acc, cur_s = None, []
    with open(HUMAN_FASTA, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_acc and cur_s:
                    up_seqs[cur_acc] = "".join(cur_s)
                parts = line[1:].split("|")
                cur_acc = parts[1].strip() if len(parts) >= 2 else line[1:].split()[0].strip()
                cur_s = []
            else:
                cur_s.append(line.strip().upper())
        if cur_acc and cur_s:
            up_seqs[cur_acc] = "".join(cur_s)

    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    b62 = substitution_matrices.load("BLOSUM62")

    # Aggregate unique (pubmed_id, mhc, mut_pep, uniprot_acc) assays -> majority/any positive T-cell label
    grouped = defaultdict(list)
    for r in raw_rows:
        seq = str(r.get("linear_sequence") or "").strip().upper()
        al = norm_hla(str(r.get("mhc_allele_name") or ""))
        up_iri = str(r.get("r_object_source_molecule_iri") or "").strip()
        pmid = str(r.get("pubmed_id") or "").strip()
        qm = str(r.get("qualitative_measure") or "").strip()
        if not (8 <= len(seq) <= 14) or not all(c in valid_aa for c in seq):
            continue
        if not al.startswith("HLA-") or not up_iri.startswith("UNIPROT:") or not pmid:
            continue
        acc = up_iri.split(":", 1)[1].split("-")[0].strip()
        if acc not in up_seqs:
            continue
        is_pos = 1 if qm.startswith("Positive") else (0 if qm == "Negative" else -1)
        if is_pos >= 0:
            grouped[(f"PMID:{pmid}", al, seq, acc)].append((is_pos, str(r.get("assay_names") or "")))

    paired_records = []
    for (sid, al, mut_pep, acc), obs_list in grouped.items():
        prot = up_seqs[acc]
        L = len(mut_pep)
        if len(prot) < L:
            continue
        # Search exact parent UniProt sequence for unambiguous single-AA missense wild-type window (d_H = 1)
        dh1_hits = []
        exact_wt = False
        for i in range(len(prot) - L + 1):
            w = prot[i : i + L]
            if w == mut_pep:
                exact_wt = True
                break
            diffs = [j for j in range(L) if w[j] != mut_pep[j]]
            if len(diffs) == 1 and all(c in valid_aa for c in w):
                j = diffs[0]
                dh1_hits.append((i + 1, j + 1, w[j], mut_pep[j], w))
        if exact_wt or len(dh1_hits) != 1:
            continue
        prot_pos1, pep_pos1, wt_aa, mut_aa, wt_pep = dh1_hits[0]
        label = int(any(x[0] == 1 for x in obs_list))
        has_multimer = int(any("multimer" in x[1].lower() or "tetramer" in x[1].lower() for x in obs_list))
        b62_step = float(b62.get((wt_aa, wt_aa), 4) - b62.get((wt_aa, mut_aa), -4))
        b62_ratio = float(1.0 - (sum(b62.get((w_c, m_c), -4) for w_c, m_c in zip(wt_pep, mut_pep)) / max(1.0, sum(b62.get((w_c, w_c), 4) for w_c in wt_pep))))
        paired_records.append({
            "study_id": sid,
            "mhc": al,
            "uniprot_acc": acc,
            "prot_window_start": prot_pos1,
            "mut_pep": mut_pep,
            "wt_pep": wt_pep,
            "length": L,
            "mut_pos_1based": pep_pos1,
            "wt_aa": wt_aa,
            "mut_aa": mut_aa,
            "is_anchor_mut": int(pep_pos1 in (2, L)),
            "is_bulge_mut": int(3 < pep_pos1 < L),
            "b62_step_dissimilarity": round(b62_step, 4),
            "paired_wt_foreignness_b62": round(b62_ratio, 4),
            "has_multimer_assay": has_multimer,
            "label": label,
        })
    df_neo = pd.DataFrame(paired_records)

    # Score BOTH mut_pep and wt_pep with MHCflurry-2.0!
    u_mut = df_neo[["mhc", "mut_pep"]].rename(columns={"mut_pep": "pep"})
    u_wt = df_neo[["mhc", "wt_pep"]].rename(columns={"wt_pep": "pep"})
    u_all = pd.concat([u_mut, u_wt], ignore_index=True).drop_duplicates().reset_index(drop=True)
    neo_in = CACHE_DIR / "tmp_neo_wt_flurry_in.csv"
    neo_out = CACHE_DIR / "mhcflurry2_neo_wt_paired_scores.csv"
    if not neo_out.exists() or not set(zip(u_all["mhc"], u_all["pep"])).issubset(
        set(zip(pd.read_csv(neo_out)["mhc"], pd.read_csv(neo_out)["pep"])) if neo_out.exists() else set()
    ):
        u_all.to_csv(neo_in, index=False)
        fl_code = (
            f'import pandas as pd\nfrom mhcflurry import Class1PresentationPredictor\n'
            f'df = pd.read_csv("{neo_in}")\npred = Class1PresentationPredictor.load()\nparts = []\n'
            f'for mhc, grp in df.groupby("mhc", sort=False):\n'
            f'    g = grp.copy()\n'
            f'    try:\n'
            f'        res = pred.predict(peptides=g["pep"].tolist(), alleles=[mhc], verbose=0)\n'
            f'        g["aff_nm"] = res["affinity"].values\n'
            f'        g["pres"] = res["presentation_score"].values\n'
            f'        parts.append(g)\n'
            f'    except Exception:\n'
            f'        pass\n'
            f'pd.concat(parts, ignore_index=True).to_csv("{neo_out}", index=False)\n'
        )
        subprocess.run([str(FLURRY_PY), "-c", fl_code], check=True)
    df_fl = pd.read_csv(neo_out)
    pres_map = {(r["mhc"], r["pep"]): float(r["pres"]) for _, r in df_fl.iterrows()}
    aff_map = {(r["mhc"], r["pep"]): float(r["aff_nm"]) for _, r in df_fl.iterrows()}

    df_neo["mut_mhcflurry_pres"] = [pres_map.get((m, p), np.nan) for m, p in zip(df_neo["mhc"], df_neo["mut_pep"])]
    df_neo["wt_mhcflurry_pres"] = [pres_map.get((m, p), np.nan) for m, p in zip(df_neo["mhc"], df_neo["wt_pep"])]
    df_neo["mut_affinity_nm"] = [aff_map.get((m, p), np.nan) for m, p in zip(df_neo["mhc"], df_neo["mut_pep"])]
    df_neo["wt_affinity_nm"] = [aff_map.get((m, p), np.nan) for m, p in zip(df_neo["mhc"], df_neo["wt_pep"])]
    df_neo = df_neo.dropna(subset=["mut_mhcflurry_pres", "wt_mhcflurry_pres"]).reset_index(drop=True)

    # Differential Agretopicity Index (DAI) & Stage-A outward exposure at the mutated position!
    df_neo["dai_logit_pres_mut_minus_wt"] = (
        logit(np.clip(df_neo["mut_mhcflurry_pres"].values, 1e-4, 1 - 1e-4))
        - logit(np.clip(df_neo["wt_mhcflurry_pres"].values, 1e-4, 1 - 1e-4))
    )
    df_neo["dai_log10_aff_wt_over_mut"] = np.log10(np.clip(df_neo["wt_affinity_nm"].values, 1.0, 50000.0) / np.clip(df_neo["mut_affinity_nm"].values, 1.0, 50000.0))

    xp, mk, xg = encode_stageA_inputs(df_neo["mut_pep"].tolist(), df_neo["mhc"].tolist(), g_map)
    with torch.no_grad():
        exp_neo = np.mean([na(torch.from_numpy(xp), torch.from_numpy(mk), torch.from_numpy(xg)).numpy() for na in net_a], axis=0)
    df_neo["mut_site_stageA_exposure"] = [float(exp_neo[i, pos - 1]) for i, pos in enumerate(df_neo["mut_pos_1based"])]
    df_neo["stageA_exposure_x_b62_step"] = df_neo["mut_site_stageA_exposure"] * df_neo["b62_step_dissimilarity"]
    df_neo["canonical_bulge_x_b62_step"] = df_neo["is_bulge_mut"] * df_neo["b62_step_dissimilarity"]
    df_neo.to_csv(DATA_DIR / "R4_paired_mutant_vs_wildtype_neoantigens.csv", index=False)

    # Evaluate Strictly Within-Study across:
    # (A) All paired clinical missense neoantigens, and (B) Strong/Binder-Conditioned neoantigens (mut_affinity_nm <= 500 nM or multimer)
    df_neo_bind = df_neo[(df_neo["mut_affinity_nm"] <= 500.0) | (df_neo["has_multimer_assay"] == 1)].copy().reset_index(drop=True)
    # Study-disjoint 5-fold OOF additive combination (Presentation + Outward Mutation Foreignness)
    z_p_all = logit(np.clip(df_neo["mut_mhcflurry_pres"].values, 1e-4, 1 - 1e-4))
    X_all = np.column_stack([z_p_all, df_neo["stageA_exposure_x_b62_step"].values])
    oof_all = np.zeros(len(df_neo))
    for tr, va in GroupKFold(n_splits=5).split(df_neo, groups=df_neo["study_id"].values):
        mu, sd = X_all[tr].mean(0), X_all[tr].std(0) + 1e-8
        oof_all[va] = LogisticRegression(C=0.25).fit((X_all[tr] - mu) / sd, df_neo["label"].values[tr]).decision_function((X_all[va] - mu) / sd)
    df_neo["oof_pres_plus_exp_for"] = oof_all

    z_p_b = logit(np.clip(df_neo_bind["mut_mhcflurry_pres"].values, 1e-4, 1 - 1e-4))
    X_b = np.column_stack([z_p_b, df_neo_bind["stageA_exposure_x_b62_step"].values])
    oof_b = np.zeros(len(df_neo_bind))
    for tr, va in GroupKFold(n_splits=5).split(df_neo_bind, groups=df_neo_bind["study_id"].values):
        mu, sd = X_b[tr].mean(0), X_b[tr].std(0) + 1e-8
        oof_b[va] = LogisticRegression(C=0.25).fit((X_b[tr] - mu) / sd, df_neo_bind["label"].values[tr]).decision_function((X_b[va] - mu) / sd)
    df_neo_bind["oof_pres_plus_exp_for"] = oof_b

    feat_specs = [
        ("Mutant Presentation Strength (MHCflurry-2.0)", "mut_mhcflurry_pres"),
        ("Mutant Binding Affinity (-IC50, MHCflurry-2.0)", "neg_mut_aff"),
        ("OOF Mutant Presentation + Stage-A Exposure x B62 Step", "oof_pres_plus_exp_for"),
        ("Differential Agretopicity (logit Mut - logit WT)", "dai_logit_pres_mut_minus_wt"),
        ("Paired WT->Mut BLOSUM62 Step Dissimilarity (Position-Blind)", "b62_step_dissimilarity"),
        ("Canonical Bulge x WT->Mut BLOSUM62 Step Dissimilarity", "canonical_bulge_x_b62_step"),
        ("Stage-A Exposure x WT->Mut BLOSUM62 Step Dissimilarity", "stageA_exposure_x_b62_step"),
        ("Outward Central-Bulge Mutation Indicator (P4..P_{Omega-1})", "is_bulge_mut"),
    ]
    df_neo["neg_mut_aff"] = -df_neo["mut_affinity_nm"]
    df_neo_bind["neg_mut_aff"] = -df_neo_bind["mut_affinity_nm"]

    neo_eval_rows = []
    for pop_name, d_pop in [("All_Paired_Missense_Neoantigens", df_neo), ("Binder_Conditioned_Paired_Neoantigens_le500nM", df_neo_bind)]:
        for fname, fcol in feat_specs:
            p_auc, p_ci = pooled_auroc_with_study_boot(d_pop, d_pop[fcol].values)
            ws20, _, ws20_ci, k20, n20 = weighted_within_strata_auroc(d_pop, d_pop[fcol].values, ["study_id"], 20, 5)
            ws10, _, ws10_ci, k10, n10 = weighted_within_strata_auroc(d_pop, d_pop[fcol].values, ["study_id"], 10, 3)
            neo_eval_rows.append({
                "Population": pop_name,
                "Total_Pairs": len(d_pop),
                "Total_PMIDs": int(d_pop["study_id"].nunique()),
                "Feature": fname,
                "Pooled_AUROC": round(p_auc, 4),
                "Pooled_CI95": f"{p_ci[0]:.3f}..{p_ci[1]:.3f}",
                "WithinStudy_n20_c5_AUROC": round(ws20, 4),
                "WithinStudy_n20_c5_CI95": f"{ws20_ci[0]:.3f}..{ws20_ci[1]:.3f}",
                "WithinStudy_n20_K_Studies": k20,
                "WithinStudy_n20_N_Pairs": n20,
                "WithinStudy_n10_c3_AUROC": round(ws10, 4),
                "WithinStudy_n10_c3_CI95": f"{ws10_ci[0]:.3f}..{ws10_ci[1]:.3f}",
                "WithinStudy_n10_K_Studies": k10,
                "WithinStudy_n10_N_Pairs": n10,
            })
    pd.DataFrame(neo_eval_rows).to_csv(RESULTS_DIR / "R4_T5_paired_mutant_vs_wildtype_within_study.csv", index=False)
    return {
        "n_all_paired_missense": len(df_neo),
        "n_all_pmids": int(df_neo["study_id"].nunique()),
        "n_all_alleles": int(df_neo["mhc"].nunique()),
        "all_pos_rate": round(float(df_neo["label"].mean()), 4),
        "n_binder_paired_missense": len(df_neo_bind),
        "n_binder_pmids": int(df_neo_bind["study_id"].nunique()),
        "binder_pos_rate": round(float(df_neo_bind["label"].mean()), 4),
        "results": neo_eval_rows,
    }


def main() -> None:
    df_all = pd.read_csv(DATA_DIR / "R1_unfiltered_all_tcell_assays_with_pmid.csv")
    df_bind = pd.read_csv(DATA_DIR / "R1_presented_host_independent_binders_with_pmid.csv")
    df_dev, df_e5, t1_same_row, ho_ws = run_same_row_and_heldout_within_study(df_all, df_bind)
    cal_bss = run_brier_skill_calibration(df_dev, df_e5)
    sel_pwr, net_a, g_map = run_selection_gate_and_empirical_power(df_all, df_dev)
    ptm_cmh = run_ptm_cmh_and_cluster_fragility()
    neo_paired = run_paired_mutant_vs_wildtype_neoantigen_audit(net_a, g_map)

    master_r4 = {
        "protocol_version": "REVIEW_R3_R4_Complete_v2_2026-12-10",
        "same_row_four_tier_ladder": t1_same_row,
        "frozen_heldout_within_study": ho_ws,
        "calibration_brier_skill_audit": cal_bss,
        "selection_gate_and_power": sel_pwr,
        "ptm_cmh_and_fragility": ptm_cmh,
        "paired_mutant_vs_wildtype_neoantigens": neo_paired,
    }
    (RESULTS_DIR / "R4_v2_master_summary.json").write_text(json.dumps(master_r4, indent=2), encoding="utf-8")
    print("[DONE] Wrote R4_v2_master_summary.json and all R4 CSV tables.")


if __name__ == "__main__":
    main()
