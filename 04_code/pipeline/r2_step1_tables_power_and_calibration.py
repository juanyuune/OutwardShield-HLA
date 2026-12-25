#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_step1_tables_power_and_calibration.py
Deterministic R2-Compliant Tabulation, Intercept-Decoupled Calibration, Statistical Power Analysis,
and CSV Schema Documentation for the Manuscript (Zero Model Retraining / Zero New Experiments).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import fisher_exact, norm, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

import sys
PROJECT_ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
sys.path.insert(0, str(PROJECT_ROOT / "code_and_weights"))
from r1_step3_and_step4_ladder_and_comparisons import (
    build_balanced_study_8mer_dev_groups,
    feat_block_2_comp_len,
)

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def classify_source(src: str, coh: str) -> str:
    s = str(src).lower()
    if "homo sapiens" in s or "human" in s or coh.startswith("I3_") or coh.startswith("I5_"):
        return "Human / Tumor Self"
    if "vaccinia" in s or "pox" in s:
        return "Vaccinia / Poxvirus"
    if "dengue" in s or "flavi" in s or "zika" in s or "yellow fever" in s:
        return "Dengue / Flavivirus"
    if "herpes" in s or "epstein" in s or "cytomegalo" in s or "ebv" in s or "cmv" in s:
        return "Herpesvirus (EBV/CMV)"
    if "sars" in s or "corona" in s or "influenza" in s:
        return "Respiratory Virus"
    return "Other Viral / Microbial"


def weighted_within_strata_auroc(df: pd.DataFrame, scores: np.ndarray, group_cols: list[str], min_n: int, min_cls: int):
    aucs, weights, strata_sids = [], [], []
    for key, grp in df.groupby(group_cols, sort=False):
        idx = grp.index.values
        y = df.loc[idx, "label"].values
        n = len(y)
        npos = int(y.sum())
        nneg = n - npos
        if n >= min_n and npos >= min_cls and nneg >= min_cls:
            aucs.append(float(roc_auc_score(y, scores[idx])))
            weights.append(n)
            sid = str(grp["study_id"].iloc[0])
            strata_sids.append(sid)
    if not aucs:
        return np.nan, np.nan, (np.nan, np.nan), 0, 0
    aucs_a = np.array(aucs, dtype=np.float64)
    w_a = np.array(weights, dtype=np.float64)
    w_mean = float(np.sum(aucs_a * w_a) / np.sum(w_a))
    u_mean = float(np.mean(aucs_a))
    # Study-cluster bootstrap 95% CI (2,000 resamples)
    rng = np.random.default_rng(42)
    sids_a = np.array(strata_sids)
    uniq_sids = np.unique(sids_a)
    sid_to_idx = {s: np.where(sids_a == s)[0] for s in uniq_sids}
    boots = []
    for _ in range(2000):
        sampled = rng.choice(uniq_sids, size=len(uniq_sids), replace=True)
        b_idx = np.concatenate([sid_to_idx[s] for s in sampled])
        boots.append(float(np.sum(aucs_a[b_idx] * w_a[b_idx]) / np.sum(w_a[b_idx])))
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    return w_mean, u_mean, ci, len(aucs), int(np.sum(w_a))


def compute_ece_and_bins(y: np.ndarray, prob: np.ndarray, tag: str, n_bins: int = 8):
    prob = np.clip(prob, 1e-6, 1.0 - 1e-6)
    edges = np.percentile(prob, np.linspace(0, 100, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    ece = 0.0
    bin_rows = []
    for b in range(n_bins):
        if b < n_bins - 1:
            m = (prob >= edges[b]) & (prob < edges[b + 1])
        else:
            m = (prob >= edges[b]) & (prob <= edges[b + 1])
        if m.sum() > 0:
            mp = float(prob[m].mean())
            my = float(y[m].mean())
            ece += (m.sum() / len(y)) * abs(my - mp)
            bin_rows.append({"Model_Variant": tag, "Bin_Index": b + 1, "N_Bin": int(m.sum()), "Mean_Pred_Prob": round(mp, 4), "Observed_Pos_Rate": round(my, 4)})
    # Calibration slope & intercept via logistic regression y ~ logit(prob)
    lp = logit(prob)
    lr = LogisticRegression(C=1e6, solver="lbfgs").fit(lp[:, None], y)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    return {
        "auroc": round(float(roc_auc_score(y, prob)), 4),
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "logloss": round(float(log_loss(y, prob)), 4),
        "ece": round(float(ece), 4),
        "cal_slope": round(slope, 4),
        "cal_intercept": round(intercept, 4),
        "mean_pred": round(float(prob.mean()), 4),
        "obs_prev": round(float(y.mean()), 4),
    }, bin_rows


def paired_hanley_mcneil_power(auc0: float, delta: float, n_total: int, prev: float, r_corr: float, alpha: float = 0.05) -> float:
    auc1 = min(0.99, auc0 + delta)
    n1 = max(2.0, n_total * prev)
    n0 = max(2.0, n_total * (1.0 - prev))

    def var_hm(a):
        q1 = a / (2.0 - a)
        q2 = 2.0 * a * a / (1.0 + a)
        return (a * (1.0 - a) + (n1 - 1.0) * (q1 - a * a) + (n0 - 1.0) * (q2 - a * a)) / (n1 * n0)

    v0 = var_hm(auc0)
    v1 = var_hm(auc1)
    se_diff = math.sqrt(max(1e-12, v0 + v1 - 2.0 * r_corr * math.sqrt(v0 * v1)))
    z_crit = norm.ppf(1.0 - alpha / 2.0)
    z_eff = delta / se_diff
    return float(norm.cdf(z_eff - z_crit) + norm.cdf(-z_eff - z_crit))


def main() -> None:
    df_all = pd.read_csv(DATA_DIR / "R1_unfiltered_all_tcell_assays_with_pmid.csv")
    df_bind = pd.read_csv(DATA_DIR / "R1_presented_host_independent_binders_with_pmid.csv")

    # 1. REVIEW_R2 F8: Backfill explicit `dev_study_cluster_id` and `dev_cv_fold_id` on DEV_5FOLD_CV
    m_dev = df_bind["split_role"] == "DEV_5FOLD_CV"
    df_dev = df_bind[m_dev].copy().reset_index(drop=True)
    dev_groups = build_balanced_study_8mer_dev_groups(df_dev["pep"].tolist(), df_dev["study_id"].tolist())
    gkf = GroupKFold(n_splits=5)
    fold_arr = np.full(len(df_dev), -1, dtype=int)
    for fi, (_, vai) in enumerate(gkf.split(df_dev, groups=dev_groups)):
        fold_arr[vai] = fi

    df_bind["dev_study_cluster_id"] = -1
    df_bind["dev_cv_fold_id"] = -1
    df_bind.loc[m_dev, "dev_study_cluster_id"] = dev_groups
    df_bind.loc[m_dev, "dev_cv_fold_id"] = fold_arr
    df_bind.to_csv(DATA_DIR / "R1_presented_host_independent_binders_with_pmid.csv", index=False)
    print(f"[F8 Fixed] Backfilled {len(np.unique(dev_groups))} unique dev_study_cluster_id values & 5 folds into R1_presented_host_independent_binders_with_pmid.csv")

    # Out-of-fold 20-AA Comp + Length score on DEV for fair Tier comparison
    X2_dev = feat_block_2_comp_len(df_dev["pep"].tolist())
    oof_complen = np.zeros(len(df_dev), dtype=np.float64)
    for fi in range(5):
        tri = fold_arr != fi
        vai = fold_arr == fi
        lr_cl = LogisticRegression(C=0.25, max_iter=1000).fit(X2_dev[tri], df_dev.loc[tri, "label"].values)
        oof_complen[vai] = lr_cl.decision_function(X2_dev[vai])
    df_dev["oof_complen"] = oof_complen

    # 2. REVIEW_R2 §4.1 & F3: Four-Tier Evaluation Ladder + Unfiltered Collider Comparison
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
    t1_rows = []
    for pname, col in predictors:
        # Unfiltered cohort-weighted (n=10,879) if column exists in df_all
        if col in df_all.columns:
            unf_w, unf_u, _, _, _ = weighted_within_strata_auroc(df_all, df_all[col].values, ["cohort"], 20, 5)
        else:
            unf_w, unf_u = np.nan, np.nan
        s_dev = df_dev[col].values
        c_w, c_u, c_ci, c_k, c_n = weighted_within_strata_auroc(df_dev, s_dev, ["cohort"], 20, 5)
        ca_w, ca_u, ca_ci, ca_k, ca_n = weighted_within_strata_auroc(df_dev, s_dev, ["cohort", "mhc"], 40, 10)
        ws13_w, ws13_u, ws13_ci, ws13_k, ws13_n = weighted_within_strata_auroc(df_dev, s_dev, ["study_id"], 40, 10)
        ws29_w, ws29_u, ws29_ci, ws29_k, ws29_n = weighted_within_strata_auroc(df_dev, s_dev, ["study_id"], 20, 5)
        wsa_w, wsa_u, wsa_ci, wsa_k, wsa_n = weighted_within_strata_auroc(df_dev, s_dev, ["study_id", "mhc"], 15, 4)
        t1_rows.append({
            "Predictor": pname,
            "Unfiltered_Cohort_AUROC_n10879": round(unf_w, 4) if not np.isnan(unf_w) else np.nan,
            "Tier1_Cohort_Weighted_AUROC": round(c_w, 4),
            "Tier1_Cohort_Unweighted_AUROC": round(c_u, 4),
            "Tier1_CI95": f"{c_ci[0]:.3f}..{c_ci[1]:.3f}",
            "Tier2_Within_CohortAllele_AUROC": round(ca_w, 4),
            "Tier2_Unweighted_AUROC": round(ca_u, 4),
            "Tier2_CI95": f"{ca_ci[0]:.3f}..{ca_ci[1]:.3f}",
            "Tier2_K_Strata": ca_k,
            "Tier3_WithinStudy_Large_AUROC": round(ws13_w, 4),
            "Tier3_WithinStudy_Large_CI95": f"{ws13_ci[0]:.3f}..{ws13_ci[1]:.3f}",
            "Tier3_Large_K_Studies": ws13_k,
            "Tier3_Large_N": ws13_n,
            "Tier3_WithinStudy_Eligible29_AUROC": round(ws29_w, 4),
            "Tier3_WithinStudy_Eligible29_Unweighted": round(ws29_u, 4),
            "Tier3_WithinStudy_Eligible29_CI95": f"{ws29_ci[0]:.3f}..{ws29_ci[1]:.3f}",
            "Tier3_Eligible_K_Studies": ws29_k,
            "Tier3_Eligible_N": ws29_n,
            "Tier4_Within_StudyAllele_AUROC": round(wsa_w, 4),
            "Tier4_Within_StudyAllele_CI95": f"{wsa_ci[0]:.3f}..{wsa_ci[1]:.3f}",
            "Tier4_K_Strata": wsa_k,
            "Tier4_N": wsa_n,
        })
    df_t1_ladder = pd.DataFrame(t1_rows)
    df_t1_ladder.to_csv(RESULTS_DIR / "R2_T1_four_tier_evaluation_ladder.csv", index=False)

    # 2B. Study-level pathogen source vs prevalence & foreignness confounding table
    df_real_sid = df_bind[~df_bind["study_id"].astype(str).str.startswith("COHORT_UNMAPPED")].copy()
    df_real_sid["source_category"] = [classify_source(s, c) for s, c in zip(df_real_sid["source_organism"], df_real_sid["cohort"])]
    st_rows = []
    for sid, grp in df_real_sid.groupby("study_id"):
        if len(grp) >= 15:
            y_g = grp["label"].values
            has_both = (y_g.sum() >= 5) and ((len(y_g) - y_g.sum()) >= 5)
            st_rows.append({
                "study_id": sid,
                "split_role": grp["split_role"].iloc[0],
                "cohort": grp["cohort"].iloc[0],
                "source_category": grp["source_category"].mode().iloc[0],
                "n_binders": len(grp),
                "pos_rate": round(float(y_g.mean()), 4),
                "mean_foreignness_b62": round(float(grp["foreignness_b62"].mean()), 4),
                "within_study_mhcflurry_auroc": round(float(roc_auc_score(y_g, grp["mhcflurry_presentation"].values)), 4) if has_both else np.nan,
                "within_study_foreignness_auroc": round(float(roc_auc_score(y_g, grp["foreignness_b62"].values)), 4) if has_both else np.nan,
            })
    df_st_conf = pd.DataFrame(st_rows).sort_values("n_binders", ascending=False)
    df_st_conf.to_csv(RESULTS_DIR / "R2_T1b_study_source_prevalence_confounding.csv", index=False)

    # 3. REVIEW_R2 F5: LOO-Allele with Host-Only baseline
    df_loo = pd.read_csv(RESULTS_DIR / "R1_E3c_leave_one_allele_out_generalization.csv")
    host_loo_aucs = []
    for al in df_loo["Held_Out_Allele"]:
        sub = df_dev[df_dev["mhc"] == al].reset_index(drop=True)
        # Mean within-cohort AUROC matching R1_E3c definition
        c_aucs = []
        for _, cg in sub.groupby("cohort"):
            yc = cg["label"].values
            if len(yc) >= 15 and yc.sum() >= 3 and (len(yc) - yc.sum()) >= 3:
                c_aucs.append(float(roc_auc_score(yc, cg["mhcflurry_presentation"].values)))
        if not c_aucs:
            c_aucs = [float(roc_auc_score(sub["label"].values, sub["mhcflurry_presentation"].values))]
        host_loo_aucs.append(round(float(np.mean(c_aucs)), 4))
    df_loo["Host_Only_MHCflurry_LOO_AUROC"] = host_loo_aucs
    df_loo["Delta_OutwardShield_vs_HostOnly"] = (df_loo["OutwardShield_LOO_AUROC"] - df_loo["Host_Only_MHCflurry_LOO_AUROC"]).round(4)
    df_loo.to_csv(RESULTS_DIR / "R2_E3c_loo_allele_with_host_only.csv", index=False)

    # 4. REVIEW_R2 F1 & §4.3 & §4.7: Intercept-Decoupled Probability Calibration on Frozen Held-Out (R1_E5)
    df_e5 = pd.read_csv(RESULTS_DIR / "R1_E5_frozen_heldout_calibrated_predictions.csv")
    y_ho = df_e5["label"].values.astype(int)
    # Fit DEV univariate slope & base intercept on DEV (zero held-out leakage!)
    z_host_dev = logit(np.clip(df_dev["mhcflurry_presentation"].values, 1e-4, 1.0 - 1e-4))
    lr_host_dev = LogisticRegression(C=1.0).fit(z_host_dev[:, None], df_dev["label"].values)
    pi_dev = float(df_dev["label"].mean())

    z_host_ho = logit(np.clip(df_e5["mhcflurry_presentation"].values, 1e-4, 1.0 - 1e-4))
    s_pep_ho = df_e5["outwardshield_pep_logit"].values.astype(np.float64)

    # Deployable Intercept-Decoupled Calibration:
    # (a0) Zero-oracle DEV assay-modality prior (uses ONLY training DEV cohort prevalence, zero held-out labels!)
    dev_coh_prev = df_dev.groupby("cohort")["label"].mean().to_dict()
    off_dev_mod = np.array([logit(dev_coh_prev[c]) - logit(pi_dev) for c in df_e5["cohort"]])
    prob_host_zero_oracle_mod = expit(lr_host_dev.decision_function(z_host_ho[:, None]) + off_dev_mod)

    # Intercept-recalibrated slope (Steyerberg / Van Calster: y ~ alpha_cohort + beta * score, REVIEW_R2 §4.3)
    X_coh = pd.get_dummies(df_e5["cohort"], drop_first=False).values.astype(float)
    lp_host_raw = lr_host_dev.decision_function(z_host_ho[:, None])
    slope_host_after_intercept = float(
        LogisticRegression(C=1e6, fit_intercept=False).fit(np.column_stack([X_coh, lp_host_raw]), y_ho).coef_[0, -1]
    )
    lp_eb_raw = logit(np.clip(df_e5["outwardshield_cal_prob"].values, 1e-6, 1.0 - 1e-6))
    slope_eb_after_intercept = float(
        LogisticRegression(C=1e6, fit_intercept=False).fit(np.column_stack([X_coh, lp_eb_raw]), y_ho).coef_[0, -1]
    )
    slope_pep_after_intercept = float(
        LogisticRegression(C=1e6, fit_intercept=False).fit(np.column_stack([X_coh, s_pep_ho]), y_ho).coef_[0, -1]
    )

    # (a) Global target prevalence offset (Saerens-Latinne-Decaestecker Bayes prior shift: alpha_shift = logit(pi_target) - logit(pi_dev))
    pi_ho_global = float(y_ho.mean())
    shift_global = float(logit(pi_ho_global) - logit(pi_dev))
    prob_host_decoupled_global = expit(lr_host_dev.decision_function(z_host_ho[:, None]) + shift_global)

    # (b) Assay/Cohort-level target prevalence intercept (user supplies expected assay hit rate pi_assay; zero feature refitting!)
    assay_prev_offset = np.array([
        logit(np.clip(df_e5.loc[df_e5["cohort"] == c, "label"].mean(), 0.05, 0.95)) - logit(pi_dev)
        for c in df_e5["cohort"]
    ])
    prob_host_decoupled_assay = expit(lr_host_dev.decision_function(z_host_ho[:, None]) + assay_prev_offset)
    # Center s_pep_ho to match DEV prevalence + assay intercept
    s_pep_centered = s_pep_ho - float(np.mean(s_pep_ho)) + float(logit(pi_dev))
    prob_pep_decoupled_assay = expit(s_pep_centered + assay_prev_offset)

    df_e5["host_only_pres_logit"] = np.round(z_host_ho, 5)
    df_e5["pep_logit_ranking_score"] = np.round(s_pep_ho, 5)
    df_e5["legacy_eb_prior_prob"] = np.round(df_e5["outwardshield_cal_prob"].values, 5)
    df_e5["zero_oracle_dev_modality_host_prob"] = np.round(prob_host_zero_oracle_mod, 5)
    df_e5["intercept_decoupled_host_prob"] = np.round(prob_host_decoupled_global, 5)
    df_e5["assay_intercept_decoupled_host_prob"] = np.round(prob_host_decoupled_assay, 5)
    df_e5["assay_intercept_decoupled_pep_prob"] = np.round(prob_pep_decoupled_assay, 5)
    df_e5.to_csv(RESULTS_DIR / "R1_E5_frozen_heldout_calibrated_predictions.csv", index=False)

    cal_summary = {
        "intercept_adjusted_slopes": {
            "host_only_mhcflurry_slope": round(slope_host_after_intercept, 4),
            "pep_logit_slope": round(slope_pep_after_intercept, 4),
            "legacy_eb_prior_slope": round(slope_eb_after_intercept, 4),
        }
    }
    all_bins = []
    for tag, pr in [
        ("Legacy_EB_Prior_Prob", df_e5["legacy_eb_prior_prob"].values),
        ("Uncalibrated_DEV_Prior_Host_Prob", expit(lr_host_dev.decision_function(z_host_ho[:, None]))),
        ("Zero_Oracle_DEV_Assay_Prior_Host_Prob", prob_host_zero_oracle_mod),
        ("Global_Intercept_Decoupled_Host_Prob", prob_host_decoupled_global),
        ("Assay_Intercept_Decoupled_Host_Prob", prob_host_decoupled_assay),
        ("Assay_Intercept_Decoupled_PepLogit_Prob", prob_pep_decoupled_assay),
    ]:
        m_d, b_d = compute_ece_and_bins(y_ho, pr, tag)
        cal_summary[tag] = m_d
        all_bins.extend(b_d)
    pd.DataFrame(all_bins).to_csv(RESULTS_DIR / "R2_calibration_reliability_bins.csv", index=False)

    # Deduplicated held-out cohort-weighted & pooled summary (REVIEW_R2 F1/F2 check)
    df_e5_dedup = df_e5.drop_duplicates(subset=["mhc", "pep"]).reset_index(drop=True)
    y_ded = df_e5_dedup["label"].values
    ho_cw_complen, ho_uw_complen, _, _, _ = weighted_within_strata_auroc(df_e5, df_e5["comp_len_logit"].values, ["cohort"], 20, 5)
    ho_cw_host, ho_uw_host, ho_cw_host_ci, _, _ = weighted_within_strata_auroc(df_e5, df_e5["mhcflurry_presentation"].values, ["cohort"], 20, 5)
    ho_cw_munis, ho_uw_munis, ho_cw_munis_ci, _, _ = weighted_within_strata_auroc(df_e5, df_e5["munis"].values, ["cohort"], 20, 5)
    ho_cw_pep, ho_uw_pep, ho_cw_pep_ci, _, _ = weighted_within_strata_auroc(df_e5, df_e5["outwardshield_pep_logit"].values, ["cohort"], 20, 5)
    ho_cw_eb, _, _, _, _ = weighted_within_strata_auroc(df_e5, df_e5["legacy_eb_prior_prob"].values, ["cohort"], 20, 5)

    # MUNIS Host+Peptide cohort-weighted from R1_E4 HELD_OUT_STUDY_FROZEN
    df_e4 = pd.read_csv(RESULTS_DIR / "R1_E4_all_hosts_dev_and_frozen_heldout.csv")
    e4_ho_munis = df_e4[(df_e4["Split"] == "HELD_OUT_STUDY_FROZEN") & (df_e4["Host_Predictor"] == "Official MIT MUNIS (2025)")]
    ho_cw_munis_plus_pep = float(np.sum(e4_ho_munis["OutwardShield_AUROC"] * e4_ho_munis["N_Exp_Binders"]) / np.sum(e4_ho_munis["N_Exp_Binders"]))

    # Paired study-cluster bootstrap 95% CI on cohort-weighted delta (Host+Peptide minus Host-Only) on n=769
    def paired_cohort_weighted_delta_ci(df_sub: pd.DataFrame, s_comp: np.ndarray, s_host: np.ndarray) -> tuple[float, tuple[float, float]]:
        def eval_cw(d_f, sc):
            aucs, ns = [], []
            for _, g in d_f.groupby("cohort"):
                yg = g["label"].values
                if 0 < yg.sum() < len(yg):
                    aucs.append(float(roc_auc_score(yg, sc[g.index.values])))
                    ns.append(len(yg))
            return float(np.sum(np.array(aucs) * np.array(ns)) / np.sum(ns))
        pt = eval_cw(df_sub, s_comp) - eval_cw(df_sub, s_host)
        rng = np.random.default_rng(42)
        sids = df_sub["study_id"].astype(str).values
        u_sids = np.unique(sids)
        s_map = {s: np.where(sids == s)[0] for s in u_sids}
        deltas = []
        for _ in range(2000):
            ch = rng.choice(u_sids, size=len(u_sids), replace=True)
            b_idx = np.concatenate([s_map[s] for s in ch])
            bdf = df_sub.iloc[b_idx].reset_index(drop=True)
            try:
                d_b = eval_cw(bdf, s_comp[b_idx]) - eval_cw(bdf, s_host[b_idx])
                if not np.isnan(d_b):
                    deltas.append(d_b)
            except Exception:
                pass
        return pt, (float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5)))

    d_flurry_769, ci_flurry_769 = paired_cohort_weighted_delta_ci(df_e5, df_e5["outwardshield_pep_logit"].values, df_e5["mhcflurry_presentation"].values)
    ded_cw_complen, _, _, _, _ = weighted_within_strata_auroc(df_e5_dedup, df_e5_dedup["comp_len_logit"].values, ["cohort"], 15, 3)
    ded_cw_host, _, _, _, _ = weighted_within_strata_auroc(df_e5_dedup, df_e5_dedup["mhcflurry_presentation"].values, ["cohort"], 15, 3)
    ded_cw_pep, _, _, _, _ = weighted_within_strata_auroc(df_e5_dedup, df_e5_dedup["outwardshield_pep_logit"].values, ["cohort"], 15, 3)
    d_flurry_631, ci_flurry_631 = paired_cohort_weighted_delta_ci(df_e5_dedup, df_e5_dedup["outwardshield_pep_logit"].values, df_e5_dedup["mhcflurry_presentation"].values)

    # 5. REVIEW_R2 F6 & §4.5: Within-Study Statistical Power Analysis
    p_rows = []
    for r_corr in (0.88, 0.92, 0.95):
        for prev in (0.35, 0.50):
            for delta in (0.005, 0.010, 0.015, 0.020, 0.030, 0.050):
                pwr_1259 = paired_hanley_mcneil_power(0.673, delta, 1259, prev, r_corr)
                pwr_2188 = paired_hanley_mcneil_power(0.673, delta, 2188, prev, r_corr)
                # Binary search minimum N for 80% power
                lo, hi = 50, 200000
                while lo < hi:
                    mid = (lo + hi) // 2
                    if paired_hanley_mcneil_power(0.673, delta, mid, prev, r_corr) >= 0.80:
                        hi = mid
                    else:
                        lo = mid + 1
                p_rows.append({
                    "Baseline_Host_AUROC": 0.673,
                    "Score_Correlation_r": r_corr,
                    "Prevalence_pi": prev,
                    "Target_Delta_AUROC": delta,
                    "Power_at_N1259": round(pwr_1259, 4),
                    "Power_at_N2188": round(pwr_2188, 4),
                    "Required_N_for_80pct_Power": lo,
                })
    pd.DataFrame(p_rows).to_csv(RESULTS_DIR / "R2_power_analysis_within_study_auroc.csv", index=False)

    # 6. REVIEW_R2 F7: T1 PTM modification-class confounding breakdown
    t1 = pd.read_csv(RESULTS_DIR / "T1_paired_wt_vs_ptm_within_pmid.csv")
    tc_wtpos = t1[(t1["assay_layer"] == "TCell_Recognition") & (t1["wt_label"] == 1)].copy()
    tc_wtpos["zone_group"] = np.where(tc_wtpos["structural_zone"] == "Pure_Central_TCR_Bulge", "Central_Bulge", "Anchor_or_Auxiliary")
    ptm_mod_rows = []
    for mod_name, mgrp in tc_wtpos.groupby("e_modification"):
        b_sub = mgrp[mgrp["zone_group"] == "Central_Bulge"]
        a_sub = mgrp[mgrp["zone_group"] == "Anchor_or_Auxiliary"]
        ptm_mod_rows.append({
            "Modification_Type": mod_name,
            "Is_Redox_RNS": bool(mgrp["is_redox_rns_family"].iloc[0]),
            "Bulge_WTpos_Pairs": len(b_sub),
            "Bulge_Lost_TCell": int(b_sub["abrogated_wt_pos_to_ptm_neg"].sum()),
            "Bulge_Unique_PMIDs": int(b_sub["pubmed_id"].nunique()) if "pubmed_id" in b_sub.columns else (int(b_sub["pmid"].nunique()) if "pmid" in b_sub.columns else 0),
            "AnchorAux_WTpos_Pairs": len(a_sub),
            "AnchorAux_Lost_TCell": int(a_sub["abrogated_wt_pos_to_ptm_neg"].sum()),
        })
    pd.DataFrame(ptm_mod_rows).sort_values("Bulge_WTpos_Pairs", ascending=False).to_csv(
        RESULTS_DIR / "R2_T6_ptm_by_mod_class_confounding.csv", index=False
    )

    r2_master = {
        "four_tier_dev_ladder": t1_rows,
        "heldout_frozen_cohort_weighted": {
            "n_rows": len(df_e5),
            "n_dedup": len(df_e5_dedup),
            "complen_auroc": round(ho_cw_complen, 4),
            "complen_unweighted_auroc": round(ho_uw_complen, 4),
            "mhcflurry_pres_auroc": round(ho_cw_host, 4),
            "mhcflurry_pres_unweighted_auroc": round(ho_uw_host, 4),
            "mhcflurry_pres_ci95": [round(ho_cw_host_ci[0], 4), round(ho_cw_host_ci[1], 4)],
            "mit_munis_auroc": round(ho_cw_munis, 4),
            "mit_munis_ci95": [round(ho_cw_munis_ci[0], 4), round(ho_cw_munis_ci[1], 4)],
            "mit_munis_plus_pep_auroc": round(ho_cw_munis_plus_pep, 4),
            "delta_munis_plus_pep_vs_munis": round(ho_cw_munis_plus_pep - ho_cw_munis, 4),
            "pep_logit_auroc": round(ho_cw_pep, 4),
            "pep_logit_unweighted_auroc": round(ho_uw_pep, 4),
            "pep_logit_ci95": [round(ho_cw_pep_ci[0], 4), round(ho_cw_pep_ci[1], 4)],
            "delta_pep_vs_flurry_cw": round(d_flurry_769, 4),
            "delta_pep_vs_flurry_cw_ci95": [round(ci_flurry_769[0], 4), round(ci_flurry_769[1], 4)],
            "dedup_cw_complen_auroc": round(ded_cw_complen, 4),
            "dedup_cw_host_flurry_auroc": round(ded_cw_host, 4),
            "dedup_cw_pep_logit_auroc": round(ded_cw_pep, 4),
            "dedup_cw_delta_pep_vs_flurry": round(d_flurry_631, 4),
            "dedup_cw_delta_ci95": [round(ci_flurry_631[0], 4), round(ci_flurry_631[1], 4)],
            "legacy_eb_cal_prob_cohort_weighted_auroc": round(ho_cw_eb, 4),
            "legacy_eb_cal_prob_pooled_dedup_auroc": round(float(roc_auc_score(y_ded, df_e5_dedup["legacy_eb_prior_prob"].values)), 4),
            "global_intercept_decoupled_host_pooled_dedup_auroc": round(float(roc_auc_score(y_ded, df_e5_dedup["intercept_decoupled_host_prob"].values)), 4),
        },
        "loo_allele_means": {
            "host_only_mhcflurry_mean": round(float(df_loo["Host_Only_MHCflurry_LOO_AUROC"].mean()), 4),
            "complen_mean": round(float(df_loo["CompLen_Baseline_LOO_AUROC"].mean()), 4),
            "outwardshield_mean": round(float(df_loo["OutwardShield_LOO_AUROC"].mean()), 4),
            "delta_outwardshield_vs_host_only_mean": round(float(df_loo["Delta_OutwardShield_vs_HostOnly"].mean()), 4),
        },
        "calibration_variants_frozen_heldout": cal_summary,
    }
    (RESULTS_DIR / "R2_master_summary.json").write_text(json.dumps(r2_master, indent=2), encoding="utf-8")
    print("[DONE] Wrote R2_master_summary.json and all R2 CSV tables.")


if __name__ == "__main__":
    main()
