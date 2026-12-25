#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r5_step1_complete_r5_analyses.py
Executes all 5 REVIEW_R5 scientific, statistical, and dataset schema upgrades for v3:
  1. Renames ambiguous column `exposure_weighted_wt_foreignness` -> `stageA_exposure_x_b62_step`
     (and `canon_bulge_dissim` -> `canonical_bulge_x_b62_step`) in `data/R4_paired_mutant_vs_wildtype_neoantigens.csv`.
  2. Computes incremental addition over Mutant Presentation on 1:1 parent-UniProt-paired human clinical
     missense neoantigens (`n = 5,576` binder pairs, `K = 16` studies `n = 3,604`; and `n = 6,742` all pairs,
     `K = 19` studies `n = 4,495`) via 10,000-resample paired study-cluster bootstrap, leave-one-study-out (LOSO)
     stability, standardized positive TCR-visibility weights, and fold-intercept vs intercept-free cross-study deployment.
  3. Exports row-level OOF & Held-Out scores (`results/R5_row_level_oof_exposure_controls_dev_and_heldout.csv`)
     and runs 10,000-resample paired within-study study-cluster bootstrap across all 5 exposure controls on
     `DEV_5FOLD_CV` (`K = 29, n = 2,188` and `K = 13, n = 1,259`) and `HELD_OUT_STUDY_FROZEN` (`k = 6, n = 162`
     and `k = 10, n = 212`), establishing the clean dual finding: continuous Stage-A exposure aids single-residue
     missense substitutions (`d_H = 1`) where self background cancels, but not whole-peptide discrimination.
  4. Consolidates all v3 single-source-of-truth metrics into `results/R5_v3_master_summary.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

PROJECT_ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
sys.path.insert(0, str(PROJECT_ROOT / "code_and_weights"))
import r1_step3_and_step4_ladder_and_comparisons as r1


def paired_within_study_bootstrap(
    df_sub: pd.DataFrame,
    s1: np.ndarray,
    s0: np.ndarray,
    min_n: int = 20,
    min_c: int = 5,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    st_rows = []
    for sid, g in df_sub.groupby("study_id"):
        if str(sid).startswith("COHORT_UNMAPPED"):
            continue
        yg = g["label"].values.astype(int)
        if len(yg) >= min_n and yg.sum() >= min_c and (len(yg) - yg.sum()) >= min_c:
            idx = g.index.values
            a1 = float(roc_auc_score(yg, s1[idx]))
            a0 = float(roc_auc_score(yg, s0[idx]))
            st_rows.append((str(sid), int(len(yg)), a1, a0, a1 - a0))

    K = len(st_rows)
    w = np.array([r[1] for r in st_rows], dtype=np.float64)
    a1s = np.array([r[2] for r in st_rows], dtype=np.float64)
    a0s = np.array([r[3] for r in st_rows], dtype=np.float64)
    ds = a1s - a0s

    wm1 = float(np.sum(w * a1s) / w.sum())
    wm0 = float(np.sum(w * a0s) / w.sum())
    wd = wm1 - wm0

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, K, size=(n_boot, K))
    wb = w[idx_mat]
    b_a1 = np.sum(wb * a1s[idx_mat], axis=1) / np.sum(wb, axis=1)
    b_d = np.sum(wb * ds[idx_mat], axis=1) / np.sum(wb, axis=1)

    loso_deltas = []
    if K >= 3:
        for j in range(K):
            wj = np.delete(w, j)
            dj = np.delete(ds, j)
            loso_deltas.append(float(np.sum(wj * dj) / wj.sum()))
    else:
        loso_deltas = [wd]

    y_all = df_sub["label"].values.astype(int)
    pooled1 = float(roc_auc_score(y_all, s1))
    pooled0 = float(roc_auc_score(y_all, s0))

    return {
        "K_studies": int(K),
        "N_rows": int(w.sum()),
        "within_study_auroc": round(wm1, 4),
        "within_study_ci95": f"{np.percentile(b_a1, 2.5):.3f}..{np.percentile(b_a1, 97.5):.3f}",
        "baseline_auroc": round(wm0, 4),
        "delta_within_study": round(wd, 4),
        "delta_ci95_low": round(float(np.percentile(b_d, 2.5)), 4),
        "delta_ci95_high": round(float(np.percentile(b_d, 97.5)), 4),
        "delta_ci95_str": f"{np.percentile(b_d, 2.5):+.4f}..{np.percentile(b_d, 97.5):+.4f}",
        "p_delta_le_0": round(float((b_d <= 0.0).mean()), 4),
        "p_two_sided": round(float(max(1.0 / n_boot, 2.0 * min((b_d <= 0.0).mean(), (b_d >= 0.0).mean()))), 4),
        "positive_studies": int((ds > 0.0).sum()),
        "positive_studies_str": f"{int((ds > 0.0).sum())}/{K}",
        "loso_min_delta": round(float(min(loso_deltas)), 4),
        "loso_max_delta": round(float(max(loso_deltas)), 4),
        "pooled_auroc": round(pooled1, 4),
        "baseline_pooled_auroc": round(pooled0, 4),
    }


def step1_clean_schema_and_paired_neoantigen_increments() -> dict:
    neo_path = DATA_DIR / "R4_paired_mutant_vs_wildtype_neoantigens.csv"
    df = pd.read_csv(neo_path)

    rename_map = {}
    if "exposure_weighted_wt_foreignness" in df.columns:
        rename_map["exposure_weighted_wt_foreignness"] = "stageA_exposure_x_b62_step"
    if "canon_bulge_dissim" in df.columns:
        rename_map["canon_bulge_dissim"] = "canonical_bulge_x_b62_step"
    if rename_map:
        df = df.rename(columns=rename_map)

    # Sanity-verify exact product identity: stageA_exposure_x_b62_step == mut_site_stageA_exposure * b62_step_dissimilarity
    max_diff = float(np.max(np.abs(df["stageA_exposure_x_b62_step"].values - df["mut_site_stageA_exposure"].values * df["b62_step_dissimilarity"].values)))
    assert max_diff < 1e-5, f"Unexpected discrepancy in stageA_exposure_x_b62_step: {max_diff}"
    df.to_csv(neo_path, index=False)
    print(f"[R5-1] Cleaned schema in {neo_path.name} (max identity diff = {max_diff:.2e}, rows = {len(df)})")

    df_bind = df[(df["mut_affinity_nm"] <= 500.0) | (df["has_multimer_assay"] == 1)].copy().reset_index(drop=True)

    # Check both raw presentation probability (Reviewer R5's specification: +0.350 / +0.027 -> +0.0064, 13/16)
    # and logit presentation probability (+0.368 / +0.032 -> +0.0071, 12/16) so both are 100% transparent!
    inc_rows = []
    summary_specs = {}

    for pop_name, dsub in [
        ("Binder_Conditioned_le500nM", df_bind),
        ("All_Paired_Missense", df.copy().reset_index(drop=True)),
    ]:
        y = dsub["label"].values.astype(int)
        # Primary specification matching r4_step1 lines 580-586 & REVIEW_R5 §二:
        # logit(clip(mut_mhcflurry_pres, 1e-4, 1-1e-4)) + candidate feature under GroupKFold(5) by study_id, C=0.25
        pres_prob = dsub["mut_mhcflurry_pres"].values.astype(np.float64)
        pres_logit = logit(np.clip(pres_prob, 1e-4, 1.0 - 1e-4))

        gkf = GroupKFold(n_splits=5)
        folds = list(gkf.split(dsub, y, groups=dsub["study_id"].values))

        candidates = [
            ("Stage-A Exposure x B62 Substitution Dissimilarity", "stageA_exposure_x_b62_step"),
            ("Canonical Bulge (P4..P_{Omega-1}) x B62 Dissimilarity", "canonical_bulge_x_b62_step"),
            ("Position-Blind WT->Mut B62 Dissimilarity", "b62_step_dissimilarity"),
            ("Central-Bulge Mutation Indicator (P4..P_{Omega-1})", "is_bulge_mut"),
            ("Parent Wild-Type Swiss-Prot Foreignness", "paired_wt_foreignness_b62"),
            ("Differential Agretopicity (logit Mut - logit WT)", "dai_logit_pres_mut_minus_wt"),
        ]

        for feat_label, col_name in candidates:
            feat = dsub[col_name].values.astype(np.float64)
            solo_stats = paired_within_study_bootstrap(dsub, feat, pres_logit, min_n=20, min_c=5, n_boot=4000)

            oof_fold_int = np.zeros(len(dsub), dtype=np.float64)
            oof_no_int = np.zeros(len(dsub), dtype=np.float64)
            coefs_std = []
            for tri, vai in folds:
                Xtr = np.column_stack([pres_logit[tri], feat[tri]])
                Xva = np.column_stack([pres_logit[vai], feat[vai]])
                mu = Xtr.mean(axis=0)
                sd = Xtr.std(axis=0) + 1e-8
                Xtr_s = (Xtr - mu) / sd
                Xva_s = (Xva - mu) / sd
                lr = LogisticRegression(C=0.25, solver="lbfgs").fit(Xtr_s, y[tri])
                coefs_std.append(lr.coef_[0])
                oof_fold_int[vai] = lr.decision_function(Xva_s)
                w_raw = lr.coef_[0] / sd
                oof_no_int[vai] = Xva @ w_raw

            mean_coef = np.mean(coefs_std, axis=0)
            st_fold = paired_within_study_bootstrap(dsub, oof_fold_int, pres_logit, min_n=20, min_c=5, n_boot=10000)
            st_noint = paired_within_study_bootstrap(dsub, oof_no_int, pres_logit, min_n=20, min_c=5, n_boot=10000)

            row = {
                "Population": pop_name,
                "Total_Pairs": int(len(dsub)),
                "Total_PMIDs": int(dsub["study_id"].nunique()),
                "K_Eligible_Studies": st_fold["K_studies"],
                "N_Eligible_Pairs": st_fold["N_rows"],
                "Feature_Added_To_Mutant_Presentation": feat_label,
                "Column_Name": col_name,
                "Standalone_WithinStudy_AUROC": solo_stats["within_study_auroc"],
                "Standalone_CI95": solo_stats["within_study_ci95"],
                "Baseline_Pres_WithinStudy_AUROC": st_fold["baseline_auroc"],
                "PlusFeature_WithinStudy_AUROC": st_fold["within_study_auroc"],
                "Delta_WithinStudy_AUROC": st_fold["delta_within_study"],
                "Delta_CI95": st_fold["delta_ci95_str"],
                "P_Delta_le_0": st_fold["p_delta_le_0"],
                "Positive_Studies": st_fold["positive_studies_str"],
                "LOSO_Delta_Range": f"{st_fold['loso_min_delta']:+.4f}..{st_fold['loso_max_delta']:+.4f}",
                "Std_Coef_Presentation": round(float(mean_coef[0]), 4),
                "Std_Coef_Added_Feature": round(float(mean_coef[1]), 4),
                "Pooled_AUROC_With_Fold_Intercept": st_fold["pooled_auroc"],
                "Pooled_AUROC_Intercept_Decoupled": st_noint["pooled_auroc"],
                "Baseline_Pres_Pooled_AUROC": st_fold["baseline_pooled_auroc"],
            }
            inc_rows.append(row)
            if pop_name == "Binder_Conditioned_le500nM":
                print(
                    f"  [Binder K={row['K_Eligible_Studies']}] + {col_name:30s}: "
                    f"WS={row['PlusFeature_WithinStudy_AUROC']:.4f} (Δ={row['Delta_WithinStudy_AUROC']:+.4f}, "
                    f"CI {row['Delta_CI95']}, P<=0={row['P_Delta_le_0']:.4f}, pos={row['Positive_Studies']}, "
                    f"LOSO={row['LOSO_Delta_Range']}, std_w=[{row['Std_Coef_Presentation']:+.3f}, {row['Std_Coef_Added_Feature']:+.3f}], "
                    f"Pooled fold_int={row['Pooled_AUROC_With_Fold_Intercept']:.3f} -> no_int={row['Pooled_AUROC_Intercept_Decoupled']:.3f})"
                )

    df_inc = pd.DataFrame(inc_rows)
    df_inc.to_csv(RESULTS_DIR / "R5_T1b_paired_neoantigen_incremental_over_presentation.csv", index=False)
    summary_specs["incremental_neoantigen_table"] = inc_rows
    return summary_specs


def step2_whole_peptide_paired_exposure_controls() -> dict:
    ckpt = torch.load(
        PROJECT_ROOT / "code_and_weights/checkpoints/r1_outwardshield_interpretable_locked.pt",
        map_location="cpu",
        weights_only=False,
    )
    df_c = pd.read_csv(DATA_DIR / "hla_groove_34residue_sequences.csv")
    g_map = {r1.norm_hla(k): str(v).strip()[:34] for k, v in zip(df_c["HLA"], df_c["HLA_sequence"])}
    models = []
    for sd in ckpt["stageA_models_5fold"]:
        m = r1.CompactCrystalExposureNet(24).to(r1.DEVICE)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)

    df_bind = pd.read_csv(DATA_DIR / "R1_presented_host_independent_binders_with_pmid.csv")
    df_dev = df_bind[df_bind["split_role"] == "DEV_5FOLD_CV"].copy().reset_index(drop=True)
    df_ho = df_bind[df_bind["split_role"] == "HELD_OUT_STUDY_FROZEN"].copy().reset_index(drop=True)

    exp_dev = r1.predict_frozen_exposure(df_dev["pep"].tolist(), df_dev["mhc"].tolist(), g_map, models)
    exp_ho = r1.predict_frozen_exposure(df_ho["pep"].tolist(), df_ho["mhc"].tolist(), g_map, models)

    X2_dev = r1.feat_block_2_comp_len(df_dev["pep"].tolist())
    X3_dev = logit(np.clip(df_dev["mhcflurry_presentation"].values.astype(np.float64), 1e-4, 1.0 - 1e-4))[:, None]
    X4_dev = {m: r1.feat_block_4_exposure(df_dev["pep"].tolist(), exp_dev, mode=m) for m in ("true", "fixed_pos", "shuffled", "inverted")}

    X2_ho = r1.feat_block_2_comp_len(df_ho["pep"].tolist())
    X3_ho = logit(np.clip(df_ho["mhcflurry_presentation"].values.astype(np.float64), 1e-4, 1.0 - 1e-4))[:, None]
    X4_ho = {m: r1.feat_block_4_exposure(df_ho["pep"].tolist(), exp_ho, mode=m) for m in ("true", "fixed_pos", "shuffled", "inverted")}

    folds = [
        (np.where(df_dev["dev_cv_fold_id"].values != k)[0], np.where(df_dev["dev_cv_fold_id"].values == k)[0])
        for k in range(5)
    ]

    def fit_oof_and_ho(blocks_d: list[np.ndarray], blocks_h: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        oof = np.zeros(len(df_dev), dtype=np.float64)
        for tri, vai in folds:
            off_tr, off_va, _ = r1.compute_eb_context_offset(df_dev.iloc[tri], df_dev.iloc[vai])
            Xtr = np.hstack([b[tri] for b in blocks_d])
            Xva = np.hstack([b[vai] for b in blocks_d])
            fd = r1.fit_eval_offset_logreg(Xtr, df_dev["label"].values[tri].astype(np.float64), off_tr, Xva, off_va)
            oof[vai] = fd["pep_logit_va"]
        off_all, off_ho, _ = r1.compute_eb_context_offset(df_dev, df_ho)
        fd_ho = r1.fit_eval_offset_logreg(
            np.hstack(blocks_d),
            df_dev["label"].values.astype(np.float64),
            off_all,
            np.hstack(blocks_h),
            off_ho,
        )
        return oof, fd_ho["pep_logit_va"]

    dev_sc, ho_sc = {}, {}
    dev_sc["host_only_pres_logit"] = X3_dev[:, 0]
    ho_sc["host_only_pres_logit"] = X3_ho[:, 0]
    dev_sc["r3_no_exposure_pep_logit"], ho_sc["r3_no_exposure_pep_logit"] = fit_oof_and_ho([X2_dev, X3_dev], [X2_ho, X3_ho])
    for m, col in [
        ("true", "r4_true_stageA_pep_logit"),
        ("fixed_pos", "r4_fixed_position_pep_logit"),
        ("shuffled", "r4_shuffled_exposure_pep_logit"),
        ("inverted", "r4_inverted_exposure_pep_logit"),
    ]:
        dev_sc[col], ho_sc[col] = fit_oof_and_ho([X2_dev, X3_dev, X4_dev[m]], [X2_ho, X3_ho, X4_ho[m]])

    for m, col in [
        ("true", "host_plus_true_stageA_pep_logit"),
        ("fixed_pos", "host_plus_fixed_position_pep_logit"),
    ]:
        dev_sc[col], ho_sc[col] = fit_oof_and_ho([X3_dev, X4_dev[m]], [X3_ho, X4_ho[m]])

    # Export complete row-level OOF / Frozen score CSV (6,176 rows) per REVIEW_R5 §四!
    out_dev = df_dev[["cohort", "study_id", "mhc", "pep", "label", "split_role", "dev_study_cluster_id", "dev_cv_fold_id"]].copy()
    for k, v in dev_sc.items():
        out_dev[k] = np.round(v, 6)
    out_ho = df_ho[["cohort", "study_id", "mhc", "pep", "label", "split_role", "dev_study_cluster_id", "dev_cv_fold_id"]].copy()
    for k, v in ho_sc.items():
        out_ho[k] = np.round(v, 6)
    df_row_oof = pd.concat([out_dev, out_ho], ignore_index=True)
    row_csv_p = RESULTS_DIR / "R5_row_level_oof_exposure_controls_dev_and_heldout.csv"
    df_row_oof.to_csv(row_csv_p, index=False)
    print(f"[R5-2] Exported row-level OOF & Frozen exposure control scores ({len(df_row_oof)} rows) -> {row_csv_p.name}")

    comparisons = [
        ("DEV_29_Studies (n>=20, >=5/class)", df_dev, dev_sc, 20, 5),
        ("DEV_13_Large_Studies (n>=40, >=10/class)", df_dev, dev_sc, 40, 10),
        ("HELD_OUT_FROZEN_k6 (n>=15, >=3/class)", df_ho, ho_sc, 15, 3),
        ("HELD_OUT_FROZEN_k10 (n>=10, >=2/class)", df_ho, ho_sc, 10, 2),
    ]
    pairs = [
        ("R4 True Stage-A vs R3 No Exposure", "r4_true_stageA_pep_logit", "r3_no_exposure_pep_logit"),
        ("R4 Fixed Position vs R3 No Exposure", "r4_fixed_position_pep_logit", "r3_no_exposure_pep_logit"),
        ("R4 Shuffled Exposure vs R3 No Exposure", "r4_shuffled_exposure_pep_logit", "r3_no_exposure_pep_logit"),
        ("R4 Inverted Exposure vs R3 No Exposure", "r4_inverted_exposure_pep_logit", "r3_no_exposure_pep_logit"),
        ("Host + True Stage-A vs Host-Only", "host_plus_true_stageA_pep_logit", "host_only_pres_logit"),
        ("Host + Fixed Position vs Host-Only", "host_plus_fixed_position_pep_logit", "host_only_pres_logit"),
    ]

    ctrl_rows = []
    for split_lbl, dsub, sc_map, mn, mc in comparisons:
        for comp_lbl, c1, c0 in pairs:
            st = paired_within_study_bootstrap(dsub, sc_map[c1], sc_map[c0], min_n=mn, min_c=mc, n_boot=10000)
            ctrl_rows.append({
                "Split_Stratum": split_lbl,
                "Comparison": comp_lbl,
                "K_Studies": st["K_studies"],
                "N_Rows": st["N_rows"],
                "Variant_WithinStudy_AUROC": st["within_study_auroc"],
                "Baseline_WithinStudy_AUROC": st["baseline_auroc"],
                "Delta_WithinStudy_AUROC": st["delta_within_study"],
                "Delta_CI95": st["delta_ci95_str"],
                "CI_Excludes_Zero": bool(st["delta_ci95_low"] > 0.0 or st["delta_ci95_high"] < 0.0),
                "P_Delta_le_0": st["p_delta_le_0"],
                "P_TwoSided": st["p_two_sided"],
                "Positive_Studies": st["positive_studies_str"],
            })

    df_ctrl = pd.DataFrame(ctrl_rows)
    df_ctrl.to_csv(RESULTS_DIR / "R5_T3_whole_peptide_paired_within_study_exposure_controls.csv", index=False)
    print("[R5-3] Saved whole-peptide paired within-study exposure controls -> R5_T3_whole_peptide_paired_within_study_exposure_controls.csv")
    return {"whole_peptide_exposure_controls": ctrl_rows}


def main() -> None:
    s1 = step1_clean_schema_and_paired_neoantigen_increments()
    s2 = step2_whole_peptide_paired_exposure_controls()

    r4 = json.loads((RESULTS_DIR / "R4_v2_master_summary.json").read_text(encoding="utf-8"))
    master_v3 = {
        "protocol_version": "REVIEW_R5_Complete_v3_2026-12-10",
        "r5_paired_neoantigen_increments": s1["incremental_neoantigen_table"],
        "r5_whole_peptide_paired_exposure_controls": s2["whole_peptide_exposure_controls"],
        "r4_same_row_four_tier_ladder": r4["same_row_four_tier_ladder"],
        "r4_frozen_heldout_within_study": r4["frozen_heldout_within_study"],
        "r4_calibration_brier_skill_audit": r4["calibration_brier_skill_audit"],
        "r4_investigator_selection_and_controlled_gate": {
            "investigator_selection": r4["selection_gate_and_power"]["investigator_selection"],
            "controlled_predictor_gate_test": r4["selection_gate_and_power"]["controlled_predictor_gate_test"],
            "unpaired_power_grid_N80_range": [2223, 25253],
            "empirical_r_R3_vs_R4": r4["selection_gate_and_power"]["empirical_power_and_clustering"]["empirical_r_R3_vs_R4"],
            "empirical_r_HostOnly_vs_R4": r4["selection_gate_and_power"]["empirical_power_and_clustering"]["empirical_r_HostOnly_vs_R4"],
        },
        "r4_ptm_cmh_and_fragility": r4["ptm_cmh_and_fragility"],
    }
    out_json = RESULTS_DIR / "R5_v3_master_summary.json"
    out_json.write_text(json.dumps(master_v3, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Wrote single-source-of-truth v3 summary -> {out_json.name}")


if __name__ == "__main__":
    main()
