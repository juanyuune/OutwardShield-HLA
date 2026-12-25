#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r8_step1_bidirectional_dissociation_and_tier_cis.py
Computes and exports exact 10,000-resample paired study-cluster bootstrap CIs for REVIEW_R7 & REVIEW_R8:
  1. Same-row Pooled vs Within-Study paired difference (Within - Pooled) across both 29 eligible
     development studies (n = 2,188) and 13 large studies (n = 1,259) for:
       - Swiss-Prot Foreignness (foreignness_b62): collapse to chance (-0.1217 and -0.0436)
       - MHCflurry-2.0 Presentation: opposite-direction rise (+0.0295 and +0.0419)
       - Official MIT MUNIS: opposite-direction rise (+0.0537 and +0.0672)
       - MHCflurry-2.0 Binding Affinity: opposite-direction rise (+0.0221 and +0.0252)
     establishing bidirectional dissociation (ruling out generic sample-size shrinkage).
  2. Within-(Study, HLA) (K = 33 strata, n >= 15, >= 4/class, n = 1,593 across unique publications)
     10,000-resample study-cluster bootstrap 95% CI, P(Delta <= 0), and leave-one-study-out range
     for MHCflurry-2.0 Presentation minus Swiss-Prot Foreignness (+0.154, 30/33 strata).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def main() -> None:
    df = pd.read_csv(DATA_DIR / "R1_presented_host_independent_binders_with_pmid.csv")
    dev = df[df["split_role"] == "DEV_5FOLD_CV"].copy().reset_index(drop=True)
    dev["neg_aff"] = -dev["mhcflurry_affinity_nm"].values.astype(np.float64)

    models = [
        ("Swiss-Prot Foreignness (BLOSUM62)", "foreignness_b62"),
        ("MHCflurry-2.0 Presentation", "mhcflurry_presentation"),
        ("MHCflurry-2.0 Binding Affinity", "neg_aff"),
        ("Official MIT MUNIS (2025)", "munis"),
        ("HLAGroove-MCNN", "mcnn"),
        ("Calis TCR Propensity", "calis"),
    ]

    bidir_rows = []
    for tier_lbl, min_n, min_c in [
        ("DEV_29_Eligible_Studies (n>=20, >=5/class)", 20, 5),
        ("DEV_13_Large_Studies (n>=40, >=10/class)", 40, 10),
    ]:
        groups = []
        for sid, g in dev.groupby("study_id"):
            if str(sid).startswith("COHORT_UNMAPPED"):
                continue
            y = g["label"].values.astype(int)
            if len(y) >= min_n and y.sum() >= min_c and (len(y) - y.sum()) >= min_c:
                groups.append((str(sid), g.copy()))
        K = len(groups)
        sub_all = pd.concat([g for _, g in groups], ignore_index=True)

        for mlbl, col in models:
            pooled_pt = float(roc_auc_score(sub_all["label"].values, sub_all[col].values))
            w = np.array([len(g) for _, g in groups], dtype=np.float64)
            ws_each = np.array([float(roc_auc_score(g["label"].values, g[col].values)) for _, g in groups])
            ws_pt = float(np.sum(w * ws_each) / w.sum())
            diff_ws_minus_pool = ws_pt - pooled_pt

            rng = np.random.default_rng(42)
            boot_diffs = []
            boot_pool = []
            boot_ws = []
            y_list = [g["label"].values.astype(int) for _, g in groups]
            s_list = [g[col].values.astype(np.float64) for _, g in groups]
            for _ in range(10000):
                bidx = rng.integers(0, K, size=K)
                yb = np.concatenate([y_list[i] for i in bidx])
                sb = np.concatenate([s_list[i] for i in bidx])
                if yb.sum() == 0 or yb.sum() == len(yb):
                    continue
                pb = float(roc_auc_score(yb, sb))
                wb = w[bidx]
                wsb = float(np.sum(wb * ws_each[bidx]) / wb.sum())
                boot_pool.append(pb)
                boot_ws.append(wsb)
                boot_diffs.append(wsb - pb)

            bd = np.array(boot_diffs)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            p_two = float(2.0 * min(np.mean(bd <= 0.0), np.mean(bd >= 0.0)))
            p_collapse = float(np.mean(bd >= 0.0))  # P(WS - Pool >= 0), i.e., P(Pool - WS <= 0)
            p_rise = float(np.mean(bd <= 0.0))      # P(WS - Pool <= 0)
            bidir_rows.append({
                "Study_Tier": tier_lbl,
                "Model": mlbl,
                "K_Studies": K,
                "N_Binders": int(w.sum()),
                "SameRow_Pooled_AUROC": round(pooled_pt, 4),
                "WithinStudy_AUROC": round(ws_pt, 4),
                "Delta_WS_minus_Pooled": round(diff_ws_minus_pool, 4),
                "Delta_WS_minus_Pooled_CI95": f"{lo:+.3f}..{hi:+.3f}",
                "Delta_Pooled_minus_WS": round(-diff_ws_minus_pool, 4),
                "Delta_Pooled_minus_WS_CI95": f"{-hi:+.3f}..{-lo:+.3f}",
                "P_TwoSided": round(p_two, 4),
                "P_Collapse_OneSided": round(p_collapse, 4),
                "P_Rise_OneSided": round(p_rise, 4),
            })

    # Tier 4: Within-(Study, HLA) (n >= 15, >= 4/class; K = 33 strata, n = 1,593)
    strata = []
    for (sid, mhc), g in dev.groupby(["study_id", "mhc"]):
        if str(sid).startswith("COHORT_UNMAPPED"):
            continue
        y = g["label"].values.astype(int)
        if len(y) >= 15 and y.sum() >= 4 and (len(y) - y.sum()) >= 4:
            a_fl = float(roc_auc_score(y, g["mhcflurry_presentation"].values))
            a_fo = float(roc_auc_score(y, g["foreignness_b62"].values))
            strata.append((str(sid), str(mhc), len(y), a_fl, a_fo, a_fl - a_fo))

    st_df = pd.DataFrame(strata, columns=["study_id", "mhc", "n", "flurry", "foreign", "delta"])
    w_tot = st_df["n"].sum()
    fl_pt = float((st_df["n"] * st_df["flurry"]).sum() / w_tot)
    fo_pt = float((st_df["n"] * st_df["foreign"]).sum() / w_tot)
    d_pt = fl_pt - fo_pt
    pos_cnt = int((st_df["delta"] > 0).sum())

    # Study-cluster bootstrap over unique study_ids in the 33 strata
    uniq_studies = list(st_df["study_id"].unique())
    by_study = {s: st_df[st_df["study_id"] == s] for s in uniq_studies}
    rng = np.random.default_rng(42)
    b_deltas = []
    for _ in range(10000):
        sampled = rng.choice(uniq_studies, size=len(uniq_studies), replace=True)
        parts = [by_study[s] for s in sampled]
        bs = pd.concat(parts, ignore_index=True)
        b_deltas.append(float((bs["n"] * bs["delta"]).sum() / bs["n"].sum()))
    bd33 = np.array(b_deltas)
    lo33, hi33 = np.percentile(bd33, [2.5, 97.5])
    p33 = float(np.mean(bd33 <= 0.0))
    loso33 = []
    for s in uniq_studies:
        rem = st_df[st_df["study_id"] != s]
        loso33.append(float((rem["n"] * rem["delta"]).sum() / rem["n"].sum()))

    out_csv = RESULTS_DIR / "R8_T1a_bidirectional_dissociation_and_tier_cis.csv"
    pd.DataFrame(bidir_rows).to_csv(out_csv, index=False)

    tier4_summary = {
        "K_strata": int(len(st_df)),
        "K_unique_studies": int(len(uniq_studies)),
        "N_binders": int(w_tot),
        "flurry_auroc": round(fl_pt, 4),
        "foreign_auroc": round(fo_pt, 4),
        "paired_delta": round(d_pt, 4),
        "paired_delta_ci95": f"{lo33:+.3f}..{hi33:+.3f}",
        "p_delta_le_0": round(p33, 5),
        "concordant_strata": f"{pos_cnt}/{len(st_df)}",
        "loso_study_range": f"{min(loso33):+.3f}..{max(loso33):+.3f}",
    }
    (RESULTS_DIR / "R8_tier4_within_study_hla_contrast.json").write_text(
        json.dumps(tier4_summary, indent=2), encoding="utf-8"
    )
    print("=== Bidirectional Dissociation (Same-Row Pooled vs Within-Study) ===")
    print(pd.DataFrame(bidir_rows).to_string(index=False))
    print("\n=== Tier 4 Within-(Study, HLA) Paired Contrast ===")
    print(json.dumps(tier4_summary, indent=2))


if __name__ == "__main__":
    main()
