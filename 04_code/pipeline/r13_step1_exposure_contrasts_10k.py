#!/usr/bin/env python3
"""Within-study exposure contrasts with a study-cluster bootstrap (10,000 resamples).

Reads the row-level out-of-fold predictions and writes one table with every
exposure comparison reported in the manuscript (Table 4 and Supplementary
Table S6a), including the direct true-minus-shuffled contrast.

P is the two-sided percentile-bootstrap P value, 2 x min(share of
resamples <= 0, share >= 0), capped at 1.
Within-study AUROC is the row-weighted mean of per-study AUROCs. Studies are
resampled with replacement; the same resample is used for every contrast in a
tier, so contrasts are paired.

Usage (from the repository root):
    python 04_code/pipeline/r13_step1_exposure_contrasts_10k.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "03_results", "neoantigen_and_calibration",
                   "R5_row_level_oof_exposure_controls_dev_and_heldout.csv")
OUT = os.path.join(ROOT, "03_results", "neoantigen_and_calibration",
                   "R13_exposure_contrasts_10k.csv")
N_BOOT = 10000
SEED = 20261222

NONE, TRUE = "r3_no_exposure_pep_logit", "r4_true_stageA_pep_logit"
FIXED, SHUF = "r4_fixed_position_pep_logit", "r4_shuffled_exposure_pep_logit"
INV = "r4_inverted_exposure_pep_logit"
HOST, HOST_TRUE = "host_only_pres_logit", "host_plus_true_stageA_pep_logit"

# (set, tier label, minimum binders, minimum per class)
TIERS = [
    ("Development", "29 studies", 20, 5),
    ("Development", "13 studies", 40, 10),
    ("Frozen", "6 studies", 15, 3),
    ("Frozen", "10 studies", 10, 2),
]
# (label, column of the variant, column of the comparator)
CONTRASTS = [
    ("True exposure vs no exposure", TRUE, NONE),
    ("Fixed canonical profile vs no exposure", FIXED, NONE),
    ("Shuffled exposure vs no exposure", SHUF, NONE),
    ("Inverted exposure vs no exposure", INV, NONE),
    ("True minus shuffled exposure", TRUE, SHUF),
    ("MHCflurry plus true exposure vs MHCflurry alone", HOST_TRUE, HOST),
]


def eligible(df, min_n, min_c):
    g = df.groupby("study_id").label.agg(["size", "sum"])
    neg = g["size"] - g["sum"]
    return list(g[(g["size"] >= min_n) & (g["sum"] >= min_c) & (neg >= min_c)].index)


def per_study_auc(df, ids, col):
    auc = np.array([roc_auc_score(df.loc[df.study_id == s, "label"],
                                  df.loc[df.study_id == s, col]) for s in ids])
    n = np.array([(df.study_id == s).sum() for s in ids])
    return auc, n


def main():
    d = pd.read_csv(SRC)
    dev = d[d.split_role == "DEV_5FOLD_CV"]
    held = d[d.split_role != "DEV_5FOLD_CV"]
    rows = []
    for setname, tier, min_n, min_c in TIERS:
        df = dev if setname == "Development" else held
        ids = eligible(df, min_n, min_c)
        k = len(ids)
        cols = [TRUE, FIXED, SHUF, INV, NONE, HOST, HOST_TRUE]
        auc = {}
        for c in cols:
            auc[c], n = per_study_auc(df, ids, c)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, k, size=(N_BOOT, k))
        for label, c1, c0 in CONTRASTS:
            diff = auc[c1] - auc[c0]
            est = (diff * n).sum() / n.sum()
            boot = (diff[idx] * n[idx]).sum(axis=1) / n[idx].sum(axis=1)
            rows.append(dict(
                set=setname, tier=tier, comparison=label, n_studies=k,
                n_binders=int(n.sum()),
                auroc_variant=round(float((auc[c1] * n).sum() / n.sum()), 4),
                auroc_comparator=round(float((auc[c0] * n).sum() / n.sum()), 4),
                change=round(float(est), 4),
                ci_lo=round(float(np.percentile(boot, 2.5)), 4),
                ci_hi=round(float(np.percentile(boot, 97.5)), 4),
                p_two_sided=round(float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))), 3),
                studies_better=int((diff > 0).sum()),
                n_boot=N_BOOT, seed=SEED))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string())
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
