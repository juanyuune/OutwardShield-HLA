"""Chance-corrected within-study average precision (secondary check on the choice of AUROC).

For each evaluation tier (29 studies: >=20 binders and >=5 per class; 13 studies:
>=40 binders and >=10 per class) and each score, this script computes
  - pooled and within-study AUROC (within-study = mean of per-study AUROCs weighted by rows),
  - within-study average-precision lift (average precision minus the study's positive rate,
    weighted by rows), and
  - the mean and SD of the same lift when labels are permuted within each study.
It writes one CSV. Input: the binder table with study identifiers and scores.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.environ.get("OUTSHIELD_PROJECT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
SRC = os.path.join(ROOT, "02_data", "R1_presented_host_independent_binders_with_pmid.csv")
OUT = os.path.join(ROOT, "03_results", "within_study_tiers", "R12_T1_within_study_ap_lift_vs_permutation_null.csv")
SEED = 42
N_PERM = 300
TIERS = {"29_studies": (20, 5), "13_studies": (40, 10)}
SCORES = {"Proteome dissimilarity": "foreignness_b62", "MHCflurry-2.0 presentation": "mhcflurry_presentation"}


def tier_rows(df, min_n, min_per_class):
    g = df.groupby("study_id").label.agg(n="size", pos="sum")
    g["neg"] = g.n - g.pos
    keep = g[(g.n >= min_n) & (g.pos >= min_per_class) & (g.neg >= min_per_class)].index
    return df[df.study_id.isin(keep)]


def within_ap_lift(df, col, rng=None):
    vals, wts = [], []
    for _, x in df.groupby("study_id"):
        y = x.label.to_numpy()
        if rng is not None:
            y = rng.permutation(y)
        vals.append(average_precision_score(y, x[col].to_numpy()) - y.mean())
        wts.append(len(x))
    return float(np.average(vals, weights=wts))


def within_auc(df, col):
    vals, wts = [], []
    for _, x in df.groupby("study_id"):
        vals.append(roc_auc_score(x.label, x[col]))
        wts.append(len(x))
    return float(np.average(vals, weights=wts))


def main():
    d = pd.read_csv(SRC, low_memory=False)
    dev = d[(d.split_role == "DEV_5FOLD_CV") & (d.exp_verified_binder == 1)]
    rng = np.random.default_rng(SEED)
    rows = []
    for tname, (mn, mp) in TIERS.items():
        t = tier_rows(dev, mn, mp)
        for sname, col in SCORES.items():
            null = np.array([within_ap_lift(t, col, rng) for _ in range(N_PERM)])
            obs = within_ap_lift(t, col)
            rows.append({
                "Tier": tname, "Studies": t.study_id.nunique(), "Rows": len(t), "Score": sname,
                "Pooled_AUROC": round(roc_auc_score(t.label, t[col]), 4),
                "WithinStudy_AUROC": round(within_auc(t, col), 4),
                "WithinStudy_AP_lift": round(obs, 4),
                "Permutation_null_mean": round(float(null.mean()), 4),
                "Permutation_null_SD": round(float(null.std()), 4),
                "AP_lift_minus_null": round(obs - float(null.mean()), 4),
                "N_permutations": N_PERM, "Seed": SEED,
            })
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
