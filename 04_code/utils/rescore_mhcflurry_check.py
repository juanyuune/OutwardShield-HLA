#!/usr/bin/env python
"""Rescore the benchmark with the installed MHCflurry and compare with the stored scores.

Usage (from the OutShield folder on the server):
    python 04_code/utils/rescore_mhcflurry_check.py                 # score with installed MHCflurry
    python 04_code/utils/rescore_mhcflurry_check.py --stored-only   # only recompute the stored-score metrics

It uses the same calls as 04_code/pipeline/r1_step1_build_traceable_datasets.py
(Class1PresentationPredictor.load(); predict(peptides=..., alleles=[allele])).
Writes 03_results/mhcflurry_version_check/ with the new scores and a summary.
"""
import argparse
import importlib.metadata as md
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="02_data/R1_presented_host_independent_binders_with_pmid.csv")
ap.add_argument("--out", default="03_results/mhcflurry_version_check")
ap.add_argument("--stored-only", action="store_true")
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(a.data, low_memory=False)
print("rows:", len(df), "| split_role counts:", df["split_role"].value_counts().to_dict())
dev = df[df["split_role"].astype(str).str.contains("DEV")].copy()
print("development rows:", len(dev))

COLS = ["mhcflurry_affinity_nm", "mhcflurry_processing", "mhcflurry_presentation"]


def tier(d, col, n_min=20, c_min=5):
    """Pooled AUROC on identical rows and n-weighted mean of per-study AUROCs."""
    rows, keep = [], []
    for sid, g in d.groupby("study_id"):
        npos = int(g["label"].sum())
        nneg = len(g) - npos
        if len(g) >= n_min and npos >= c_min and nneg >= c_min:
            keep.append(sid)
            rows.append((sid, len(g), roc_auc_score(g["label"], g[col])))
    k = d[d["study_id"].isin(keep)]
    pooled = roc_auc_score(k["label"], k[col])
    w = np.array([r[1] for r in rows], float)
    within = float(np.average([r[2] for r in rows], weights=w))
    return len(keep), len(k), pooled, within


def report(d, col, label):
    for nm, nmin, cmin in (("29-study tier", 20, 5), ("13-study tier", 40, 10)):
        K, n, p, w = tier(d, col, nmin, cmin)
        print(f"  {label:<14} {nm}: K={K} n={n} pooled={p:.4f} within={w:.4f}")


print("\nStored scores (as in the benchmark file):")
report(dev, "mhcflurry_presentation", "stored")

if a.stored_only:
    raise SystemExit(0)

from mhcflurry import Class1PresentationPredictor  # noqa: E402

ver = md.version("mhcflurry")
print("\nInstalled mhcflurry:", ver)
pairs = df[["mhc", "pep"]].drop_duplicates().reset_index(drop=True)
print("unique (allele, peptide) pairs:", len(pairs))
pred = Class1PresentationPredictor.load()
parts = []
for mhc, grp in pairs.groupby("mhc", sort=False):
    g = grp.copy()
    res = pred.predict(peptides=g["pep"].tolist(), alleles=[mhc], verbose=0)
    g["new_affinity_nm"] = res["affinity"].values
    g["new_processing"] = res["processing_score"].values
    g["new_presentation"] = res["presentation_score"].values
    parts.append(g)
new = pd.concat(parts, ignore_index=True)
new["mhcflurry_version"] = ver
new.to_csv(out / f"mhcflurry_{ver}_rescored_pairs.csv", index=False)

m = df.merge(new, on=["mhc", "pep"], how="left")
print("\nAgreement of stored vs new scores (all rows):")
for old, nw in zip(COLS, ["new_affinity_nm", "new_processing", "new_presentation"]):
    ok = m[old].notna() & m[nw].notna()
    rho = spearmanr(m.loc[ok, old], m.loc[ok, nw])[0]
    dmax = float(np.abs(m.loc[ok, old] - m.loc[ok, nw]).max())
    print(f"  {old:<24} n={int(ok.sum())} spearman={rho:.5f} max|diff|={dmax:.4g}")

dev_new = m[m["split_role"].astype(str).str.contains("DEV")].copy()
print(f"\nDevelopment-set metrics (installed mhcflurry {ver}):")
report(dev_new, "mhcflurry_presentation", "stored")
report(dev_new, "new_presentation", "new")
