"""Like-for-like overlap sensitivity: same studies, all rows vs overlap-removed rows, three eligibility thresholds,
study-cluster bootstrap CIs. Needs R9_predictor_overlap_flags_<name>.csv from predictor_overlap.py.
Usage: python predictor_overlap_followup.py MHCflurry"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "03_results" / "core_dev_ladder_and_controls"
name = sys.argv[1] if len(sys.argv) > 1 else "MHCflurry"
fl = pd.read_csv(RES / f"R9_predictor_overlap_flags_{name}.csv", index_col="row_id")
b = pd.read_csv(ROOT / "02_data" / "R1_presented_host_independent_binders_with_pmid.csv")
b["exact"] = fl.exact.reindex(b.index).values.astype(bool)
dev = b[b.split_role == "DEV_5FOLD_CV"]
SC = ["mhcflurry_presentation", "munis", "foreignness_b62"]

def per_study(df, mn, mc):
    out = {}
    for s, g in df.groupby("study_id"):
        y = g.label.values
        if len(y) >= mn and y.sum() >= mc and len(y) - y.sum() >= mc:
            out[s] = (len(y), np.array([roc_auc_score(y, g[c]) for c in SC]))
    return out

def wm(d, idx):
    w = np.array([d[s][0] for s in idx], float); return (np.array([d[s][1] for s in idx]) * w[:, None]).sum(0) / w.sum()

def stat(A, N, idx):
    a, n = wm(A, idx), wm(N, idx)
    return a[0] - a[2], n[0] - n[2]

rng = np.random.default_rng(42); rows = []
for mn, mc in [(20, 5), (10, 3), (10, 2)]:
    A, N = per_study(dev, mn, mc), per_study(dev[~dev.exact], mn, mc)
    S = [s for s in N if s in A]
    if len(S) < 3: rows.append(dict(min_n=mn, min_per_class=mc, K_same_studies=len(S))); continue
    ca, cn = stat(A, N, S); bs = []
    for _ in range(5000):
        idx = [S[i] for i in rng.integers(0, len(S), len(S))]; x, y = stat(A, N, idx); bs.append((y, y - x))
    bs = np.array(bs); n_all = sum(A[s][0] for s in S); n_non = sum(N[s][0] for s in S)
    na = wm(N, S)
    rows.append(dict(min_n=mn, min_per_class=mc, K_same_studies=len(S), n_rows_all=n_all, n_rows_nonoverlap=n_non,
        flurry_minus_foreignness_all=round(ca, 3), flurry_minus_foreignness_nonoverlap=round(cn, 3),
        nonoverlap_contrast_CI95=f"{np.percentile(bs[:, 0], 2.5):+.3f}..{np.percentile(bs[:, 0], 97.5):+.3f}",
        change_nonoverlap_minus_all=round(cn - ca, 3), change_CI95=f"{np.percentile(bs[:, 1], 2.5):+.3f}..{np.percentile(bs[:, 1], 97.5):+.3f}",
        flurry_nonoverlap=round(na[0], 3), munis_nonoverlap=round(na[1], 3), foreignness_nonoverlap=round(na[2], 3)))
out = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(out.T.to_string())
out.to_csv(RES / f"R9_predictor_overlap_followup_{name}.csv", index=False)
