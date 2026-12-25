"""Exact (allele, peptide) overlap between the 6,176 benchmark binders and a predictor's training table, plus a
within-study AUROC sensitivity with overlapping rows removed.
Usage: python predictor_overlap.py --name MHCflurry --train /path/file_or_dir [--train more ...]
Training tables: csv / csv.bz2 / csv.gz with a peptide column (peptide|pep) and an allele column (allele|mhc|hla)."""
import argparse, glob, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--train", nargs="+", required=True)
a = ap.parse_args()
norm = lambda x: re.sub(r"[^A-Z0-9]", "", str(x).upper())
files = []
for t in a.train:
    files += sorted(glob.glob(str(Path(t) / "*.csv*"))) if Path(t).is_dir() else [t]
pairs, peps = set(), set()
for f in files:
    h = pd.read_csv(f, nrows=0).columns
    pc = next((c for c in ("peptide", "pep") if c in h), None); ac = next((c for c in ("allele", "mhc", "hla") if c in h), None)
    if pc is None or ac is None: print("skip (no peptide/allele column):", f, list(h)[:8]); continue
    t = pd.read_csv(f, usecols=[pc, ac]).dropna()
    pairs |= set(zip(t[ac].map(norm), t[pc].astype(str).str.upper())); peps |= set(t[pc].astype(str).str.upper())
    print("read", f, len(t))
if not pairs: raise SystemExit("No usable training rows found.")
b = pd.read_csv(ROOT / "02_data" / "R1_presented_host_independent_binders_with_pmid.csv")
b["exact"] = [(norm(m), p.upper()) in pairs for m, p in zip(b.mhc, b.pep)]; b["pep_only"] = b.pep.str.upper().isin(peps)
dev = b[b.split_role == "DEV_5FOLD_CV"]
print(f"[{a.name}] exact allele-peptide overlap: {b.exact.sum()}/{len(b)} ({b.exact.mean():.1%}); peptide-only: {b.pep_only.mean():.1%}")
print("overlap rate by label (neg, pos):", b.groupby("label").exact.mean().round(3).to_dict())
def ws(df, col, mn=20, mc=5):
    r = [(len(g), roc_auc_score(g.label, g[col])) for _, g in df.groupby("study_id")
         if len(g) >= mn and g.label.sum() >= mc and (len(g) - g.label.sum()) >= mc]
    return (len(r), sum(n for n, _ in r), round(float(np.average([x for _, x in r], weights=[n for n, _ in r])), 3)) if r else (0, 0, None)
rows = []
for lab, sub in [("all DEV", dev), ("DEV, exact overlap removed", dev[~dev.exact]), ("DEV, peptide-only overlap removed", dev[~dev.pep_only])]:
    for c in ["mhcflurry_presentation", "munis", "foreignness_b62"]:
        k, n, v = ws(sub, c); rows.append(dict(predictor=a.name, subset=lab, score=c, K_studies=k, n_rows=n, within_study_AUROC=v))
out = pd.DataFrame(rows); print(out.to_string(index=False))
out.to_csv(ROOT / "03_results" / "core_dev_ladder_and_controls" / f"R9_predictor_overlap_{a.name}.csv", index=False)
b[["mhc", "pep", "study_id", "label", "split_role", "exact", "pep_only"]].to_csv(
    ROOT / "03_results" / "core_dev_ladder_and_controls" / f"R9_predictor_overlap_flags_{a.name}.csv", index=True, index_label="row_id")
