"""Independent check of headline numbers from 02_data. Run from anywhere:  python verify_headline_numbers.py
Needs: pandas numpy scikit-learn. Paths are relative to this file."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc
D = Path(__file__).resolve().parents[2] / "02_data"
allr = pd.read_csv(D/"R1_unfiltered_all_tcell_assays_with_pmid.csv", low_memory=False)
b = pd.read_csv(D/"R1_presented_host_independent_binders_with_pmid.csv", low_memory=False)
c = pd.read_csv(D/"R1_canonical_dedup_allele_peptide_binders.csv", low_memory=False)
dev, ho = b[b.split_role=="DEV_5FOLD_CV"], b[b.split_role!="DEV_5FOLD_CV"]
print("rows all/binders/canonical:", len(allr), len(b), len(c), "(10879/6176/4858)")
print("DEV/FROZEN:", len(dev), len(ho), "(5407/769)")
print("PMID overlap:", len(set(dev.study_id)&set(ho.study_id)))
k8 = lambda s: {x[i:i+8] for x in s for i in range(len(x)-7)}
print("8-mer overlap:", len(k8(dev.pep)&k8(ho.pep)))
print("fold sizes:", dev.dev_cv_fold_id.value_counts().sort_index().tolist(), "(1429/995/995/994/994)")
print("studies spanning >1 fold:", int((dev.groupby("study_id").dev_cv_fold_id.nunique()>1).sum()), "(0)")
print("peptide length range in data:", int(allr.length.min()), int(allr.length.max()))
def elig(df, n, k):
    g = df.groupby("study_id").label.agg(["size","sum"]); g["neg"] = g["size"]-g["sum"]
    return g[(g["size"]>=n)&(g["sum"]>=k)&(g["neg"]>=k)].index
def wsauc(df, col, sign=1):
    r = [(len(g), auc(g.label, sign*g[col])) for _, g in df.groupby("study_id")]
    n, a = np.array(r).T; return np.average(a, weights=n), a.mean()
for n, k in [(20,5),(40,10)]:
    s = dev[dev.study_id.isin(elig(dev,n,k))]
    print(f"\nTier n>={n},>={k}/class: K={s.study_id.nunique()} n={len(s)}")
    for col, sg in [("mhcflurry_presentation",1),("munis",1),("foreignness_b62",1)]:
        w, u = wsauc(s, col, sg)
        print(f"  {col:24s} pooled {auc(s.label, sg*s[col]):.3f}  within-study n-weighted {w:.3f}  unweighted {u:.3f}")
