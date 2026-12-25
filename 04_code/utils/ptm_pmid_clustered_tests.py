"""PMID-clustered re-test of the PTM 'bulge abrogation' contrast.
Pairs are conditioned on WT-positive (abrogation is undefined otherwise), as in R4_T4.
Contrast: pure Central-TCR-bulge vs pure non-bulge (P1-P3 or primary anchor); outcome = WT+ -> PTM- abrogation.
Writes 03_results/ptm_and_crystal/R9_ptm_pmid_clustered_tests.csv"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, chi2

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "03_results" / "ptm_and_crystal"
d = pd.read_csv(RES / "T1_paired_wt_vs_ptm_within_pmid.csv")
rng = np.random.default_rng(42)
B = 10000

def prep(df, layer):
    t = df[(df.assay_layer == layer) & (df.wt_label == 1) & df.structural_zone.isin(
        ["Pure_Central_TCR_Bulge", "Pure_Primary_Anchor", "Pure_Auxiliary_P1_P3"])].copy()
    t["bulge"] = (t.structural_zone == "Pure_Central_TCR_Bulge").astype(int)
    t["y"] = t.abrogated_wt_pos_to_ptm_neg.astype(int)
    return t

def rates(t):
    b, a = t[t.bulge == 1], t[t.bulge == 0]
    return b.y.sum(), len(b), a.y.sum(), len(a)

def rd(t):
    b, bn, a, an = rates(t)
    return (b / bn if bn else np.nan) - (a / an if an else np.nan)

def mh(t):
    num = den = ex = var = obs = 0.0
    for _, g in t.groupby("pubmed_id"):
        a = ((g.bulge == 1) & (g.y == 1)).sum(); b = ((g.bulge == 1) & (g.y == 0)).sum()
        c = ((g.bulge == 0) & (g.y == 1)).sum(); dd = ((g.bulge == 0) & (g.y == 0)).sum()
        n = a + b + c + dd
        if n < 2 or (a + b) == 0 or (c + dd) == 0 or (a + c) == 0 or (b + dd) == 0: continue
        num += a * dd / n; den += b * c / n
        obs += a; ex += (a + b) * (a + c) / n
        var += (a + b) * (c + dd) * (a + c) * (b + dd) / (n ** 2 * (n - 1))
    chi = (abs(obs - ex) - 0.5) ** 2 / var if var > 0 else np.nan
    return (num / den if den > 0 else np.nan), chi, (chi2.sf(chi, 1) if var > 0 else np.nan)

def cluster_perm_p(t):
    obs = rd(t); bulge = t.bulge.values.copy(); y = t.y.values
    pos = {i: k for k, i in enumerate(t.index)}
    gi = [np.array([pos[i] for i in g.index.values]) for _, g in t.groupby("pubmed_id")]
    cnt = 0
    for _ in range(B):
        bb = bulge.copy()
        for g in gi: bb[g] = rng.permutation(bulge[g])
        s = (y[bb == 1].mean() if (bb == 1).any() else np.nan) - (y[bb == 0].mean() if (bb == 0).any() else np.nan)
        cnt += abs(s) >= abs(obs) - 1e-12
    return (cnt + 1) / (B + 1)

def cluster_boot_ci(t):
    ids = t.pubmed_id.unique(); grp = {k: g for k, g in t.groupby("pubmed_id")}; out = []
    for _ in range(B):
        v = rd(pd.concat([grp[k] for k in rng.choice(ids, len(ids))]))
        if not np.isnan(v): out.append(v)
    return np.percentile(out, [2.5, 97.5])

rows = []
def run(label, t):
    b, bn, a, an = rates(t)
    row = dict(subset=label, n_pairs=len(t), n_pmids=t.pubmed_id.nunique(),
               bulge_abrog=f"{b}/{bn}", nonbulge_abrog=f"{a}/{an}", risk_diff=round(rd(t), 4))
    if bn and an:
        row["fisher_P_unclustered"] = fisher_exact([[b, bn - b], [a, an - a]])[1]
        orr, chi, p = mh(t); row.update(MH_OR_PMID_strata=orr, CMH_chi2=chi, CMH_P=p)
        row["within_PMID_perm_P"] = cluster_perm_p(t)
        lo, hi = cluster_boot_ci(t); row.update(clusterboot_RD_lo=lo, clusterboot_RD_hi=hi)
    rows.append(row)

for layer, name in [("TCell_Recognition", "T-cell"), ("MHC_Binding", "binding")]:
    t = prep(d, layer)
    hla = t[t.mhc_allele_name.str.startswith("HLA-")]
    for lab, sub in [("all alleles", t), ("HLA-only", hla)]:
        run(f"{name} | {lab} | all PTM", sub)
        run(f"{name} | {lab} | non-redox", sub[~sub.is_redox_rns_family])
out = pd.DataFrame(rows); out.to_csv(RES / "R9_ptm_pmid_clustered_tests.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.round(4).to_string(index=False))
