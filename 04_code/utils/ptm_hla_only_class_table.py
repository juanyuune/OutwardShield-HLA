"""HLA-only, non-redox PTM class table behind Figure 4 panels c and d.
Reads 03_results/ptm_and_crystal/T1_paired_wt_vs_ptm_within_pmid.csv (repository root relative) and writes
03_results/ptm_and_crystal/R9_ptm_by_mod_class_HLA_only.csv with the same columns as R2_T6_ptm_by_mod_class_confounding.csv.
Pairs are conditioned on a WT-positive T-cell assay, HLA alleles only, redox/RNS classes excluded.
Contrast: pure central-bulge versus pure anchor or P1-P3 modifications; outcome = WT-positive -> PTM-negative."""
from pathlib import Path
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "03_results" / "ptm_and_crystal"
d = pd.read_csv(RES / "T1_paired_wt_vs_ptm_within_pmid.csv")
t = d[(d.assay_layer == "TCell_Recognition") & (d.wt_label == 1) & d.structural_zone.isin(
    ["Pure_Central_TCR_Bulge", "Pure_Primary_Anchor", "Pure_Auxiliary_P1_P3"])].copy()
t = t[t.mhc_allele_name.str.startswith("HLA-") & ~t.is_redox_rns_family].copy()
t["bulge"] = (t.structural_zone == "Pure_Central_TCR_Bulge").astype(int)
t["y"] = t.abrogated_wt_pos_to_ptm_neg.astype(int)

rows = []
for m, g in t.groupby("e_modification"):
    b, a = g[g.bulge == 1], g[g.bulge == 0]
    rows.append(dict(Modification_Type=m, Is_Redox_RNS=False, Bulge_WTpos_Pairs=len(b), Bulge_Lost_TCell=int(b.y.sum()),
                     Bulge_Unique_PMIDs=b.pubmed_id.nunique(), AnchorAux_WTpos_Pairs=len(a), AnchorAux_Lost_TCell=int(a.y.sum())))
out = pd.DataFrame(rows).sort_values(["Bulge_WTpos_Pairs", "AnchorAux_WTpos_Pairs", "Modification_Type"],
                                     ascending=[False, False, True])
out.to_csv(RES / "R9_ptm_by_mod_class_HLA_only.csv", index=False)

b, a = t[t.bulge == 1], t[t.bulge == 0]
print(f"HLA-only non-redox T-cell pairs: bulge {b.y.sum()}/{len(b)}, non-bulge {a.y.sum()}/{len(a)}; PMIDs {t.pubmed_id.nunique()}")
ex = t[~t.e_modification.str.contains("Other|2-aminoisobutiric", case=False, regex=True)]
eb, ea = ex[ex.bulge == 1], ex[ex.bulge == 0]
p = fisher_exact([[eb.y.sum(), len(eb) - eb.y.sum()], [ea.y.sum(), len(ea) - ea.y.sum()]])[1]
print(f"excluding Other and Aib: bulge {eb.y.sum()}/{len(eb)}, non-bulge {ea.y.sum()}/{len(ea)}; Fisher P = {p:.3f}")
shown = out[out.Bulge_WTpos_Pairs + out.AnchorAux_WTpos_Pairs >= 3].head(7)
print(f"seven largest classes (bulge+anchor >= 3): bulge {shown.Bulge_Lost_TCell.sum()}/{shown.Bulge_WTpos_Pairs.sum()}")
print(out.to_string(index=False))
