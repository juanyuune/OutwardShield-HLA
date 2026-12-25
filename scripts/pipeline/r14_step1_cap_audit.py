#!/usr/bin/env python3
"""Audit of the per-allele sampling caps (Methods 2.1).

Reads the unfiltered assay table, finds allele x assay-class combinations at or within
3% of the caps used when the source tables were built (see r1_step1_build_traceable_datasets.py),
and reports the stratified Mantel-Haenszel odds ratio for T-cell positivity of verified
binders against other records (Robins-Breslow-Greenland variance).
Writes results/R14_cap_audit.csv and R14_cap_audit_summary.txt.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CAPS = {"M6_Tetramer_TCR": 350, "M7_Cytokine_ICS_ELISpot": 320,
        "I2_HLA_Tg_Mouse_InVivo_TCell_MultiAllele": 420,
        "I3_CEDAR_HLA_Tg_Mouse_Tumor_Neoantigen": 380,
        "I5_CEDAR_Clinical_Patient_TIL_Neoantigen": 380}

def mh_or(d, by):
    R = S = PR = PSQR = QS = 0.0
    for _, s in d.groupby(by):
        a = ((s.v == 1) & (s.label == 1)).sum(); b = ((s.v == 1) & (s.label == 0)).sum()
        c = ((s.v == 0) & (s.label == 1)).sum(); e = ((s.v == 0) & (s.label == 0)).sum()
        n = a + b + c + e
        if n == 0:
            continue
        r, t, p, q = a * e / n, b * c / n, (a + e) / n, (b + c) / n
        R += r; S += t; PR += p * r; PSQR += p * t + q * r; QS += q * t
    est = R / S
    se = np.sqrt(PR / (2 * R**2) + PSQR / (2 * R * S) + QS / (2 * S**2))
    return est, est * np.exp(-1.96 * se), est * np.exp(1.96 * se)

def main():
    u = pd.read_csv(ROOT / "data" / "R1_unfiltered_all_tcell_assays_with_pmid.csv")
    u["v"] = u["exp_verified_binder"]
    n_cell = u.groupby(["cohort", "mhc"])["label"].transform("size")
    cap = u["cohort"].map(CAPS)
    u["at_cap"] = cap.notna() & (n_cell >= cap * 0.97)
    cells = (u.groupby(["cohort", "mhc"]).agg(n=("label", "size"), pos_rate=("label", "mean"),
             at_cap=("at_cap", "first")).reset_index())
    cells["cap"] = cells["cohort"].map(CAPS)
    cells.to_csv(ROOT / "results" / "R14_cap_audit.csv", index=False)
    capped_cls = cells[cells.cap.notna()]
    lines = [f"records: {len(u)}",
             f"allele-class combinations in the five thinned classes: {len(capped_cls)}",
             f"combinations at or within 3% of cap: {int(capped_cls.at_cap.sum())}",
             f"share of all records in those combinations: {u.at_cap.mean():.3f}",
             f"verified positive rate {u[u.v==1].label.mean():.3f}; other {u[u.v==0].label.mean():.3f}"]
    for name, d in [("all", u), ("without 51Cr", u[~u.cohort.str.startswith("M8")])]:
        est, lo, hi = mh_or(d, ["cohort", "mhc"])
        lines.append(f"MH odds ratio ({name}; strata = class x allele): {est:.2f} ({lo:.2f} to {hi:.2f})")
    m8 = u[u.cohort.str.startswith("M8")]
    lines.append(f"51Cr positive rate: verified {m8[m8.v==1].label.mean():.3f}; other {m8[m8.v==0].label.mean():.3f}")
    m7 = cells[cells.cohort.str.startswith("M7")]
    lines.append(f"cytokine class alleles with exactly 45.0% positives: {int((m7.pos_rate.round(4)==0.45).sum())} of {len(m7)}")
    (ROOT / "results" / "R14_cap_audit_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
