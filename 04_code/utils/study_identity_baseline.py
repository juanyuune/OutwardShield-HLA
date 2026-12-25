"""Can study identity alone reproduce the pooled foreignness signal?

Pooled AUROC on the 29- and 13-study development tiers for row-level scores and for study-level scores
that carry no peptide information (each row gets its study's mean foreignness, or its study's hit rate as an oracle).
Study-cluster bootstrap (2,000 resamples, seed 20261222). Also reports an exact k-mer match definition of foreignness and a study-cluster interval for the within-study AUROC.
Writes 03_results/within_study_tiers/R9_study_identity_baseline.csv.
Repository root: env OUTSHIELD_REPO, else two levels above this file.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

P = os.environ.get('OUTSHIELD_REPO', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
SEED, NBOOT = 20261222, 2000
b = pd.read_csv(os.path.join(P, '02_data/R1_presented_host_independent_binders_with_pmid.csv'))
d = b[(b.split_role == 'DEV_5FOLD_CV') & (~b.study_id.astype(str).str.startswith('COHORT_UNMAPPED'))].copy()
d['kmer_foreignness'] = -d.max_human_kmer_match
g = d.groupby('study_id').label.agg(['size', 'sum'])
rng = np.random.default_rng(SEED)
rows = []
for tier, mn, mc in [('29 studies', 20, 5), ('13 studies', 40, 10)]:
    keep = g[(g['size'] >= mn) & (g['sum'] >= mc) & (g['size'] - g['sum'] >= mc)].index
    x = d[d.study_id.isin(keep)].copy()
    x['study_mean_foreignness'] = x.groupby('study_id').foreignness_b62.transform('mean')
    x['study_mean_kmer_foreignness'] = x.groupby('study_id').kmer_foreignness.transform('mean')
    x['oracle_study_hit_rate'] = x.groupby('study_id').label.transform('mean')
    scores = [('Foreignness (BLOSUM62), row level', 'foreignness_b62', False),
              ('Foreignness (BLOSUM62), study mean only', 'study_mean_foreignness', True),
              ('Foreignness (longest exact k-mer match), row level', 'kmer_foreignness', False),
              ('Foreignness (longest exact k-mer match), study mean only', 'study_mean_kmer_foreignness', True),
              ('Study hit rate (oracle, uses labels)', 'oracle_study_hit_rate', True),
              ('MHCflurry presentation, row level', 'mhcflurry_presentation', False)]
    sids = np.array(sorted(keep))
    grp = {s: np.where(x.study_id.values == s)[0] for s in sids}
    sdraws = [rng.choice(sids, len(sids)) for _ in range(NBOOT)]
    draws = [np.concatenate([grp[s] for s in sd]) for sd in sdraws]
    y = x.label.values
    for name, col, study_level in scores:
        sc = x[col].values
        bs = [roc_auc_score(y[i], sc[i]) for i in draws]
        # within-study AUROC (weighted by rows); undefined for study-level scores, which are constant inside a study
        wlo = whi = np.nan
        if study_level:
            ws = np.nan
        else:
            a = {s: roc_auc_score(y[grp[s]], sc[grp[s]]) for s in sids}
            w = {s: len(grp[s]) for s in sids}
            ws = float(np.average([a[s] for s in sids], weights=[w[s] for s in sids]))
            wb = [np.average([a[s] for s in sd], weights=[w[s] for s in sd]) for sd in sdraws]
            wlo, whi = np.percentile(wb, [2.5, 97.5])
        rows.append(dict(tier=tier, n_studies=len(sids), n_binders=len(x), score=name, pooled_auroc=round(roc_auc_score(y, sc), 3),
                         ci_lo=round(np.percentile(bs, 2.5), 3), ci_hi=round(np.percentile(bs, 97.5), 3),
                         within_study_auroc=None if np.isnan(ws) else round(ws, 3),
                         within_ci_lo=None if np.isnan(wlo) else round(wlo, 3), within_ci_hi=None if np.isnan(whi) else round(whi, 3), n_boot=NBOOT, seed=SEED))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(os.path.join(P, '03_results/within_study_tiers/R9_study_identity_baseline.csv'), index=False)
