"""Within-study AUROC change of each exposure variant versus the no-exposure model.

Study-cluster bootstrap (2,000 resamples, seed 20261222); changes are weighted by study rows.
Writes 03_results/core_dev_ladder_and_controls/R9_exposure_variant_ci.csv.
Repository root: env OUTSHIELD_REPO, else two levels above this file.
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

P = os.environ.get('OUTSHIELD_REPO', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
SEED, NBOOT = 20261222, 2000
d = pd.read_csv(os.path.join(P, '03_results/neoantigen_and_calibration/R5_row_level_oof_exposure_controls_dev_and_heldout.csv'))
d = d[~d.study_id.astype(str).str.startswith('COHORT_UNMAPPED')]
VARS = {'True exposure': 'r4_true_stageA_pep_logit', 'Fixed canonical profile': 'r4_fixed_position_pep_logit',
        'Shuffled exposure': 'r4_shuffled_exposure_pep_logit', 'Inverted exposure': 'r4_inverted_exposure_pep_logit'}
BASE = 'r3_no_exposure_pep_logit'
TIERS = [('Development', 'DEV_5FOLD_CV', 20, 5, '29 studies'), ('Development', 'DEV_5FOLD_CV', 40, 10, '13 studies'),
         ('Frozen', 'HELD_OUT_STUDY_FROZEN', 15, 3, '6 studies'), ('Frozen', 'HELD_OUT_STUDY_FROZEN', 10, 2, '10 studies')]
rng = np.random.default_rng(SEED)
rows = []
for part, role, mn, mc, label in TIERS:
    x = d[d.split_role == role]
    g = x.groupby('study_id').label.agg(['size', 'sum'])
    keep = g[(g['size'] >= mn) & (g['sum'] >= mc) & (g['size'] - g['sum'] >= mc)].index
    x = x[x.study_id.isin(keep)]
    sids = list(keep)
    w = np.array([int((x.study_id == s).sum()) for s in sids], float)
    auc = {k: np.array([roc_auc_score(x[x.study_id == s].label, x[x.study_id == s][c]) for s in sids]) for k, c in {'base': BASE, **VARS}.items()}
    idx = [rng.integers(0, len(sids), len(sids)) for _ in range(NBOOT)]
    for name in VARS:
        dl = auc[name] - auc['base']
        bs = [np.average(dl[i], weights=w[i]) for i in idx]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(set=part, tier=label, variant=name, n_studies=len(sids), n_binders=int(w.sum()),
                         change=round(float(np.average(dl, weights=w)), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                         studies_better=int((dl > 0).sum()), n_boot=NBOOT, seed=SEED))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(os.path.join(P, '03_results/core_dev_ladder_and_controls/R9_exposure_variant_ci.csv'), index=False)
