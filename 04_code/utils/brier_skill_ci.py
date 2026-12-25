"""Brier skill with study-cluster bootstrap intervals on the frozen held-out studies.

Writes 03_results/neoantigen_and_calibration/R9_brier_skill_ci.csv.
Repository root: env OUTSHIELD_REPO, else two levels above this file.
"""
import os
import numpy as np
import pandas as pd

P = os.environ.get('OUTSHIELD_REPO', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
SEED, NBOOT = 20261222, 2000

h = pd.read_csv(os.path.join(P, '03_results/neoantigen_and_calibration/R1_E5_frozen_heldout_calibrated_predictions.csv'))
b = pd.read_csv(os.path.join(P, '02_data/R1_presented_host_independent_binders_with_pmid.csv'))
dev = b[b.split_role == 'DEV_5FOLD_CV']
y = h.label.values.astype(float)
const_train = h.cohort.map(dev.groupby('cohort').label.mean()).values
const_held = h.groupby('cohort').label.transform('mean').values

def sq(p):
    return (np.asarray(p, float) - y) ** 2

specs = [
    ('Training-set cohort and allele offsets kept', sq(h.legacy_eb_prior_prob), sq(const_train), 'training prevalence per assay type'),
    ('Intercept-decoupled host model', sq(h.zero_oracle_dev_modality_host_prob), sq(const_train), 'training prevalence per assay type'),
    ('Host model with held-out prevalence intercept', sq(h.assay_intercept_decoupled_host_prob), sq(const_held), 'held-out prevalence per assay type'),
]
sid = h.study_id.values
ids = np.unique(sid)
groups = {s: np.where(sid == s)[0] for s in ids}
rng = np.random.default_rng(SEED)
draws = [np.concatenate([groups[s] for s in rng.choice(ids, len(ids))]) for _ in range(NBOOT)]

rows = []
for name, e, k, ref in specs:
    sk = [100 * (1 - e[i].mean() / k[i].mean()) for i in draws]
    lo, hi = np.percentile(sk, [2.5, 97.5])
    rows.append(dict(model=name, reference=ref, brier=round(e.mean(), 4), reference_brier=round(k.mean(), 4),
                     skill_pct=round(100 * (1 - e.mean() / k.mean()), 2), ci_lo=round(lo, 1), ci_hi=round(hi, 1),
                     n_studies=len(ids), n_boot=NBOOT, seed=SEED))
out = pd.DataFrame(rows)

leg, host = sq(h.legacy_eb_prior_prob).mean(), sq(h.zero_oracle_dev_modality_host_prob).mean()
host_o = sq(h.assay_intercept_decoupled_host_prob).mean()
share_train = (leg - sq(const_train).mean()) / (leg - host)
share_held = (leg - sq(const_held).mean()) / (leg - host_o)
print(out.to_string(index=False))
print('share of Brier reduction (legacy -> host) taken by the constant: training prevalence %.1f%%, held-out prevalence %.1f%%' % (100 * share_train, 100 * share_held))
out.to_csv(os.path.join(P, '03_results/neoantigen_and_calibration/R9_brier_skill_ci.csv'), index=False)
