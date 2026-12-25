"""Empirical power of the within-study exposure comparison, by simulation on the real study structure.

For each tier (29 and 13 development studies) the real no-exposure out-of-fold scores are kept. A comparison score is
built as  base + beta * (y - study mean y) + sigma * sd_study(base) * noise,  where sigma is set so that the comparison
score correlates 0.963 with the base score within studies (the value measured between the real no-exposure and true-exposure
scores) and beta is solved so that the weighted within-study AUROC gain equals the target. Each replicate resamples whole
studies, draws fresh noise, and applies the same test as the paper: the 95% study-cluster bootstrap interval of the
row-weighted mean within-study AUROC change excludes zero (lower bound above zero). Power = share of replicates that do.
Target 0 gives the false-positive rate. Writes 03_results/core_dev_ladder_and_controls/R9_empirical_power.csv.
Repository root: env OUTSHIELD_REPO, else two levels above this file.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata

P = os.environ.get('OUTSHIELD_REPO', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
SEED, NREP, NINNER, RHO = 20261222, 400, 500, 0.963
TARGETS = [0.0, 0.005, 0.010, 0.015, 0.020, 0.030]
SIGMA = float(np.sqrt(1.0 / RHO ** 2 - 1.0))


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


d = pd.read_csv(os.path.join(P, '03_results/neoantigen_and_calibration/R5_row_level_oof_exposure_controls_dev_and_heldout.csv'))
d = d[(d.split_role == 'DEV_5FOLD_CV') & (~d.study_id.astype(str).str.startswith('COHORT_UNMAPPED'))]
g = d.groupby('study_id').label.agg(['size', 'sum'])
rng = np.random.default_rng(SEED)
rows = []
for tier, mn, mc in [('29 studies', 20, 5), ('13 studies', 40, 10)]:
    keep = list(g[(g['size'] >= mn) & (g['sum'] >= mc) & (g['size'] - g['sum'] >= mc)].index)
    S = [d[d.study_id == s] for s in keep]
    Y = [x.label.values.astype(int) for x in S]
    B = [x['r3_no_exposure_pep_logit'].values for x in S]
    W = np.array([len(y) for y in Y], float)
    SD = [b.std() for b in B]
    C = [y - y.mean() for y in Y]
    base_auc = np.array([auc(y, b) for y, b in zip(Y, B)])

    def new_scores(beta, r):
        return [b + beta * c + SIGMA * sd * r.standard_normal(len(b)) for b, c, sd in zip(B, C, SD)]

    def gain(beta, r):
        idx = r.integers(0, len(S), len(S))      # same estimator as the replicates: resampled studies, row-weighted
        dl = np.array([auc(y, s) for y, s in zip(Y, new_scores(beta, r))]) - base_auc
        return np.average(dl[idx], weights=W[idx])

    for tgt in TARGETS:
        lo_b, hi_b = -2.0, 2.0
        for _ in range(18):                       # bisection on beta with common random numbers
            mid = (lo_b + hi_b) / 2
            gm = np.mean([gain(mid, np.random.default_rng(SEED + k)) for k in range(150)])
            if gm < tgt: lo_b = mid
            else: hi_b = mid
        beta = (lo_b + hi_b) / 2
        hits, gains, cors = 0, [], []
        for _ in range(NREP):
            idx = rng.integers(0, len(S), len(S))
            ns = new_scores(beta, rng)
            dl = np.array([auc(Y[i], ns[i]) - base_auc[i] for i in range(len(S))])
            gains.append(np.average(dl[idx], weights=W[idx]))
            inner = rng.integers(0, len(S), (NINNER, len(S)))
            bs = (dl[inner] * W[inner]).sum(1) / W[inner].sum(1)
            hits += np.percentile(bs, 2.5) > 0
            cors.append(np.mean([np.corrcoef(B[i], ns[i])[0, 1] for i in range(len(S))]))
        rows.append(dict(tier=tier, n_studies=len(S), n_binders=int(W.sum()), target_gain=tgt, realised_gain=round(float(np.mean(gains)), 4),
                         score_corr=round(float(np.mean(cors)), 3), power=round(hits / NREP, 3), n_rep=NREP, n_inner=NINNER, seed=SEED))
        print(rows[-1], flush=True)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(P, '03_results/core_dev_ladder_and_controls/R9_empirical_power.csv'), index=False)
