import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc
P = os.environ.get('OUTSHIELD_REPO', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
r = pd.read_csv(P + '/03_results/neoantigen_and_calibration/R5_row_level_oof_exposure_controls_dev_and_heldout.csv')
b = pd.read_csv(P + '/02_data/R1_presented_host_independent_binders_with_pmid.csv')[['cohort', 'study_id', 'mhc', 'pep', 'mhcflurry_presentation', 'munis', 'foreignness_b62']].drop_duplicates(['cohort', 'study_id', 'mhc', 'pep'])
r = r.merge(b, on=['cohort', 'study_id', 'mhc', 'pep'])
dev, ho = r[r.split_role == 'DEV_5FOLD_CV'], r[r.split_role != 'DEV_5FOLD_CV']
V = {'true': 'r4_true_stageA_pep_logit', 'fixed': 'r4_fixed_position_pep_logit', 'shuffled': 'r4_shuffled_exposure_pep_logit', 'inverted': 'r4_inverted_exposure_pep_logit'}
N0 = 'r3_no_exposure_pep_logit'
def tier(d, mn, mc):
    S = [s for s, x in d.groupby('study_id') if len(x) >= mn and x.label.sum() >= mc and len(x) - x.label.sum() >= mc]
    return d[d.study_id.isin(S)]
def per(t, c): return np.array([[len(x), auc(x.label, x[c])] for _, x in t.groupby('study_id')])
rng = np.random.default_rng(20261222); out = []
for tn, (mn, mc) in {'K29': (20, 5), 'K13': (40, 10)}.items():
    t = tier(dev, mn, mc); a0 = per(t, N0); n = a0[:, 0]
    for k, c in V.items():
        a1 = per(t, c); d = a1[:, 1] - a0[:, 1]; obs = np.average(d, weights=n)
        bs = [np.average(d[i], weights=n[i]) for i in (rng.integers(0, len(n), len(n)) for _ in range(2000))]
        out.append((tn, k, round(obs, 4), round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4), int((d > 0).sum()), len(n)))
print(pd.DataFrame(out, columns=['tier', 'variant_minus_no_exposure', 'delta', 'lo', 'hi', 'studies_better', 'K']).to_string(index=False))
for mn, mc in [(15, 3), (10, 2)]:
    t = tier(ho, mn, mc); res = {}
    for c in ['mhcflurry_presentation', 'munis', 'foreignness_b62', N0, V['true']]:
        a = per(t, c); res[c] = round(np.average(a[:, 1], weights=a[:, 0]), 3)
    print('frozen floor', (mn, mc), 'K', t.study_id.nunique(), 'n', len(t), res)
