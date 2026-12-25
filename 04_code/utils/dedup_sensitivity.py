import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as auc
P = os.environ.get('OUTSHIELD_REPO', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
b = pd.read_csv(P + '/02_data/R1_presented_host_independent_binders_with_pmid.csv')
dev = b[b.split_role == 'DEV_5FOLD_CV'].copy(); K = ['mhc', 'pep']
g = b.groupby(K).label.agg(['size', 'nunique'])
print('rows', len(b), 'unique pairs', len(g), 'conflicting pairs', int((g['nunique'] > 1).sum()))
t = dev.groupby(['study_id', 'mhc', 'pep']).agg(n=('label', 'size'), pos=('label', 'sum')).reset_index()
t['lab'] = np.where(t.pos * 2 > t.n, 1, np.where(t.pos * 2 < t.n, 0, -1))
B = dev.drop_duplicates(['study_id', 'mhc', 'pep']).drop(columns='label').merge(t[['study_id', 'mhc', 'pep', 'lab']], on=['study_id', 'mhc', 'pep'])
B = B[B.lab >= 0].rename(columns={'lab': 'label'})
C = dev[~dev.set_index(K).index.isin(g[g['nunique'] > 1].index)]
def tier(d, mn, mc):
    S = [s for s, x in d.groupby('study_id') if len(x) >= mn and x.label.sum() >= mc and len(x) - x.label.sum() >= mc]
    return d[d.study_id.isin(S)]
def wm(d, c):
    st = [(len(x), auc(x.label, x[c])) for _, x in d.groupby('study_id')]
    return np.average([a for _, a in st], weights=[n for n, _ in st])
rows = []
for nm, d in {'A row-level': dev, 'B one row per study-allele-peptide': B, 'C drop conflicting pairs': C}.items():
    for tn, (mn, mc) in {'K29': (20, 5), 'K13': (40, 10)}.items():
        x = tier(d, mn, mc)
        f, m = wm(x, 'foreignness_b62'), wm(x, 'mhcflurry_presentation')
        rows.append(dict(variant=nm, tier=tn, K=x.study_id.nunique(), n=len(x), fore_pooled=auc(x.label, x.foreignness_b62), fore_within=f, flurry_pooled=auc(x.label, x.mhcflurry_presentation), flurry_within=m, gap=m - f))
R = pd.DataFrame(rows).round(3); print(R.to_string(index=False))
R.to_csv(P + '/03_results/core_dev_ladder_and_controls/R10_duplicate_conflict_sensitivity.csv', index=False)
