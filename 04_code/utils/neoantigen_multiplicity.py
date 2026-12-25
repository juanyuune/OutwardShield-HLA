"""Familywise (max-T) adjustment for the six neoantigen increments over mutant presentation.
Refits the six 5-fold study-grouped OOF logistic additions (as r5_step1) on the binder-conditioned subset, then uses ONE shared
study-cluster bootstrap for all six so the joint distribution is respected. Writes 03_results/neoantigen_and_calibration/R9_neoantigen_multiplicity.csv"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "02_data" / "R4_paired_mutant_vs_wildtype_neoantigens.csv")
d = df[(df.mut_affinity_nm <= 500.0) | (df.has_multimer_assay == 1)].reset_index(drop=True)
y = d.label.values.astype(int); pres = logit(np.clip(d.mut_mhcflurry_pres.values.astype(float), 1e-4, 1 - 1e-4))
folds = list(GroupKFold(5).split(d, y, groups=d.study_id.values))
cols = ["stageA_exposure_x_b62_step", "canonical_bulge_x_b62_step", "b62_step_dissimilarity",
        "is_bulge_mut", "paired_wt_foreignness_b62", "dai_logit_pres_mut_minus_wt"]
studies = []
for sid, g in d.groupby("study_id"):
    yg = g.label.values
    if not str(sid).startswith("COHORT_UNMAPPED") and len(yg) >= 20 and yg.sum() >= 5 and (len(yg) - yg.sum()) >= 5:
        studies.append((sid, g.index.values))
w = np.array([len(i) for _, i in studies], float); K = len(studies)
base = np.array([roc_auc_score(y[i], pres[i]) for _, i in studies])
D = []
for c in cols:
    f = d[c].values.astype(float); oof = np.zeros(len(d))
    for tr, va in folds:
        X = np.column_stack([pres, f]); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        oof[va] = LogisticRegression(C=0.25).fit((X[tr] - mu) / sd, y[tr]).decision_function((X[va] - mu) / sd)
    D.append(np.array([roc_auc_score(y[i], oof[i]) for _, i in studies]) - base)
D = np.array(D)
obs = (D * w).sum(1) / w.sum()
rng = np.random.default_rng(42); B = 20000
idx = rng.integers(0, K, size=(B, K)); wb = w[idx]
bd = np.stack([(wb * D[v][idx]).sum(1) / wb.sum(1) for v in range(6)], 1)
se = bd.std(0, ddof=1)
t_obs = obs / se
null_max = ((bd - obs) / se).max(1)
null_abs = np.abs((bd - obs) / se).max(1)
rows = []
for v, c in enumerate(cols):
    p1 = max((bd[:, v] <= 0).mean(), 1 / B)
    rows.append(dict(feature=c, K_studies=K, delta=round(obs[v], 4), unadj_P_le0=round(p1, 5),
                     bonferroni_P=round(min(1, 6 * p1), 5), maxT_adj_P=round((null_max >= t_obs[v]).mean(), 5),
                     CI95_unadj=f"{np.percentile(bd[:, v], 2.5):+.4f}..{np.percentile(bd[:, v], 97.5):+.4f}",
                     CI95_simultaneous=f"{obs[v] - np.percentile(null_abs, 95) * se[v]:+.4f}..{obs[v] + np.percentile(null_abs, 95) * se[v]:+.4f}"))
out = pd.DataFrame(rows); out.to_csv(ROOT / "03_results" / "neoantigen_and_calibration" / "R9_neoantigen_multiplicity.csv", index=False)
pd.set_option("display.width", 220); print(out.to_string(index=False))
