"""Checks of the reliability score.
1. Comparison of classifiers on the same features and the same 10-fold cross-validation as 07:
   logistic regression, random forest, a small neural network and the gradient-boosted trees of 07.
2. Training on U=3 only versus U>=2, evaluated on the U=3 objects.
3. A single held-out test set (80/20 split), in addition to the cross-validation.
4. Precision, recall, accuracy and F1 at fixed thresholds of the out-of-fold score.
5. Distribution of DR4 periods for the whole catalog, for solutions with a high score, and for the LCDB.
6. The same model without the LCDB periods from sparse-data inversion, which can include Gaia photometry (Appendix B).
Writes data/score_model_comparison.csv, data/score_thresholds.csv, data/period_dist_score.csv and figures/fig6_period_dist.png."""
import importlib.util, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
warnings.filterwarnings('ignore')
pr = lambda *a: print(*a, flush=True)

spec = importlib.util.spec_from_file_location('m07', os.path.join(os.path.dirname(__file__), '07_reliability_model.py'))
src = open(spec.origin).read(); features_src = src[src.index('def features'):src.index("g = pd.read_csv")]
exec(features_src)                                   # same feature definition as 07, without running 07

g = pd.read_csv('data/dr4_spin.csv'); g = g[(g.spin_period.abs() < 9000) & (g.number_mp > 0)].reset_index(drop=True)
m = pd.read_csv('data/xmatch_classes.csv', low_memory=False)
d = g.merge(m[m.Unum >= 2][['number_mp', 'cls', 'Unum', 'PERIOD']], on='number_mp')
X = features(d); y = (d.cls == '1').astype(int).values; u3 = (d.Unum >= 3).values
cv = StratifiedKFold(10, shuffle=True, random_state=2)
cal = lambda est: CalibratedClassifierCV(est, method='isotonic', cv=5)
imp = lambda *steps: make_pipeline(SimpleImputer(strategy='median', add_indicator=True), *steps)
models = {
    'Logistic regression': cal(imp(StandardScaler(), LogisticRegression(max_iter=2000))),
    'Random forest': cal(imp(RandomForestClassifier(500, min_samples_leaf=5, n_jobs=-1, random_state=1))),
    'Neural network (MLP)': cal(imp(StandardScaler(), MLPClassifier((32, 16), alpha=1e-3, max_iter=500, early_stopping=True, random_state=1))),
    'Gradient-boosted trees (adopted)': cal(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=1)),
}
pr('== 1. classifier comparison (10-fold out-of-fold, N=%d, base rate %.3f; U=3: N=%d, base rate %.3f)' % (len(y), y.mean(), u3.sum(), y[u3].mean()))
rows, P = [], {}
for name, est in models.items():
    p = cross_val_predict(est, X, y, cv=cv, method='predict_proba')[:, 1]; P[name] = p
    rows.append(dict(model=name, AUC=roc_auc_score(y, p), AUC_U3=roc_auc_score(y[u3], p[u3]), AP=average_precision_score(y, p),
                     Brier=brier_score_loss(y, p), logloss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
                     precision_at_70=y[p >= .7].mean(), retained_at_70=(p >= .7).mean()))
t = pd.DataFrame(rows).round(3); pr(t.to_string(index=False)); t.to_csv('data/score_model_comparison.csv', index=False)
o = pd.read_csv('data/reliability_oof.csv')
pr('adopted model identical to 07:', np.allclose(P['Gradient-boosted trees (adopted)'], o.set_index('number_mp').loc[d.number_mp].p_correct_oof.values))

pr('== 2. training on U=3 only (10-fold within the 3696 U=3 objects) vs U>=2 model, evaluated on U=3')
X3, y3 = X[u3], y[u3]
p3 = cross_val_predict(models['Gradient-boosted trees (adopted)'], X3, y3, cv=StratifiedKFold(10, shuffle=True, random_state=2), method='predict_proba')[:, 1]
pp = P['Gradient-boosted trees (adopted)'][u3]
for name, q in (('trained on U=3', p3), ('trained on U>=2', pp)):
    pr(name, 'AUC %.3f  AP %.3f  Brier %.3f  precision at p>=0.7: %.3f (retained %.3f)' % (roc_auc_score(y3, q), average_precision_score(y3, q), brier_score_loss(y3, q), y3[q >= .7].mean(), (q >= .7).mean()))

pr('== 2b. paired bootstrap of AUC differences (1000 resamples of the objects, out-of-fold scores held fixed)')
P3 = np.full(len(y), np.nan); P3[u3] = p3
ab = {'GBT': P['Gradient-boosted trees (adopted)'], 'RF': P['Random forest'], 'NN': P['Neural network (MLP)'], 'LR': P['Logistic regression']}
rng = np.random.default_rng(0); i3 = np.where(u3)[0]; res = {}
pairs = [('GBT', 'RF'), ('GBT', 'NN'), ('GBT', 'LR'), ('NN', 'RF')]
for _ in range(1000):
    i = rng.integers(0, len(y), len(y)); j = rng.choice(i3, len(i3))
    for a_, b_ in pairs:
        res.setdefault(f'{a_}-{b_} U>=2', []).append(roc_auc_score(y[i], ab[a_][i]) - roc_auc_score(y[i], ab[b_][i]))
        res.setdefault(f'{a_}-{b_} U=3', []).append(roc_auc_score(y[j], ab[a_][j]) - roc_auc_score(y[j], ab[b_][j]))
    res.setdefault('GBT(U>=2 training)-GBT(U=3 training) U=3', []).append(roc_auc_score(y[j], ab['GBT'][j]) - roc_auc_score(y[j], P3[j]))
for k_, v_ in res.items():
    v_ = np.array(v_); pr(f' {k_:42s} {v_.mean():+.4f} +- {v_.std():.4f}  95% [{np.percentile(v_, 2.5):+.4f}, {np.percentile(v_, 97.5):+.4f}]')

pr('== 3. held-out test set (stratified 80/20 split; isotonic calibration by 5-fold CV inside the training part)')
itr, ite = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=3)
pr('held-out test set: N', len(ite), ' U=3', int(u3[ite].sum()))
est = models['Gradient-boosted trees (adopted)'].fit(X.iloc[itr], y[itr]); pt = est.predict_proba(X.iloc[ite])[:, 1]; yt = y[ite]
pr('test N %d  AUC %.3f  AUC(U=3) %.3f  AP %.3f  Brier %.3f  precision at p>=0.7 %.3f retained %.3f' % (len(ite), roc_auc_score(yt, pt), roc_auc_score(yt[u3[ite]], pt[u3[ite]]),
   average_precision_score(yt, pt), brier_score_loss(yt, pt), yt[pt >= .7].mean(), (pt >= .7).mean()))

pr('== 4. thresholds (out-of-fold score of 07)')
p = P['Gradient-boosted trees (adopted)']; rows = []
for lab, sel in (('U>=2', np.ones(len(y), bool)), ('U=3', u3)):
    yy, qq = y[sel], p[sel]
    cands = [('flags = 0', (d.phot_inversion_flags == 0).values[sel])] + [(f'score >= {c}', qq >= c) for c in (0.5, 0.6, 0.7, 0.8, 0.9)]
    for name, k in cands:
        tp = (k & (yy == 1)).sum(); fp = (k & (yy == 0)).sum(); fn = (~k & (yy == 1)).sum(); tn = (~k & (yy == 0)).sum()
        prec, rec = tp / (tp + fp), tp / (tp + fn)
        rows.append(dict(sample=lab, selection=name, retained=k.mean(), precision=prec, recall=rec, accuracy=(tp + tn) / len(yy),
                         F1=2 * prec * rec / (prec + rec), false_pos_rate=fp / (fp + tn)))
t = pd.DataFrame(rows).round(3); pr(t.to_string(index=False)); t.to_csv('data/score_thresholds.csv', index=False)

pr('== 5. period distribution')
v = pd.read_csv('data/dr4_period_vac.csv'); L = m[m.Unum >= 3]
# labeled objects: use the out-of-fold score, since the final model has seen them
lab_idx = v.number_mp.isin(o.number_mp); v['p_sel'] = v.p_correct
v.loc[lab_idx, 'p_sel'] = v.loc[lab_idx, 'number_mp'].map(o.set_index('number_mp').p_correct_oof)
bins = [2.4, 3, 4, 6, 10, 20, 50, 200, 1e5]; lbl = ['2.4-3', '3-4', '4-6', '6-10', '10-20', '20-50', '50-200', '>200']
h = lambda P, w=None: np.histogram(P, bins, weights=w)[0] / (np.sum(w) if w is not None else len(P))
hi = v.p_sel >= 0.8
t = pd.DataFrame({'bin_h': lbl, 'DR4_all': h(v.P_abs), 'DR4_score_weighted': h(v.P_abs, v.p_correct), 'DR4_score_ge_0.8': h(v.P_abs[hi]),
                  'DR4_unlabeled_score_ge_0.8': h(v.P_abs[hi & ~lab_idx]), 'LCDB_U3_P_ge_2.4': h(L.PERIOD[L.PERIOD >= 2.4])})
t[t.columns[1:]] = (100 * t[t.columns[1:]]).round(1); pr('N all', len(v), ' score>=0.8', hi.sum(), ' LCDB U=3 >=2.4 h', (L.PERIOD >= 2.4).sum()); pr(t.to_string(index=False))
t.to_csv('data/period_dist_score.csv', index=False)
nl = ~v.number_mp.isin(m[m.Unum >= 2].number_mp)
pr('objects without LCDB U>=2: N', nl.sum(), ' score>=0.8:', (hi & nl).sum(), ' median P all %.2f, score>=0.8 %.2f h' % (v[nl].P_abs.median(), v[nl & hi].P_abs.median()))

# the score uses the period itself; refit without logP and bit 4 (period outside 3-500 h) to see how much of the
# shape of the high-score distribution comes from that feature
drop = ['logP', 'bit4']; est = models['Gradient-boosted trees (adopted)']
pn = cross_val_predict(est, X.drop(columns=drop), y, cv=cv, method='predict_proba')[:, 1]
pr('score without period features: AUC %.3f (U=3 %.3f), precision at p>=0.7 %.3f retained %.3f' % (roc_auc_score(y, pn), roc_auc_score(y[u3], pn[u3]), y[pn >= .7].mean(), (pn >= .7).mean()))
gc = g.copy(); est.fit(X.drop(columns=drop), y); pc = est.predict_proba(features(gc).drop(columns=drop))[:, 1]
# labeled objects: out-of-fold period-free score, as for the adopted score
lab_g = gc.number_mp.isin(d.number_mp).values; pc[lab_g] = pd.Series(pn, index=d.number_mp.values).loc[gc.number_mp[lab_g]].values
hn = pc >= 0.8; t['DR4_noP_score_ge_0.8'] = (100 * h(gc.spin_period.abs()[hn])).round(1)
pr('N score(no P)>=0.8:', hn.sum(), ' of which > 200 h: %.1f%%' % (100 * (gc.spin_period.abs()[hn] > 200).mean())); pr(t.to_string(index=False)); t.to_csv('data/period_dist_score.csv', index=False)

sys.path.insert(0, os.path.dirname(__file__)); import style; import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(3.6, 2.8))
lb = np.log10(np.r_[2.4, np.logspace(np.log10(2.5), 4, 40)])
for lab_, P_, w, kw in (('DR4, all', v.P_abs, None, dict(color='0.5', lw=1.2)),
                        ('DR4, score $\\geq0.8$', v.P_abs[hi], None, dict(color='C0', lw=1.5)),
                        ('DR4 without LCDB period, score $\\geq0.8$', v.P_abs[hi & ~lab_idx], None, dict(color='C1', lw=1.2, ls='-.')),
                        ('DR4, score without period $\\geq0.8$', gc.spin_period.abs()[hn], None, dict(color='C2', lw=1.2, ls=':')),
                        ('LCDB, $U=3$', L.PERIOD[L.PERIOD >= 2.4], None, dict(color='C3', lw=1.2, ls='--'))):
    c, _ = np.histogram(np.log10(P_), lb); ax.stairs(c / c.sum() / np.diff(lb), lb, label=f'{lab_} ({len(P_):,})', **kw)
ax.set_xlabel('$\\log_{10}$ period (h)'); ax.set_ylabel('Density'); ax.set_ylim(0, 2.6); ax.legend(fontsize=6, frameon=False, loc='upper right')
fig.tight_layout(); fig.savefig('figures/fig6_period_dist.png'); plt.close()

pr('== 6. labels independent of Gaia: the same model without the LCDB periods from sparse-data inversion (SurvA = LCI-W),')
pr('      which can include Gaia DR2 photometry; 10-fold out-of-fold, evaluated on all remaining U>=2 and on U=3')
Ls = pd.read_csv('data/lcdb_summary.csv', low_memory=False)[['NUMBER', 'SurvA']].drop_duplicates('NUMBER')
sa = d[['number_mp']].merge(m[['number_mp', 'NUMBER']].drop_duplicates('number_mp'), on='number_mp', how='left').merge(Ls, on='NUMBER', how='left').SurvA.values
keep = sa != 'LCI-W'
pk = cross_val_predict(models['Gradient-boosted trees (adopted)'], X[keep], y[keep], cv=cv, method='predict_proba')[:, 1]
pa = P['Gradient-boosted trees (adopted)'][keep]; yk, u3k = y[keep], u3[keep]
pr('removed', int((~keep).sum()), ' remaining N', int(keep.sum()), ' U=3', int(u3k.sum()))
for name, q in (('trained without LCI-W', pk), ('adopted model, same objects', pa)):
    pr(name, ' AUC %.3f  AUC(U=3) %.3f  Brier %.3f  precision at p>=0.8 %.3f (retained %.3f)  U=3: precision at p>=0.8 %.3f (retained %.3f)' % (
       roc_auc_score(yk, q), roc_auc_score(yk[u3k], q[u3k]), brier_score_loss(yk, q), yk[q >= .8].mean(), (q >= .8).mean(),
       yk[u3k][q[u3k] >= .8].mean(), (q[u3k] >= .8).mean()))
