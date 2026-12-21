"""Numbers for the U=3-centred version of the paper (draft v4), and checks of the reliability score.
1. Median diameter of the samples.
2. U=3 versions of the recommendations: unflagged wrong fraction; b/a > 0.85; DR4 periods > 50 h; slow rotators.
3. Breakdown of the wrong U=3 periods (doubled, halved, aliases, near misses, unrelated).
4. Alias-family counts for U=3 (members as defined in 09) and the alias fraction of fast rotators.
5. Bootstrap uncertainty of the AUC of the adopted model (out-of-fold scores held fixed; the paired comparison of the classifiers is in 18).
6. Average precision for wrong periods, and the baselines.
7. Calibration of the score against U>=2 and U=3 labels in bins of the score.
8. Selection function: by LCDB period (U=3), fraction with a correct DR4 period and with correct and score >= 0.8.
9. High-score selection with out-of-fold scores for labeled objects; objects without an LCDB period.
10. DR4 periods above 200 h: fraction correct, and how many get a high score; precision of the score without the period.
11. Permutation importance on the held-out 20% (instead of the training data).
Writes data/selection_function.csv, data/calibration_bins.csv, data/period_dist_score_oof.csv."""
import importlib.util, os, warnings
import numpy as np, pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.inspection import permutation_importance
warnings.filterwarnings('ignore')
pr = lambda *a: print(*a, flush=True)
pc = lambda x: f'{100 * x:.1f}%'

spec = importlib.util.spec_from_file_location('m07', os.path.join(os.path.dirname(__file__), '07_reliability_model.py'))
src = open(spec.origin).read(); exec(src[src.index('def features'):src.index("g = pd.read_csv")])

m = pd.read_csv('data/xmatch_classes.csv', low_memory=False)
s = m[m.Unum >= 2].copy(); u = s[s.Unum >= 3].copy()
al = pd.read_csv('data/alias_members.csv')
s = s.merge(al.rename(columns={'alias': 'am'}), on='number_mp', how='left'); s['am'] = s.am.fillna(False).astype(bool)
u = s[s.Unum >= 3]
o = pd.read_csv('data/reliability_oof.csv'); v = pd.read_csv('data/dr4_period_vac.csv')

pr('== 1. median LCDB diameter: U>=2 %.1f km (N=%d with D), U=3 %.1f km (N=%d)' % (s.DIA.median(), s.DIA.notna().sum(), u.DIA.median(), u.DIA.notna().sum()))

pr('== 2. recommendations, U=3 (U>=2 in brackets)')
for lab, d in (('U=3', u), ('U>=2', s)):
    f0 = d[d.phot_inversion_flags == 0]
    pr(f' {lab}: unflagged N {len(f0)}, wrong {pc((f0.cls != "1").mean())} ({(f0.cls != "1").sum()})')
    r = d[d.ba_ratio > 0.85]
    pr(f' {lab}: b/a>0.85 N {len(r)}, correct {pc((r.cls == "1").mean())}, doubled {pc((r.cls == "2").mean())}; doubled with b/a>0.85: {pc((d[d.cls == "2"].ba_ratio > 0.85).mean())}')
    l = d[d.P > 50]
    pr(f' {lab}: DR4 P>50 h N {len(l)}, correct {pc((l.cls == "1").mean())}, LCDB P<50 h {pc((l.PERIOD < 50).mean())} ({(l.PERIOD < 50).sum()})')
    for lo, hi in ((20, 50), (50, 200), (200, 1e5)):
        k = d[(d.PERIOD >= lo) & (d.PERIOD < hi)]
        pr(f' {lab}: LCDB {lo}-{hi} h N {len(k)}, DR4 correct {pc((k.cls == "1").mean())}')

pr('== 3. wrong U=3 periods')
for lab, d in (('U=3', u), ('U>=2', s)):
    n = len(d); w = d.cls != '1'; R = d.P / d.PERIOD
    # mutually exclusive categories, assigned in this order: doubled/halved, alias family, simple ratio, near miss, unrelated
    dh = d.cls.isin(['2', '1/2']); am = w & ~dh & d.am
    simple = w & ~dh & ~am & d.cls.isin(['3/2', '2/3', '3', '1/3', '4'])
    near = w & ~dh & ~am & ~simple & (np.abs(R - 1) <= 0.10)
    unrel = w & ~dh & ~am & ~near & ~simple
    pr(f' {lab}: exclusive counts: wrong {w.sum()} = doubled/halved {dh.sum()} + alias {am.sum()} + simple {simple.sum()} + near {near.sum()} + unrelated {unrel.sum()}'
       f' (check {dh.sum() + am.sum() + simple.sum() + near.sum() + unrel.sum()})')
    pr(f' {lab}: N {n}; wrong {pc(w.mean())}; doubled {pc((d.cls == "2").mean())} halved {pc((d.cls == "1/2").mean())}; alias families {pc(am.mean())} ({am.sum()});'
       f' other simple ratios {pc(simple.mean())}; within 10% {pc(near.mean())}; unrelated {pc(unrel.mean())}; of unrelated >50 h {pc((d[unrel].P > 50).mean())}, >200 h {pc((d[unrel].P > 200).mean())}')

pr('== 4. alias families by quality code')
FD = 48 / s.P; FL = 48 / s.PERIOD
fam = {'F_D=F_L-12': FD - FL + 12, 'F_D=12-F_L': FD + FL - 12, 'F_D=28-F_L': FD + FL - 28, 'F_D=16-F_L': FD + FL - 16, 'F_D=F_L-16': FD - FL + 16}
wrong = ~s.cls.isin(['1', '2', '1/2'])
for k, D in fam.items():
    hit = wrong & (np.abs(D) < 0.05)
    pr(f' {k}: U>=2 {hit.sum()}, U=3 {(hit & (s.Unum >= 3)).sum()}')
for lab, d in (('U=3', u), ('U>=2', s)):
    f = d[(d.PERIOD > 2.4) & (d.PERIOD < 4)]
    pr(f' {lab}: alias fraction for 2.4<P<4 h: {pc(f.am.mean())} of {len(f)}; 4-6 h {pc(d[(d.PERIOD >= 4) & (d.PERIOD < 6)].am.mean())}; >8 h {pc(d[d.PERIOD > 8].am.mean())}')
f = u[(u.PERIOD > 2.4) & (u.PERIOD < 3.5)]
pr(f' U=3 2.4-3.5 h: N {len(f)}, correct {pc((f.cls == "1").mean())}, alias {pc(f.am.mean())}, alias share of wrong {pc(f.am.sum() / (f.cls != "1").sum())}')
for lab, d in (('U=3', u), ('U>=2', s)):
    f = d[(d.PERIOD > 2.4) & (d.PERIOD < 4)]
    pr(f' {lab} 2.4-4 h: N {len(f)}, correct {pc((f.cls == "1").mean())}, alias {pc(f.am.mean())}, alias share of wrong {pc(f.am.sum() / (f.cls != "1").sum())}')

pr('== 5. bootstrap uncertainty of the AUC (1000 resamples)')
y = (o.cls == '1').astype(int).values; p = o.p_correct_oof.values; u3 = (o.Unum >= 3).values
rng = np.random.default_rng(0); b, b3 = [], []
i3 = np.where(u3)[0]
for _ in range(1000):
    i = rng.integers(0, len(y), len(y)); b.append(roc_auc_score(y[i], p[i]))
    j = rng.choice(i3, len(i3)); b3.append(roc_auc_score(y[j], p[j]))
pr(f' adopted model: AUC {roc_auc_score(y, p):.3f} +- {np.std(b):.3f}; U=3 {roc_auc_score(y[u3], p[u3]):.3f} +- {np.std(b3):.3f}')

pr('== 6. average precision')
for lab, k in (('U>=2', np.ones(len(y), bool)), ('U=3', u3)):
    pr(f' {lab}: AP(correct) {average_precision_score(y[k], p[k]):.3f} (baseline {y[k].mean():.3f}); AP(wrong) {average_precision_score(1 - y[k], 1 - p[k]):.3f} (baseline {1 - y[k].mean():.3f})')

pr('== 7. calibration by score bin')
rows = []
for lo, hi in ((0, .2), (.2, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)):
    k = (p >= lo) & (p < hi)
    rows.append(dict(bin=f'{lo:.1f}-{min(hi, 1):.1f}', N=k.sum(), mean_score=p[k].mean(), obs_Uge2=y[k].mean(), N_U3=(k & u3).sum(),
                     mean_score_U3=p[k & u3].mean(), obs_U3=y[k & u3].mean()))
t = pd.DataFrame(rows).round(3); pr(t.to_string(index=False)); t.to_csv('data/calibration_bins.csv', index=False)
pr(f' U=3: mean score {p[u3].mean():.3f}, observed {y[u3].mean():.3f}')

pr('== 8. selection function (U=3, out-of-fold score)')
q = o[u3].copy(); q['ok'] = q.cls == '1'; q['hi'] = q.p_correct_oof >= 0.8
lcdb = m.set_index('number_mp').PERIOD; q['PL'] = q.number_mp.map(lcdb)
bins = [2.4, 3, 4, 6, 10, 20, 50, 200, 1e5]; lbl = ['2.4-3', '3-4', '4-6', '6-10', '10-20', '20-50', '50-200', '>200']
q['pb'] = pd.cut(q.PL, bins, labels=lbl, right=False)
t = q.groupby('pb', observed=True).agg(N=('ok', 'size'), correct=('ok', 'mean'), correct_and_ge08=('ok', lambda x: (x & q.loc[x.index, 'hi']).mean())).reset_index()
t[['correct', 'correct_and_ge08']] = (100 * t[['correct', 'correct_and_ge08']]).round(1)
pr(t.to_string(index=False))   # the file data/selection_function.csv is written in section 13

pr('== 9. high-score selection with out-of-fold scores for labeled objects')
v['p_use'] = v.p_correct; lab_idx = v.number_mp.isin(o.number_mp)
v.loc[lab_idx, 'p_use'] = v.loc[lab_idx, 'number_mp'].map(o.set_index('number_mp').p_correct_oof)
hi_final, hi_oof = v.p_correct >= 0.8, v.p_use >= 0.8
pr(f' score>=0.8: final model {hi_final.sum()} ({pc(hi_final.mean())}), with out-of-fold scores for labeled {hi_oof.sum()} ({pc(hi_oof.mean())});'
   f' labeled {(hi_oof & lab_idx).sum()} (final-model {(hi_final & lab_idx).sum()}), unlabeled {(hi_oof & ~lab_idx).sum()} of {(~lab_idx).sum()} ({pc((hi_oof & ~lab_idx).sum() / (~lab_idx).sum())})')
pr(f' precision of labeled with oof>=0.8: {pc(y[p >= 0.8].mean())}; U=3 {pc(y[u3 & (p >= 0.8)].mean())}')
pr(f' mean score: all (final model) {v.p_correct.mean():.3f}, sum {v.p_correct.sum():.0f}; with oof for labeled {v.p_use.mean():.3f}, sum {v.p_use.sum():.0f}; unlabeled {v[~lab_idx].p_correct.mean():.3f}')
h = lambda P: np.histogram(P, bins)[0] / len(P)
L = m[(m.Unum >= 3) & (m.PERIOD >= 2.4)].PERIOD
t = pd.DataFrame({'bin_h': lbl, 'DR4_all': h(v.P_abs), 'DR4_score_ge_0.8': h(v.P_abs[hi_oof]), 'DR4_unlabeled_score_ge_0.8': h(v.P_abs[hi_oof & ~lab_idx]),
                  'LCDB_U3_P_ge_2.4': h(L)})
t[t.columns[1:]] = (100 * t[t.columns[1:]]).round(1); pr(t.to_string(index=False)); t.to_csv('data/period_dist_score_oof.csv', index=False)

pr('== 10. DR4 periods above 200 h')
for lab, k in (('U>=2', np.ones(len(o), bool)), ('U=3', u3)):
    z = o[k & (o.spin_period.abs() > 200)]
    pr(f' {lab}: N {len(z)}, correct {pc((z.cls == "1").mean())}, oof score >= 0.8: {(z.p_correct_oof >= 0.8).sum()}, >= 0.5: {(z.p_correct_oof >= 0.5).sum()}')
# score without the period (same as 18): precision at >= 0.8 for the labeled objects
g = pd.read_csv('data/dr4_spin.csv'); g = g[(g.spin_period.abs() < 9000) & (g.number_mp > 0)].reset_index(drop=True)
d = g.merge(m[m.Unum >= 2][['number_mp', 'cls', 'Unum']], on='number_mp'); X = features(d); yy = (d.cls == '1').astype(int).values
est = CalibratedClassifierCV(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=1), method='isotonic', cv=5)
cv = StratifiedKFold(10, shuffle=True, random_state=2)
pn = cross_val_predict(est, X.drop(columns=['logP', 'bit4']), yy, cv=cv, method='predict_proba')[:, 1]
for c in (0.7, 0.8):
    pr(f' score without period >= {c}: retained {pc((pn >= c).mean())}, precision {pc(yy[pn >= c].mean())}; U=3 precision {pc(yy[(pn >= c) & (d.Unum >= 3).values].mean())}')
lp = d.spin_period.abs().values > 200; z = pn[lp]; yz = yy[lp]
pr(f' without period: labeled DR4 > 200 h with score >= 0.8: {(z >= 0.8).sum()} of {len(z)}, of which correct {pc(yz[z >= 0.8].mean())}; not selected: correct {pc(yz[z < 0.8].mean())}')

pr('== 11. permutation importance on the held-out 20%')
itr, ite = train_test_split(np.arange(len(yy)), test_size=0.2, stratify=yy, random_state=3)
est.fit(X.iloc[itr], yy[itr])
pi = permutation_importance(est, X.iloc[ite], yy[ite], scoring='roc_auc', n_repeats=10, random_state=0)
pr(pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).round(3).to_string())

pr('== 12. shape, amplitude and flags for U=3')
b = pd.cut(u.ba_ratio, [0, .5, .6, .7, .8, .85, .9, 1])
pr(u.groupby(b, observed=True).agg(N=('cls', 'size'), correct=('cls', lambda x: round(100 * (x == '1').mean(), 1)),
                                   dshare=('cls', lambda x: round(100 * (x == '2').sum() / max(1, (x.isin(['1', '2'])).sum()), 1))).to_string())
for lo, hi in ((0.1, 0.2), (0.5, 9)):
    k = u[(u.AMAX > lo) & (u.AMAX <= hi)]; pr(f' U=3 alias fraction for A {lo}-{hi}: {pc(k.am.mean())} of {len(k)}')
pr(f' aliased U=3: unflagged {pc((u[u.am].phot_inversion_flags == 0).mean())}, bit 3 {pc(((u[u.am].phot_inversion_flags // 8) % 2).mean())}; whole U=3 unflagged {pc((u.phot_inversion_flags == 0).mean())}')
dd = u[u.cls == '2']; cc = u[u.cls == '1']
pr(f' U=3 doubled N {len(dd)}: unflagged {pc((dd.phot_inversion_flags == 0).mean())} vs correct {pc((cc.phot_inversion_flags == 0).mean())}; median b/a {dd.ba_ratio.median():.2f} vs {cc.ba_ratio.median():.2f};'
   f' median residual {dd.phot_inv_sol_residuals.median():.3f} vs {cc.phot_inv_sol_residuals.median():.3f}')
lo = u[u.AMAX <= 0.2]; pr(f' U=3 A<0.2: median residual doubled {lo[lo.cls == "2"].phot_inv_sol_residuals.median():.3f} (N {(lo.cls == "2").sum()}) vs correct {lo[lo.cls == "1"].phot_inv_sol_residuals.median():.3f}')

pr('== 13. Table of the period distribution and the selection function (U=3, N=3696)')
bins = [0, 2.4, 3, 4, 6, 10, 20, 50, 200, 1e5]; lbl = ['<2.4', '2.4-3', '3-4', '4-6', '6-10', '10-20', '20-50', '50-200', '>200']
qq = o[u3].copy(); qq['PL'] = qq.number_mp.map(lcdb); qq['PD'] = qq.spin_period.abs(); qq['ok'] = qq.cls == '1'; qq['hi'] = qq.p_correct_oof >= 0.8
t = pd.DataFrame({'bin_h': lbl, 'LCDB_pct': 100 * np.histogram(qq.PL, bins)[0] / len(qq), 'DR4_pct': 100 * np.histogram(qq.PD, bins)[0] / len(qq),
                  'DR4_score_ge_0.8_pct': 100 * np.histogram(qq.PD[qq.hi], bins)[0] / qq.hi.sum()})
qq['pb'] = pd.cut(qq.PL, bins, labels=lbl, right=False)
a = qq.groupby('pb', observed=False).agg(N=('ok', 'size'), correct=('ok', 'mean'), correct_hi=('ok', lambda x: (x & qq.loc[x.index, 'hi']).mean())).reset_index(drop=True)
t = pd.concat([t, a], axis=1); t[['correct', 'correct_hi']] *= 100
pr(t.round(1).to_string(index=False)); pr(f' N with score >= 0.8: {qq.hi.sum()}'); t.round(1).to_csv('data/selection_function.csv', index=False)

pr('== 14. further checks for v4')
g0 = pd.read_csv('data/dr4_spin.csv'); L = pd.read_csv('data/lcdb_summary.csv', low_memory=False); L['Unum'] = L.U.astype(str).str[0].map({'1': 1, '2': 2, '3': 3, '0': 0})
big = g0[g0.spin_period.abs() > 9000].merge(L[['NUMBER', 'Unum']], left_on='number_mp', right_on='NUMBER'); big = big[big.Unum >= 2]
pr(f' rows with |P| > 9000 h that have an LCDB period: {len(big)} (U=3: {(big.Unum >= 3).sum()}); U=3 correct with them included: {pc((u.cls == "1").sum() / (len(u) + (big.Unum >= 3).sum()))} vs {pc((u.cls == "1").mean())}')
lo = u[u.AMAX <= 0.2]
pr(f' U=3 A<=0.2: doubled {(lo.cls == "2").sum()}, unflagged doubled {pc((lo[lo.cls == "2"].phot_inversion_flags == 0).mean())} vs correct {pc((lo[lo.cls == "1"].phot_inversion_flags == 0).mean())}')
k = u[u.PERIOD >= 2.4]; pr(f' U=3 correct without P_LCDB < 2.4 h: {(k.cls == "1").sum()} of {len(k)} = {100 * (k.cls == "1").mean():.2f}%')
q3 = o[u3]
for lo_, hi_ in ((0, 0.1), (0.1, 0.15), (0.3, 9)):
    k = q3[(q3.AMAX > lo_) & (q3.AMAX <= hi_)] if lo_ > 0 else q3[q3.AMAX <= hi_]
    pr(f' U=3 A in ({lo_}, {hi_}]: N {len(k)}, mean score {k.p_correct_oof.mean():.2f}, correct {pc((k.cls == "1").mean())}')
