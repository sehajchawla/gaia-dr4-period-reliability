"""Probability that a DR4 rotation period is correct, from DR4 catalogue columns only.
Training labels: LCDB U>=2 periods; correct = |P_DR4/P_LCDB - 1| <= 0.02.
Model: histogram gradient boosting, 10-fold stratified CV (out-of-fold predictions for evaluation),
isotonic calibration via CalibratedClassifierCV (cv=5; the five calibrated models are averaged, ensemble=True). Final model fitted to all labelled data and
applied to all 55,488 DR4 solutions."""
import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, brier_score_loss

def features(g):
    X = pd.DataFrame(index=g.index)
    X['logP'] = np.log10(g.spin_period.abs())
    X['ba'] = g.ba_ratio; X['ca'] = g.ca_ratio; X['ca_ba'] = g.ca_ratio / g.ba_ratio
    X['resid'] = g.phot_inv_sol_residuals
    X['n_tr'] = g.n_photometry_transits; X['n_obs'] = g.n_observations
    X['mag0'] = g.extrapolated_mag; X['slope'] = g.mag_phase_slope
    X['pole_lat'] = g.pole_lat; X['has2'] = g.pole_long2.notna().astype(int)
    for b in range(3, 7): X[f'bit{b}'] = (g.phot_inversion_flags // 2 ** b) % 2
    return X

g = pd.read_csv('data/dr4_spin.csv'); g = g[(g.spin_period.abs() < 9000) & (g.number_mp > 0)].reset_index(drop=True)
m = pd.read_csv('data/xmatch_classes.csv', low_memory=False)
lab = m[m.Unum >= 2][['number_mp', 'cls', 'cls2', 'Unum', 'AMAX']]
d = g.merge(lab, on='number_mp')
X = features(d); y = (d.cls == '1').astype(int).values
clf = CalibratedClassifierCV(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=1), method='isotonic', cv=5)
cv = StratifiedKFold(10, shuffle=True, random_state=2)
p = cross_val_predict(clf, X, y, cv=cv, method='predict_proba')[:, 1]
d['p_correct_oof'] = p
print('N', len(d), 'base rate', y.mean().round(3), 'AUC', round(roc_auc_score(y, p), 3), 'Brier', round(brier_score_loss(y, p), 3))
for thr in (0.5, 0.7, 0.8, 0.9):
    s = p >= thr; print(f'p>={thr}: keeps {s.mean()*100:.1f}% of sample, precision {y[s].mean()*100:.1f}%')
# baseline: DR4's own recommended cut (flags == 0), and Cellino's residual < 0.08 cut
for name, s in [('flags==0', d.phot_inversion_flags == 0), ('resid<0.08', d.phot_inv_sol_residuals < 0.08), ('flags0 & resid<0.08', (d.phot_inversion_flags == 0) & (d.phot_inv_sol_residuals < 0.08))]:
    print(f'{name}: keeps {s.mean()*100:.1f}%, precision {y[s].mean()*100:.1f}%')
# U=3 only evaluation
u3 = (d.Unum == 3).values; print('U=3 subset AUC', round(roc_auc_score(y[u3], p[u3]), 3))
# reliability for doubled & alias classes
print(d.groupby('cls2').p_correct_oof.median().round(2).to_string())
d.to_csv('data/reliability_oof.csv', index=False)
clf.fit(X, y)
print('boosting iterations of the five calibrated models (early stopping):', [c.estimator.n_iter_ for c in clf.calibrated_classifiers_])
g['p_correct'] = clf.predict_proba(features(g))[:, 1]
g[['number_mp', 'denomination', 'spin_period', 'p_correct']].to_csv('data/dr4_period_reliability.csv', index=False)
print('All DR4: fraction with p>=0.8:', round((g.p_correct >= 0.8).mean(), 3), ' p<0.5:', round((g.p_correct < 0.5).mean(), 3))
# permutation importance
from sklearn.inspection import permutation_importance
pi = permutation_importance(clf, X, y, scoring='roc_auc', n_repeats=5, random_state=0)
print(pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False).round(3).to_string())
