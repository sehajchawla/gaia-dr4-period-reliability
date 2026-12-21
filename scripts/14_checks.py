"""Numbers quoted in the paper that are not produced by the other scripts:
doubling by quality code at matched amplitude, the b/a > 0.85 warning flag, doubled vs correct solutions for U = 3,
effect of the 2.4 h lower limit of DR4, period distribution, unrelated failures, calibration of the score by amplitude,
logistic regression of doubling, daily LCDB aliases, satellites, chance rate of the alias classifier in the simulation."""
import pandas as pd, numpy as np
import statsmodels.api as sm

m = pd.read_csv('data/xmatch_classes.csv', low_memory=False)
s = m[m.Unum >= 2].copy(); u3 = s[s.Unum >= 3]
pr = lambda *a: print(*a, flush=True)

pr('== doubling vs quality code at matched amplitude (correct or doubled, A known)')
d = s[s.cls.isin(['1', '2']) & (s.AMAX > 0)].copy()
d['dbl'] = (d.cls == '2').astype(int); d['U3'] = (d.Unum >= 3).astype(int); d['lA'] = np.log10(d.AMAX)
r = sm.Logit(d.dbl, sm.add_constant(d[['lA', 'U3']])).fit(disp=0)
pr(r.params.round(3).to_dict(), r.bse.round(3).to_dict(), 'N', len(d), 'k', d.dbl.sum())
pr('odds ratio U3 vs U2 at fixed amplitude', np.exp(r.params.U3).round(2), 'CI', np.exp(r.conf_int().loc['U3']).round(2).tolist())
for lab, q in (('U=2', d[d.U3 == 0]), ('U=3', d[d.U3 == 1])):
    g = q.groupby(pd.cut(q.AMAX, [0, .1, .15, .2, .3, .5, 3]), observed=True).dbl.agg(['size', 'sum', 'mean'])
    pr(lab); pr(g.round(3).to_string())
pr('f2 overall U=2 only', d[d.U3 == 0].dbl.mean().round(4), 'U=3', d[d.U3 == 1].dbl.mean().round(4))

pr('== b/a > 0.85 warning flag (U>=2)')
hb = s.ba_ratio > 0.85
pr('N', hb.sum(), 'correct', (s[hb].cls == '1').mean().round(3), 'doubled', (s[hb].cls == '2').mean().round(3))
pr('recall: doubled with b/a>0.85', (s[s.cls == '2'].ba_ratio > .85).mean().round(3), ' correct with b/a>0.85', (s[s.cls == '1'].ba_ratio > .85).mean().round(3))
lo = hb & (s.AMAX < 0.2)
pr('b/a>0.85 and A<0.2: N', lo.sum(), 'correct', (s[lo].cls == '1').mean().round(3), 'doubled', (s[lo].cls == '2').mean().round(3))

pr('== doubled vs correct, U=3')
for lab, q in (('U>=2', s), ('U=3', u3)):
    c, w = q[q.cls == '1'], q[q.cls == '2']
    pr(lab, 'n', len(c), len(w), 'median b/a', round(c.ba_ratio.median(), 2), round(w.ba_ratio.median(), 2),
       'median resid', round(c.phot_inv_sol_residuals.median(), 4), round(w.phot_inv_sol_residuals.median(), 4),
       'flags0', round((c.phot_inversion_flags == 0).mean(), 2), round((w.phot_inversion_flags == 0).mean(), 2))
# residuals at matched amplitude (U>=2)
q = s[s.cls.isin(['1', '2']) & (s.AMAX > 0)]
for b, g in q.groupby(pd.cut(q.AMAX, [0, .15, .3, 3]), observed=True):
    pr('A', b, 'resid correct/doubled', round(g[g.cls == '1'].phot_inv_sol_residuals.median(), 4), round(g[g.cls == '2'].phot_inv_sol_residuals.median(), 4), 'n doubled', (g.cls == '2').sum())

pr('== effect of the 2.4 h lower limit')
pr('U>=2 with P_LCDB<2.4:', (s.PERIOD < 2.4).sum(), ' classes', s[s.PERIOD < 2.4].cls.value_counts().to_dict())
for lab, q in (('U>=2', s), ('U=3', u3)):
    k = q[q.PERIOD >= 2.4]; pr(lab, 'success excl. P<2.4:', round((k.cls == '1').mean(), 4), 'N', len(k))
k = u3[(u3.PERIOD >= 2.4) & (u3.PERIOD < 3.5)]; pr('U=3 2.4<=P<3.5 success', round((k.cls == '1').mean(), 3), 'N', len(k))

pr('== period distribution, U=3 (all 3696 objects in denominator)')
b = [0, 2.4, 3, 4, 6, 10, 20, 50, 1e9]
for c in ('PERIOD', 'P'):
    pr(c, (100 * pd.cut(u3[c], b).value_counts(sort=False) / len(u3)).round(1).tolist())

pr('== unrelated failures')
for lab, q in (('U>=2', s), ('U=3', u3)):
    o = q[q.cls == 'other']
    pr(lab, 'other frac', round(len(o) / len(q), 3), 'P_DR4>50', round((o.P > 50).mean(), 2), '>200', round((o.P > 200).mean(), 2),
       'bit4 set', round(((o.phot_inversion_flags & 16) > 0).mean(), 2), 'bit3 set', round(((o.phot_inversion_flags & 8) > 0).mean(), 2))
    c = q[q.cls == '1']; pr('   correct: bit4', round(((c.phot_inversion_flags & 16) > 0).mean(), 2), 'bit3', round(((c.phot_inversion_flags & 8) > 0).mean(), 2), 'P>50', round((c.P > 50).mean(), 3))
    pr('   success for P_DR4>50:', round((q[q.P > 50].cls == '1').mean(), 3), 'N', (q.P > 50).sum(), ' P_LCDB>50 among them', round((q[q.P > 50].PERIOD > 50).mean(), 2))
g = pd.read_csv('data/dr4_spin.csv'); g = g[(g.spin_period.abs() < 9000) & (g.number_mp > 0)]
P = g.spin_period.abs(); pr('catalogue P>50', round((P > 50).mean(), 3), ' >1000:', (P > 1000).sum(), ' N', len(g))

pr('== calibration of out-of-fold score')
o = pd.read_csv('data/reliability_oof.csv'); o['y'] = (o.cls == '1').astype(int)
pr(o.groupby(pd.cut(o.AMAX, [0, .1, .15, .2, .3, .5, 3]), observed=True).agg(n=('y', 'size'), pred=('p_correct_oof', 'mean'), obs=('y', 'mean')).round(3).to_string())
pr('U=3: pred', o[o.Unum >= 3].p_correct_oof.mean().round(3), 'obs', o[o.Unum >= 3].y.mean().round(3))
pr('U=2: pred', o[o.Unum < 3].p_correct_oof.mean().round(3), 'obs', o[o.Unum < 3].y.mean().round(3))
pr('mean OOF score', o.p_correct_oof.mean().round(3))
v = pd.read_csv('data/dr4_period_vac.csv'); inl = v.number_mp.isin(m.number_mp); inl2 = v.number_mp.isin(s.number_mp)
pr('objects not in LCDB at all', (~inl).sum(), 'mean score', v[~inl].p_correct.mean().round(3), ' not U>=2', (~inl2).sum(), v[~inl2].p_correct.mean().round(3))

pr('== logistic regression of doubling (correct or doubled, complete covariates)')
q = s[s.cls.isin(['1', '2'])].copy(); q = q[(q.AMAX > 0) & (q.DIA > 0) & (q.ALBEDO > 0)]
X = pd.DataFrame({'logA': np.log10(q.AMAX), 'logD': np.log10(q.DIA), 'albedo': q.ALBEDO, 'logP': np.log10(q.PERIOD)})
X = (X - X.mean()) / X.std(); r = sm.Logit((q.cls == '2').astype(int), sm.add_constant(X)).fit(disp=0)
pr('N', len(q), 'doubled', (q.cls == '2').sum()); pr(pd.DataFrame({'coef': r.params, 'se': r.bse, 'z': r.tvalues}).round(2).to_string())
if 'F3' in q: pr('albedo/diameter flagged as assumed (F3 non-empty):', q.F3.notna().mean().round(2))

pr('== LCDB daily alias')
w = s[~s.cls.isin(['1', '2', '1/2'])]; D = 48 / w.P - 48 / w.PERIOD
for tol in (0.05, 0.03):
    hit = (np.abs(np.abs(D) - 1) < tol); pr('tol', tol, 'n', hit.sum())
    t = w.assign(h=hit)
    for lab, sel in (("U='2' strict", s.Uq == '2'), ('U=2,2+,2-', (s.Unum >= 2) & (s.Unum < 3)), ("U='3' strict", s.Uq == '3'), ('U=3,3-', s.Unum >= 3)):
        pr('   ', lab, round(t[t.number_mp.isin(s[sel].number_mp)].h.sum() / sel.sum(), 4))

pr('== satellites in DR4')
sat = g0 = pd.read_csv('data/dr4_spin.csv'); sat = sat[sat.type == 2]
pr(sat[['denomination', 'spin_period', 'phot_inversion_flags', 'ba_ratio', 'n_photometry_transits']].to_string(index=False))

pr('== simulation, hard case: chance that an unrelated period falls in an alias window')
h = pd.read_csv('data/simulation_hard.csv'); rng = np.random.default_rng(1)
Pr = 10 ** rng.uniform(np.log10(2), np.log10(2000), 200000)   # kept: advances the random state used below
Frand = 48 / rng.choice(h.P_rec.values, 200000)
Ft = 48 / rng.choice(h.P.values, 200000); D1, D2 = Frand - Ft, Frand + Ft
ali = np.zeros(200000, bool)
for k in range(1, 9):
    ali |= (np.abs(np.abs(D1) - 4 * k) < 0.05) | (np.abs(D2 - 4 * k) < 0.05)
pr('chance rate for recovered periods shuffled between injections:', ali.mean().round(3))
pr('recovered periods at the grid edges (<=2.01 h or 2.39-2.41 h):', ((h.P_rec <= 2.01) | ((h.P_rec > 2.39) & (h.P_rec < 2.41))).mean().round(3))
pr(h.groupby('P').cls.value_counts(normalize=True).unstack(fill_value=0).round(3).to_string())

pr('== round 2 additions')
al = pd.read_csv('data/alias_members.csv'); s = s.merge(al, on='number_mp', how='left', suffixes=('', '_m')); s['am'] = s.alias_m.fillna(False).astype(bool)
u3 = s[s.Unum >= 3]
for lab, q in (('U>=2', s), ('U=3', u3)):
    wrong = q.cls != '1'; other = (q.cls == 'other') & ~q.am; rat = q.cls.isin(['3/2', '2/3', '3', '1/3', '4'])
    near = other & (np.abs(q.R - 1) <= 0.10)
    pr(lab, 'wrong', round(wrong.mean(), 4), 'doubled', round((q.cls == '2').mean(), 4), 'halved', round((q.cls == '1/2').mean(), 4),
       'alias members', round(q.am.mean(), 4), 'other ratios', round(rat.mean(), 4), 'near-miss 2-10%', round(near.mean(), 4), 'unrelated', round((other & ~near).mean(), 4))
    for tol in (0.02, 0.05, 0.10):
        L = q[q.PERIOD > 50]; pr('   P_LCDB>50: N', len(L), 'tol', tol, 'correct', round((np.abs(L.R - 1) <= tol).mean(), 3))
    B = q[(q.PERIOD > 50) & (q.P > 50)]; pr('   both >50: N', len(B), 'within 2%', round((np.abs(B.R - 1) <= .02).mean(), 3), 'within 10%', round((np.abs(B.R - 1) <= .10).mean(), 3))
    D = q[q.P > 50]; pr('   P_DR4>50: N', len(D), 'correct', round((D.cls == '1').mean(), 3), 'with P_LCDB<=50:', (D.PERIOD <= 50).sum(), 'correct among them', round((D[D.PERIOD <= 50].cls == '1').mean(), 3))
# alias family members by sign
FD, FL = 48 / s.P, 48 / s.PERIOD; wr = ~s.cls.isin(['1', '2', '1/2'])
for k in (-16, -12, 12, 16):
    pr('F_D = F_L %+d:' % k, ((np.abs(FD - FL - k) < .05) & wr).sum())
pr('12-F family U=3 members', ((np.abs(FD + FL - 12) < .05) & wr & (s.Unum >= 3)).sum(), 'with P>50', ((np.abs(FD + FL - 12) < .05) & wr & (s.Unum >= 3) & (s.P > 50)).sum())
# residual by amplitude
q = s[s.cls.isin(['1', '2']) & (s.AMAX > 0)]
for b, g in q.groupby(pd.cut(q.AMAX, [0, .15, .3, 3]), observed=True):
    pr('A', b, 'median resid correct/doubled', round(g[g.cls == '1'].phot_inv_sol_residuals.median(), 3), round(g[g.cls == '2'].phot_inv_sol_residuals.median(), 3), 'n', (g.cls == '2').sum())
pr('doubled with P_LCDB<2.4:', ((s.cls == '2') & (s.PERIOD < 2.4)).sum())
q2 = q[q.PERIOD >= 2.4]
pr('f2 A<0.15 excl <2.4:', (q2[q2.AMAX <= .15].cls == '2').sum(), (q2.AMAX <= .15).sum(), ' A>0.3:', (q2[q2.AMAX > .3].cls == '2').sum(), (q2.AMAX > .3).sum())
u = q2[q2.Unum >= 3]; pr('U3 f2 A<=0.2:', (u[u.AMAX <= .2].cls == '2').sum(), (u.AMAX <= .2).sum(), ' A>0.3', (u[u.AMAX > .3].cls == '2').sum(), (u.AMAX > .3).sum())
# selection table for U=3
o = pd.read_csv('data/reliability_oof.csv'); o['y'] = (o.cls == '1').astype(int)
for lab, q in (('U>=2', o), ('U=3', o[o.Unum >= 3])):
    for name, sel in (('all', q.y >= 0), ('flags0', q.phot_inversion_flags == 0), ('res<0.08', q.phot_inv_sol_residuals < .08),
                      ('p>=.5', q.p_correct_oof >= .5), ('p>=.7', q.p_correct_oof >= .7), ('p>=.8', q.p_correct_oof >= .8), ('p>=.9', q.p_correct_oof >= .9)):
        pr(lab, name, round(100 * sel.mean(), 1), round(100 * q[sel].y.mean(), 1))
# Ceres-like pile-up at 4 c/d across the catalogue
cat = pd.read_csv('data/dr4_spin.csv'); cat = cat[(cat.spin_period.abs() < 9000) & (cat.number_mp > 0)]; F = 48 / cat.spin_period.abs()
pr('catalogue objects with |F_DR4-4|<0.02:', (np.abs(F - 4) < .02).sum(), ' controls (3.9, 4.1, 3.95, 4.05 windows mean):', np.mean([(np.abs(F - c) < .02).sum() for c in (3.9, 3.95, 4.05, 4.1)]))
g0 = pd.read_csv('data/dr4_spin.csv'); big = g0[g0.spin_period.abs() > 9000]; pr('removed |P|>9000:', len(big), big.spin_period.abs().min().round(0), big.spin_period.abs().max().round(0), ' max kept', cat.spin_period.abs().max().round(0))
# alias candidates vs chance
v = pd.read_csv('data/dr4_period_vac.csv').merge(m[['number_mp', 'PERIOD', 'Unum', 'cls']], on='number_mp'); v = v[(v.Unum >= 2) & (v.cls != '1')]
cols = [c for c in v if c.startswith('P_alias_')] + ['P_half']
for c in cols: pr(c, (np.abs(v[c] / v.PERIOD - 1) < .02).sum())
hit = lambda per: (np.abs(v[[c for c in v if c.startswith('P_alias_')]].values / per[:, None] - 1) < .02).any(1).sum()
rng = np.random.default_rng(3); pr('alias hits', hit(v.PERIOD.values), 'shuffled', np.mean([hit(rng.permutation(v.PERIOD.values)) for _ in range(20)]))

pr('== round 3 additions')
d = s[s.cls.isin(['1', '2']) & (s.AMAX > 0) & (s.PERIOD >= 2.4)].copy()
d['dbl'] = (d.cls == '2').astype(int); d['U3'] = (d.Unum >= 3).astype(int); d['lA'] = np.log10(d.AMAX); d['int'] = d.lA * d.U3
r = sm.Logit(d.dbl, sm.add_constant(d[['lA', 'U3', 'int']])).fit(disp=0); pr('interaction', r.params.round(2).to_dict(), r.bse.round(2).to_dict())
for lab, sel in (('A<=0.2', d.AMAX <= .2), ('A>0.3', d.AMAX > .3)):
    for u in (0, 1):
        q = d[sel & (d.U3 == u)]; pr(lab, 'U3' if u else 'U2', q.dbl.sum(), len(q), round(q.dbl.mean(), 4))
# expected doubled in U=2 if it had U=3 rates per amplitude bin
bins = [0, .1, .15, .2, .3, .5, 3]; d['ab'] = pd.cut(d.AMAX, bins)
r3 = d[d.U3 == 1].groupby('ab', observed=True).dbl.mean(); q2 = d[d.U3 == 0]
exp = (q2.groupby('ab', observed=True).size() * r3).round(1); obs = q2.groupby('ab', observed=True).dbl.sum()
pr('U=2 expected with U=3 rates:', exp.to_dict(), 'observed', obs.to_dict(), 'tot', exp.sum().round(0), obs.sum())
# daily alias with local background
w = s[~s.cls.isin(['1', '2', '1/2'])]; D = 48 / w.P - 48 / w.PERIOD
c = lambda x: (np.abs(D - x) < .05).sum()
pr('daily alias -1,+1:', c(-1), c(1), ' controls -1.5,-.5,.5,1.5:', c(-1.5), c(-.5), c(.5), c(1.5))
# other simple ratios vs chance
wr = s[s.cls != '1']; rng = np.random.default_rng(5)
def nrat(Pl): 
    R = wr.P.values / Pl; return sum((np.abs(R / v - 1) <= .02).sum() for v in (1.5, 2 / 3, 3, 1 / 3, 4))
pr('other ratios', nrat(wr.PERIOD.values), 'shuffled', np.mean([nrat(rng.permutation(wr.PERIOD.values)) for _ in range(20)]))
def nnear(Pl):
    R = wr.P.values / Pl; return ((np.abs(R - 1) > .02) & (np.abs(R - 1) <= .10)).sum()
pr('near-miss', nnear(wr.PERIOD.values), 'shuffled', np.mean([nnear(rng.permutation(wr.PERIOD.values)) for _ in range(20)]))
for cut in (0.05, 0.08):
    q = o[(o.Unum >= 3) & (o.phot_inv_sol_residuals < cut)]; pr('U3 residual <', cut, 'retained', round(len(q) / (o.Unum >= 3).sum(), 3), 'correct', round(q.y.mean(), 3))
pr('most common albedos among all 15,568 U>=2 objects:', m[m.Unum >= 2].ALBEDO.round(3).value_counts().head(3).to_dict())
pr('4 c/d windows:', {c0: (np.abs(F - c0) < .02).sum() for c0 in (3.9, 3.95, 4.0, 4.05, 4.1)})

pr('== round 2 of the v4 review: tests with the definitions used in the paper')
s2 = m[m.Unum >= 2].copy()
# logistic regression of doubling without the LCDB periods below 2.4 h (which DR4 cannot reproduce)
q = s2[s2.cls.isin(['1', '2']) & (s2.PERIOD >= 2.4)].copy(); q = q[(q.AMAX > 0) & (q.DIA > 0) & (q.ALBEDO > 0)]
X = pd.DataFrame({'logA': np.log10(q.AMAX), 'logD': np.log10(q.DIA), 'albedo': q.ALBEDO, 'logP': np.log10(q.PERIOD)})
X = (X - X.mean()) / X.std(); r = sm.Logit((q.cls == '2').astype(int), sm.add_constant(X)).fit(disp=0)
pr('regression without P_LCDB < 2.4 h: N', len(q), 'doubled', (q.cls == '2').sum()); pr(pd.DataFrame({'coef': r.params, 'se': r.bse, 'z': r.tvalues}).round(2).to_string())
# injection test, second set: alias rate among the wrong recoveries vs chance, with the classification of 13_sim_results.py
def cls13(ratio, Ft, Fr):
    if abs(ratio - 1) <= 0.02: return 'correct'
    if abs(ratio / 2 - 1) <= 0.02: return 'doubled'
    if abs(ratio * 2 - 1) <= 0.02: return 'halved'
    for k in (4, 8, 12, 16, 20, 24, 28, 32):
        for D in (Fr - Ft, Fr + Ft, Fr - Ft / 2, Fr + Ft / 2):
            if abs(abs(D) - k) < 0.05: return 'alias'
    return 'other'
hh = pd.read_csv('data/simulation_hard.csv'); hh['c'] = [cls13(a, 48 / b, 48 / c) for a, b, c in zip(hh.ratio, hh.P, hh.P_rec)]
wq = hh[hh.c != 'correct']; obs = (wq.c == 'alias').mean(); rng = np.random.default_rng(7); sh = []
for _ in range(500):
    Pr_ = rng.permutation(wq.P_rec.values); sh.append(np.mean([cls13(a / b, 48 / b, 48 / a) == 'alias' for a, b in zip(Pr_, wq.P.values)]))
pr(f'hard set: wrong recoveries {len(wq)}, on an alias relation {(wq.c == "alias").sum()} ({100 * obs:.1f}%); shuffled among wrong recoveries: {100 * np.mean(sh):.1f} +- {100 * np.std(sh):.1f}%; alias of all injections {100 * (hh.c == "alias").mean():.1f}%')
# other simple ratios vs chance, with the categories of Table 3 (wrong, not doubled/halved, not an alias-family member)
al = pd.read_csv('data/alias_members.csv'); s2 = s2.merge(al.rename(columns={'alias': 'am'}), on='number_mp', how='left'); s2['am'] = s2.am.fillna(False).astype(bool)
for lab, q in (('U=3', s2[s2.Unum >= 3]), ('U>=2', s2)):
    wr2 = q[(q.cls != '1') & ~q.cls.isin(['2', '1/2']) & ~q.am]; rng = np.random.default_rng(5)
    nr = lambda Pl: sum((np.abs(wr2.P.values / Pl / v - 1) <= .02).sum() for v in (1.5, 2 / 3, 3, 1 / 3, 4))
    exp_ = np.mean([nr(rng.permutation(wr2.PERIOD.values)) for _ in range(200)])
    pr(f'{lab}: other simple ratios {nr(wr2.PERIOD.values)}, expected by chance {exp_:.1f} ({100 * exp_ / len(q):.2f}% of {len(q)})')
