"""Numbers quoted in the paper that 08, 09, 12, 14 and 16 do not print. Run after 01-16.

Sections: sample definition; LCDB reference sources (SurvA column); success by b/a; doubling details; Table 4 (examples);
unrelated failures; alias direction and the +-4 c/d deficit; daily alias; calibration of the score by
magnitude; application to the catalog; period distribution and aliases of fast rotators."""
import numpy as np, pandas as pd
pr = lambda *a: print(*a, flush=True)
pct = lambda x: round(100 * float(x), 1)

g0 = pd.read_csv('data/dr4_spin.csv')
m = pd.read_csv('data/xmatch_classes.csv', low_memory=False)
L = pd.read_csv('data/lcdb_summary.csv', low_memory=False); print('LCDB summary entries:', len(L))
o = pd.read_csv('data/reliability_oof.csv'); o['y'] = (o.cls == '1').astype(int)
v = pd.read_csv('data/dr4_period_vac.csv')
al = pd.read_csv('data/alias_members.csv')
m = m.merge(L[['NUMBER', 'SurvA']], on='NUMBER', how='left').merge(al.rename(columns={'alias': 'am'}), on='number_mp', how='left')
m['am'] = m.am.fillna(False).astype(bool)
m['src'] = m.SurvA.fillna('none').replace({'SD': 'none', 'LCI-D': 'none'})     # dense-data entries count as classical
s = m[m.Unum >= 2].copy(); u3 = s[s.Unum >= 3]; u2 = s[s.Unum < 3]
FD, FL = 48 / s.P, 48 / s.PERIOD

pr('== sample')
pr('rows', len(g0), ' type counts of unnumbered:', g0[g0.number_mp.isna() | (g0.number_mp <= 0)].type.value_counts().to_dict())
big = g0[g0.spin_period.abs() > 9000]
pr('|P|>9000 h:', len(big), ' exactly 9999 h:', (big.spin_period.abs().round(1) == 9999.0).sum(),
   ' with LCDB U>=2:', sorted(L[L.NUMBER.isin(big.number_mp) & L.U.astype(str).str[0].isin(['2', '3'])].PERIOD.round(3).tolist()))
g = g0[(g0.spin_period.abs() < 9000) & (g0.number_mp > 0)]
pr('kept', len(g), ' median transits', g.n_photometry_transits.median(), ' min', g.n_photometry_transits.min())
pr('spin_period_error = 0.001 h for', (g.spin_period_error.round(4) == 0.001).sum(), 'of', g.spin_period_error.notna().sum())
pr('DR4 periods per 1000 h above 1000 h:', np.histogram(g.spin_period.abs(), np.arange(1000, 10000, 1000))[0].tolist())
pr('U codes among U>=2:', s.U.value_counts().to_dict(), ' no amplitude:', s.AMAX.isna().sum() + (s.AMAX <= 0).sum())
pr('LCDB entries with a period:', L.PERIOD.notna().sum(), ' by SurvA:', L[L.PERIOD.notna()].SurvA.value_counts(dropna=False).to_dict())
pr('DR4 objects without any LCDB match:', len(g) - g.number_mp.isin(m.number_mp).sum(), pct(1 - g.number_mp.isin(m.number_mp).mean()), '%')

pr('== LCDB reference source (SurvA: SWF sparse wide-field, DWF dense wide-field, LCI-W sparse inversion, none = classical)')
for lab, q in (('U=2', u2), ('U=3', u3), ('U>=2', s)):
    t = q.groupby('src').agg(N=('cls', 'size'), correct=('cls', lambda c: pct((c == '1').mean())), doubled=('cls', lambda c: (c == '2').sum()))
    pr(lab); pr(t.to_string())
pr('U>=2 with a survey flag:', pct((s.src != 'none').mean()), '%')
d = s[s.cls.isin(['1', '2']) & (s.AMAX > 0) & (s.PERIOD >= 2.4)]
for lab, sel in (('A>0.3', d.AMAX > .3), ('A<=0.2', d.AMAX <= .2)):
    for u, q in (('U=2', d[sel & (d.Unum < 3)]), ('U=3', d[sel & (d.Unum >= 3)])):
        pr(lab, u, {k: f'{(x.cls == "2").sum()}/{len(x)} ({pct((x.cls == "2").mean())}%)' for k, x in q.groupby('src')},
           ' all', f'{(q.cls == "2").sum()}/{len(q)}')
w = s[~s.cls.isin(['1', '2', '1/2'])]; D = 48 / w.P - 48 / w.PERIOD
dl = w[np.abs(np.abs(D) - 1) < .05]
pr('daily alias members', len(dl), ' at -1:', (np.abs(D + 1) < .05).sum(), ' at +1:', (np.abs(D - 1) < .05).sum(), ' by source', dl.src.value_counts().to_dict())
pr('daily alias rate by source (all U>=2 of that source):', {k: pct(dl.src.eq(k).sum() / (s.src == k).sum()) for k in ('none', 'SWF', 'DWF', 'LCI-W')})
q = s[(s.cls.isin(['1', '2'])) & (s.AMAX > .3) & (s.Unum < 3)]
for c in ('1', '2'):
    x = q[q.cls == c]; pr('U=2 A>0.3', 'correct' if c == '1' else 'doubled', 'N', len(x), 'median resid', round(x.phot_inv_sol_residuals.median(), 3),
                          'median mag', round(x.extrapolated_mag.median(), 2), 'median transits', x.n_photometry_transits.median())

pr('== success by b/a (U>=2)')
pr(s.groupby(pd.cut(s.ba_ratio, [0, .5, .6, .7, .85, .9, 1.01]), observed=True).cls.agg(lambda c: pct((c == '1').mean())).to_dict())
pr('b/a at the 0.15 fit boundary (catalog):', (g.ba_ratio.round(3) <= 0.150).sum())

pr('== doubling details')
x = d[(d.Unum >= 3) & (d.AMAX <= .15)]; pr('U=3 A<=0.15: doubled', (x.cls == '2').sum(), 'of', len(x))
x = s[(s.cls == '2')]; pr('doubled total', len(x))
for n in (4, 18, 712, 1804, 50000):
    r = m[m.number_mp == n]
    if len(r): r = r.iloc[0]; pr(n, r.NAME, 'P_LCDB', r.PERIOD, 'U', r.U, 'P_DR4', round(r.P, 4), 'R', round(r.R, 4), 'flags', r.phot_inversion_flags, 'b/a', round(r.ba_ratio, 3))

pr('== Table 4 (examples of doubled and aliased periods)')
T3 = [10, 154, 236, 569, 2760, 1031, 1741, 3830, 433, 453, 632, 939, 1497, 1804, 2304, 5186, 4954]
t = m[m.number_mp.isin(T3)].merge(o[['number_mp', 'p_correct_oof']], on='number_mp', how='left')
t = t.set_index('number_mp').loc[T3].reset_index()
t['FD'] = (48 / t.P).round(3); t['FL'] = (48 / t.PERIOD).round(3)
pr(t[['number_mp', 'NAME', 'PERIOD', 'U', 'AMAX', 'P', 'FD', 'FL', 'phot_inversion_flags', 'ba_ratio', 'p_correct_oof', 'n_photometry_transits', 'src']]
   .round({'P': 3, 'ba_ratio': 2, 'p_correct_oof': 2}).to_string(index=False))

pr('== unrelated failures (not alias member, not within 10%, no simple ratio)')
other = (s.cls == 'other') & ~s.am & (np.abs(s.R - 1) > .10); c = s[s.cls == '1']
x = s[other]; bit = lambda q, b: pct(((q.phot_inversion_flags & b) > 0).mean())
pr('N', len(x), pct(len(x) / len(s)), '% ; P>50', pct((x.P > 50).mean()), ' P>200', pct((x.P > 200).mean()),
   ' bit4', bit(x, 16), 'vs correct', bit(c, 16), ' bit3', bit(x, 8), 'vs correct', bit(c, 8))

pr('== alias families: direction and eligible fractions')
pr('P_LCDB>6 h', pct((s.PERIOD > 6).mean()), ' >12 h', pct((s.PERIOD > 12).mean()), ' <4 h', pct((s.PERIOD < 4).mean()))
mem = s[s.am]; pr('members', len(mem), ' DR4 period longer than LCDB:', pct((mem.P > mem.PERIOD).mean()), '%')
wr = ~s.cls.isin(['1', '2', '1/2'])
fam = {'F-12': np.abs(FD - FL + 12) < .05, 'F-16': np.abs(FD - FL + 16) < .05, '12-F': np.abs(FD + FL - 12) < .05,
       '16-F': np.abs(FD + FL - 16) < .05, '28-F': np.abs(FD + FL - 28) < .05}
for k, sel in fam.items():
    q = s[sel & wr]; pr(k, 'N', len(q), ' longer period', pct((q.P > q.PERIOD).mean()), '%')
pr('excess over background (from Table 5):', round(len(mem) - (9.5 + 17.5 + 2.5 + 13.75 + 3.25), 1),
   ' as % of wrong', pct((len(mem) - 46.5) / wr.sum()), ' of U>=2', pct((len(mem) - 46.5) / len(s)))
lo = (FL < 8) & wr
pr('F_LCDB<8 (N=%d): 12-F' % (FL < 8).sum(), (lo & fam['12-F']).sum(), ' F+12', (lo & (np.abs(FD - FL - 12) < .05)).sum(),
   ' 16-F', (lo & fam['16-F']).sum(), ' F+16', (lo & (np.abs(FD - FL - 16) < .05)).sum())
pr('F_DR4 max in catalog:', round((48 / g.spin_period.abs()).max(), 2), 'c/d')
for k in (-4, 4):
    cnt = lambda x: (np.abs(FD - FL - x) < .05).__and__(wr).sum()
    pr('F_D=F_L%+d: N' % k, cnt(k), ' controls', [cnt(k + dd) for dd in (-2, -1.5, 1.5, 2)])

pr('== aliases by amplitude (U>=2, P_LCDB>2.4)')
q = s[(s.PERIOD > 2.4) & (s.AMAX > 0)]
pr(q.groupby(pd.cut(q.AMAX, [0, .1, .2, .3, .5, 3]), observed=True).am.agg(lambda a: pct(a.mean())).to_dict())

pr('== spectral window')
W = pd.read_csv('data/spectral_window.csv'); at = lambda f0: round(W[np.abs(W.f - f0) < .05].W.max(), 3)        # peak within 0.05 c/d
pr('W(1)', at(1), ' W(4)', at(4), ' median 0-32', round(W[W.f < 32].W.median(), 4))

pr('== calibration of the score by extrapolated magnitude (out-of-fold)')
b = pd.cut(o.extrapolated_mag, [0, 12, 13, 14, 15, 16, 17], include_lowest=True)
t = o.groupby(b, observed=True).agg(n=('y', 'size'), pred=('p_correct_oof', 'mean'), obs=('y', 'mean'))
t['diff'] = t.pred - t.obs; pr(t.round(3).to_string())

pr('== application to the catalog')
lab = v.number_mp.isin(s.number_mp)
pr('sum of score (final model) over all', len(v), ':', round(v.p_correct.sum()), ' mean', round(v.p_correct.mean(), 3))
pr('sum with out-of-fold score for labelled objects:', round(v.p_correct.where(~lab, v.p_correct_oof).sum()))
v2 = v.merge(g[['number_mp', 'extrapolated_mag', 'n_photometry_transits']], on='number_mp')
lab2 = v2.number_mp.isin(s.number_mp); sc = v2.p_correct.where(~lab2, v2.p_correct_oof)
bin1415 = (v2.extrapolated_mag >= 14) & (v2.extrapolated_mag < 15)
for name, sel in (('no LCDB U>=2', ~lab2), ('LCDB U>=2', lab2)):
    q = v2[sel & bin1415]
    pr('14-15 mag', name, 'N', len(q), 'mean score', round(sc[sel & bin1415].mean(), 3), 'median b/a', round(q.ba_ratio.median(), 3),
       'median transits', q.n_photometry_transits.median(), 'median P', round(q.P_abs.median(), 2))
pr('median score: doubled', round(o[o.cls == '2'].p_correct_oof.median(), 3), ' all labelled', round(o.p_correct_oof.median(), 3))

pr('== fast rotators')
for lab_, q in (('U>=2', s), ('U=3', u3)):
    x = q[(q.PERIOD > 2.4) & (q.PERIOD < 3.5)]; wrong = x[x.cls != '1']
    pr(lab_, '2.4-3.5 h: N', len(x), 'correct', pct((x.cls == '1').mean()), ' wrong that are alias members', pct(wrong.am.mean()))
