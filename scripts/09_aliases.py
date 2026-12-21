"""Gaia-spin alias accounting. F = 48/P (c/d, lightcurve fundamental for a double-peaked curve).
For each wrong period (not within 2% of 1x, 2x, 1/2x LCDB) compute offsets D- = F_D - F_L and D+ = F_D + F_L.
Count objects within tol of k*4 c/d (k=+-1..+-8) and estimate background from control offsets k*4+2 c/d."""
import pandas as pd, numpy as np
m = pd.read_csv('data/xmatch_classes.csv', low_memory=False)
s = m[(m.Unum >= 2) & ~m.cls.isin(['1', '2', '1/2'])].copy()
FD = 48 / s.P; FL = 48 / s.PERIOD; tol = 0.05
rows = []
used = np.zeros(len(s), bool)
for k in range(-8, 9):
    if k == 0: continue
    for name, D in (('-', FD - FL), ('+', FD + FL)):
        if name == '+' and k < 0: continue
        hit = np.abs(D - 4 * k) < tol
        ctrl = np.mean([(np.abs(D - (4 * k + c)) < tol).sum() for c in (-2, -1.5, 1.5, 2)])
        rows.append(dict(rel=f'F_D = {"" if name=="-" else "-"}F_L {4*k:+d}', k=k, sign=name, n=int(hit.sum()), bg=ctrl))
        used |= hit.values
t = pd.DataFrame(rows); t['excess'] = t.n - t.bg
# significance: background rate has a Gamma(C+1, 4) posterior from the C counts in the four control windows,
# so the predictive count in the signal window is negative binomial; correct for the number of relations tested
from scipy import stats
from scipy.stats import norm
C = (4 * t.bg).round().astype(int)
t['p_local'] = stats.nbinom.sf(t.n - 1, C + 1, 4 / 5)
ntrial = len(t)
t['p_global'] = (t.p_local * ntrial).clip(upper=1)
t['sigma'] = norm.isf(t.p_global.clip(lower=1e-300))
print('relations tested:', ntrial)
print(t.sort_values('p_local').head(10).round(4).to_string(index=False))
tot = t[t.sigma > 3]
print('families with global sigma>3:', len(tot))
print('deficits:', t[(t.n < t.bg - 2 * np.sqrt(t.bg))].round(2).to_string(index=False))
t.to_csv('data/alias_families.csv', index=False)
s['alias'] = False
for _, r in tot.iterrows():
    D = FD - FL if r.sign == '-' else FD + FL
    s.loc[np.abs(D - 4 * r.k) < tol, 'alias'] = True
print('unique objects in significant families', int(s.alias.sum()), 'excess', round(tot.excess.sum()), 'of', len(s), 'wrong periods; of all', (m.Unum >= 2).sum())
s[['number_mp', 'alias']].to_csv('data/alias_members.csv', index=False)
# dependence on true period and amplitude
a = m[m.Unum >= 2].drop(columns='alias').merge(s[['number_mp', 'alias']], on='number_mp', how='left').fillna({'alias': False})
print(a.groupby(pd.cut(a.PERIOD, [0, 2.4, 3, 4, 6, 8, 12, 24, 2000]), observed=True).alias.agg(['size', 'mean']).round(3))
b = a[a.PERIOD >= 2.4]
print('alias fraction 2.4-4 h:', b[b.PERIOD < 4].alias.mean().round(3), ' 4-6 h:', b[(b.PERIOD >= 4) & (b.PERIOD < 6)].alias.mean().round(3), ' >8 h:', b[b.PERIOD > 8].alias.mean().round(4))
# largest family by quality code, raw and for P < 4 h
FDa, FLa = 48 / a.P, 48 / a.PERIOD; a['m12'] = np.abs(FDa - FLa + 12) < tol
for lab, sel in (('U=3,3-', a.Unum >= 3), ('U=2 (all 2 codes)', (a.Unum >= 2) & (a.Unum < 3))):
    q = a[sel]; f = q[(q.PERIOD < 4) & (q.PERIOD >= 2.4)]
    print('F-12 family', lab, 'all:', q.m12.mean().round(4), ' 2.4<=P<4 h:', f.m12.mean().round(3), len(f))
print('flag bit 3 among alias members', ((a[a.alias].phot_inversion_flags & 8) > 0).mean().round(2))
print(a.groupby(pd.cut(a.AMAX, [0, .1, .2, .3, .5, 3]), observed=True).alias.agg(['size', 'mean']).round(3))
print('DR4 P of alias members:', a[a.alias].P.describe().round(2).to_dict())
print('flags==0 among alias members', (a[a.alias].phot_inversion_flags == 0).mean().round(2), 'vs overall', (a.phot_inversion_flags == 0).mean().round(2))

# the same counts with the in-flight spin frequency of Gaia, 24 h / 6.0040 h = 3.9974 c/d (59.9605 arcsec/s; Gaia Collaboration 2016)
fG = 86400 * 59.9605 / 1296000.0
print(f'in-flight spin frequency {fG:.4f} c/d; counts within {tol} c/d of the significant relations:')
for k, name in ((-3, '-'), (3, '+'), (7, '+'), (4, '+'), (-4, '-'), (3, '-'), (6, '+')):
    D = FD - FL if name == '-' else FD + FL
    hit = np.abs(D - fG * k) < tol; ctrl = np.mean([(np.abs(D - (fG * k + c)) < tol).sum() for c in (-2, -1.5, 1.5, 2)])
    n4 = (np.abs(D - 4 * k) < tol).sum()
    print(f'  F_D {"=" if name == "-" else "= -"}F_L {"+" if k > 0 else "-"}{abs(k)}x: n {n4} (4 c/d) -> {hit.sum()} ({fG:.4f} c/d), background {ctrl:.2f}, '
          f'sigma {norm.isf(min(1, 24 * stats.nbinom.sf(hit.sum() - 1, int(round(4 * ctrl)) + 1, 4 / 5))):.1f}')
