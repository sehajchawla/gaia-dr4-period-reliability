"""Classify DR4-vs-LCDB period disagreements: exact ratios (1, 2, 1/2, ...) and Gaia spin aliases.
Lightcurve frequency F = 2/P (double-peaked).  Gaia spin frequency f_G = 4 c/d (6-h period).
Alias: F_DR4 = +-F_LCDB + k f_G, with k != 0 (or with F_LCDB replaced by F_LCDB/2, 2 F_LCDB)."""
import pandas as pd, numpy as np
m = pd.read_csv('data/xmatch.csv', low_memory=False)
fG = 4.0
FD = 2 * 24 / m.P; FL = 2 * 24 / m.PERIOD
tol = 0.05  # c/d
best = pd.Series('', index=m.index)
for mult, lab in [(1, ''), (2, 'x2'), (0.5, '/2')]:
    for sgn, s in [(1, '-'), (-1, '+')]:
        x = (FD - sgn * mult * FL) / fG
        k = np.round(x); hit = (np.abs(x - k) * fG < tol) & (k != 0) & (best == '')
        best[hit & (m.cls == 'other')] = [f'alias F_D={"" if sgn>0 else "-"}{lab and lab+" "}F{int(kk):+d}fG' for kk in k[hit & (m.cls == 'other')]]
m['alias'] = best
m['cls2'] = np.where(m.alias != '', 'gaia_alias', m.cls)
m.to_csv('data/xmatch_classes.csv', index=False)
s = m[m.Unum >= 2]
print((s.cls2.value_counts(normalize=True) * 100).round(2).to_string())
# random expectation of alias matches among 'other' (6 alias families x 2 tol / fG)
o = s[s.cls == 'other']; print('other N', len(o), 'alias hits', (o.alias != '').sum(), 'expected by chance ~', round(len(o) * 6 * 2 * tol / fG))
print(o[o.alias != ''].alias.str.replace(r'[+-]\d+fG', lambda z: z.group(0), regex=True).value_counts().head(20).to_string())
