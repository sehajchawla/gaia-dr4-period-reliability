"""Robustness of the headline numbers to LCDB quality and match tolerance; binomial CIs."""
import pandas as pd, numpy as np
from scipy.stats import beta
m = pd.read_csv('data/xmatch_classes.csv', low_memory=False)
def ci(k, n):  # Clopper-Pearson 68%
    lo = beta.ppf(0.16, k, n - k + 1) if k > 0 else 0; hi = beta.ppf(0.84, k + 1, n - k) if k < n else 1
    return lo, hi
def frac(R, v, tol): return np.abs(R / v - 1) <= tol
rows = []
for lab, sel in [('U>=2', m.Unum >= 2), ('U=3 (incl 3-)', m.Unum == 3), ("U='3' strict", m.Uq == '3')]:
    for tol in (0.01, 0.02, 0.03):
        s = m[sel]; n = len(s); k1 = frac(s.R, 1, tol).sum(); k2 = frac(s.R, 2, tol).sum(); kh = frac(s.R, .5, tol).sum()
        rows.append(dict(sample=lab, tol=tol, n=n, correct=k1 / n, doubled=k2 / n, halved=kh / n))
print(pd.DataFrame(rows).round(4).to_string(index=False))
# amplitude trend with CIs, U>=2 and U=3
for lab, sel in [('U>=2', m.Unum >= 2), ('U=3', m.Unum == 3)]:
    s = m[sel].copy(); s['ab'] = pd.cut(s.AMAX, [0, .05, .1, .15, .2, .3, .5, 3])
    out = []
    for b, g in s.groupby('ab', observed=True):
        n = len(g); k1 = (g.cls == '1').sum(); k2 = (g.cls == '2').sum()
        out.append(dict(Amax=str(b), n=n, correct=k1 / n, c_lo=ci(k1, n)[0], c_hi=ci(k1, n)[1], doubled=k2 / n,
                        dshare=k2 / max(k1 + k2, 1), d_lo=ci(k2, k1 + k2)[0], d_hi=ci(k2, k1 + k2)[1]))
    t = pd.DataFrame(out); print(lab); print(t.round(3).to_string(index=False))
    t.to_csv(f'data/amp_trend_{lab.replace(">=","ge").replace("=","")}.csv', index=False)
