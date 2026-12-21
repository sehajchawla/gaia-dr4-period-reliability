import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from style import *
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve
m = pd.read_csv('data/xmatch_classes.csv', low_memory=False); s = m[m.Unum >= 2]; s3 = m[m.Unum >= 3]

# Fig 1: ratio histogram, U=3 only, split by amplitude
fig, ax = plt.subplots(figsize=(6.6, 2.8))
bins = np.linspace(-2.2, 3.2, 271)
for sel, lab, c in [(s3.AMAX >= 0.3, 'LCDB amplitude ≥ 0.3 mag', PAL[0]), (s3.AMAX < 0.3, 'LCDB amplitude < 0.3 mag', PAL[1])]:
    ax.hist(np.log2(s3[sel].R), bins=bins, histtype='step', lw=1.2, color=c, label=f'{lab} (N = {sel.sum():,})')
print('Fig 1: U=3 objects without amplitude:', s3.AMAX.isna().sum())
lr = np.log2(s3[s3.AMAX.notna()].R); print('Fig 1: plotted', len(lr), 'outside range', ((lr < -2.2) | (lr > 3.2)).sum(), 'above', (lr > 3.2).sum(), 'below', (lr < -2.2).sum())
ax.set_yscale('log'); ax.set_ylim(0.7, 1e4); ax.set_xlabel(r'$\log_2(P_{\rm DR4}/P_{\rm LCDB})$'); ax.set_ylabel('Asteroids per bin')
for x, t in [(0, '1×'), (1, '2×'), (-1, '½×'), (np.log2(1.5), '3/2'), (np.log2(3), '3×'), (2, '4×')]:
    ax.text(x, 4e3, t, ha='center', color=INK2, fontsize=7)
ax.legend(loc='upper right', bbox_to_anchor=(1, 0.86), fontsize=7); fig.savefig(f'{FIG}/fig1_ratio_hist.png'); plt.close()

# Fig 2: success and doubling share vs amplitude
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
for lab, f, c, off in [('LCDB U = 3', 'data/amp_trend_U3.csv', PAL[0], 0.01), ('LCDB U ≥ 2', 'data/amp_trend_Uge2.csv', PAL[1], -0.01)]:
    t = pd.read_csv(f); t = t[t.n >= 20]
    x = np.array([0.025, 0.075, 0.125, 0.175, 0.25, 0.4, 0.7])[:len(pd.read_csv(f))][pd.read_csv(f).n.values >= 20]
    axs[0].errorbar(x * (1 + off * 5), 100 * t.correct, yerr=[100 * (t.correct - t.c_lo), 100 * (t.c_hi - t.correct)], fmt='o-', ms=4, color=c, label=lab, lw=1.2)
    axs[1].errorbar(x * (1 + off * 5), 100 * t.dshare, yerr=[100 * (t.dshare - t.d_lo), 100 * (t.d_hi - t.dshare)], fmt='o-', ms=4, color=c, label=lab, lw=1.2)
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
for a in axs:
    a.set_xscale('log'); a.set_xlabel('LCDB maximum amplitude (mag)')
    a.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1])); a.xaxis.set_major_formatter(FixedFormatter(['0.03', '0.1', '0.3', '1'])); a.xaxis.set_minor_formatter(NullFormatter())
axs[0].set_ylabel(r'$P_{\rm DR4}$ correct (%)'); axs[1].set_ylabel('Doubled / (correct + doubled) (%)')
axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f'{FIG}/fig2_amplitude.png'); plt.close()

# fig3_aliases.png = Figure 5 of the paper: Gaia-spin aliases
w = s[~s.cls.isin(['1', '2', '1/2'])]; FD = 48 / w.P; FL = 48 / w.PERIOD
fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.9))
axs[0].scatter(FL, FD, s=2, color=INK2, alpha=0.4, lw=0)
xx = np.linspace(0, 40, 2)
for k, c in [(-12, PAL[1]), (-16, PAL[2])]:
    axs[0].plot(xx, xx + k, color=c, lw=0.8)
for k, c in [(12, PAL[1]), (16, PAL[2]), (28, PAL[6])]:
    axs[0].plot(xx, k - xx, color=c, lw=0.8, ls='--')
for k in (-1, 1):  # daily alias of the LCDB
    axs[0].plot(xx, xx + k, color=INK2, lw=0.6, ls=':')
axs[0].set_xlim(0, 34); axs[0].set_ylim(0, 24); axs[0].set_xlabel(r'$F_{\rm LCDB}=2/P_{\rm LCDB}$ (cycles d$^{-1}$)'); axs[0].set_ylabel(r'$F_{\rm DR4}$ (cycles d$^{-1}$)')
for D, lab, c in [(FD - FL, r'$F_{\rm DR4}-F_{\rm LCDB}$', PAL[0]), (FD + FL, r'$F_{\rm DR4}+F_{\rm LCDB}$', PAL[1])]:
    D = D[np.abs(D) > 2]; fr = ((D / 4 + 0.5) % 1 - 0.5) * 4
    axs[1].hist(fr, bins=80, range=(-2, 2), histtype='step', color=c, lw=1.2, label=lab)
axs[1].set_xlabel('Offset from nearest multiple of 4 d$^{-1}$'); axs[1].set_ylabel('Wrong periods per bin'); axs[1].legend(fontsize=7)
Wd = pd.read_csv('data/spectral_window.csv')
axs[2].plot(Wd.f, Wd.W, color=INK2, lw=0.6)
for k, c in [(12, PAL[1]), (16, PAL[2]), (28, PAL[6])]:
    axs[2].axvline(k, color=c, lw=0.8, ls=':', zorder=0)
axs[2].set_xlabel('Frequency (cycles d$^{-1}$)'); axs[2].set_ylabel('Mean spectral window'); axs[2].set_xlim(0, 32)
for a, l in zip(axs, 'abc'): a.text(0.02, 0.97, f'({l})', transform=a.transAxes, va='top', fontsize=9)
fig.tight_layout(); fig.savefig(f'{FIG}/fig3_aliases.png'); plt.close()

# fig4_period_shape.png = Figure 3 of the paper: failure modes vs period, and doubling vs DR4 b/a
al = pd.read_csv('data/alias_members.csv'); a = s3.merge(al, on='number_mp', how='left', suffixes=('', '_m')); a['am'] = a.alias_m.fillna(False).astype(bool)
pb = [2.4, 3, 4, 6, 8, 12, 24, 48, 200, 2000]; a['pb'] = pd.cut(a.PERIOD, pb)  # DR4 has no periods below 2.4 h
g = a.groupby('pb', observed=True).agg(ok=('cls', lambda x: (x == '1').mean()), dbl=('cls', lambda x: (x == '2').mean()), ali=('am', 'mean'), n=('cls', 'size'))
xc = np.sqrt(np.array(pb[:-1]) * np.array(pb[1:]))[:len(g)]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
axs[0].plot(xc, 100 * g.ok, 'o-', color=PAL[0], ms=4, lw=1.2, label='correct')
nz = lambda x: np.where(x > 0, x, np.nan)
axs[0].plot(xc, nz(100 * g.ali), 's-', color=PAL[1], ms=4, lw=1.2, label='Gaia-spin alias')
axs[0].plot(xc, nz(100 * g.dbl), '^-', color=PAL[2], ms=4, lw=1.2, label='doubled')
axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[0].set_xlabel(r'$P_{\rm LCDB}$ (h)'); axs[0].set_ylabel('Fraction (%)'); axs[0].legend(fontsize=7)
a['bb'] = pd.cut(a.ba_ratio, [0, .5, .6, .7, .8, .85, .9, 1])
g2 = a.groupby('bb', observed=True).agg(ok=('cls', lambda x: (x == '1').mean()), dbl=('cls', lambda x: (x == '2').mean()))
xb = [0.4, .55, .65, .75, .825, .875, .935][:len(g2)]
axs[1].plot(xb, 100 * g2.ok, 'o-', color=PAL[0], ms=4, lw=1.2, label='correct')
axs[1].plot(xb, 100 * g2.dbl / (g2.ok + g2.dbl), '^-', color=PAL[2], ms=4, lw=1.2, label='doubled / (correct + doubled)')
axs[1].set_xlabel('DR4 b/a'); axs[1].set_ylabel('Fraction (%)'); axs[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{FIG}/fig4_period_shape.png'); plt.close()

# fig5_reliability.png = Figure 6 of the paper: reliability score, U=3 (solid) and U>=2 (dashed)
o = pd.read_csv('data/reliability_oof.csv')
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
axs[0].plot([0, 1], [0, 1], color=GRID, lw=1)
th = np.linspace(0.05, 0.97, 60)
for lab, k, c, ls, mk in (('$U=3$', o.Unum >= 3, PAL[0], '-', 'o'), ('$U\\geq2$', o.Unum >= 2, PAL[1], '--', 's')):
    oo = o[k]; y = (oo.cls == '1').astype(int); p = oo.p_correct_oof
    b = pd.cut(p, [0, .2, .4, .5, .6, .7, .8, .9, 1.01], right=False)
    cal = oo.assign(y=y).groupby(b, observed=True).agg(pm=('p_correct_oof', 'mean'), om=('y', 'mean'))
    axs[0].plot(cal.pm, cal.om, mk + ls, color=c, ms=4, lw=1.2, label=lab)
    keep = [(p >= t_).mean() for t_ in th]; prec = [y[p >= t_].mean() for t_ in th]
    axs[1].plot(100 * np.array(keep), 100 * np.array(prec), ls, color=c, lw=1.5, label=f'score, {lab}')
    f0 = oo.phot_inversion_flags == 0
    axs[1].plot(100 * f0.mean(), 100 * y[f0].mean(), 's', color=c, ms=6, mfc='white' if ls == '--' else c, label=f'flags = 0, {lab}')
    axs[1].plot(100, 100 * y.mean(), 'o', color=c, ms=5, mfc='white' if ls == '--' else c)
axs[0].set_xlabel('Predicted probability correct'); axs[0].set_ylabel('Observed fraction correct'); axs[0].legend(fontsize=7, loc='upper left')
axs[1].set_xlabel('Retained (%)'); axs[1].set_ylabel('Correct among retained (%)'); axs[1].legend(fontsize=6.5, loc='lower left')
fig.tight_layout(); fig.savefig(f'{FIG}/fig5_reliability.png'); plt.close()
print('ok')
