"""Success rate of the DR4 periods for U=3 asteroids under cuts on two catalog quantities at once,
in the cumulative form of McNeill et al. (2023) and Gowanlock et al. (2024): a cell keeps the objects with at least the
number of transits of its row and at most (or, for the score, at least) the value of its column.
Panels: transits and b/a; transits and fit residual; transits and the out-of-fold reliability score.
Reads data/reliability_oof.csv (written by 07). Writes data/heatmap_cuts.csv and figures/fig8_heatmaps.png."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
pr = lambda *a: print(*a, flush=True)

o = pd.read_csv('data/reliability_oof.csv')
o = o[o.Unum >= 3].reset_index(drop=True)
y = (o.cls == '1').values; N = len(o)
pr('U=3 objects:', N, ' correct: %.3f' % y.mean())

rows = [25, 30, 40, 50, 60, 70, 80]                                   # minimum number of transits
panels = [('ba_ratio', 'max', [1.0, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6], 'Maximum $b/a$'),
          ('phot_inv_sol_residuals', 'max', [1.0, 0.06, 0.05, 0.045, 0.04, 0.035, 0.03], 'Maximum residual (mag)'),
          ('p_correct_oof', 'min', [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9], 'Minimum reliability score')]
out = []
for col, kind, cuts, _ in panels:
    for r in rows:
        for c in cuts:
            s = (o.n_photometry_transits >= r) & ((o[col] <= c) if kind == 'max' else (o[col] >= c))
            out.append(dict(quantity=col, min_transits=r, cut=c, N=int(s.sum()), kept=s.mean(), correct=y[s].mean() if s.any() else np.nan))
t = pd.DataFrame(out); t.round(4).to_csv('data/heatmap_cuts.csv', index=False)
for col, *_ in panels:
    pr('==', col); pr(t[t.quantity == col].pivot(index='min_transits', columns='cut', values='correct').round(3).to_string())
    pr(t[t.quantity == col].pivot(index='min_transits', columns='cut', values='N').to_string())

pr('== best cut on two quantities (transits and b/a, or transits and residual) at a given minimum retained fraction')
two = t[t.quantity != 'p_correct_oof']
for k in (0.2, 0.4, 0.59):
    b = two[two.kept >= k].sort_values('correct').iloc[-1]
    sc = t[(t.quantity == 'p_correct_oof') & (t.min_transits == 25)]
    bs = sc[sc.kept >= k].sort_values('correct').iloc[-1]
    pr(f'kept >= {k:.2f}: two quantities {b.quantity} transits>={b.min_transits} cut {b.cut}: correct {b.correct:.3f} kept {b.kept:.3f} (N {b.N});'
       f'  score >= {bs.cut}: correct {bs.correct:.3f} kept {bs.kept:.3f} (N {bs.N})')
pr('highest fraction correct of any two-quantity cell with N >= 100:', two[two.N >= 100].sort_values('correct').iloc[-1][['quantity', 'min_transits', 'cut', 'N', 'correct']].to_dict())

fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), constrained_layout=True)
for ax, (col, kind, cuts, lab) in zip(axs, panels):
    q = t[t.quantity == col]
    F = q.pivot(index='min_transits', columns='cut', values='correct').loc[rows, cuts].values
    M = q.pivot(index='min_transits', columns='cut', values='N').loc[rows, cuts].values
    im = ax.imshow(F, cmap='Blues', vmin=0.75, vmax=1.0, aspect='auto')
    for i in range(len(rows)):
        for j in range(len(cuts)):
            ax.text(j, i, f'{F[i, j]:.2f}\n{M[i, j]}', ha='center', va='center', fontsize=5.6, linespacing=1.0,
                    color='white' if F[i, j] > 0.895 else 'black')
    ax.set_xticks(range(len(cuts))); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=6.5)
    ax.set_xticklabels(['all' if (kind == 'max' and c == 1.0) or (kind == 'min' and c == 0) else f'{c:g}' for c in cuts], fontsize=6.5)
    ax.set_xlabel(lab, fontsize=7.5); ax.set_ylabel('Minimum number of transits', fontsize=7.5)
    ax.tick_params(length=0)
cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.01); cb.set_label('Fraction of correct DR4 periods', fontsize=7.5); cb.ax.tick_params(labelsize=6.5)
for ax, l in zip(axs, 'abc'): ax.set_title(f'({l})', fontsize=7.5, loc='left')
fig.savefig('figures/fig8_heatmaps.png', dpi=300); plt.close()
