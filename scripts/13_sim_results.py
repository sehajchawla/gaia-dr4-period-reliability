"""Summarise the injection-recovery results of Appendix C (the figure it writes is not used in the paper)."""
import sys, os, glob; sys.path.insert(0, os.path.dirname(__file__))
from style import *
import numpy as np, pandas as pd
r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data/simulation_part*.csv'))], ignore_index=True)
r.to_csv('data/simulation.csv', index=False)
FL = 48 / r.P; FR = 48 / r.P_rec
def cls(row_ratio, Ft, Fr):
    if abs(row_ratio - 1) <= 0.02: return 'correct'
    if abs(row_ratio / 2 - 1) <= 0.02: return 'doubled'
    if abs(row_ratio * 2 - 1) <= 0.02: return 'halved'
    for k in (4, 8, 12, 16, 20, 24, 28, 32):
        for D in (Fr - Ft, Fr + Ft, Fr - Ft / 2, Fr + Ft / 2):
            if abs(abs(D) - k) < 0.05: return 'Gaia-spin alias'
    return 'other'
r['cls'] = [cls(a, b, c) for a, b, c in zip(r.ratio, FL, FR)]
t = r.groupby(['case', 'P']).cls.value_counts(normalize=True).unstack(fill_value=0)
print((100 * t).round(1).to_string())
print((100 * r.groupby('case').cls.value_counts(normalize=True)).round(1).to_string())
t.to_csv('data/simulation_summary.csv')
fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.8), sharey=True)
order = [('correct', PAL[0]), ('doubled', PAL[2]), ('Gaia-spin alias', PAL[1]), ('halved', PAL[3]), ('other', INK2)]
for ax, case, title in [(axs[0], 'albedo', 'Single-peaked (albedo) input'), (axs[1], 'shape', 'Double-peaked (shape) input')]:
    tt = t.loc[case]; x = np.arange(len(tt)); bottom = np.zeros(len(tt))
    for c, col in order:
        v = 100 * tt[c].values if c in tt else np.zeros(len(tt))
        ax.bar(x, v, bottom=bottom, color=col, width=0.8, edgecolor='white', linewidth=0.5, label=c); bottom += v
    ax.set_xticks(x); ax.set_xticklabels([f'{p:g}' for p in tt.index]); ax.set_xlabel('True period (h)'); ax.set_title(title, fontsize=9)
h = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data/simulation_hard_part*.csv'))], ignore_index=True)
h['cls'] = [cls(a, b, c) for a, b, c in zip(h.ratio, 48 / h.P, 48 / h.P_rec)]; h['cls'] = h.cls.replace({'Gaia-spin alias': 'alias'})
h.to_csv('data/simulation_hard.csv', index=False)
print((100 * h.groupby('P').cls.value_counts(normalize=True).unstack(fill_value=0)).round(1).to_string())
th = h.groupby('P').cls.value_counts(normalize=True).unstack(fill_value=0).rename(columns={'alias': 'Gaia-spin alias'})
x = np.arange(len(th)); bottom = np.zeros(len(th))
for c, col in order:
    v = 100 * th[c].values if c in th else np.zeros(len(th))
    axs[2].bar(x, v, bottom=bottom, color=col, width=0.8, edgecolor='white', linewidth=0.5, label=c); bottom += v
axs[2].set_xticks(x); axs[2].set_xticklabels([f'{p:g}' for p in th.index]); axs[2].set_xlabel('True period (h)'); axs[2].set_title('Double-peaked, harsh conditions', fontsize=9)
for a in axs: a.grid(False, axis='x')
axs[0].set_ylabel('Recovered as (%)'); axs[2].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
fig.tight_layout(); fig.savefig(f'{FIG}/fig6_simulation.png'); plt.close()
