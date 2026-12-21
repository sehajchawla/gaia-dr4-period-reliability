import os
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")

# ---- figure style (validated reference palette; paper figures are static, light mode) ----
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2,
                     'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'figure.dpi': 100})
