"""Value-added table for all DR4 rotation solutions, plus the large-asteroid comparison table."""
import pandas as pd, numpy as np
g = pd.read_csv('data/dr4_spin.csv'); g = g[(g.spin_period.abs() < 9000) & (g.number_mp > 0)].copy()
r = pd.read_csv('data/dr4_period_reliability.csv')[['number_mp', 'p_correct']]
g = g.merge(r, on='number_mp')
oof = pd.read_csv('data/reliability_oof.csv')[['number_mp', 'p_correct_oof']]
g = g.merge(oof, on='number_mp', how='left')  # out-of-fold score for the labeled (LCDB U>=2) objects
g['P_abs'] = g.spin_period.abs(); FD = 48 / g.P_abs
# observed alias families: F_true = F_D + 12, F_D + 16 (from F_D = F - 12/16); F_true = 12 - F_D, 16 - F_D, 28 - F_D
alts = {'alt_Fp12': FD + 12, 'alt_Fp16': FD + 16, 'alt_12mF': 12 - FD, 'alt_16mF': 16 - FD, 'alt_28mF': 28 - FD}
for k, F in alts.items():
    P = 48 / F; g[k.replace('alt_', 'P_alias_')] = np.where((F > 0) & (P >= 2) & (P <= 2000), P, np.nan)
g['P_half'] = g.P_abs / 2
g['flag_round'] = (g.ba_ratio > 0.85).astype(int)  # nearly spheroidal model: period unreliable, P/2 possible
cols = ['number_mp', 'denomination', 'spin_period', 'P_abs', 'ba_ratio', 'phot_inversion_flags', 'p_correct', 'p_correct_oof', 'flag_round', 'P_half'] + [c for c in g if c.startswith('P_alias_')]
g[cols].round(5).to_csv('data/dr4_period_vac.csv', index=False)
print(len(g), 'rows; b/a>0.85 flagged', g.flag_round.sum(), '; p>=0.8:', (g.p_correct >= .8).sum(), '; p<0.5:', (g.p_correct < .5).sum())
# Validation of alias alternatives on LCDB alias members
m = pd.read_csv('data/xmatch_classes.csv', low_memory=False); al = pd.read_csv('data/alias_members.csv')
v = g.merge(m[['number_mp', 'PERIOD', 'Unum', 'cls']], on='number_mp')
pa = v[[c for c in g if c.startswith('P_alias_')]].values
hit = (np.abs(pa / v.PERIOD.values[:, None] - 1) < 0.02).any(1)
v['alias_alt_hit'] = hit
print('LCDB U>=2: true period among listed alias alternatives for', v[(v.Unum >= 2)].alias_alt_hit.sum(), 'objects;',
      'among those wrong:', v[(v.Unum >= 2) & (v.cls != '1')].alias_alt_hit.sum(), '; among correct (chance coincidence):', v[(v.Unum >= 2) & (v.cls == '1')].alias_alt_hit.sum())
# Large asteroids table
big = m[(m.DIA >= 200) & (m.Unum >= 2)].sort_values('DIA', ascending=False)
big = big.merge(g[['number_mp', 'p_correct']], on='number_mp', how='left')
t = big[['number_mp', 'NAME', 'DIA', 'CLASS', 'PERIOD', 'Uq', 'AMAX', 'P', 'R', 'cls2', 'ba_ratio', 'phot_inversion_flags', 'p_correct']]
t.to_csv('data/large_asteroids.csv', index=False); print(t.round(3).to_string(index=False))
