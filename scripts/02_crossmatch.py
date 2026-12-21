import pandas as pd, numpy as np
g = pd.read_csv('data/dr4_spin.csv'); L = pd.read_csv('data/lcdb_summary.csv', low_memory=False)
g = g[(g.spin_period.abs() < 9000) & (g.number_mp > 0)].copy(); g['P'] = g.spin_period.abs()
L = L[(L.NUMBER > 0) & L.PERIOD.notna()].copy(); L['NUMBER'] = L.NUMBER.astype(int)
L['Unum'] = L.U.astype(str).str[0].map({'1':1,'2':2,'3':3,'0':0})
L['Uq'] = L.U.astype(str).str.strip()
m = g.merge(L[['NUMBER','NAME','PERIOD','AMIN','AMAX','U','Uq','Unum','DIA','ALBEDO','CLASS','BIN','F4','F3']], left_on='number_mp', right_on='NUMBER')
m['R'] = m.P / m.PERIOD
def cls(r):
    for k, v in [('1', 1), ('2', 2), ('1/2', .5), ('3/2', 1.5), ('2/3', 2/3), ('3', 3), ('1/3', 1/3), ('4', 4)]:
        if abs(r / v - 1) <= 0.02: return k
    return 'other'
m['cls'] = m.R.map(cls)
m.to_csv('data/xmatch.csv', index=False)
print('matched', len(m))
for sel, lab in [(m.Unum >= 2, 'U>=2'), (m.Unum == 3, 'U=3'), (m.Uq == '3', "U='3'")]:
    s = m[sel]; print(lab, len(s)); print((s.cls.value_counts(normalize=True) * 100).round(2).to_string())
