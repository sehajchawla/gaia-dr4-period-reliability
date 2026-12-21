"""Harder injection-recovery for fast rotators (shape lightcurves only): low amplitude (0.03-0.15 mag),
amplitude modulated by viewing geometry over the mission (A(t) = A [1 + 0.6 sin(2 pi t / 1600 d + psi)]),
the 2nd-harmonic phase drifting by up to one cycle over the mission (synodic/aspect drift),
and unmodelled scatter sigma = 0.02 mag + 0.5 A. Same recovery model as 10_simulation.py."""
import numpy as np, pandas as pd, sys, importlib, os
sys.path.insert(0, os.path.dirname(__file__)); S = importlib.import_module('10_simulation')
if len(sys.argv) != 4:
    sys.exit('usage: 10b_simulation_hard.py N W I   (paper: N=120, W=4, I=0..3)')
N, W, I = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(2000 + I); rows = []
for si, (t, a) in enumerate(S.sample_sets(N, W, I)):
    w = np.ones_like(t) / 0.03
    for P in (2.5, 3.0, 3.5, 4.5, 6.0):
        A = rng.uniform(0.03, 0.15); phi, psi = rng.uniform(0, 2 * np.pi, 2); drift = rng.uniform(-1, 1)
        At = A * (1 + 0.6 * np.sin(2 * np.pi * t / 1600 + psi))
        ph = 4 * np.pi * (24 / P) * t + phi + 2 * np.pi * drift * t / t.max()
        y = 0.035 * a + At * np.cos(ph) + rng.normal(0, np.hypot(0.02, 0.5 * A), len(t))
        Fb = S.grid_search(t, y, a, w, 48 / 2000, 48 / 2)
        rows.append(dict(sample=si, case='shape_hard', P=P, A=A, P_rec=48 / Fb))
    print(si, flush=True)
r = pd.DataFrame(rows); r['ratio'] = r.P_rec / r.P; r.to_csv(f'data/simulation_hard_part{I}.csv', index=False)
