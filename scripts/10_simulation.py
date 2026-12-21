"""Injection-recovery on real Gaia DR4 sampling.
For 120 asteroids (30 per worker, from the first epoch file) take the actual transit times and phase angles. Inject
  (a) 'albedo' lightcurve: single-peaked, m = A cos(2 pi t / P + phi)  (one maximum per rotation)
  (b) 'shape' lightcurve: double-peaked, m = A cos(4 pi t / P + phi) + 0.15 A cos(2 pi t/P + phi2)
plus phase-angle slope and Gaussian noise (sigma = 0.02 mag + 0.3 A 'model error' to mimic aspect changes).
Recover with a two-peak model (one sinusoid at F = 2/P_trial, i.e. the 2nd rotational harmonic that dominates a
triaxial-ellipsoid lightcurve, + linear phase term) on a full frequency grid
covering P = 2-2000 h, as an ellipsoid inversion effectively does.
Usage (as in the paper): python scripts/10_simulation.py 120 4 I   for I = 0, 1, 2, 3 (see run_all.sh); 13 merges the parts.
Output: recovered/true period ratio distribution for each case and true period."""
import numpy as np, pandas as pd, glob, sys
rng = np.random.default_rng(42)

def _chi(t, y, a, w, Fs):
    yw = y * w; out = np.empty(len(Fs))
    for i in range(0, len(Fs), 4000):
        F = Fs[i:i + 4000][:, None]
        ph1 = 2 * np.pi * F * t[None, :]
        X = np.stack([np.broadcast_to(w, ph1.shape), np.broadcast_to(a * w, ph1.shape), np.cos(ph1) * w, np.sin(ph1) * w], -1)
        XtX = np.einsum('fni,fnj->fij', X, X) + 1e-9 * np.eye(4)
        Xty = np.einsum('fni,n->fi', X, yw)
        c = np.linalg.solve(XtX, Xty[..., None])[..., 0]
        out[i:i + 4000] = (yw ** 2).sum() - np.einsum('fi,fi->f', c, Xty)
    return out

def grid_search(t, y, a, w, Fmin, Fmax):
    """Coarse grid (0.5/T), then refine the 30 deepest local minima at 0.05/T."""
    T = t.max() - t.min()
    Fs = np.arange(Fmin, Fmax, 0.5 / T); c = _chi(t, y, a, w, Fs)
    loc = np.where((c[1:-1] < c[:-2]) & (c[1:-1] < c[2:]))[0] + 1
    loc = loc[np.argsort(c[loc])[:30]]
    best = (np.inf, None)
    for j in loc:
        Fr = np.arange(Fs[j] - 0.5 / T, Fs[j] + 0.5 / T, 0.05 / T); cr = _chi(t, y, a, w, Fr); k = int(np.argmin(cr))
        if cr[k] < best[0]: best = (cr[k], Fr[k])
    return best[1]

def sample_sets(n=200, W=1, I=0):
    srng = np.random.default_rng(42)
    fs = sorted(glob.glob('data/epochs/ep_*.csv'))
    if fs: e = pd.read_csv(fs[0]).drop_duplicates(['source_id', 'transit_id'])
    else:  # committed subset of the first two epoch batches (written by 03b_epoch_sample.py)
        e = pd.read_csv('data/epochs_sample.csv'); e = e[e.batch == 0]
    e = e.dropna(subset=['epoch_utc', 'phase_angle'])
    ids = srng.choice(e.source_id.unique(), n, replace=False)
    for sid in ids[I::W]:
        d = e[e.source_id == sid]
        yield d.epoch_utc.values - d.epoch_utc.values.min(), np.degrees(d.phase_angle.values)

if __name__ == '__main__':
    Ptrue = [2.5, 3.0, 3.5, 4.5, 6, 8, 12, 20, 40]
    if len(sys.argv) != 4:
        sys.exit('usage: 10_simulation.py N W I   (paper: N=120, W=4, I=0..3)')
    N, W, I = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    rng = np.random.default_rng(1000 + I)
    rows = []
    for si, (t, a) in enumerate(sample_sets(N, W, I)):
        w = np.ones_like(t) / 0.03
        for P in Ptrue:
            for case in ('albedo', 'shape'):
                A = rng.uniform(0.05, 0.3); phi, phi2 = rng.uniform(0, 2 * np.pi, 2)
                f = 24 / P
                sig = np.hypot(0.02, 0.3 * A)
                if case == 'albedo':
                    s = A * np.cos(2 * np.pi * f * t + phi)
                else:
                    s = A * np.cos(4 * np.pi * f * t + phi) + 0.15 * A * np.cos(2 * np.pi * f * t + phi2)
                y = 0.035 * a + s + rng.normal(0, sig, len(t))
                Fb = grid_search(t, y, a, w, 48 / 2000, 48 / 2)
                rows.append(dict(sample=si, n=len(t), case=case, P=P, A=A, P_rec=48 / Fb))
        print(si, flush=True)
    r = pd.DataFrame(rows); r['ratio'] = r.P_rec / r.P
    r.to_csv(f'data/simulation_part{I}.csv' if W > 1 else 'data/simulation.csv', index=False)
