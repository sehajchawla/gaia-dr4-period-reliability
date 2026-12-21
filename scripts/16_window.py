"""Spectral window W(f) = |sum exp(2 pi i f t_j) / N|^2 of the DR4 transit times, averaged over the
first 300 asteroids of the downloaded epoch files (LCDB-matched objects)."""
import pandas as pd, numpy as np, glob
fs = sorted(glob.glob('data/epochs/ep_*.csv'))[:2]
if fs: e = pd.concat([pd.read_csv(f, usecols=['source_id', 'transit_id', 'epoch_utc']) for f in fs]).drop_duplicates(['source_id', 'transit_id'])
else: e = pd.read_csv('data/epochs_sample.csv', usecols=['source_id', 'transit_id', 'epoch_utc'])  # committed subset (03b_epoch_sample.py)
f = np.arange(0.05, 32, 0.005); W = np.zeros_like(f); n = 0
for sid, d in list(e.groupby('source_id'))[:300]:
    t = d.epoch_utc.values; W += np.abs(np.exp(2j * np.pi * f[:, None] * t[None, :]).sum(1) / len(t)) ** 2; n += 1
W /= n; pd.DataFrame({'f': f, 'W': W}).to_csv('data/spectral_window.csv', index=False)
for k in range(1, 9):
    j = np.abs(f - 4 * k) < 0.3; print(f'near {4*k} c/d: max W={W[j].max():.3f} at f={f[j][np.argmax(W[j])]:.3f}')
for c in [1, 2, 6, 10, 13.52, 27.05]:
    j = np.abs(f - c) < 0.3; print(f'near {c}: max W={W[j].max():.3f}')
print('median W', round(np.median(W), 4), ' asteroids', n)
