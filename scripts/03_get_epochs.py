"""Download DR4 epoch G photometry (one row per transit) for LCDB-matched asteroids with DR4 periods."""
import pandas as pd, os, sys
sys.path.insert(0, os.path.dirname(__file__)); import tap
ids = pd.read_csv('data/dr4_spin_ids.csv'); m = pd.read_csv('data/xmatch.csv', low_memory=False)
ids = ids[ids.number_mp.isin(m.number_mp)].source_id.tolist()
os.makedirs('data/epochs', exist_ok=True)
W, I = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (1, 0)
for j, k in enumerate(range(0, len(ids), 500)):
    if j % W != I: continue
    f = f'data/epochs/ep_{k:05d}.csv'
    if os.path.exists(f): continue   # a leftover .tmp file from a failed download is overwritten
    q = ("SELECT source_id, transit_id, epoch_utc, g_mag, g_mag_reduced, g_flux, g_flux_error, phase_angle "
         f"FROM gaiadr4.sso_observation WHERE source_id IN ({','.join(map(str, ids[k:k+500]))}) ORDER BY source_id, transit_id, epoch_utc")
    tap.asyncq(q, f + '.tmp'); os.rename(f + '.tmp', f); print(k, len(ids), flush=True)
