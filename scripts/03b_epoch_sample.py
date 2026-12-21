"""Write data/epochs_sample.csv: one row per transit (first row of each transit, as in 10 and 16) of the first two
epoch batches (1000 asteroids), with the columns needed by 10_simulation.py, 10b_simulation_hard.py and 16_window.py.
The file is committed, so that the simulations and the spectral window can be rerun without the 874 MB of data/epochs."""
import glob, pandas as pd
parts = []
for i, f in enumerate(sorted(glob.glob('data/epochs/ep_*.csv'))[:2]):
    e = pd.read_csv(f).drop_duplicates(['source_id', 'transit_id'])[['source_id', 'transit_id', 'epoch_utc', 'phase_angle']]
    e.insert(0, 'batch', i); parts.append(e)
pd.concat(parts).to_csv('data/epochs_sample.csv', index=False)
