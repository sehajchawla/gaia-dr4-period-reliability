"""Download the DR4 rotation solutions used in the paper.

Writes data/dr4_spin.csv (the 24 columns used by the analysis) and data/dr4_spin_ids.csv
(source_id for every numbered object, needed by 03_get_epochs.py to fetch the epoch photometry).
Usage: python scripts/00_get_dr4_spin.py [outdir]   (default outdir: data)

The cross-validation folds of 07, 18 and 20 depend on the row order of dr4_spin.csv. The committed file is the
snapshot used in the paper (downloaded before ORDER BY was added); run_all.sh does not overwrite it.
"""
import sys, os
import pandas as pd
from tap import asyncq

COLS = ("number_mp, denomination, type, spin_period, spin_period_error, pole_long, pole_lat, "
        "pole_long_error, pole_lat_error, ba_ratio, ba_ratio_error, ca_ratio, ca_ratio_error, "
        "mag_phase_slope, pole_long2, pole_lat2, ba_ratio2, ca_ratio2, phot_inversion_flags, "
        "phot_inv_sol_residuals, n_photometry_transits, n_observations, extrapolated_mag, taxonomic_class")

out = sys.argv[1] if len(sys.argv) > 1 else 'data'
os.makedirs(out, exist_ok=True)
raw = os.path.join(out, 'dr4_spin_raw.csv')
asyncq(f"SELECT source_id, {COLS} FROM gaiadr4.sso_source WHERE spin_period IS NOT NULL ORDER BY source_id", raw)
d = pd.read_csv(raw)
print('rows with spin_period:', len(d))                       # paper: 55,539
d.drop(columns='source_id').to_csv(os.path.join(out, 'dr4_spin.csv'), index=False)
d.loc[d.number_mp > 0, ['source_id', 'number_mp']].to_csv(os.path.join(out, 'dr4_spin_ids.csv'), index=False)
os.remove(raw)
