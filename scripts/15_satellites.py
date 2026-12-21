"""Planetary satellites with DR4 rotation solutions.

Prints the satellite rows of Table 9: the DR4 period, flags and b/a, the ratio to the orbital period of the nine
synchronous satellites, and a Lomb-Scargle periodogram of the DR4 epoch photometry (one row per transit,
linear phase function removed) for the synchronous satellites and Phoebe.
Orbital periods: mean sidereal periods of the JPL Solar System Dynamics planetary-satellite tables
(https://ssd.jpl.nasa.gov/sats/elem/), in days."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import tap
from astropy.timeseries import LombScargle

P_ORB_D = {'tethys': 1.887802, 'dione': 2.736915, 'rhea': 4.518212, 'iapetus': 79.3215,
           'ariel': 2.520379, 'umbriel': 4.144177, 'titania': 8.705872, 'oberon': 13.463239,
           'triton': 5.876854}
P_REF = dict({k: 24 * v for k, v in P_ORB_D.items()}, phoebe=9.2735)       # Phoebe: Bauer et al. (2004)

s = tap.sync("SELECT source_id, denomination, spin_period, phot_inversion_flags, ba_ratio, n_photometry_transits "
             "FROM gaiadr4.sso_source WHERE number_mp = 0 AND spin_period IS NOT NULL AND type = 2 ORDER BY source_id")
s['name'] = s.denomination.str.strip().str.lower(); s['P'] = s.spin_period.abs()
print(s[['denomination', 'P', 'phot_inversion_flags', 'ba_ratio', 'n_photometry_transits']].to_string(index=False))

rows = []
for _, r in s[s.name.isin(P_REF)].iterrows():
    e = tap.sync("SELECT transit_id, epoch_utc, g_mag_reduced, phase_angle FROM gaiadr4.sso_observation "
                 f"WHERE source_id = {int(r.source_id)} ORDER BY transit_id, epoch_utc")
    e = e.dropna(subset=['g_mag_reduced']).sort_values(['transit_id', 'epoch_utc']).drop_duplicates('transit_id')
    t = e.epoch_utc.values; y = e.g_mag_reduced.values; a = np.degrees(e.phase_angle.values)
    y = y - np.polyval(np.polyfit(a, y, 1), a)                  # remove linear phase function
    Pref = P_REF[r['name']]
    fmin, fmax = 24 / (4 * Pref), 24 / (0.3 * Pref)             # periods 0.3-4 times the reference, c/d
    f = np.linspace(fmin, fmax, 200000); pw = LombScargle(t, y).power(f)
    at = lambda P: pw[np.argmin(abs(24 / f - P))]
    rows.append(dict(name=r['name'], P_ref=round(Pref, 4), P_DR4=round(r.P, 4), ratio=round(r.P / Pref, 4),
                     flags=r.phot_inversion_flags, ba=round(r.ba_ratio, 2), transits=len(e),
                     LS_peak_h=round(24 / f[np.argmax(pw)], 3), LS_peak_over_Pref=round(24 / f[np.argmax(pw)] / Pref, 4),
                     power_at_Pref=round(at(Pref), 3), power_at_2Pref=round(at(2 * Pref), 3)))
t = pd.DataFrame(rows).sort_values('ratio'); print(t.to_string(index=False))
t.to_csv(os.path.join(os.path.dirname(__file__), '..', 'data', 'satellites.csv'), index=False)
syn = t[(t.name != 'phoebe') & (abs(t.ratio - 2) < 0.004)]        # the eight within 0.1% of 2; Iapetus is 1.9% off
print('LS peak within 1% of the orbital period:', list(t[(t.name != 'phoebe') & (abs(t.LS_peak_over_Pref - 1) < .01)].name))
print('synchronous within 0.1% of 2: N', len(syn), 'range %.4f-%.4f mean %.4f sd %.4f' %
      (syn.ratio.min(), syn.ratio.max(), syn.ratio.mean(), syn.ratio.std()), ' unflagged', (syn['flags'] == 0).sum())
