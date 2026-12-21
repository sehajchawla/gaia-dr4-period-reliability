"""Example DR4 lightcurves (Figure 4 of the paper): DR4 epoch photometry folded at the reference period and at the DR4 period.
Objects: (4954) Eric (large amplitude, DR4 correct), (10) Hygiea (DR4 doubled; period established from disk-resolved images),
(5186) Donalu (DR4 on the alias F_DR4 = F_LCDB - 12 c/d), and the tidally locked satellite Rhea (DR4 = 2 x orbital period).
One point per transit; the reduced G magnitude minus a linear function of the phase angle is shown.
Times are corrected for light travel time: the Gaia-object distance Delta follows from g_mag - g_mag_reduced = 5 log10(r Delta),
with r = |x_Gaia + Delta u| (u = unit vector to the observed RA, Dec; Gaia barycentric position used for the Sun).
A fold in time at a fixed period ignores the changing viewing geometry: the synodic period differs from the sidereal one by
of order P / (1 yr), about 0.1% for P = 10 h, and an LCDB period is rounded to a few digits; over 66 months either can amount
to a large fraction of a rotation. Each period (reference and DR4 alike) is therefore adjusted within +-0.1%, far inside the
2% tolerance used in the paper, to the value at which a two-harmonic Fourier series explains the largest fraction of the variance.
The epochs used are saved in data/examples/epochs_examples_v4.csv, which is read instead of the archive if it exists."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import style, tap; import matplotlib.pyplot as plt
OBJ = [(4954, 'Eric', '(4954) Eric', 12.056, 'LCDB', 'correct'),
       (10, 'Hygiea', '(10) Hygiea', 13.828, 'LCDB', 'doubled'),
       (5186, 'Donalu', '(5186) Donalu', 3.153, 'LCDB', r'alias $F_{\rm LCDB}-12$ d$^{-1}$'),
       ('rhea', 'Rhea', 'Rhea', 24 * 4.518212, 'orbital', 'doubled')]
out = 'data/examples/epochs_examples_v4.csv'
COLS = 'source_id, transit_id, epoch_utc, g_mag, g_mag_reduced, phase_angle, ra, dec, x_gaia, y_gaia, z_gaia'
g = pd.read_csv('data/dr4_spin.csv')
if os.path.exists(out):
    E = pd.read_csv(out)
else:
    ids = pd.read_csv('data/dr4_spin_ids.csv'); parts = []
    for key, *_ in OBJ:
        if key == 'rhea':
            sid = int(tap.sync("SELECT source_id FROM gaiadr4.sso_source WHERE denomination = 'rhea' AND type = 2 AND spin_period IS NOT NULL").source_id[0])
        else:
            sid = int(ids[ids.number_mp == key].source_id.iloc[0])
        r = tap.sync(f"SELECT {COLS} FROM gaiadr4.sso_observation WHERE source_id = {sid}"); r['number_mp'] = key; parts.append(r)
    E = pd.concat(parts).dropna(subset=['g_mag_reduced']).sort_values(['source_id', 'transit_id', 'epoch_utc']).drop_duplicates(['source_id', 'transit_id'])
    os.makedirs(os.path.dirname(out), exist_ok=True); E.to_csv(out, index=False)
E['number_mp'] = E.number_mp.astype(str)

C_AU_PER_DAY = 173.144633
WIN = 0.001   # periods are adjusted within +-0.1% (see docstring)

def delta_au(e):
    """Gaia-object distance from the distance modulus 5 log10(r Delta) and the observing geometry."""
    k = 10 ** ((e.g_mag.values - e.g_mag_reduced.values) / 5)       # r * Delta
    ra, de = np.radians(e.ra.values), np.radians(e.dec.values)
    u = np.c_[np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)]
    G = e[['x_gaia', 'y_gaia', 'z_gaia']].values
    lo, hi = np.full(len(e), 1e-3), np.full(len(e), 100.0)        # Delta * r(Delta) = k, solved by bisection
    for _ in range(80):
        D = 0.5 * (lo + hi); big = D * np.linalg.norm(G + D[:, None] * u, axis=1) > k
        hi = np.where(big, D, hi); lo = np.where(big, lo, D)
    return D

def design(t, P, nh=2):
    ph = 2 * np.pi * t * 24 / P
    return np.c_[[np.ones_like(t)] + [f(j * ph) for j in range(1, nh + 1) for f in (np.cos, np.sin)]].T

def var_expl(t, y, P):
    A = design(t, P); c, *_ = np.linalg.lstsq(A, y, rcond=None); return 1 - np.var(y - A @ c) / np.var(y), c

fig, axs = plt.subplots(len(OBJ), 2, figsize=(6.6, 7.2))
for i, (key, name, label, Pref, kind, what) in enumerate(OBJ):
    e = E[E.number_mp == str(key)].sort_values('epoch_utc')
    gg = g[g.denomination.str.strip().str.lower() == name.lower()]; row = (gg[gg.type == 2] if key == 'rhea' else gg[gg.number_mp == key]).iloc[0]; Pd = abs(row.spin_period)
    D = delta_au(e); t = e.epoch_utc.values - D / C_AU_PER_DAY
    a = e.phase_angle.values; y = e.g_mag_reduced.values; y = y - np.polyval(np.polyfit(a, y, 1), a)
    refine = lambda P0: max(P0 * (1 + np.linspace(-WIN, WIN, 1601)), key=lambda P: var_expl(t, y, P)[0])
    Pfit, Pdf = refine(Pref), refine(Pd)
    for j, (P, lab) in enumerate(((Pfit, f'{label}: {kind} period {Pref:.5g} h'), (Pdf, f'DR4 period {Pd:.5g} h ({what})'))):
        v, c = var_expl(t, y, P); ph = (t * 24 / P) % 1; ax = axs[i, j]
        ax.plot(np.r_[ph, ph + 1], np.r_[y, y], '.', ms=3.5, color=style.PAL[0] if j == 0 else style.PAL[1])
        xx = np.linspace(0, 2, 400); ax.plot(xx, design(xx * P / 24, P) @ c, color=style.INK2, lw=0.9)
        lo_, hi_ = np.percentile(y, [0, 100]); ax.set_ylim(hi_ + 0.35 * (hi_ - lo_), lo_ - 0.08 * (hi_ - lo_)); ax.set_xlim(0, 2)
        ax.set_title(lab, fontsize=8)
        ax.text(0.02, 0.04, f'{len(e)} transits; two-harmonic fit explains {100 * v:.0f}% of the variance', transform=ax.transAxes, fontsize=6.5, color=style.INK2)
        if j == 0: ax.set_ylabel('$\\Delta G$ (mag)')
        if i == len(OBJ) - 1: ax.set_xlabel('Phase (two cycles shown)')
        print(f'{name}: {lab}: variance explained by two harmonics {v:.2f}')
    # the same adjustment at 40 random periods of 5-40 h, as a reference for what a wrong period gives
    rnd = np.random.default_rng(1).uniform(5, 40, 40); vr = np.array([var_expl(t, y, refine(P))[0] for P in rnd])
    print(f'{name}: random periods: median variance explained {np.median(vr):.2f}, 90th percentile {np.percentile(vr, 90):.2f}')
    print(f'{name}: transits {len(e)}, P_ref {Pref} -> fold {Pfit:.5f} h ({100*(Pfit/Pref-1):+.3f}%), P_DR4 {Pd:.4f} -> fold {Pdf:.4f} h ({100*(Pdf/Pd-1):+.3f}%), light time {24*60*D.min()/C_AU_PER_DAY:.1f}-{24*60*D.max()/C_AU_PER_DAY:.1f} min')
fig.tight_layout(); fig.savefig(os.path.join(style.FIG, 'fig7_lightcurves.png')); plt.close()
