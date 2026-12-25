# A reliability score for Gaia DR4 asteroid rotation periods: period doubling and scanning-law aliases

[![arXiv](https://img.shields.io/badge/arXiv-2612.40184-b31b1b.svg)](https://arxiv.org/abs/2612.40184) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25573170.svg)](https://doi.org/10.5281/zenodo.25573170)

Code, derived tables and manuscript for a study of the reliability of the Gaia DR4 asteroid rotation periods
(`gaiadr4.sso_source.spin_period`). The study compares them with the Asteroid Lightcurve Database (LCDB) and with
synchronous satellites, and covers period doubling, aliases of the Gaia spin period, and a calibrated reliability
score for every DR4 period.

## Reproducing the paper

```
pip install -r requirements.txt        # versions used for the paper (tested with Python 3.13; >= 3.11 should work)
bash run_all.sh                         # runs every script in the right order
```

`run_all.sh` downloads the DR4 data from the Gaia archive (`scripts/00_get_dr4_spin.py`, `scripts/03_get_epochs.py`,
`scripts/15_satellites.py`, `scripts/19_example_lightcurves.py`; needs `curl` and network access to gea.esac.esa.int)
and runs the analysis. The parsed LCDB summary (release of 1 October 2023) is committed as `data/lcdb_summary.csv`, so
the LCDB itself is not needed. To parse it again, put `lc_summary_pub.txt` of that release from https://minplanobs.org in
`data/lcdb/`; a newer release gives somewhat different numbers. Building the
manuscript needs a TeX distribution with `latexmk` and the AASTeX 6.3.1 class (part of TeX Live).

Notes on determinism:

- Every random step is seeded, and rerunning scripts 02-21 on the committed data (with network access for 15 and 19, and the epoch
  download of 03 only if `data/epochs_sample.csv` is missing) reproduces the committed CSV files
  and figures exactly.
- The printed output of scripts 02, 05, 07-09 and 11-21 is saved in `data/logs/<script>.txt` (`run_all.sh` writes a log for every script, the simulations one per process); the numbers quoted in the paper can be
  found there (`data/numbers_20.txt` is a copy of the log of script 20).
- The cross-validation folds depend on the row order of `data/dr4_spin.csv`. The committed file is the snapshot used
  in the paper, and `run_all.sh` does not download it again if it exists. A fresh download (now sorted by
  `source_id`) gives slightly different scores (for example, a retained fraction at a score of 0.8 that differs by
  less than one percentage point).
- `data/epochs/` (874 MB) is not committed. The simulations (10, 10b) and the spectral window (16) use the first two
  epoch batches, which are committed as `data/epochs_sample.csv`; `run_all.sh` downloads the epochs only if that file is missing. The examples
  of Figure 4 are cached in `data/examples/`.

Where each number in the paper comes from:

| Script | Produces |
|---|---|
| `00_get_dr4_spin.py` | `data/dr4_spin.csv` (24 columns used), `data/dr4_spin_ids.csv` |
| `01`, `02`, `05` | LCDB parsing (`data/lcdb_summary.csv`), cross-match (`data/xmatch.csv`), classification (`data/xmatch_classes.csv`) |
| `03_get_epochs.py` | DR4 epoch photometry of the 16,242 LCDB objects (`data/epochs/`, not committed) |
| `03b_epoch_sample.py` | `data/epochs_sample.csv` (first two epoch batches, one row per transit) |
| `07_reliability_model.py` | reliability score, out-of-fold scores (`data/dr4_period_reliability.csv`, `data/reliability_oof.csv`) |
| `08_robustness.py` | Tables 1 and 2 (tolerance, amplitude; `data/amp_trend_*.csv`) |
| `09_aliases.py` | alias families (Table 5, `data/alias_families.csv`, `data/alias_members.csv`) |
| `10_simulation.py`, `10b_simulation_hard.py`, `13_sim_results.py` | injection-recovery tests of Appendix C (run as `120 4 I`, I = 0..3; `data/simulation*.csv`) |
| `11_figures.py` | `fig1_ratio_hist` = Figure 1, `fig2_amplitude` = Figure 2, `fig4_period_shape` = Figure 3, `fig3_aliases` = Figure 5, `fig5_reliability` = Figure 6 (written to `figures/`; `run_all.sh` copies them to `paper/latex/figures/`) |
| `12_catalogue.py` | value-added table `data/dr4_period_vac.csv`; large asteroids with LCDB periods (`data/large_asteroids.csv`, asteroid rows of Table 9) |
| `14_checks.py`, `17_more_numbers.py` | the remaining numbers quoted in the text, the examples in Table 4, LCDB reference types (Table 10, Appendix B), the Melpomene, Boliviana and Quaoar rows of Table 9 |
| `15_satellites.py` | planetary satellites and Phoebe: satellite rows of Table 9 (Appendix A) and periodograms (`data/satellites.csv`) |
| `16_window.py` | spectral window of the DR4 sampling (`data/spectral_window.csv`) |
| `18_score_checks.py` | classifier comparison (Table 6, `data/score_model_comparison.csv`), held-out test, precision/recall/accuracy (Table 7, `data/score_thresholds.csv`), test without sparse-inversion labels (Appendix B), period-distribution figure (`fig6_period_dist.png`, Figure 8 of the paper; `data/period_dist_score.csv`) |
| `19_example_lightcurves.py` | example lightcurves (`fig7_lightcurves.png`, Figure 4 of the paper; epochs with geometry saved in `data/examples/`) |
| `20_u3_numbers.py` | the numbers for the $U=3$ sample used in the main text, the breakdown of wrong periods (Table 3), the $U=3$ column of Table 5, AUC uncertainties, calibration in score bins, selection function and period distribution (Table 8), permutation importance on held-out data (`data/numbers_20.txt`, `data/selection_function.csv`, `data/calibration_bins.csv`, `data/period_dist_score_oof.csv`) |
| `21_heatmaps.py` | fraction of correct periods for $U=3$ under cuts on two quantities at once: transits with $b/a$, residual or score (`fig8_heatmaps.png`, Figure 7 of the paper; `data/heatmap_cuts.csv`) |

`13_sim_results.py` also writes a diagnostic figure of the simulation (`figures/fig6_simulation.png`) that is not used in the paper.

## Value-added table

`data/dr4_period_vac.csv` has one row for each of the 55,488 DR4 solutions, with the columns:

- `number_mp`, `denomination`, `spin_period` (signed, h), `P_abs` (h), `ba_ratio`, `phot_inversion_flags`: from DR4;
- `p_correct`: reliability score of the final model (all rows);
- `p_correct_oof`: out-of-fold score, only for the 15,568 objects with an LCDB period of quality U >= 2 (empty
  otherwise); use it instead of `p_correct` for these objects;
- `flag_round`: 1 if b/a > 0.85 (computed before rounding);
- `P_half`: `P_abs`/2;
- `P_alias_Fp12`, `P_alias_Fp16`, `P_alias_12mF`, `P_alias_16mF`, `P_alias_28mF`: the periods 48/F (h) for
  F = F_DR4 + 12, F_DR4 + 16, 12 - F_DR4, 16 - F_DR4 and 28 - F_DR4 cycles per day, where F_DR4 = 48/`P_abs`; empty where
  F <= 0 or the period is outside 2-2000 h.

Values are rounded to five decimals; the isotonic calibration gives exactly 0 or 1 for a few rows.

## Manuscript

`paper/latex/main.tex` (AASTeX 6.3.1). Build with `latexmk -pdf main.tex` in `paper/latex/`.

## Archive and citation

Paper: S. H. Chawla, "A reliability score for Gaia DR4 asteroid rotation periods: period doubling and scanning-law
aliases", arXiv:2612.40184 (2026), https://arxiv.org/abs/2612.40184.

Version v1.0 of this repository, the version used for the arXiv version of the paper, is archived on Zenodo:
https://doi.org/10.5281/zenodo.25573171. The DOI https://doi.org/10.5281/zenodo.25573170 covers all versions and
always resolves to the latest one. If you use the code or the reliability scores, please cite the paper and the
archived version you used (`CITATION.cff` gives both; GitHub's "Cite this repository" gives the paper).

## License

The code (`scripts/`, `run_all.sh`) is released under the MIT License (`LICENSE`). The derived data tables, figures and
manuscript are released under CC BY 4.0 (`LICENSE-DATA`). The Gaia DR4 and LCDB values used to build them remain subject
to the terms of their providers; please acknowledge Gaia DR4 and cite the LCDB when you use them.
