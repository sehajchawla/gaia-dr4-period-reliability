#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper.
# Needs: Python (tested with 3.13) with requirements.txt, curl and network access to gea.esac.esa.int.
# The parsed LCDB summary is committed; the raw LCDB file in data/lcdb/ is optional (see README).
# Run from the repository root:  bash run_all.sh   (about 1-2 h, mostly the epoch download and the simulations)
# The printed output of every script is saved in data/logs/<script>.txt; the numbers quoted in the paper are there.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/logs
py() { local s; s=$(basename "$1" .py); echo "== $*"; python3 "$@" 2>&1 | tee "data/logs/$s.txt"; }
par() { # run "script args" for I = 0..3 in parallel and fail if any of them fails
  local pids=() I; for I in 0 1 2 3; do python3 "$@" "$I" > "data/logs/$(basename "$1" .py)_$I.txt" 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p"; done; }

# The committed data/dr4_spin.csv is the snapshot used in the paper. The cross-validation folds depend on its row
# order, so it is not downloaded again if it exists (delete it to download a fresh copy, sorted by source_id).
[ -f data/dr4_spin.csv ] && [ -f data/dr4_spin_ids.csv ] || py scripts/00_get_dr4_spin.py   # -> dr4_spin.csv, dr4_spin_ids.csv
if [ -f data/lcdb/lc_summary_pub.txt ]; then py scripts/01_parse_lcdb.py   # LCDB summary -> data/lcdb_summary.csv
else echo "== data/lcdb/ not found: using the committed data/lcdb_summary.csv (LCDB release of 1 October 2023)"; fi
py scripts/02_crossmatch.py             # DR4 x LCDB -> data/xmatch.csv
# Epoch photometry (33 batches, 874 MB, not committed). The analysis uses only the committed subset data/epochs_sample.csv
# (first two batches of the paper's download), so the download runs only if that file is missing.
if [ ! -f data/epochs_sample.csv ]; then par scripts/03_get_epochs.py 4; py scripts/03b_epoch_sample.py; fi
py scripts/05_alias_classes.py          # classification -> data/xmatch_classes.csv
py scripts/07_reliability_model.py      # reliability score
py scripts/08_robustness.py             # Tables 1 and 2 (amplitude)
py scripts/09_aliases.py                # alias families, Table 5
par scripts/10_simulation.py 120 4      # injection tests, first set (Appendix C)
par scripts/10b_simulation_hard.py 120 4  # injection tests, second set
py scripts/12_catalogue.py              # value-added table data/dr4_period_vac.csv
py scripts/13_sim_results.py            # simulation summary
py scripts/16_window.py                 # spectral window (needed by 11)
py scripts/11_figures.py                # Figures 1, 2, 3, 5, 6
py scripts/14_checks.py                 # further numbers quoted in the text
py scripts/15_satellites.py             # satellites and Phoebe (Table 9, periodograms)
py scripts/17_more_numbers.py           # remaining numbers, Table 4 (examples), Table 10 (LCDB reference types)
py scripts/18_score_checks.py           # classifier comparison (Table 6), held-out test, precision/recall (Table 7), Figure 8
py scripts/19_example_lightcurves.py    # Figure 4 (example lightcurves)
py scripts/21_heatmaps.py               # cuts on two quantities at once (Figure 7)
py scripts/20_u3_numbers.py             # U=3 numbers, uncertainties, Tables 3 and 8
cp data/logs/20_u3_numbers.txt data/numbers_20.txt
mkdir -p paper/latex/figures && cp figures/fig[1-5]_*.png figures/fig6_period_dist.png figures/fig7_lightcurves.png figures/fig8_heatmaps.png paper/latex/figures/
