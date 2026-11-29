#!/usr/bin/env bash
# Reproduce every low-dimensional figure. Pass --fast for a quick CPU smoke run.
set -euo pipefail
cd "$(dirname "$0")/.."
for f in fig2_iterated_map fig3_basins fig4_spiral_flow_vs_map fig6_drifting fig7_kappa_sweep fig8_hitting_time fig9_coulomb; do
  echo "== $f"; python scripts/$f.py "$@"
done
