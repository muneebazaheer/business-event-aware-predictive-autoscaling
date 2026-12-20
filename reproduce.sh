#!/usr/bin/env bash
# From the extracted source directory. Regenerate R5 or audit the supplied CSVs.
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
dest="${2:-generated}"
mkdir -p "$dest/figures"
case "${1:-audit}" in
  rerun)
    g++ -std=c++17 -O3 -fPIC -shared examples/r5_queue.cpp -o examples/r5_queue.so
    python examples/r5_sweep.py grid
    python examples/r5_sweep.py calibrate
    python examples/r5_holdout.py direct
    python examples/r5_holdout.py grid
    python examples/r5_timing.py
    ;;
  audit) ;;
  *) echo "Usage: bash reproduce.sh [audit|rerun] [output_directory]" >&2; exit 2;;
esac
python examples/r5_report.py "$dest"
python examples/r5_heatmap.py "$dest"
python examples/r5_intervals.py
python -m pytest -q
