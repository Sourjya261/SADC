#!/bin/bash
# Unbiased dose-response: 10 parents NOT selected for switching, step 25, K=5000.
set -euo pipefail
cd "$(dirname "$0")/../.."; export PYTHONPATH="$(pwd)/src"
python3 scripts/run_fixed_horizon.py \
  --parents parent_003_seed303 parent_005_seed305 parent_007_seed307 parent_009_seed309 parent_012_seed312 \
            parent_019_seed319 parent_026_seed326 parent_030_seed330 parent_034_seed334 parent_038_seed338 \
  --ckpt-root outputs/scale40/checkpoints --steps 25 --alphas 0.02 0.03 0.05 --directions 2 \
  --horizon 5000 --mode tensor_wise --summary-csv outputs/scale40/review_dose_unbiased.csv
