#!/bin/bash
set -euo pipefail
cd /Users/sourjya/Projects/stability_research/learned-algorithm-stability
export PYTHONPATH="$(pwd)/src"

echo "=== Stage A (resumed): Alpha dose-response at step 25 (remaining 8 parents, K=5000) ==="
python3 scripts/run_fixed_horizon.py \
  --parents parent_013_seed313 parent_016_seed316 parent_020_seed320 parent_010_seed310 parent_022_seed322 parent_017_seed317 parent_024_seed324 parent_015_seed315 \
  --ckpt-root outputs/scale40/checkpoints \
  --steps 25 \
  --alphas 0.0001 0.001 0.01 \
  --directions 2 \
  --horizon 5000 \
  --mode tensor_wise \
  --summary-csv outputs/scale40/dose_response_step25_part2.csv

python3 -c '
import pandas as pd
p1 = pd.read_csv("outputs/scale40/dose_response_step25_part1.csv")
p2 = pd.read_csv("outputs/scale40/dose_response_step25_part2.csv")
pd.concat([p1, p2], ignore_index=True).to_csv("outputs/scale40/dose_response_step25.csv", index=False)
print("Merged dose_response_step25.csv rows:", len(p1) + len(p2))
'

echo "=== Stage B1: Train 12 parents at modulus p=53 ==="
python3 scripts/train_parent.py \
  --config configs/parent_training/mod53.yaml \
  --output-dir outputs/mod53

echo "=== Stage B2: Fork 12 p=53 parents at steps 25, 50, 100 (alpha=0.05, K=5000) ==="
P53=$(ls outputs/mod53/checkpoints | sort | tr '\n' ' ')
python3 scripts/run_fixed_horizon.py \
  --parents $P53 \
  --ckpt-root outputs/mod53/checkpoints \
  --steps 25 50 100 \
  --alphas 0.05 \
  --directions 2 \
  --horizon 5000 \
  --mode tensor_wise \
  --summary-csv outputs/mod53/fork_timing_k5000.csv

echo "=== ALL DONE ==="
