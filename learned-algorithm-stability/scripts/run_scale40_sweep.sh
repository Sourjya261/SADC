#!/bin/bash
# Fork every scale40 parent at steps 25,50,75,100 (equal-per-tensor, alpha=0.05, 2 directions), K=2000 updates.
export PYTHONPATH=$(pwd)/src
P=$(ls outputs/scale40/checkpoints | tr '\n' ' ')
python3 scripts/run_fixed_horizon.py --parents $P --ckpt-root outputs/scale40/checkpoints \
  --steps 25 50 75 100 --alphas 0.05 --directions 2 --horizon 2000 --mode tensor_wise \
  --summary-csv outputs/scale40/fork_timing.csv
