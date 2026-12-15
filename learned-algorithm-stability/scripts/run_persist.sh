#!/bin/bash
export PYTHONPATH=$(pwd)/src
python3 scripts/run_fixed_horizon.py --parents $(ls outputs/scale40/checkpoints | tr '\n' ' ') --ckpt-root outputs/scale40/checkpoints \
  --steps 25 50 75 100 --alphas 0.05 --directions 2 --horizon 5000 --mode tensor_wise \
  --pairs $(cat outputs/scale40/persist_pairs.txt) --summary-csv outputs/scale40/persist_k5000.csv
