#!/bin/bash
set -e
cd /Users/sourjya/Projects/stability_research/learned-algorithm-stability
export PYTHONPATH=src
PARENTS=(
  parent_001_seed301 parent_002_seed302 parent_003_seed303 parent_004_seed304 parent_005_seed305
  parent_006_seed306 parent_007_seed307 parent_008_seed308 parent_009_seed309 parent_010_seed310
)
N=${#PARENTS[@]}
PIDS=()
for i in $(seq 0 $((N - 1))); do
  P="${PARENTS[$i]}"
  D="${PARENTS[$(((i + 1) % N))]}"
  python3 scripts/review/adam_vt_early_window.py \
    --parent "$P" --donor "$D" --root outputs/scale40/checkpoints \
    --step 25 --K 5000 --gamma 3.0 --seed-scramble $((9100 + i * 31)) \
    --device cpu --threads 1 \
    --out "outputs/stage2_factorial/early_s25_parts/${P}.csv" \
    > "outputs/stage2_factorial/early_s25_parts/${P}.log" 2>&1 &
  PIDS+=($!)
done
echo "Launched ${#PIDS[@]} parallel step-25 workers: ${PIDS[*]}"
for pid in "${PIDS[@]}"; do
  wait "$pid"
done
python3 -c "
import glob, pandas as pd
files = sorted(glob.glob('outputs/stage2_factorial/early_s25_parts/*.csv'))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.to_csv('outputs/stage2_factorial/review_vt_early_s25_n10.csv', index=False)
print('Merged', len(files), 'files ->', len(df), 'rows')
"
