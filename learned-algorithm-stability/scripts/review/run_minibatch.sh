#!/bin/bash
# Resumable: just rerun this script after any interruption.
cd "$(dirname "$0")/../.."; export PYTHONPATH="$(pwd)/src"
python3 scripts/review/minibatch_replication.py --out outputs/minibatch "$@" 2>&1 | tee -a outputs_minibatch.log
