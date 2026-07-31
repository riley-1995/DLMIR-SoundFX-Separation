#!/usr/bin/env bash
set -euo pipefail

# Usage: ./run.sh [stage] [tag]
#   stage 0  validate the dataset
#   stage 1  train
#   stage 2  evaluate
# The tag is appended to the run id, e.g. convtasnet_20260729_181500_baseline.
stage=${1:-0}
tag=${2:-}
config=conf/convtasnet.yml

train_args=(--config "$config")
if [ -n "$tag" ]; then
    train_args+=(--tag "$tag")
fi

if [ "$stage" -le 0 ]; then
    python preprocess.py --config "$config" --validate-only
fi

if [ "$stage" -le 1 ]; then
    python train.py "${train_args[@]}"
fi

if [ "$stage" -le 2 ]; then
    # Without --run-id, eval.py uses the run recorded in exp/latest_run.txt.
    python eval.py --config "$config"
fi
