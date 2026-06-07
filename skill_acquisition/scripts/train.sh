#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

python train.py \
    --experiment_name "skill_acquisition" \
    --epochs 1 \
    --batchsize 1 \
    --group_size 4 \
    --similarity_threshold 0.7 \
    --rollout_concurrency 16 \
    --rollout_temperature 0.0 \
    --max_update_operations 1 \
    --max_workers 16
