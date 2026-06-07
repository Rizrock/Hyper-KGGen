#!/bin/bash

set -e

cd "$(dirname "$0")/.."

python main.py \
    --experiment_name "test" \
    --output_dir "./results" \
    --similarity_threshold 0.75 \
    --rollout_concurrency 8 \
    --rollout_temperature 0.0 \
    --experience_file your_experience_file_absolute_path