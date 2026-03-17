#!/bin/bash

# Evaluate DP-OPD models and calculate test set perplexity
#
# Usage:
#   ./run_results.sh                    # Evaluate with default model
#   ./run_results.sh /path/to/model     # Evaluate specific model
#
# For fast eval (skip baselines), run directly:
#   python results_dp_opd.py --test_data_dir /path/to/data --model_dir /path/to/model --skip_baselines
# cd "/Users/fatemeh/Documents/New research/dp_compress/dp_opd"
# python results_dp_opd.py \
    # --test_data_dir "/Users/fkhadem/Documents/New research/data/big_patent" \
    # --model_dir ./outputs/dp-opd-gkd-distilgpt2-big_patent-2.0-beta0.5-lmbda1.0-dp/checkpoint-8497 \
    # --target_epsilon 2.0 \                       
    # --skip_baselines 

MODEL_DIR=${1:-"./outputs/dp-opd-gkd-distilgpt2-yelp-2.0-beta0.5-lmbda1.0-dp"}
DATA_DIR="/home/fkhadem/Documents/data/yelp"

python results_dp_opd.py \
    --test_data_dir "${DATA_DIR}" \
    --model_dir "${MODEL_DIR}" \
    --student_model_name distilgpt2 \
    --teacher_model_name gpt2-large \
    --sequence_len 128 \
    --stride 64 \
    --target_epsilon 2.0 \
    --output_file ./results.json
