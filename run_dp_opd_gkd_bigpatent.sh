#!/bin/bash

# Run DP-OPD with PrivateGKDTrainer on Big Patent dataset
#
# Based on DP-Distill paper specifications:
#   - 200K training samples (increased from 150K)
#   - 5K validation/test samples
#   - Uses patent abstracts as text
#   - Uses CPC (Cooperative Patent Classification) codes as control codes
#
# First run preprocessing to create the dataset:
#   python preprocess_big_patent.py --output_dir /path/to/data/big_patent
#
# GKD parameter recommendations (same as Yelp):
#   β=0.5 (JSD)  - balanced between forward and reverse KL
#   λ=1.0        - always on-policy, reduces exposure bias

export TRL_EXPERIMENTAL_SILENCE=1

# Dataset sizes - Updated for 200K training samples
MAX_TRAIN_SAMPLES=200000  # 200K samples (increased from 150K)
MAX_EVAL_SAMPLES=5000     # Paper: 5K

# Quick test run (uncomment for testing)
# MAX_TRAIN_SAMPLES=2000    # Quick test
# MAX_EVAL_SAMPLES=500      # Quick test

# Best model selection
LOAD_BEST=True

# TensorBoard logging
USE_TENSORBOARD=True

# Device: Set to False to use CUDA/GPU if available
USE_CPU=False  # GPU training enabled

# Data directory - UPDATE THIS to your Big Patent data location
# New server (35.193.77.102): /workspace/data/big_patent
# Old server: /home/fkhadem/Documents/data/big_patent
# Local Mac: /Users/fkhadem/Documents/New\ research/data/big_patent
# DATA_DIR=/workspace/data/big_patent
DATA_DIR=/Users/fkhadem/Documents/New\ research/data/big_patent

# Set save_strategy based on LOAD_BEST
if [ "$LOAD_BEST" = "True" ]; then
    SAVE_STRATEGY="epoch"
else
    SAVE_STRATEGY="no"
fi

# Set TensorBoard args
if [ "$USE_TENSORBOARD" = "True" ]; then
    TB_ARGS="--report_to tensorboard"
else
    TB_ARGS="--report_to none"
fi

# Set CPU/GPU args
if [ "$USE_CPU" = "True" ]; then
    DEVICE_ARGS="--use_cpu"
else
    DEVICE_ARGS=""
fi

python3 train_dp_opd_gkd.py \
    --data_dir "$DATA_DIR" \
    --dataset_name big_patent \
    --student_model_name distilgpt2 \
    --teacher_model_name gpt2-large \
    --use_cc \
    --beta 0.5 \
    --lmbda 1.0 \
    --distill_temperature 1.0 \
    --sequence_len 128 \
    --prompt_max_length 64 \
    --max_new_tokens 64 \
    --max_train_samples $MAX_TRAIN_SAMPLES \
    --max_eval_samples $MAX_EVAL_SAMPLES \
    --per_device_train_batch_size 64 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --lr_scheduler_type constant \
    --num_train_epochs 30 \
    --logging_steps 50 \
    --eval_strategy epoch \
    --save_strategy $SAVE_STRATEGY \
    --save_total_limit 3 \
    --output_dir ./outputs \
    --target_epsilon 2.0 \
    --per_sample_max_grad_norm 1.0 \
    --seed 42 \
    --weight_decay 0.01 \
    --max_grad_norm 0.0 \
    --load_best_model_at_end $LOAD_BEST \
    --save_safetensors False \
    $DEVICE_ARGS \
    $TB_ARGS

# to see loss plots in tensorboard, run the following commands:
# On server, start TensorBoard
# tensorboard --logdir ./outputs/dp-opd-gkd-distilgpt2-big_patent-2.0-beta0.5-lmbda1.0-dp/runs --port 6006

# Then access from your browser via SSH tunnel:
# On your Mac:
# ssh -L 6006:localhost:6006 fkhadem@server_ip

# Open in browser: http://localhost:6006