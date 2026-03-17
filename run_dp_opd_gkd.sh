#!/bin/bash

# Run DP-OPD with PrivateGKDTrainer (TRL's GKD utilities)
# Configurable β (loss type) and λ (on-policy probability)
#
# Recommended configs from GKD paper:
#   β=0.5 (JSD)  - balanced between forward and reverse KL, often best
#   β=1.0        - reverse-KL, mode-seeking, matches PrivateOPDTrainer
#   λ=1.0        - always on-policy, reduces exposure bias (recommended)
#   λ=0.5        - 50% on-policy, 50% off-policy
#
# Best model selection:
#   To save best model based on validation loss (instead of final model):
#   1. Set LOAD_BEST=True
#   2. Ensure save_strategy matches eval_strategy (both "epoch" or both "steps")
#   Note: Requires more disk space for checkpoints

export TRL_EXPERIMENTAL_SILENCE=1

# Sample limits for quick experiments (comment out for full 1.9M training)
# Note: CSVs already have paper-correct sizes (1.9M train, 5K val, 5K test)
MAX_TRAIN_SAMPLES=1900000  # Full dataset 
MAX_EVAL_SAMPLES=5000      # Full eval (paper: 5K)

# Best model selection (set to True to keep best checkpoint based on val loss)
LOAD_BEST=True
# LOAD_BEST=False   # Uncomment to disable best model selection

# TensorBoard logging (set to True to enable)
# Logs are saved to: output_dir/<model_name>/runs/
# Run: tensorboard --logdir ./outputs
USE_TENSORBOARD=True
# USE_TENSORBOARD=False   # Uncomment to disable TensorBoard logging

# Device: Set to False to use CUDA/GPU if available
# USE_CPU=True   # True for Mac/CPU, False for CUDA GPU
USE_CPU=False  # GPU training enabled

# Set save_strategy based on LOAD_BEST
if [ "$LOAD_BEST" = "True" ]; then
    SAVE_STRATEGY="epoch"
else
    SAVE_STRATEGY="no"
fi

# Set TensorBoard args (logs go to output_dir/runs/ automatically)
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

python train_dp_opd_gkd.py \
    --data_dir /workspace/data/yelp \
    --dataset_name yelp \
    --student_model_name distilgpt2 \
    --teacher_model_name gpt2-large \
    --use_cc \
    --beta 0.5 \
    --lmbda 1.0 \
    --sequence_len 128 \
    --prompt_max_length 64 \
    --max_new_tokens 64 \
    --max_train_samples $MAX_TRAIN_SAMPLES \
    --max_eval_samples $MAX_EVAL_SAMPLES \
    --per_device_train_batch_size 128 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --lr_scheduler_type constant \
    --num_train_epochs 12 \
    --logging_steps 50 \
    --eval_strategy epoch \
    --save_strategy $SAVE_STRATEGY \
    --save_total_limit 5 \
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
