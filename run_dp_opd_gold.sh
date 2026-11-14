#!/bin/bash

# Run DP-OPD with PrivateGOLDTrainer (cross-tokenizer support)
# Use this when student and teacher have DIFFERENT tokenizers
#
# For same-tokenizer pairs (gpt2-large → distilgpt2), use run_dp_opd.sh instead
#
# Best model selection:
#   To save best model based on validation loss (instead of final model):
#   1. Set LOAD_BEST=True
#   2. Ensure save_strategy matches eval_strategy (both "epoch" or both "steps")
#   Note: Requires more disk space for checkpoints

# Sample limits for quick experiments
MAX_TRAIN_SAMPLES=50000
MAX_EVAL_SAMPLES=5000

# Best model selection (set to True to keep best checkpoint based on val loss)
LOAD_BEST=False
# LOAD_BEST=True   # Uncomment to enable best model selection

# TensorBoard logging (set to True to enable)
# Logs are saved to: output_dir/<model_name>/runs/
# Run: tensorboard --logdir ./outputs
USE_TENSORBOARD=False
# USE_TENSORBOARD=True   # Uncomment to enable TensorBoard logging

# Device: Set to False to use CUDA/GPU if available
USE_CPU=True   # True for Mac/CPU, False for CUDA GPU
# USE_CPU=False  # Uncomment for GPU training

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

# Example: Cross-tokenizer distillation
# Change teacher_model_name to a model with different tokenizer
# e.g., meta-llama/Llama-3.2-1B, Qwen/Qwen2.5-0.5B, etc.

# Override DATA_DIR with your preprocessed Yelp directory.
DATA_DIR="${DATA_DIR:-./data/yelp}"

python train_dp_opd_gold.py \
    --data_dir "$DATA_DIR" \
    --dataset_name yelp \
    --student_model_name distilgpt2 \
    --teacher_model_name gpt2-large \
    --use_cc \
    --lmbda 1.0 \
    --sequence_len 128 \
    --prompt_max_length 64 \
    --max_new_tokens 64 \
    --max_train_samples $MAX_TRAIN_SAMPLES \
    --max_eval_samples $MAX_EVAL_SAMPLES \
    --per_device_train_batch_size 16 \
    --gradient_accumulation_steps 32 \
    --learning_rate 1e-4 \
    --lr_scheduler_type constant \
    --num_train_epochs 3 \
    --logging_steps 50 \
    --eval_strategy epoch \
    --save_strategy $SAVE_STRATEGY \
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

# To run with a truly different tokenizer (cross-model family), change:
#   --teacher_model_name meta-llama/Llama-3.2-1B
# or
#   --teacher_model_name Qwen/Qwen2.5-0.5B-Instruct
