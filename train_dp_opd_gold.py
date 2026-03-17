"""
Train DP-OPD with cross-tokenizer support using PrivateGOLDTrainer.

Use this when student and teacher have DIFFERENT tokenizers.
For same-tokenizer pairs (e.g., gpt2-large → distilgpt2), use train_dp_opd.py instead.

Example (cross-tokenizer):
    python train_dp_opd_gold.py \
        --data_dir /path/to/yelp \
        --student_model_name distilgpt2 \
        --teacher_model_name meta-llama/Llama-3.2-1B \
        --use_cc \
        --per_device_train_batch_size 8 \
        --gradient_accumulation_steps 64 \
        --learning_rate 1e-4 \
        --num_train_epochs 3 \
        --output_dir ./outputs \
        --target_epsilon 2.0 \
        --per_sample_max_grad_norm 1.0
"""

import logging
import os

import datasets
import dp_transformers
import torch
import transformers

from dp_opd_args import ModelArguments
from dp_opd_data import PromptDataCollator, load_prompt_dataset
from dp_opd_gold_trainer import PrivateGOLDTrainer


logger = logging.getLogger(__name__)


def main(args):
    transformers.set_seed(args.train.seed)
    train_args = args.train
    privacy_args = args.privacy

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler()],
    )

    log_level = train_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # Load dataset
    dataset, label_column_names = load_prompt_dataset(
        data_dir=args.model.data_dir,
        use_cache=args.model.use_hf_cache,
        cache_dir=args.model.cache_dir,
        max_train_samples=args.model.max_train_samples,
        max_eval_samples=args.model.max_eval_samples,
    )

    # Load student tokenizer
    student_tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model.student_model_name,
        cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
    )
    if student_tokenizer.pad_token is None:
        student_tokenizer.pad_token = student_tokenizer.eos_token

    # Load teacher tokenizer (may be different!)
    teacher_tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model.teacher_model_name,
        cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
    )
    if teacher_tokenizer.pad_token is None:
        teacher_tokenizer.pad_token = teacher_tokenizer.eos_token

    # Check if tokenizers are different
    same_tokenizer = student_tokenizer.name_or_path == teacher_tokenizer.name_or_path
    if same_tokenizer:
        logger.warning(
            "Student and teacher use the same tokenizer. "
            "Consider using train_dp_opd.py or train_dp_opd_gkd.py for better efficiency."
        )

    # Load models
    student_model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model.student_model_name,
        cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
    )
    teacher_model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model.teacher_model_name,
        cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
    )

    # Device handling - respect --use_cpu flag, otherwise use CUDA if available
    use_cpu = getattr(train_args, 'use_cpu', False) or getattr(train_args, 'no_cuda', False)
    
    if torch.cuda.is_available() and not use_cpu:
        device = torch.device("cuda")
        logger.info("Using CUDA GPU")
    else:
        # Force CPU (MPS doesn't support some DP operations)
        device = torch.device("cpu")
        train_args.use_cpu = True
        train_args.no_cuda = True
        if hasattr(train_args, 'use_mps_device'):
            train_args.use_mps_device = False
        logger.info("Using CPU")
    
    student_model = student_model.to(device)
    teacher_model = teacher_model.to(device)

    # Freeze position embeddings for Opacus compatibility
    # (position embeddings don't have per-sample gradients)
    for name, param in student_model.named_parameters():
        if "wpe" in name or "position" in name.lower():
            param.requires_grad = False
            logger.info(f"Frozen for Opacus: {name}")

    student_model.train()
    teacher_model.eval()

    # Setup prompt length
    prompt_max_length = min(args.model.prompt_max_length, args.model.sequence_len)
    if prompt_max_length + args.model.max_new_tokens > args.model.sequence_len:
        logger.warning(
            "prompt_max_length + max_new_tokens exceeds sequence_len. Adjusting."
        )
        prompt_max_length = max(1, args.model.sequence_len - args.model.max_new_tokens)

    # Training args
    train_args.remove_unused_columns = False
    train_args.label_names = []
    train_args.output_dir = os.path.join(
        train_args.output_dir,
        f"dp-opd-gold-{args.model.student_model_name.replace('/', '-')}-"
        f"{args.model.teacher_model_name.replace('/', '-')}-"
        f"{args.model.dataset_name}-{args.privacy.target_epsilon}-dp",
    )
    
    # Put TensorBoard logs inside output directory for automatic run naming
    if train_args.report_to and "tensorboard" in train_args.report_to:
        train_args.logging_dir = os.path.join(train_args.output_dir, "runs")

    # Data collator (uses student tokenizer)
    data_collator = PromptDataCollator(
        tokenizer=student_tokenizer,
        label_column_names=label_column_names,
        use_cc=args.model.use_cc,
        max_prompt_length=prompt_max_length,
    )

    # Create trainer
    trainer = PrivateGOLDTrainer(
        model=student_model,
        args=train_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        privacy_args=privacy_args,
        tokenizer=student_tokenizer,
        teacher_model=teacher_model,
        teacher_tokenizer=teacher_tokenizer,
        temperature=args.model.distill_temperature,
        max_new_tokens=args.model.max_new_tokens,
        lmbda=args.model.lmbda,
        use_hybrid_loss=True,  # Better for partial vocab overlap
    )

    # Train
    try:
        train_result = trainer.train()
    finally:
        trainer.log(
            {
                "final_epsilon_prv": trainer.get_prv_epsilon(),
                "final_epsilon_rdp": trainer.get_rdp_epsilon(),
            }
        )

    # Save
    if train_args.local_rank == 0 or train_args.local_rank == -1:
        metrics = train_result.metrics
        trainer.save_model()
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)


if __name__ == "__main__":
    arg_parser = transformers.HfArgumentParser(
        (dp_transformers.TrainingArguments, dp_transformers.PrivacyArguments, ModelArguments)
    )
    train_args, privacy_args, model_args = arg_parser.parse_args_into_dataclasses()
    main(type("Args", (), {"train": train_args, "privacy": privacy_args, "model": model_args}))
