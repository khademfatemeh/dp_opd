"""
Training script for DP-OPD using TRL's GKDTrainer utilities.

This uses PrivateGKDTrainer which combines:
- OpacusDPTrainer for DP-SGD
- GKDTrainer's generalized_jsd_loss and generate_on_policy_outputs
"""

import logging
import os

import datasets
import dp_transformers
import torch
import transformers

from dp_opd_args import ModelArguments
from dp_opd_data import PromptDataCollator, load_prompt_dataset
from dp_opd_gkd_trainer import PrivateGKDTrainer
from dataclasses import dataclass, field


logger = logging.getLogger(__name__)


@dataclass
class GKDModelArguments(ModelArguments):
    """Extended arguments for GKD-style training."""
    
    beta: float = field(
        default=0.5,
        metadata={"help": "GKD interpolation: 0=forward-KL, 1=reverse-KL, 0.5=JSD."},
    )
    lmbda: float = field(
        default=1.0,
        metadata={"help": "On-policy probability: 1.0=always on-policy, 0.0=off-policy."},
    )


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

    dataset, label_column_names = load_prompt_dataset(
        data_dir=args.model.data_dir,
        use_cache=args.model.use_hf_cache,
        cache_dir=args.model.cache_dir,
        max_train_samples=args.model.max_train_samples,
        max_eval_samples=args.model.max_eval_samples,
    )

    # Student tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model.student_model_name,
        cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load models
    # Check if we should resume from a checkpoint
    resume_from_checkpoint = getattr(train_args, 'resume_from_checkpoint', None)
    
    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        logger.info(f"Resuming training from checkpoint: {resume_from_checkpoint}")
        # Load student model from checkpoint
        student_model = transformers.AutoModelForCausalLM.from_pretrained(
            resume_from_checkpoint,
            cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
        )
    else:
        # Load student model from base model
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

    # Prompt length handling
    prompt_max_length = min(args.model.prompt_max_length, args.model.sequence_len)
    if prompt_max_length + args.model.max_new_tokens > args.model.sequence_len:
        logger.warning(
            "prompt_max_length + max_new_tokens exceeds sequence_len. "
            "Setting prompt_max_length to sequence_len - max_new_tokens."
        )
        prompt_max_length = max(1, args.model.sequence_len - args.model.max_new_tokens)

    train_args.remove_unused_columns = False
    train_args.label_names = []
    
    # Disable safetensors to avoid shared memory issues with Opacus
    if hasattr(train_args, 'save_safetensors'):
        train_args.save_safetensors = False
    
    # Output directory with beta, lmbda, and temperature info
    train_args.output_dir = os.path.join(
        train_args.output_dir,
        f"dp-opd-gkd-{args.model.student_model_name}-{args.model.dataset_name}-{args.privacy.target_epsilon}-beta{args.model.beta}-lmbda{args.model.lmbda}-temp{args.model.distill_temperature}-dp",
    )
    
    # Put TensorBoard logs inside output directory with meaningful run name + timestamp
    if train_args.report_to and "tensorboard" in train_args.report_to:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{args.model.dataset_name}-e{args.privacy.target_epsilon}-b{args.model.beta}-l{args.model.lmbda}-{timestamp}"
        train_args.logging_dir = os.path.join(train_args.output_dir, "runs", run_name)

    data_collator = PromptDataCollator(
        tokenizer=tokenizer,
        label_column_names=label_column_names,
        use_cc=args.model.use_cc,
        max_prompt_length=prompt_max_length,
    )

    trainer = PrivateGKDTrainer(
        model=student_model,
        args=train_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        privacy_args=privacy_args,
        tokenizer=tokenizer,
        teacher_model=teacher_model,
        lmbda=args.model.lmbda,
        beta=args.model.beta,
        temperature=args.model.temperature,  # For on-policy generation
        distill_temperature=args.model.distill_temperature,  # For distillation loss
        max_new_tokens=args.model.max_new_tokens,
    )

    try:
        # Resume from checkpoint if specified
        resume_from_checkpoint = getattr(train_args, 'resume_from_checkpoint', None)
        if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
            logger.info(f"Resuming training from checkpoint: {resume_from_checkpoint}")
            train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            train_result = trainer.train()
    finally:
        trainer.log(
            {
                "final_epsilon_prv": trainer.get_prv_epsilon(),
                "final_epsilon_rdp": trainer.get_rdp_epsilon(),
            }
        )

    if train_args.local_rank == 0 or train_args.local_rank == -1:
        metrics = train_result.metrics
        # Save model - unwrap GradSampleModule first for proper saving
        if hasattr(trainer.model, "_module"):
            # GradSampleModule wrapper - save the inner model
            trainer.model._module.save_pretrained(train_args.output_dir)
            tokenizer.save_pretrained(train_args.output_dir)
        else:
            trainer.save_model()
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)


if __name__ == "__main__":
    # # this is just for debugging purposes
    # import sys 
    # sys.argv = [
    #     "train_dp_opd_gkd.py",
    #     "--data_dir", "/Users/fkhadem/Documents/New research/data/yelp",
    #     "--dataset_name", "yelp",
    #     "--student_model_name", "distilgpt2",
    #     "--teacher_model_name", "gpt2-large",
    #     "--max_train_samples", "1000",
    #     "--max_eval_samples", "1000",
    #     "--per_device_train_batch_size", "16",
    #     "--gradient_accumulation_steps", "32",
    #     "--learning_rate", "1e-4",
    #     "--lr_scheduler_type", "constant",
    #     "--num_train_epochs", "1",
    #     "--logging_steps", "1",
    #     "--output_dir", "./outputs",
    #     "--target_epsilon", "2.0",
    #     "--per_sample_max_grad_norm", "1.0",
    #     "--use_cc",
    # ] 
    # # end of debugging purposes
    arg_parser = transformers.HfArgumentParser(
        (dp_transformers.TrainingArguments, dp_transformers.PrivacyArguments, GKDModelArguments)
    )
    train_args, privacy_args, model_args = arg_parser.parse_args_into_dataclasses()
    main(type("Args", (), {"train": train_args, "privacy": privacy_args, "model": model_args}))
