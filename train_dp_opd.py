import logging
import os

import datasets
import dp_transformers
import torch
import transformers

from dp_opd_args import ModelArguments
from dp_opd_data import PromptDataCollator, load_prompt_dataset
from dp_opd_trainer import PrivateOPDTrainer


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

    dataset, label_column_names = load_prompt_dataset(
        data_dir=args.model.data_dir,
        use_cache=args.model.use_hf_cache,
        cache_dir=args.model.cache_dir,
        max_train_samples=args.model.max_train_samples,
        max_eval_samples=args.model.max_eval_samples,
    )

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model.student_model_name,
        cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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

    prompt_max_length = min(args.model.prompt_max_length, args.model.sequence_len)
    if prompt_max_length + args.model.max_new_tokens > args.model.sequence_len:
        logger.warning(
            "prompt_max_length + max_new_tokens exceeds sequence_len. "
            "Setting prompt_max_length to sequence_len - max_new_tokens."
        )
        prompt_max_length = max(1, args.model.sequence_len - args.model.max_new_tokens)

    train_args.remove_unused_columns = False
    train_args.label_names = []
    train_args.output_dir = os.path.join(
        train_args.output_dir,
        f"dp-opd-{args.model.student_model_name}-{args.model.dataset_name}-{args.privacy.target_epsilon}-dp",
    )
    
    # Put TensorBoard logs inside output directory for automatic run naming
    if train_args.report_to and "tensorboard" in train_args.report_to:
        train_args.logging_dir = os.path.join(train_args.output_dir, "runs")

    data_collator = PromptDataCollator(
        tokenizer=tokenizer,
        label_column_names=label_column_names,
        use_cc=args.model.use_cc,
        max_prompt_length=prompt_max_length,
    )

    trainer = PrivateOPDTrainer(
        model=student_model,
        args=train_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        privacy_args=privacy_args,
        tokenizer=tokenizer,
        teacher_model=teacher_model,
        distill_temperature=args.model.distill_temperature,
        max_new_tokens=args.model.max_new_tokens,
        do_sample=args.model.do_sample,
        top_p=args.model.top_p,
        top_k=args.model.top_k,
        temperature=args.model.temperature,
    )

    try:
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
        # Save model - unwrap GradSampleModule for proper saving
        if hasattr(trainer.model, "_module"):
            trainer.model._module.save_pretrained(train_args.output_dir)
            tokenizer.save_pretrained(train_args.output_dir)
        else:
            trainer.save_model()
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)


if __name__ == "__main__":
    arg_parser = transformers.HfArgumentParser(
        (dp_transformers.TrainingArguments, dp_transformers.PrivacyArguments, ModelArguments)
    )
    train_args, privacy_args, model_args = arg_parser.parse_args_into_dataclasses()
    main(type("Args", (), {"train": train_args, "privacy": privacy_args, "model": model_args}))
