"""
Training script for DP-OPD using standard Knowledge Distillation (off-policy).

This is the off-policy baseline that trains on dataset text directly,
without on-policy generation. Uses standard KL divergence loss.

For comparison with DP-OPD GKD (on-policy) approach.
"""

import logging
import os

import datasets
import dp_transformers
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

from dp_opd_args import ModelArguments
from dp_opd_data import load_prompt_dataset
from dataclasses import dataclass, field


logger = logging.getLogger(__name__)


@dataclass
class KDModelArguments(ModelArguments):
    """Arguments for standard Knowledge Distillation (off-policy)."""
    
    lambda_param: float = field(
        default=0.5,
        metadata={"help": "Weight for distillation loss vs student loss (0=only student loss, 1=only distillation)."},
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature for softmax in distillation loss."},
    )


class FullTextDataCollator:
    """Data collator for off-policy KD - tokenizes full text (not just prompts)."""
    
    def __init__(
        self,
        tokenizer: transformers.PreTrainedTokenizer,
        label_column_names: list,
        use_cc: bool,
        max_length: int,
    ) -> None:
        self.tokenizer = tokenizer
        self.label_column_names = label_column_names
        self.use_cc = use_cc
        self.max_length = max_length

    def _build_text(self, example: dict) -> str:
        """Build full text with optional control codes."""
        text = str(example.get("text", ""))
        if not self.use_cc:
            return text
        control = "\t".join([str(example.get(name, "")) for name in self.label_column_names])
        return f"{control}\n\n{text}"

    def __call__(self, examples: list) -> dict:
        """Tokenize full text sequences."""
        texts = [self._build_text(ex) for ex in examples]
        tokenized = self.tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )
        # Create labels (copy of input_ids for causal LM)
        tokenized["labels"] = tokenized["input_ids"].clone()
        return tokenized


class DPDistilTrainer(dp_transformers.dp_utils.OpacusDPTrainer):
    """
    DP Knowledge Distillation Trainer (off-policy).
    
    Based on: https://arxiv.org/pdf/1503.02531.pdf
    Uses standard KL divergence loss between teacher and student.
    """
    
    def __init__(
        self,
        teacher_model=None,
        student_model=None,
        temperature=1.0,
        lambda_param=0.5,
        *args,
        **kwargs
    ):
        super().__init__(model=student_model, *args, **kwargs)
        self.teacher = teacher_model
        self.student = student_model
        self.loss_function = nn.KLDivLoss(reduction='batchmean')
        self.temperature = temperature
        self.lambda_param = lambda_param

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        Compute Knowledge Distillation loss.
        
        Loss = (1 - lambda) * student_loss + lambda * distillation_loss
        where distillation_loss is KL(student || teacher) with temperature.
        """
        student_output = self.student(**inputs, output_hidden_states=True)

        with torch.no_grad():
            teacher_output = self.teacher(**inputs, output_hidden_states=True)

        # Compute soft targets for teacher and student
        soft_teacher = F.softmax(teacher_output.logits / self.temperature, dim=-1)
        soft_student = F.log_softmax(student_output.logits / self.temperature, dim=-1)

        # Compute distillation loss (KL divergence)
        distillation_loss = self.loss_function(soft_student, soft_teacher) * (self.temperature ** 2)

        # Compute student's own loss (cross-entropy on labels)
        student_target_loss = student_output.loss

        # Weighted combination
        loss = (1 - self.lambda_param) * student_target_loss + self.lambda_param * distillation_loss
        
        return (loss, student_output) if return_outputs else loss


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

    # Load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model.student_model_name,
        cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load models
    student_model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model.student_model_name,
        cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
    )
    teacher_model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model.teacher_model_name,
        cache_dir=args.model.cache_dir if args.model.use_hf_cache else None,
    )

    # Device handling
    use_cpu = getattr(train_args, 'use_cpu', False) or getattr(train_args, 'no_cuda', False)
    
    if torch.cuda.is_available() and not use_cpu:
        device = torch.device("cuda")
        logger.info("Using CUDA GPU")
    else:
        device = torch.device("cpu")
        train_args.use_cpu = True
        train_args.no_cuda = True
        if hasattr(train_args, 'use_mps_device'):
            train_args.use_mps_device = False
        logger.info("Using CPU")

    student_model = student_model.to(device)
    teacher_model = teacher_model.to(device)

    # Freeze position embeddings for Opacus compatibility
    for name, param in student_model.named_parameters():
        if "wpe" in name or "position" in name.lower():
            param.requires_grad = False
            logger.info(f"Frozen for Opacus: {name}")

    student_model.train()
    teacher_model.eval()

    # Setup training arguments
    train_args.remove_unused_columns = False
    train_args.label_names = ['labels']
    
    # Disable safetensors to avoid shared memory issues with Opacus
    if hasattr(train_args, 'save_safetensors'):
        train_args.save_safetensors = False
    
    # Output directory
    train_args.output_dir = os.path.join(
        train_args.output_dir,
        f"dp-kd-{args.model.student_model_name}-{args.model.dataset_name}-{args.privacy.target_epsilon}-lambda{args.model.lambda_param}-dp",
    )
    
    # TensorBoard logging
    if train_args.report_to and "tensorboard" in train_args.report_to:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{args.model.dataset_name}-e{args.privacy.target_epsilon}-lambda{args.model.lambda_param}-{timestamp}"
        train_args.logging_dir = os.path.join(train_args.output_dir, "runs", run_name)

    # Data collator for full text (off-policy)
    data_collator = FullTextDataCollator(
        tokenizer=tokenizer,
        label_column_names=label_column_names,
        use_cc=args.model.use_cc,
        max_length=args.model.sequence_len,
    )

    # Create trainer
    trainer = DPDistilTrainer(
        student_model=student_model,
        teacher_model=teacher_model,
        args=train_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        privacy_args=privacy_args,
        tokenizer=tokenizer,
        temperature=args.model.temperature,
        lambda_param=args.model.lambda_param,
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
        # Save model - unwrap GradSampleModule first for proper saving
        if hasattr(trainer.model, "_module"):
            trainer.model._module.save_pretrained(train_args.output_dir)
            tokenizer.save_pretrained(train_args.output_dir)
        else:
            trainer.save_model()
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)


if __name__ == "__main__":
    arg_parser = transformers.HfArgumentParser(
        (dp_transformers.TrainingArguments, dp_transformers.PrivacyArguments, KDModelArguments)
    )
    train_args, privacy_args, model_args = arg_parser.parse_args_into_dataclasses()
    main(type("Args", (), {"train": train_args, "privacy": privacy_args, "model": model_args}))
