"""
PrivateGKDTrainer: DP-OPD using TRL's GKDTrainer utilities.

This trainer extends OpacusDPTrainer (for DP-SGD) and uses GKDTrainer's
static methods for loss computation and on-policy generation.

This is cleaner than multiple inheritance because:
- OpacusDPTrainer handles all DP-SGD machinery (GradSampleModule, DPOptimizer, accountants)
- GKDTrainer provides well-tested JSD loss and generation utilities
"""

import random
from typing import Any, Dict, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationConfig, PreTrainedModel, PreTrainedTokenizer

import dp_transformers

# Import TRL's GKDTrainer utilities
try:
    from trl.trainer import GKDTrainer
    from trl.models.utils import unwrap_model_for_generation
    TRL_AVAILABLE = True
except ImportError:
    TRL_AVAILABLE = False
    GKDTrainer = None


class PrivateGKDTrainer(dp_transformers.dp_utils.OpacusDPTrainer):
    """
    DP-OPD trainer using TRL's GKD (Generalized Knowledge Distillation) utilities.
    
    Combines:
    - OpacusDPTrainer for DP-SGD (per-example clipping + Gaussian noise + accounting)
    - GKDTrainer's generalized_jsd_loss for flexible loss computation
    - GKDTrainer's generate_on_policy_outputs for on-policy rollouts
    
    Args:
        teacher_model: Frozen teacher model for distillation.
        tokenizer: Student tokenizer.
        lmbda: On-policy probability (1.0 = always on-policy, 0.0 = off-policy).
        beta: JSD interpolation (0=forward-KL, 0.5=JSD, 1=reverse-KL).
        temperature: Sampling temperature for on-policy generation.
        distill_temperature: Softmax temperature for distillation loss (defaults to temperature if not set).
        max_new_tokens: Number of tokens to generate for on-policy rollouts.
        **kwargs: Passed to OpacusDPTrainer.
    """

    def __init__(
        self,
        teacher_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        lmbda: float = 1.0,
        beta: float = 0.5,
        temperature: float = 1.0,
        distill_temperature: float = None,
        max_new_tokens: int = 64,
        **kwargs: Dict[str, Any],
    ) -> None:
        if not TRL_AVAILABLE:
            raise ImportError(
                "TRL is required for PrivateGKDTrainer. Install with: pip install trl"
            )
        
        # Store GKD-specific params before super().__init__
        self._teacher_model = teacher_model
        self._teacher_model.eval()
        for param in self._teacher_model.parameters():
            param.requires_grad = False
        
        self.lmbda = lmbda
        self.beta = beta
        # Use separate temperatures: one for generation, one for distillation loss
        self.sampling_temperature = temperature  # For on-policy generation
        self.distill_temperature = distill_temperature if distill_temperature is not None else temperature  # For loss calculation
        self.max_new_tokens = max_new_tokens
        self._tokenizer = tokenizer
        
        # Call parent init (this wraps model with GradSampleModule)
        # Handle both transformers 4.x (tokenizer=) and 5.x (processing_class=)
        import transformers
        if int(transformers.__version__.split('.')[0]) >= 5:
            super().__init__(processing_class=tokenizer, **kwargs)
        else:
            super().__init__(tokenizer=tokenizer, **kwargs)
        
        # Store tokenizer and set up generation config
        self.tokenizer = tokenizer
        self.teacher_model = self._teacher_model
        
        # Generation config for on-policy rollouts (use sampling_temperature)
        self.generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=self.sampling_temperature,
            do_sample=True,
            top_k=0,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    def _get_base_model(self, model: nn.Module) -> nn.Module:
        """Unwrap GradSampleModule/DDP to get the base model for generation."""
        base_model = model
        if hasattr(model, "module"):
            base_model = model.module
        elif hasattr(model, "_module"):
            base_model = model._module
        return base_model

    def _generate_on_policy(
        self, model: nn.Module, inputs: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Generate on-policy outputs using TRL's utility.
        
        Uses GKDTrainer.generate_on_policy_outputs for consistency with TRL.
        """
        prompt_input_ids = inputs["input_ids"]
        prompt_attention_mask = inputs["attention_mask"]
        prompt_lengths = inputs.get("prompt_lengths", None)
        
        base_model = self._get_base_model(model)
        
        # Prepare inputs in TRL format
        trl_inputs = {
            "prompts": prompt_input_ids,
            "prompt_attention_mask": prompt_attention_mask,
        }
        
        with torch.no_grad():
            generated_tokens, new_attention_mask, new_labels = GKDTrainer.generate_on_policy_outputs(
                base_model,
                trl_inputs,
                self.generation_config,
                self.tokenizer.pad_token_id,
            )
        
        # Calculate actual prompt lengths if not provided
        if prompt_lengths is None:
            prompt_lengths = prompt_attention_mask.sum(dim=1)
        
        return {
            "input_ids": generated_tokens,
            "attention_mask": new_attention_mask,
            "labels": new_labels,
            "prompts": prompt_input_ids,
            "prompt_lengths": prompt_lengths,
        }

    def compute_loss(
        self,
        model: Union[PreTrainedModel, nn.Module],
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
    ) -> Union[torch.Tensor, Any]:
        """
        Compute GKD loss using TRL's generalized_jsd_loss.
        
        This method:
        1. Gets student logits from the forward pass
        2. Gets teacher logits (no gradients)
        3. Computes generalized JSD loss on continuation tokens only
        """
        inputs = self._prepare_inputs(inputs)
        
        # Ensure teacher model is on the same device as inputs
        device = inputs["input_ids"].device
        if next(self.teacher_model.parameters()).device != device:
            self.teacher_model = self.teacher_model.to(device)
        
        # Student forward pass
        student_outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        
        # Teacher forward pass (no gradients)
        self.teacher_model.eval()
        with torch.no_grad():
            teacher_outputs = self.teacher_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
        
        # Get prompt lengths for masking
        # logits.shape = (batch_size, sequence_length, vocab_size)
        prompt_lengths = inputs.get("prompt_lengths", None)
        if prompt_lengths is None:
            # If no prompt_lengths, use labels to determine mask
            labels = inputs.get("labels", None)
            if labels is not None:
                # Use labels directly for masking
                shifted_student_logits = student_outputs.logits[:, :-1, :]
                shifted_teacher_logits = teacher_outputs.logits[:, :-1, :]
                shifted_labels = labels[:, 1:]
            else:
                # No masking - use all tokens
                shifted_student_logits = student_outputs.logits[:, :-1, :]
                shifted_teacher_logits = teacher_outputs.logits[:, :-1, :]
                shifted_labels = None
        else:
            # Slice logits for continuation tokens only
            # prompt_lengths is shape (batch_size,) - we need consistent slicing
            # For now, use the minimum prompt length for batch consistency
            # Only use CONTINUATION tokens (after prompt)
            min_prompt_len = prompt_lengths.min().item()
            # Start from position (min_prompt_len - 1) to skip prompt
            shifted_student_logits = student_outputs.logits[:, min_prompt_len - 1 : -1, :]
            shifted_teacher_logits = teacher_outputs.logits[:, min_prompt_len - 1 : -1, :]
            
            # Create labels mask for continuation tokens
            if "labels" in inputs:
                shifted_labels = inputs["labels"][:, min_prompt_len:]
            else:
                shifted_labels = None
        
        # Compute loss using TRL's utility (use distill_temperature)
        loss = GKDTrainer.generalized_jsd_loss(
            student_logits=shifted_student_logits,
            teacher_logits=shifted_teacher_logits,
            labels=shifted_labels,
            beta=self.beta,
            temperature=self.distill_temperature,
        )
        
        if return_outputs:
            return loss, student_outputs
        return loss

    def training_step(
        self, 
        model: nn.Module, 
        inputs: Dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Training step with on-policy generation (GKD-style) and DP-SGD.
        
        With probability `lmbda`, generates on-policy outputs before computing loss.
        Then uses OpacusDPTrainer's training_step for DP-SGD gradient handling.
        """
        inputs = self._prepare_inputs(inputs)
        
        # On-policy generation with probability lmbda
        if random.random() <= self.lmbda:
            inputs = self._generate_on_policy(model, inputs)
        
        # Use parent's training_step for DP-SGD handling
        # OpacusDPTrainer.training_step handles:
        # - loss.backward() without gradient accumulation scaling
        # - proper gradient clipping and noise via DPOptimizer
        model.train()
        
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        
        if self.args.n_gpu > 1:
            loss = loss.mean()
        
        loss.backward() # DP-SGD handles gradient clipping/noise
        
        return loss.detach() / self.args.gradient_accumulation_steps

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys=None,
    ):
        """Evaluation step - compute loss without on-policy generation."""
        inputs = self._prepare_inputs(inputs)
        
        # For evaluation, always use the provided inputs (no on-policy generation)
        loss = self.compute_loss(model, inputs)
        
        if prediction_loss_only:
            return loss.detach(), None, None
        return loss.detach(), None, None
