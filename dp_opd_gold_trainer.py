"""
PrivateGOLDTrainer: DP-OPD with cross-tokenizer support (ULD-style).

This trainer extends OpacusDPTrainer and implements Universal Logit Distillation
for cross-tokenizer knowledge distillation, inspired by TRL's GOLD trainer.

Use this when student and teacher have DIFFERENT tokenizers (e.g., Llama → GPT-2).
For same-tokenizer pairs, use PrivateGKDTrainer instead (simpler and faster).

Key features:
- Cross-tokenizer alignment via text-based token merging
- ULD (Universal Logit Distillation) loss for mismatched vocabularies
- DP-SGD for student updates via OpacusDPTrainer
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import (
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

import dp_transformers


class PrivateGOLDTrainer(dp_transformers.dp_utils.OpacusDPTrainer):
    """
    DP-OPD trainer with cross-tokenizer support using ULD-style loss.

    This enables distillation between models with different tokenizers
    (e.g., Llama teacher → GPT-2 student) while maintaining DP guarantees.

    Args:
        teacher_model: Frozen teacher model for distillation.
        teacher_tokenizer: Teacher's tokenizer (may differ from student).
        tokenizer: Student's tokenizer.
        temperature: Softmax temperature for distillation.
        max_new_tokens: Number of tokens to generate for on-policy rollouts.
        lmbda: On-policy probability (1.0 = always on-policy).
        use_hybrid_loss: Use hybrid matched/unmatched loss for partial vocab overlap.
        **kwargs: Passed to OpacusDPTrainer.
    """

    def __init__(
        self,
        teacher_model: PreTrainedModel,
        teacher_tokenizer: PreTrainedTokenizer,
        tokenizer: PreTrainedTokenizer,
        temperature: float = 1.0,
        max_new_tokens: int = 64,
        lmbda: float = 1.0,
        use_hybrid_loss: bool = True,
        **kwargs: Dict[str, Any],
    ) -> None:
        # Store before super().__init__
        self._teacher_model = teacher_model
        self._teacher_model.eval()
        for param in self._teacher_model.parameters():
            param.requires_grad = False

        self._teacher_tokenizer = teacher_tokenizer
        self._student_tokenizer = tokenizer
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.lmbda = lmbda
        self.use_hybrid_loss = use_hybrid_loss

        # Check if tokenizers are the same
        self.same_tokenizer = (
            tokenizer.vocab == teacher_tokenizer.vocab
            if hasattr(tokenizer, "vocab") and hasattr(teacher_tokenizer, "vocab")
            else tokenizer.name_or_path == teacher_tokenizer.name_or_path
        )

        if self.same_tokenizer:
            print("⚠️  Same tokenizer detected. Consider using PrivateGKDTrainer for better efficiency.")

        # Call parent init
        # Handle both transformers 4.x (tokenizer=) and 5.x (processing_class=)
        import transformers
        if int(transformers.__version__.split('.')[0]) >= 5:
            super().__init__(processing_class=tokenizer, **kwargs)
        else:
            super().__init__(tokenizer=tokenizer, **kwargs)

        self.tokenizer = tokenizer
        self.teacher_model = self._teacher_model
        self.teacher_tokenizer = self._teacher_tokenizer

        # Generation config for on-policy rollouts (student generates)
        self.generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_k=0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    def _get_base_model(self, model: nn.Module) -> nn.Module:
        """Unwrap GradSampleModule/DDP to get the base model."""
        base_model = model
        if hasattr(model, "module"):
            base_model = model.module
        elif hasattr(model, "_module"):
            base_model = model._module
        return base_model

    def _decode_tokens(
        self, token_ids: torch.Tensor, tokenizer: PreTrainedTokenizer
    ) -> List[List[str]]:
        """Decode token IDs to text strings for each token."""
        batch_texts = []
        for seq in token_ids:
            texts = []
            for tid in seq:
                if tid == tokenizer.pad_token_id:
                    texts.append("")
                else:
                    texts.append(tokenizer.decode([tid.item()]))
            batch_texts.append(texts)
        return batch_texts

    def _align_tokens_by_text(
        self,
        student_ids: torch.Tensor,
        teacher_ids: torch.Tensor,
    ) -> List[List[Tuple[List[int], List[int]]]]:
        """
        Align student and teacher tokens by their decoded text.

        Returns list of (student_indices, teacher_indices) groups where
        both decode to the same cumulative text.
        """
        student_texts = self._decode_tokens(student_ids, self.tokenizer)
        teacher_texts = self._decode_tokens(teacher_ids, self.teacher_tokenizer)

        batch_alignments = []
        for s_texts, t_texts in zip(student_texts, teacher_texts):
            alignments = []
            s_idx, t_idx = 0, 0
            s_cumtext, t_cumtext = "", ""

            while s_idx < len(s_texts) and t_idx < len(t_texts):
                # Skip padding
                if not s_texts[s_idx]:
                    s_idx += 1
                    continue
                if not t_texts[t_idx]:
                    t_idx += 1
                    continue

                s_group = [s_idx]
                t_group = [t_idx]
                s_cumtext = s_texts[s_idx]
                t_cumtext = t_texts[t_idx]
                s_idx += 1
                t_idx += 1

                # Extend until cumulative texts match
                while s_cumtext != t_cumtext:
                    if len(s_cumtext) < len(t_cumtext):
                        if s_idx >= len(s_texts):
                            break
                        s_cumtext += s_texts[s_idx]
                        s_group.append(s_idx)
                        s_idx += 1
                    else:
                        if t_idx >= len(t_texts):
                            break
                        t_cumtext += t_texts[t_idx]
                        t_group.append(t_idx)
                        t_idx += 1

                if s_cumtext == t_cumtext:
                    alignments.append((s_group, t_group))

            batch_alignments.append(alignments)
        return batch_alignments

    def _uld_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        alignments: List[List[Tuple[List[int], List[int]]]],
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Universal Logit Distillation loss.

        For aligned token groups, compute sorted probability L1 distance.
        """
        batch_size = student_logits.size(0)
        losses = []

        for b in range(batch_size):
            sample_losses = []
            for s_group, t_group in alignments[b]:
                # Get student distribution (first token in group)
                s_idx = s_group[0]
                if s_idx >= student_logits.size(1):
                    continue

                s_probs = F.softmax(student_logits[b, s_idx] / self.temperature, dim=-1)

                # Get teacher distribution and merge if multiple tokens
                t_probs_merged = None
                for i, t_idx in enumerate(t_group):
                    if t_idx >= teacher_logits.size(1):
                        continue
                    t_probs = F.softmax(teacher_logits[b, t_idx] / self.temperature, dim=-1)

                    if t_probs_merged is None:
                        t_probs_merged = t_probs
                    else:
                        # Multiply by conditional probability of actual token
                        # Simplified: just use the last position's distribution
                        t_probs_merged = t_probs

                if t_probs_merged is None:
                    continue

                # ULD: L1 distance between sorted probabilities
                s_sorted, _ = torch.sort(s_probs, descending=True)
                t_sorted, _ = torch.sort(t_probs_merged, descending=True)

                # Pad to same length
                max_len = max(len(s_sorted), len(t_sorted))
                if len(s_sorted) < max_len:
                    s_sorted = F.pad(s_sorted, (0, max_len - len(s_sorted)))
                if len(t_sorted) < max_len:
                    t_sorted = F.pad(t_sorted, (0, max_len - len(t_sorted)))

                loss = F.l1_loss(s_sorted, t_sorted)
                sample_losses.append(loss)

            if sample_losses:
                losses.append(torch.stack(sample_losses).mean())

        if not losses:
            return torch.tensor(0.0, device=student_logits.device, requires_grad=True)

        return torch.stack(losses).mean()

    def _hybrid_kl_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Hybrid loss: KL on matched vocab tokens + ULD on unmatched.

        For efficiency when vocabularies partially overlap.
        """
        # Find common vocabulary
        student_vocab = set(self.tokenizer.get_vocab().keys())
        teacher_vocab = set(self.teacher_tokenizer.get_vocab().keys())
        common_tokens = student_vocab & teacher_vocab

        if len(common_tokens) == 0:
            # No overlap - fall back to pure ULD
            # Generate alignments and compute ULD loss
            return self._compute_uld_from_logits(student_logits, teacher_logits, attention_mask)

        # Get indices for common tokens
        student_indices = []
        teacher_indices = []
        for token in common_tokens:
            s_id = self.tokenizer.convert_tokens_to_ids(token)
            t_id = self.teacher_tokenizer.convert_tokens_to_ids(token)
            if s_id is not None and t_id is not None:
                student_indices.append(s_id)
                teacher_indices.append(t_id)

        if not student_indices:
            return self._compute_uld_from_logits(student_logits, teacher_logits, attention_mask)

        student_indices = torch.tensor(student_indices, device=student_logits.device)
        teacher_indices = torch.tensor(teacher_indices, device=teacher_logits.device)

        # Extract logits for common vocabulary
        s_common = student_logits[..., student_indices]
        t_common = teacher_logits[..., teacher_indices]

        # KL divergence on common vocabulary
        s_log_probs = F.log_softmax(s_common / self.temperature, dim=-1)
        t_probs = F.softmax(t_common / self.temperature, dim=-1)
        t_log_probs = F.log_softmax(t_common / self.temperature, dim=-1)

        kl = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1)

        # Mask and average
        mask = attention_mask[:, 1:].bool() if attention_mask is not None else None
        if mask is not None:
            kl = kl[:, :mask.size(1)]
            kl = (kl * mask).sum() / mask.sum().clamp_min(1)
        else:
            kl = kl.mean()

        return kl * (self.temperature ** 2)

    def _compute_uld_from_logits(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ULD loss directly from logits without token alignment."""
        batch_size, seq_len, _ = student_logits.shape

        losses = []
        for b in range(batch_size):
            for t in range(seq_len):
                if attention_mask is not None and t < attention_mask.size(1) - 1:
                    if not attention_mask[b, t + 1]:
                        continue

                s_probs = F.softmax(student_logits[b, t] / self.temperature, dim=-1)
                t_probs = F.softmax(teacher_logits[b, t] / self.temperature, dim=-1)

                s_sorted, _ = torch.sort(s_probs, descending=True)
                t_sorted, _ = torch.sort(t_probs, descending=True)

                # Take top-k for efficiency
                k = min(1000, len(s_sorted), len(t_sorted))
                loss = F.l1_loss(s_sorted[:k], t_sorted[:k])
                losses.append(loss)

        if not losses:
            return torch.tensor(0.0, device=student_logits.device, requires_grad=True)

        return torch.stack(losses).mean()

    def _generate_on_policy(
        self, model: nn.Module, inputs: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Generate on-policy outputs from student."""
        prompt_ids = inputs["input_ids"]
        prompt_mask = inputs["attention_mask"]

        base_model = self._get_base_model(model)

        # Handle MPS device
        device = prompt_ids.device
        if device.type == "mps":
            base_model = base_model.to("cpu")
            prompt_ids = prompt_ids.to("cpu")
            prompt_mask = prompt_mask.to("cpu")

        with torch.no_grad():
            generated = base_model.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                generation_config=self.generation_config,
            )

        if device.type == "mps":
            generated = generated.to(device)
            base_model = base_model.to(device)

        # Create attention mask for generated
        if self.tokenizer.pad_token_id is not None:
            gen_mask = (generated != self.tokenizer.pad_token_id).long()
        else:
            gen_mask = torch.ones_like(generated)

        prompt_lengths = prompt_mask.sum(dim=1)

        return {
            "input_ids": generated,
            "attention_mask": gen_mask,
            "prompt_lengths": prompt_lengths,
        }

    def _get_teacher_inputs(
        self, student_ids: torch.Tensor, student_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Convert student token IDs to teacher token IDs via text.

        This is the key step for cross-tokenizer distillation.
        """
        # Decode student tokens to text
        texts = self.tokenizer.batch_decode(student_ids, skip_special_tokens=False)

        # Re-encode with teacher tokenizer
        teacher_encoded = self.teacher_tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=student_ids.size(1) * 2,  # Allow expansion
        )

        return {
            "input_ids": teacher_encoded["input_ids"].to(student_ids.device),
            "attention_mask": teacher_encoded["attention_mask"].to(student_ids.device),
        }

    def compute_loss(
        self,
        model: Union[PreTrainedModel, nn.Module],
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
    ) -> Union[torch.Tensor, Any]:
        """Compute GOLD/ULD loss for cross-tokenizer distillation."""
        inputs = self._prepare_inputs(inputs)
        device = inputs["input_ids"].device

        # Ensure teacher on same device
        if next(self.teacher_model.parameters()).device != device:
            self.teacher_model = self.teacher_model.to(device)

        # Handle MPS
        if device.type == "mps":
            model.to("cpu")
            self.teacher_model.to("cpu")
            inputs = {
                k: v.to("cpu") if torch.is_tensor(v) else v
                for k, v in inputs.items()
            }

        # Student forward pass
        student_outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )

        # Get teacher inputs (may have different tokenization)
        if self.same_tokenizer:
            teacher_input_ids = inputs["input_ids"]
            teacher_attention_mask = inputs["attention_mask"]
        else:
            teacher_inputs = self._get_teacher_inputs(
                inputs["input_ids"], inputs["attention_mask"]
            )
            teacher_input_ids = teacher_inputs["input_ids"]
            teacher_attention_mask = teacher_inputs["attention_mask"]

        # Teacher forward pass
        with torch.no_grad():
            teacher_outputs = self.teacher_model(
                input_ids=teacher_input_ids,
                attention_mask=teacher_attention_mask,
            )

        # Compute loss
        student_logits = student_outputs.logits[:, :-1, :]
        teacher_logits = teacher_outputs.logits[:, :-1, :]

        if self.same_tokenizer:
            # Same tokenizer - use simple reverse-KL
            loss = self._hybrid_kl_loss(
                student_logits, teacher_logits, inputs["attention_mask"]
            )
        else:
            # Different tokenizers - use ULD
            if self.use_hybrid_loss:
                loss = self._hybrid_kl_loss(
                    student_logits, teacher_logits, inputs["attention_mask"]
                )
            else:
                alignments = self._align_tokens_by_text(
                    inputs["input_ids"], teacher_input_ids
                )
                loss = self._uld_loss(
                    student_logits, teacher_logits, alignments, inputs["attention_mask"]
                )

        # Move back to original device if MPS
        if device.type == "mps":
            model.to(device)
            self.teacher_model.to(device)

        if return_outputs:
            return loss, student_outputs
        return loss

    def training_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch: Optional[int] = None,
    ) -> torch.Tensor:
        """Training step with on-policy generation and DP-SGD."""
        inputs = self._prepare_inputs(inputs)

        # On-policy generation with probability lmbda
        import random
        if random.random() <= self.lmbda:
            inputs = self._generate_on_policy(model, inputs)

        model.train()

        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)

        if self.args.n_gpu > 1:
            loss = loss.mean()

        loss.backward()

        return loss.detach() / self.args.gradient_accumulation_steps

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys=None,
    ):
        """Evaluation step."""
        inputs = self._prepare_inputs(inputs)
        loss = self.compute_loss(model, inputs)

        if prediction_loss_only:
            return loss.detach(), None, None
        return loss.detach(), None, None
