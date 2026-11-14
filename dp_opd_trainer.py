from typing import Any, Dict, Optional, Union, List

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel

import dp_transformers


class PrivateOPDTrainer(dp_transformers.dp_utils.OpacusDPTrainer):
    """
    DP-OPD trainer: on-policy rollouts from the student and reverse-KL
    distillation from a frozen teacher on continuation tokens only.
    
    This is a simple, self-contained implementation with no TRL dependency.
    Always generates on-policy (λ=1) and uses reverse-KL loss (β=1).
    """

    def __init__(
        self,
        teacher_model: PreTrainedModel,
        distill_temperature: float,
        max_new_tokens: int,
        do_sample: bool,
        top_p: float,
        top_k: int,
        temperature: float,
        tokenizer,
        **kwargs: Dict[str, Any],
    ) -> None:
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        self.distill_temperature = distill_temperature
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.top_p = top_p
        self.top_k = top_k
        self.temperature = temperature
        # Handle both transformers 4.x (tokenizer=) and 5.x (processing_class=)
        import transformers
        if int(transformers.__version__.split('.')[0]) >= 5:
            super().__init__(processing_class=tokenizer, **kwargs)
        else:
            super().__init__(tokenizer=tokenizer, **kwargs)
        self.tokenizer = tokenizer

    def _generate_rollouts(self, model: nn.Module, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        prompt_input_ids = inputs["input_ids"]
        prompt_attention_mask = inputs["attention_mask"]
        prompt_lengths = inputs["prompt_lengths"]

        pad_token_id = self.tokenizer.pad_token_id
        eos_token_id = self.tokenizer.eos_token_id

        base_model = model
        if hasattr(model, "module"):
            base_model = model.module
        elif hasattr(model, "_module"):
            base_model = model._module

        with torch.no_grad():
            generated = base_model.generate(
                input_ids=prompt_input_ids,
                attention_mask=prompt_attention_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
                top_p=self.top_p,
                top_k=self.top_k if self.top_k > 0 else 0,
                temperature=self.temperature,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
            )

        if pad_token_id is None:
            attention_mask = torch.ones_like(generated, dtype=torch.long)
        else:
            attention_mask = (generated != pad_token_id).long()

        return {
            "generated_ids": generated,
            "generated_attention_mask": attention_mask,
            "prompt_lengths": prompt_lengths,
        }

    def _reverse_kl_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_lengths: torch.Tensor,
    ) -> torch.Tensor:
        temperature = self.distill_temperature
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        teacher_log_probs = F.log_softmax(teacher_logits / temperature, dim=-1)
        teacher_probs = teacher_log_probs.exp()

        kl = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)

        shift_attention_mask = attention_mask[:, 1:]
        seq_len = kl.size(1)
        positions = torch.arange(seq_len, device=kl.device).unsqueeze(0)
        continuation_mask = positions >= (prompt_lengths.unsqueeze(1) - 1)
        token_mask = shift_attention_mask.bool() & continuation_mask

        token_counts = token_mask.sum(dim=1).clamp_min(1)
        loss_per_sample = (kl * token_mask).sum(dim=1) / token_counts
        return loss_per_sample.mean() * (temperature ** 2)

    def compute_loss(
        self,
        model: Union[PreTrainedModel, nn.Module],
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
    ) -> Union[torch.Tensor, Any]:
        inputs = self._prepare_inputs(inputs)
        
        # Ensure teacher model is on the same device as inputs
        device = inputs["input_ids"].device
        if next(self.teacher_model.parameters()).device != device:
            self.teacher_model = self.teacher_model.to(device)
        
        rollouts = self._generate_rollouts(model, inputs)
        generated_ids = rollouts["generated_ids"]
        attention_mask = rollouts["generated_attention_mask"]
        prompt_lengths = rollouts["prompt_lengths"]

        student_outputs = model(input_ids=generated_ids, attention_mask=attention_mask)
        with torch.no_grad():
            teacher_outputs = self.teacher_model(input_ids=generated_ids, attention_mask=attention_mask)

        student_logits = student_outputs.logits[:, :-1, :]
        teacher_logits = teacher_outputs.logits[:, :-1, :]

        loss = self._reverse_kl_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            attention_mask=attention_mask,
            prompt_lengths=prompt_lengths,
        )

        if return_outputs:
            return loss, student_outputs
        return loss

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[Union[List[str], set]] = None,
    ):
        loss = self.compute_loss(model, inputs)
        if prediction_loss_only:
            return loss.detach(), None, None
        return loss.detach(), None, None
