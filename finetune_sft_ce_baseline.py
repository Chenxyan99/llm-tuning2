import os
import sys
import gc
import json
import math
import re
import argparse
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainerCallback,
)
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTTrainer, SFTConfig
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)

# Runtime toggles (no CLI changes needed)
# - PSWA_SDP_PREF=1 enables SDP kernel preference hints.
# - PSWA_ATTN_IMPL can set transformers attn_implementation, e.g. "sdpa" / "eager".
# - PSWA_BNB_COMPUTE_DTYPE can be "bf16" or "fp16" for QLoRA matmul compute.
# - PSWA_DEVICE_MAP can be:
#     - "auto" (default): let transformers/accelerate decide
#     - "gpu0": force everything onto cuda:0 (no CPU/disk offload)
ENABLE_SDP_KERNEL_PREF = os.environ.get("PSWA_SDP_PREF", "0") == "1"
FORCE_ATTN_IMPL = os.environ.get("PSWA_ATTN_IMPL", "").strip() or None
BNB_COMPUTE_DTYPE = os.environ.get("PSWA_BNB_COMPUTE_DTYPE", "bf16").strip().lower()
DEVICE_MAP_MODE = os.environ.get("PSWA_DEVICE_MAP", "auto").strip().lower() or "auto"


def _token_logp_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token logp of the target labels from causal-LM logits.

    Returns (logp_valid, valid_mask_flat) where valid_mask_flat corresponds to labels != ignore_index.
    Expects logits shape (B,T,V) and labels shape (B,T).
    """
    if logits.dim() != 3 or labels.dim() != 2:
        raise ValueError(f"Unexpected shapes: logits={tuple(logits.shape)} labels={tuple(labels.shape)}")
    bsz, seqlen, vocab = logits.shape
    flat_logits = logits.view(-1, vocab)
    flat_labels = labels.view(-1)

    ce = torch.nn.functional.cross_entropy(
        flat_logits,
        flat_labels,
        reduction="none",
        ignore_index=ignore_index,
    )
    valid = flat_labels.ne(ignore_index)
    if not torch.any(valid):
        # keep graph/device; caller typically expects a scalar
        return ce[valid], valid
    logp = -ce
    return logp[valid], valid


def minor_sft_loss_from_logits(
    current_logits: torch.Tensor,
    reference_logits: torch.Tensor,
    labels: torch.Tensor,
    beta: float = 0.04,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Token-level MinorSFT loss.

    Implements: L = -log(sigmoid(beta * (logp_theta - logp_ref))) averaged over valid tokens.
    Expects already-shifted logits/labels (caller controls shifting).
    Returns (loss, metrics_dict).
    """
    if current_logits.shape != reference_logits.shape:
        raise ValueError(
            f"logits shape mismatch: current={tuple(current_logits.shape)} ref={tuple(reference_logits.shape)}"
        )
    if current_logits.dim() != 3 or labels.dim() != 2:
        raise ValueError(
            f"Unexpected shapes: current_logits={tuple(current_logits.shape)} ref_logits={tuple(reference_logits.shape)} labels={tuple(labels.shape)}"
        )

    logp_cur, valid = _token_logp_from_logits(current_logits, labels, ignore_index=ignore_index)
    if logp_cur.numel() == 0:
        zero = current_logits.sum() * 0.0
        return zero, {"minor_deviation": zero.detach(), "minor_c_mean": zero.detach()}

    with torch.no_grad():
        logp_ref, _ = _token_logp_from_logits(reference_logits, labels, ignore_index=ignore_index)

    # Same valid positions, by construction
    delta = logp_cur - logp_ref
    beta_t = torch.as_tensor(beta, device=delta.device, dtype=delta.dtype)
    loss = -torch.nn.functional.logsigmoid(beta_t * delta).mean()

    # Metrics (detach)
    c_mean = torch.sigmoid(-beta_t * delta).mean()
    dev = delta.mean()
    return loss, {"minor_deviation": dev.detach(), "minor_c_mean": c_mean.detach()}


def focal_loss_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.5,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Token-level focal loss for causal LM logits (memory-efficient).

    Avoids materializing full (B,T,V) softmax/log-softmax tensors.
    Uses per-token CE then derives pt = exp(-ce).

    Expects already-shifted logits/labels (caller controls shifting).
    Returns mean over non-ignored labels.
    """
    if logits.dim() != 3 or labels.dim() != 2:
        raise ValueError(f"Unexpected shapes: logits={tuple(logits.shape)} labels={tuple(labels.shape)}")

    bsz, seqlen, vocab = logits.shape
    flat_logits = logits.view(-1, vocab)
    flat_labels = labels.view(-1)

    ce = torch.nn.functional.cross_entropy(
        flat_logits,
        flat_labels,
        reduction="none",
        ignore_index=ignore_index,
    )
    valid = flat_labels.ne(ignore_index)
    if not torch.any(valid):
        return ce.sum() * 0.0

    ce_valid = ce[valid]
    # pt = exp(-ce); clamp for stability
    pt = torch.exp(-ce_valid)
    pt = pt.clamp(1e-6, 1.0)
    focal_weight = (1.0 - pt).pow(gamma)
    loss = alpha * focal_weight * ce_valid
    return loss.mean()


def linupper_r_scheduler(
    step: int,
    total_steps: int,
    start_r: float = 1.0,
    end_r: float = 0.1,
    schedule: str = "linear",
) -> float:
    """Temperature schedule r that transitions from start_r -> end_r across training steps."""

    t = float(max(int(step), 0))
    T = float(max(int(total_steps), 1))
    frac = min(t / T, 1.0)

    s = (schedule or "linear").strip().lower()
    if s == "cosine":
        # cosine from 0->1
        frac = 0.5 * (1.0 - math.cos(math.pi * frac))
    # linear default
    return float(start_r + frac * (end_r - start_r))


def per_sample_ce_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute per-sample CE (mean over non-ignored tokens) from already-shifted logits/labels.

    logits: (B,T,V), labels: (B,T)
    returns: (B,)
    """

    if logits.dim() != 3 or labels.dim() != 2:
        raise ValueError(f"Unexpected shapes: logits={tuple(logits.shape)} labels={tuple(labels.shape)}")

    bsz, seqlen, vocab = logits.shape
    flat_logits = logits.view(-1, vocab)
    flat_labels = labels.view(-1)

    token_ce = torch.nn.functional.cross_entropy(
        flat_logits,
        flat_labels,
        reduction="none",
        ignore_index=ignore_index,
    )
    token_ce = token_ce.view(bsz, seqlen)
    valid = labels.ne(ignore_index)
    valid_count = valid.sum(dim=1).clamp_min(1)
    sum_ce = (token_ce * valid).sum(dim=1)
    return sum_ce / valid_count


def per_token_ce_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token CE and validity mask for already-shifted logits/labels.

    logits: (B,T,V), labels: (B,T)
    returns: (token_ce: (B,T), valid_mask: (B,T) bool)
    """

    if logits.dim() != 3 or labels.dim() != 2:
        raise ValueError(f"Unexpected shapes: logits={tuple(logits.shape)} labels={tuple(labels.shape)}")

    bsz, seqlen, vocab = logits.shape
    flat_logits = logits.view(-1, vocab)
    flat_labels = labels.view(-1)

    token_ce = torch.nn.functional.cross_entropy(
        flat_logits,
        flat_labels,
        reduction="none",
        ignore_index=ignore_index,
    ).view(bsz, seqlen)
    valid = labels.ne(ignore_index)
    return token_ce, valid


def lilaw_seq_confidence_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-sequence confidence features used by LiLAW from already-shifted logits/labels.

    Returns (s_true_mean, s_max_mean, valid_count) with shape (B,), where:
    - s_true_mean: mean softmax probability of the true label over valid tokens
    - s_max_mean: mean max softmax probability over vocab over valid tokens
    """

    if logits.dim() != 3 or labels.dim() != 2:
        raise ValueError(f"Unexpected shapes: logits={tuple(logits.shape)} labels={tuple(labels.shape)}")

    valid = labels.ne(ignore_index)
    valid_count = valid.sum(dim=1).clamp_min(1).to(dtype=torch.float32)

    # Avoid full softmax: p_true = exp(logit_true - logsumexp), p_max = exp(max_logit - logsumexp)
    safe_labels = torch.clamp(labels, min=0)
    logit_true = logits.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    lse = torch.logsumexp(logits, dim=-1)
    max_logit = logits.max(dim=-1).values

    p_true = torch.exp(logit_true - lse)
    p_max = torch.exp(max_logit - lse)

    p_true = p_true.masked_fill(~valid, 0.0)
    p_max = p_max.masked_fill(~valid, 0.0)

    s_true_mean = p_true.sum(dim=1).to(dtype=torch.float32) / valid_count
    s_max_mean = p_max.sum(dim=1).to(dtype=torch.float32) / valid_count
    return s_true_mean, s_max_mean, valid_count


class LossSwitchingSFTTrainer(SFTTrainer):
    def __init__(
        self,
        *args,
        loss_type: str = "ce",
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.5,
        minor_beta: float = 0.04,
        iwsft_temp: float = 1.0,
        iwsft_clamp_max: float = 16.0,
        lilaw_init_alpha: float = 10.0,
        lilaw_init_beta: float = 2.0,
        lilaw_init_delta: float = 6.0,
        lilaw_meta_lr: float = 1e-3,
        lilaw_meta_every: int = 1,
        lilaw_meta_grad_clip: float = 1.0,
        linupper_delta: float = 1.0,
        linupper_r_start: float = 1.0,
        linupper_r_end: float = 0.1,
        linupper_schedule: str = "linear",
        linupper_burnout_steps: int = 0,
        linupper_eps: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_type = (loss_type or "ce").lower()
        self.focal_gamma = float(focal_gamma)
        self.focal_alpha = float(focal_alpha)
        self.minor_beta = float(minor_beta)
        self.iwsft_temp = float(iwsft_temp)
        self.iwsft_clamp_max = float(iwsft_clamp_max)
        self.lilaw_init_alpha = float(lilaw_init_alpha)
        self.lilaw_init_beta = float(lilaw_init_beta)
        self.lilaw_init_delta = float(lilaw_init_delta)
        self.lilaw_meta_lr = float(lilaw_meta_lr)
        self.lilaw_meta_every = int(max(int(lilaw_meta_every), 1))
        self.lilaw_meta_grad_clip = float(lilaw_meta_grad_clip)
        self.linupper_delta = float(linupper_delta)
        self.linupper_r_start = float(linupper_r_start)
        self.linupper_r_end = float(linupper_r_end)
        self.linupper_schedule = str(linupper_schedule or "linear")
        self.linupper_burnout_steps = int(max(int(linupper_burnout_steps), 0))
        self.linupper_eps = float(linupper_eps)
        self._minor_last_logged_step: int | None = None
        self._iwsft_last_logged_step: int | None = None
        self._lilaw_last_logged_step: int | None = None
        self._lilaw_last_logged_step_train: int | None = None
        self._linupper_last_logged_step: int | None = None

        # LiLAW meta-parameters (only used when loss_type == 'lilaw')
        self.lilaw_alpha: torch.nn.Parameter | None = None
        self.lilaw_beta: torch.nn.Parameter | None = None
        self.lilaw_delta: torch.nn.Parameter | None = None
        self._lilaw_meta_optim: torch.optim.Optimizer | None = None
        self._lilaw_eval_dataloader = None
        self._lilaw_eval_iter = None
        self._lilaw_last_meta_step: int | None = None

        if self.loss_type == "lilaw":
            device = getattr(getattr(self, "accelerator", None), "device", None) or torch.device("cpu")
            self.lilaw_alpha = torch.nn.Parameter(torch.tensor(self.lilaw_init_alpha, device=device, dtype=torch.float32))
            self.lilaw_beta = torch.nn.Parameter(torch.tensor(self.lilaw_init_beta, device=device, dtype=torch.float32))
            self.lilaw_delta = torch.nn.Parameter(torch.tensor(self.lilaw_init_delta, device=device, dtype=torch.float32))
            self._lilaw_meta_optim = torch.optim.Adam(
                [self.lilaw_alpha, self.lilaw_beta, self.lilaw_delta],
                lr=self.lilaw_meta_lr,
            )

    def optimizer_step(self, *args, **kwargs):
        # Run the normal optimizer step first (updates model params), then do LiLAW meta-update.
        out = super().optimizer_step(*args, **kwargs)
        if self.loss_type == "lilaw":
            try:
                # Some Trainer variants may not call this hook consistently; compute_loss also triggers meta-update.
                self._lilaw_meta_update()
            except Exception:
                # Don't crash training, but make it visible.
                try:
                    step = int(getattr(getattr(self, "state", None), "global_step", 0) or 0)
                    self.log({"lilaw_meta_error": 1, "lilaw_meta_error_step": int(step)})
                except Exception:
                    pass
        return out

    def _lilaw_meta_update(self, meta_step: int | None = None):
        if self._lilaw_meta_optim is None or self.lilaw_alpha is None or self.lilaw_beta is None or self.lilaw_delta is None:
            return

        step = int(meta_step) if meta_step is not None else int(getattr(getattr(self, "state", None), "global_step", 0) or 0)
        if step <= 0 or (step % int(self.lilaw_meta_every) != 0):
            return

        # Avoid double-running for the same optimizer step.
        if self._lilaw_last_meta_step == step:
            return
        self._lilaw_last_meta_step = step

        if getattr(self, "eval_dataset", None) is None:
            return

        if self._lilaw_eval_dataloader is None:
            self._lilaw_eval_dataloader = self.get_eval_dataloader(self.eval_dataset)
            self._lilaw_eval_iter = iter(self._lilaw_eval_dataloader)

        try:
            batch = next(self._lilaw_eval_iter)
        except StopIteration:
            self._lilaw_eval_iter = iter(self._lilaw_eval_dataloader)
            batch = next(self._lilaw_eval_iter)

        batch = self._prepare_inputs(batch)
        labels = batch.get("labels")
        if labels is None:
            return
        model_inputs = {k: v for k, v in batch.items() if k != "labels"}

        was_training = bool(getattr(self.model, "training", False))
        try:
            self.model.eval()
            # Use no_grad (not inference_mode): inference tensors can break backward to LiLAW params.
            with torch.no_grad():
                outputs = self.model(**model_inputs)
                logits = outputs.logits
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                base_losses = per_sample_ce_from_logits(shift_logits, shift_labels, ignore_index=-100).detach().to(torch.float32)
                s_true, s_max, _ = lilaw_seq_confidence_from_logits(shift_logits, shift_labels, ignore_index=-100)
        finally:
            if was_training:
                self.model.train()

        z = self.lilaw_alpha * s_true - s_max
        w_alpha = torch.sigmoid(z)
        w_beta = torch.sigmoid(-((self.lilaw_beta * s_true) - s_max))
        w_delta = torch.exp(-0.5 * ((self.lilaw_delta * s_true - s_max) ** 2))
        weights = (w_alpha + w_beta + w_delta).to(dtype=base_losses.dtype)
        val_loss = (weights * base_losses).mean()

        self._lilaw_meta_optim.zero_grad(set_to_none=True)
        val_loss.backward()
        if self.lilaw_meta_grad_clip and self.lilaw_meta_grad_clip > 0:
            torch.nn.utils.clip_grad_norm_([self.lilaw_alpha, self.lilaw_beta, self.lilaw_delta], float(self.lilaw_meta_grad_clip))
        self._lilaw_meta_optim.step()

        try:
            logging_steps = int(getattr(getattr(self, "args", None), "logging_steps", 0) or 0)
            if logging_steps > 0 and (step % logging_steps == 0) and self._lilaw_last_logged_step != step:
                self._lilaw_last_logged_step = step
                self.log(
                    {
                        "lilaw_alpha": float(self.lilaw_alpha.detach().cpu().item()),
                        "lilaw_beta": float(self.lilaw_beta.detach().cpu().item()),
                        "lilaw_delta": float(self.lilaw_delta.detach().cpu().item()),
                        "lilaw_meta_val_loss": float(val_loss.detach().cpu().item()),
                        "lilaw_meta_w_mean": float(weights.detach().mean().cpu().item()),
                        "lilaw_meta_w_max": float(weights.detach().max().cpu().item()),
                    }
                )
        except Exception:
            pass

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        labels = inputs.get("labels")

        # Default CE path: delegate to parent (uses built-in fused CE, includes shifting)
        if self.loss_type == "ce" or labels is None:
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
                **kwargs,
            )

        # For focal/minorsft we don't want the model to compute its own CE loss (extra compute/mem)
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}

        if self.loss_type == "focal":
            outputs = model(**model_inputs)
            logits = outputs.logits

            # Match causal LM loss shifting: predict token t+1 from token t
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss = focal_loss_from_logits(
                shift_logits,
                shift_labels,
                gamma=self.focal_gamma,
                alpha=self.focal_alpha,
                ignore_index=-100,
            )
            return (loss, outputs) if return_outputs else loss

        if self.loss_type == "minorsft":
            # NOTE: MinorSFT needs TWO forwards. To reduce peak VRAM,
            # we avoid holding both current and reference logits at the same time.
            if not isinstance(model, PeftModel) or not hasattr(model, "disable_adapter"):
                raise ValueError(
                    "MinorSFT requires a PEFT/LoRA model so we can compute reference logits via disable_adapter()."
                )

            shift_labels = labels[..., 1:].contiguous()

            # 1) Current forward (with adapters enabled) -> token logp
            outputs = model(**model_inputs)
            cur_logits = outputs.logits
            cur_shift_logits = cur_logits[..., :-1, :].contiguous()
            logp_cur, _valid = _token_logp_from_logits(cur_shift_logits, shift_labels, ignore_index=-100)

            # Release big tensors ASAP (critical on 4bit+bnb to avoid mid-epoch OOM)
            try:
                del cur_shift_logits
                del cur_logits
            except Exception:
                pass
            if not return_outputs:
                try:
                    del outputs
                    outputs = None
                except Exception:
                    outputs = None

            # 2) Reference forward (adapters disabled) -> token logp
            was_training = bool(getattr(model, "training", False))
            try:
                model.eval()
                with torch.inference_mode():
                    with model.disable_adapter():
                        ref_outputs = model(**model_inputs)
                        ref_logits = ref_outputs.logits
                        ref_shift_logits = ref_logits[..., :-1, :].contiguous()
                        logp_ref, _ = _token_logp_from_logits(ref_shift_logits, shift_labels, ignore_index=-100)
            finally:
                if was_training:
                    model.train()

            # Free reference big tensors before building final loss
            try:
                del ref_shift_logits
                del ref_logits
                del ref_outputs
            except Exception:
                pass

            if logp_cur.numel() == 0:
                loss = (logp_cur.sum() * 0.0)
                metrics = {"minor_deviation": loss.detach(), "minor_c_mean": loss.detach()}
            else:
                delta = logp_cur - logp_ref
                beta_t = torch.as_tensor(self.minor_beta, device=delta.device, dtype=delta.dtype)
                loss = -torch.nn.functional.logsigmoid(beta_t * delta).mean()
                metrics = {
                    "minor_deviation": delta.mean().detach(),
                    "minor_c_mean": torch.sigmoid(-beta_t * delta).mean().detach(),
                }

            # Log extra metrics at logging cadence (train only)
            try:
                if bool(getattr(model, "training", False)):
                    step = int(getattr(getattr(self, "state", None), "global_step", 0) or 0)
                    logging_steps = int(getattr(getattr(self, "args", None), "logging_steps", 0) or 0)
                    if logging_steps > 0 and step > 0 and (step % logging_steps == 0) and self._minor_last_logged_step != step:
                        self._minor_last_logged_step = step
                        self.log(
                            {
                                "minor_deviation": float(metrics["minor_deviation"].cpu().item()),
                                "minor_c_mean": float(metrics["minor_c_mean"].cpu().item()),
                            }
                        )
            except Exception:
                pass

            return (loss, outputs) if return_outputs else loss

        if self.loss_type == "iwsft":
            # iw-SFT reweights token CE by an importance weight derived from reference (no-adapter) vs current.
            # To keep memory reasonable in QLoRA, we use the SAME PEFT model with adapters disabled as reference.
            if not isinstance(model, PeftModel) or not hasattr(model, "disable_adapter"):
                raise ValueError(
                    "iw-SFT requires a PEFT/LoRA model so we can compute reference logits via disable_adapter()."
                )

            outputs = model(**model_inputs)
            logits = outputs.logits

            shift_labels = labels[..., 1:].contiguous()
            shift_logits = logits[..., :-1, :].contiguous()

            token_ce_cur, valid = per_token_ce_from_logits(shift_logits, shift_labels, ignore_index=-100)
            valid_count = valid.sum(dim=1).clamp_min(1).to(dtype=token_ce_cur.dtype)
            mean_cur = (token_ce_cur * valid).sum(dim=1) / valid_count

            # Release big tensors ASAP (helps avoid mid-epoch OOM under QLoRA)
            try:
                del shift_logits
                del logits
            except Exception:
                pass
            if not return_outputs:
                try:
                    del outputs
                    outputs = None
                except Exception:
                    outputs = None

            # 2) Reference forward (adapters disabled)
            was_training = bool(getattr(model, "training", False))
            try:
                model.eval()
                with torch.inference_mode():
                    with model.disable_adapter():
                        ref_outputs = model(**model_inputs)
                        ref_logits = ref_outputs.logits
                        ref_shift_logits = ref_logits[..., :-1, :].contiguous()
                        token_ce_ref, _ = per_token_ce_from_logits(ref_shift_logits, shift_labels, ignore_index=-100)
                        mean_ref = (token_ce_ref * valid).sum(dim=1) / valid_count
            finally:
                if was_training:
                    model.train()

            # Importance weights (no grad)
            with torch.no_grad():
                diff = (mean_ref - mean_cur).to(dtype=torch.float32)
                # Clamp the exponent for numerical safety (prevents exp overflow before post-clamp).
                exponent = diff * float(self.iwsft_temp)
                exponent = torch.clamp(exponent, min=-60.0, max=60.0)
                iw = torch.exp(exponent)
                clamp_max = float(self.iwsft_clamp_max)
                if clamp_max > 0:
                    iw = iw.clamp(0.0, clamp_max)
                iw = iw.to(dtype=token_ce_cur.dtype)

            weighted = (token_ce_cur * valid) * iw[:, None]
            denom = valid.sum().clamp_min(1).to(dtype=weighted.dtype)
            if num_items_in_batch is not None:
                denom = torch.as_tensor(float(num_items_in_batch), device=denom.device, dtype=denom.dtype).clamp_min(1.0)
            loss = weighted.sum() / denom

            # Log diagnostics at logging cadence (train only)
            try:
                if bool(getattr(model, "training", False)):
                    step = int(getattr(getattr(self, "state", None), "global_step", 0) or 0)
                    logging_steps = int(getattr(getattr(self, "args", None), "logging_steps", 0) or 0)
                    if logging_steps > 0 and step > 0 and (step % logging_steps == 0) and self._iwsft_last_logged_step != step:
                        self._iwsft_last_logged_step = step
                        self.log(
                            {
                                "iwsft_temp": float(self.iwsft_temp),
                                "iwsft_clamp_max": float(self.iwsft_clamp_max),
                                "iwsft_diff_mean": float(diff.mean().cpu().item()),
                                "iwsft_iw_mean": float(iw.mean().cpu().item()),
                                "iwsft_iw_max": float(iw.max().cpu().item()),
                                "iwsft_iw_min": float(iw.min().cpu().item()),
                            }
                        )
            except Exception:
                pass

            # Cleanup reference tensors early
            try:
                del ref_shift_logits
                del ref_logits
                del ref_outputs
                del token_ce_ref
            except Exception:
                pass

            return (loss, outputs) if return_outputs else loss

        if self.loss_type == "lilaw":
            if self.lilaw_alpha is None or self.lilaw_beta is None or self.lilaw_delta is None:
                raise ValueError("LiLAW parameters not initialized.")

            # Meta-update using one validation mini-batch, triggered at the start of a new optimizer step.
            # This is effectively "after" the previous step's model update.
            try:
                if bool(getattr(model, "training", False)):
                    step = int(getattr(getattr(self, "state", None), "global_step", 0) or 0)
                    if step > 0 and (step % int(self.lilaw_meta_every) == 0) and self._lilaw_last_meta_step != step:
                        self._lilaw_meta_update(meta_step=step)
            except Exception:
                try:
                    step = int(getattr(getattr(self, "state", None), "global_step", 0) or 0)
                    self.log({"lilaw_meta_error": 1, "lilaw_meta_error_step": int(step)})
                except Exception:
                    pass

            outputs = model(**model_inputs)
            logits = outputs.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            base_losses = per_sample_ce_from_logits(shift_logits, shift_labels, ignore_index=-100)

            with torch.no_grad():
                s_true, s_max, _ = lilaw_seq_confidence_from_logits(shift_logits, shift_labels, ignore_index=-100)
                a = self.lilaw_alpha.detach()
                b = self.lilaw_beta.detach()
                d = self.lilaw_delta.detach()
                w_alpha = torch.sigmoid(a * s_true - s_max)
                w_beta = torch.sigmoid(-((b * s_true) - s_max))
                w_delta = torch.exp(-0.5 * ((d * s_true - s_max) ** 2))
                weights = (w_alpha + w_beta + w_delta).to(dtype=base_losses.dtype)

            loss = (weights * base_losses).mean()

            try:
                if bool(getattr(model, "training", False)):
                    step = int(getattr(getattr(self, "state", None), "global_step", 0) or 0)
                    logging_steps = int(getattr(getattr(self, "args", None), "logging_steps", 0) or 0)
                    if (
                        logging_steps > 0
                        and step > 0
                        and (step % logging_steps == 0)
                        and self._lilaw_last_logged_step_train != step
                    ):
                        self._lilaw_last_logged_step_train = step
                        self.log(
                            {
                                "lilaw_w_mean": float(weights.mean().cpu().item()),
                                "lilaw_w_max": float(weights.max().cpu().item()),
                                "lilaw_w_min": float(weights.min().cpu().item()),
                            }
                        )
            except Exception:
                pass

            return (loss, outputs) if return_outputs else loss

        if self.loss_type == "linupperreweightedce":
            outputs = model(**model_inputs)
            logits = outputs.logits

            # Match causal LM loss shifting: predict token t+1 from token t
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            losses = per_sample_ce_from_logits(shift_logits, shift_labels, ignore_index=-100)

            # Length-normalization (matches reference.py's len_norms * losses)
            valid_counts = shift_labels.ne(-100).sum(dim=1).to(dtype=losses.dtype)
            len_norms = valid_counts / valid_counts.sum().clamp_min(1.0)

            # Weight computation should not backprop through the weighting function.
            loss_for_weight = losses.detach()
            lmin = loss_for_weight.min()
            lmax = loss_for_weight.max()

            # h_func: map losses from [lmin,lmax] to [-delta, +delta]
            delta = torch.as_tensor(self.linupper_delta, device=loss_for_weight.device, dtype=loss_for_weight.dtype)
            denom = (lmax - lmin).clamp_min(1e-6)
            h_losses = 2.0 * delta * loss_for_weight / denom - delta * (lmax + lmin) / denom

            # f_func_linupper: min(h_losses + delta, delta)
            f_losses = torch.minimum(h_losses + delta, torch.full_like(h_losses, delta))

            step = int(getattr(getattr(self, "state", None), "global_step", 0) or 0)
            total_steps = int(getattr(getattr(self, "state", None), "max_steps", 0) or 0)
            if total_steps <= 0:
                total_steps = int(getattr(getattr(self, "args", None), "max_steps", 0) or 0)
            r = linupper_r_scheduler(
                step,
                total_steps,
                start_r=self.linupper_r_start,
                end_r=self.linupper_r_end,
                schedule=self.linupper_schedule,
            )
            r_t = torch.as_tensor(r, device=f_losses.device, dtype=f_losses.dtype).clamp_min(1e-6)

            # g_func: exp((f_losses - max_f) / r)
            scaled = torch.exp((f_losses - f_losses.max()) / r_t)
            weights = scaled / scaled.sum().clamp_min(1e-12)

            bsz = int(losses.numel())

            linupper_degenerate = 1 if (bsz <= 1) else 0

            # Optional smoothing (matches reference's reweight_eps idea)
            if self.linupper_eps and self.linupper_eps > 0:
                eps = float(self.linupper_eps)
                eps = max(0.0, min(eps, 1.0))
                weights = (1.0 - eps) * weights + eps / float(bsz)

            # Burn-in: skip reweighting for first N steps
            linupper_active = 1
            if self.linupper_burnout_steps and step < int(self.linupper_burnout_steps):
                linupper_active = 0
                weights = torch.full_like(weights, 1.0 / float(bsz))

            # Match reference scaling: when weights are uniform, loss equals sum(len_norms * losses).
            loss = torch.sum(weights * len_norms * losses) * bsz

            # Log extra metrics at logging cadence (train only)
            try:
                if bool(getattr(model, "training", False)):
                    logging_steps = int(getattr(getattr(self, "args", None), "logging_steps", 0) or 0)
                    if logging_steps > 0 and step > 0 and (step % logging_steps == 0) and self._linupper_last_logged_step != step:
                        self._linupper_last_logged_step = step
                        self.log(
                            {
                                "linupper_r": float(r),
                                "linupper_active": int(linupper_active),
                                "linupper_bsz": int(bsz),
                                "linupper_lmin": float(lmin.cpu().item()),
                                "linupper_lmax": float(lmax.cpu().item()),
                                "linupper_degenerate": int(linupper_degenerate),
                                "linupper_avg_norm_loss": float(h_losses.mean().cpu().item()),
                                "linupper_raw_w_mean": float(f_losses.mean().cpu().item()),
                                "linupper_raw_w_std": float(f_losses.std(unbiased=False).cpu().item()),
                                "linupper_weight_max": float(weights.max().cpu().item()),
                            }
                        )
            except Exception:
                pass

            return (loss, outputs) if return_outputs else loss

        # Fallback to CE
        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
            **kwargs,
        )


def _resolve_device_map(mode: str):
    m = (mode or "auto").strip().lower()
    if m in ("gpu0", "cuda0", "cuda:0", "0"):
        return {"": 0}
    return "auto"


def _summarize_device_map(device_map: Any) -> str:
    if not isinstance(device_map, dict) or not device_map:
        return ""
    counts: Dict[str, int] = {}
    for _, dev in device_map.items():
        k = str(dev)
        counts[k] = counts.get(k, 0) + 1
    items = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return ", ".join([f"{k}:{v}" for k, v in items])


def _json_default_serializer(obj):
    iso = getattr(obj, "isoformat", None)
    if callable(iso):
        try:
            return iso()
        except Exception:
            pass
    try:
        return str(obj)
    except Exception:
        return repr(obj)


def extract_last_assistant_content(example):
    if "messages" in example:
        for msg in reversed(example["messages"]):
            if msg.get("role") == "assistant" and "content" in msg:
                return msg["content"]
    if "output" in example:
        return example["output"]
    if "text" in example:
        return example["text"]
    return ""


def extract_messages(example):
    msgs = example.get("messages")
    return msgs if isinstance(msgs, list) else None


def normalize_messages_for_render(messages):
    if not isinstance(messages, list):
        return None
    normalized = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if not isinstance(role, str) or role not in ("system", "user", "assistant", "tool"):
            continue
        name = msg.get("name")
        content = msg.get("content")
        if not isinstance(content, str):
            content = None

        if content is None and role == "assistant" and isinstance(msg.get("function_call"), dict):
            content = json.dumps(
                {"function_call": msg.get("function_call")},
                ensure_ascii=False,
                default=_json_default_serializer,
            )
        elif content is None and role == "tool":
            obs = msg.get("observation")
            if isinstance(obs, str):
                content = obs
            else:
                content = (
                    json.dumps(obs, ensure_ascii=False, default=_json_default_serializer)
                    if obs is not None
                    else ""
                )
        elif content is None:
            content = "" if msg.get("content") is None else str(msg.get("content"))

        nm = {"role": role, "content": content}
        if role == "tool" and isinstance(name, str) and name:
            nm["name"] = name
        normalized.append(nm)
    return normalized


def build_chat_text_from_messages(tokenizer, messages):
    if not hasattr(tokenizer, "apply_chat_template"):
        return None
    norm = normalize_messages_for_render(messages)
    if not norm:
        return None
    try:
        return tokenizer.apply_chat_template(
            norm,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        return None


def build_plain_text_from_messages(messages):
    norm = normalize_messages_for_render(messages)
    if not norm:
        return None, []

    last_assistant_index = None
    for i in range(len(norm) - 1, -1, -1):
        if (
            norm[i].get("role") == "assistant"
            and isinstance(norm[i].get("content"), str)
            and norm[i]["content"].strip()
        ):
            last_assistant_index = i
            break
    if last_assistant_index is None:
        return None, []

    parts = []
    spans = []
    cursor = 0
    for i, msg in enumerate(norm):
        role = msg.get("role")
        name = msg.get("name")
        header = f"### {role}" + (f"[{name}]" if role == "tool" and name else "") + ":\n"
        body = msg.get("content") or ""
        chunk = header + body + "\n\n"
        start = cursor + len(header)
        end = start + len(body)
        parts.append(chunk)
        cursor += len(chunk)
        if i == last_assistant_index:
            spans.append((start, end))
    return "".join(parts), spans


def iter_assistant_spans_in_chat_text(chat_text: str):
    spans = []
    if not isinstance(chat_text, str) or not chat_text:
        return spans
    pattern = r"<\|im_start\|>assistant\s*\n(.*?)<\|im_end\|>"
    for m in re.finditer(pattern, chat_text, flags=re.DOTALL):
        spans.append((m.start(1), m.end(1)))
    return spans


def preprocess_for_ce(
    example,
    tokenizer,
    label_all_assistant_turns: bool,
    max_length: int,
):
    messages = extract_messages(example)
    chat_text = None
    assistant_spans: List[tuple[int, int]] = []

    if messages:
        chat_text = build_chat_text_from_messages(tokenizer, messages)
        if chat_text:
            assistant_spans = iter_assistant_spans_in_chat_text(chat_text)
        if not chat_text or not assistant_spans:
            chat_text, assistant_spans = build_plain_text_from_messages(messages)

    if assistant_spans and not label_all_assistant_turns:
        assistant_spans = [assistant_spans[-1]]

    if not chat_text:
        chat_text = extract_last_assistant_content(example)
        assistant_spans = [(0, len(chat_text))] if isinstance(chat_text, str) else []

    if not isinstance(chat_text, str):
        chat_text = str(chat_text) if chat_text is not None else ""

    if not chat_text.strip():
        return {"input_ids": [], "attention_mask": [], "labels": []}

    encoding = tokenizer(chat_text, return_offsets_mapping=True, add_special_tokens=True)
    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]
    offsets = encoding["offset_mapping"]

    labels = [-100] * len(input_ids)

    if not assistant_spans:
        assistant_spans = [(0, len(chat_text))]

    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_start is None or tok_end is None:
            continue
        if tok_end <= tok_start:
            continue
        for span_start, span_end in assistant_spans:
            if tok_start < span_end and tok_end > span_start:
                labels[i] = input_ids[i]
                break

    if max_length and len(input_ids) > max_length:
        input_ids = input_ids[-max_length:]
        attention_mask = attention_mask[-max_length:]
        labels = labels[-max_length:]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class DataCollatorWithLabels:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        labels_list = [f.get("labels") for f in features]

        pad_features = []
        for f in features:
            item = {k: v for k, v in f.items() if k != "labels"}
            pad_features.append(item)

        batch = self.tokenizer.pad(pad_features, padding=True, return_tensors="pt")
        max_len = int(batch["input_ids"].shape[1])

        padded_labels = []
        for l in labels_list:
            if l is None:
                padded_labels.append([-100] * max_len)
                continue
            l = list(l)
            if len(l) > max_len:
                l = l[:max_len]
            padded_labels.append(l + [-100] * (max_len - len(l)))

        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        if "attention_mask" in batch:
            batch["labels"][batch["attention_mask"] == 0] = -100
        return batch


class ExperimentLoggerCallback(TrainerCallback):
    def __init__(self, output_dir: str):
        self.log_file = os.path.join(output_dir, "experiment_metrics.jsonl")
        os.makedirs(output_dir, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        has_minor = any(isinstance(k, str) and k.startswith("minor_") for k in logs.keys())
        has_linupper = any(isinstance(k, str) and k.startswith("linupper_") for k in logs.keys())
        has_iwsft = any(isinstance(k, str) and k.startswith("iwsft_") for k in logs.keys())
        has_lilaw = any(isinstance(k, str) and k.startswith("lilaw_") for k in logs.keys())
        if (
            logs.get("loss", None) is None
            and logs.get("eval_loss", None) is None
            and logs.get("learning_rate", None) is None
            and not has_minor
            and not has_linupper
            and not has_iwsft
            and not has_lilaw
        ):
            return
        log_entry: Dict[str, Any] = {
            "step": state.global_step,
            "epoch": state.epoch,
        }

        # Core Trainer metrics (only include when present)
        if "loss" in logs:
            log_entry["train_loss"] = logs.get("loss")
        if "eval_loss" in logs:
            log_entry["val_loss"] = logs.get("eval_loss")
        if "learning_rate" in logs:
            log_entry["lr"] = logs.get("learning_rate")
        if "grad_norm" in logs:
            log_entry["grad_norm"] = logs.get("grad_norm")

        # Loss-specific metrics: only persist keys relevant to the currently used method.
        for prefix in ("minor_", "linupper_", "iwsft_", "lilaw_"):
            for k, v in logs.items():
                if isinstance(k, str) and k.startswith(prefix) and v is not None:
                    log_entry[k] = v

        # CUDA memory diagnostics: helps distinguish allocator cache growth (reserved) vs real growth (allocated)
        if torch.cuda.is_available():
            try:
                gb = 1024**3
                log_entry["cuda_alloc_gb"] = float(torch.cuda.memory_allocated() / gb)
                log_entry["cuda_reserved_gb"] = float(torch.cuda.memory_reserved() / gb)
                log_entry["cuda_max_alloc_gb"] = float(torch.cuda.max_memory_allocated() / gb)
                log_entry["cuda_max_reserved_gb"] = float(torch.cuda.max_memory_reserved() / gb)
                free_b, total_b = torch.cuda.mem_get_info()
                log_entry["cuda_free_gb"] = float(free_b / gb)
                log_entry["cuda_total_gb"] = float(total_b / gb)
                log_entry["cuda_used_gb"] = float((total_b - free_b) / gb)
            except Exception:
                pass

        # Drop nulls to keep the jsonl compact and method-specific
        log_entry = {k: v for k, v in log_entry.items() if v is not None}
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


class CudaCleanupCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, **kwargs):
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            gc.collect()

    def on_save(self, args, state, control, **kwargs):
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            gc.collect()


MODEL_PATH = "./Qwen3-8B"
TRAIN_PATH = "./dataset/auto_balanced_samples.train.jsonl"
VAL_PATH = "./dataset/auto_balanced_samples.val.jsonl"
TEST_PATH = "./dataset/auto_balanced_samples.test.jsonl"

VAL_EVAL_SUBSET_SIZE = 200
OUTPUT_DIR = "./output/Qwen3-8B-sft-ce"
DEFAULT_LABEL_ALL_ASSISTANT_TURNS = True


def _append_metrics(output_dir: str, payload: Dict[str, Any]):
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "experiment_metrics.jsonl")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, default=_json_default_serializer) + "\n")


def _has_adapter_files(path: str) -> bool:
    if not path or not os.path.isdir(path):
        return False
    return (
        os.path.isfile(os.path.join(path, "adapter_config.json"))
        and (
            os.path.isfile(os.path.join(path, "adapter_model.safetensors"))
            or os.path.isfile(os.path.join(path, "adapter_model.bin"))
        )
    )


def _is_full_trainer_checkpoint(path: str) -> bool:
    return bool(path) and os.path.isfile(os.path.join(path, "trainer_state.json"))


def find_latest_adapter_dir(output_dir: str) -> str | None:
    if _has_adapter_files(output_dir):
        return output_dir
    if not output_dir or not os.path.isdir(output_dir):
        return None
    candidates = []
    for name in os.listdir(output_dir):
        if not name.startswith("checkpoint-"):
            continue
        ckpt = os.path.join(output_dir, name)
        if _has_adapter_files(ckpt):
            try:
                step = int(name.split("-")[-1])
            except Exception:
                step = -1
            candidates.append((step, ckpt))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _enable_gradient_checkpointing(model) -> str:
    """Enable gradient checkpointing in the most stable/efficient mode available.

    Newer Transformers supports `gradient_checkpointing_kwargs={"use_reentrant": False}` which
    avoids RNG forking overhead and tends to be more stable on long runs.
    """

    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return "non-reentrant"
    except TypeError:
        model.gradient_checkpointing_enable()
        return "default"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--data_ratio", type=float, default=1.0)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--max_length", type=int, default=1280)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument(
        "--optim",
        type=str,
        default="paged_adamw_8bit",
        choices=["paged_adamw_8bit", "paged_adamw_32bit", "adamw_torch"],
    )
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--max_grad_norm", type=float, default=0.3)
    parser.add_argument("--dataloader_num_workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--num_proc_train", type=int, default=1 if os.name == "nt" else 4)
    parser.add_argument("--num_proc_val", type=int, default=1 if os.name == "nt" else 2)
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    parser.add_argument("--disable_tqdm", action="store_true")

    parser.add_argument(
        "--loss_type",
        type=str.lower,
        default="ce",
        choices=["ce", "focal", "minorsft", "linupperreweightedce", "iwsft", "lilaw"],
        help="Which loss to use: standard CE, Focal Loss, MinorSFT, LinUpperReweightedCE, iw-SFT, or LiLAW",
    )
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--focal_alpha", type=float, default=0.5)
    parser.add_argument(
        "--minor_beta",
        type=float,
        default=0.04,
        help="MinorSFT beta (sensitivity) for -log(sigmoid(beta*(logp-logp_ref)))",
    )
    parser.add_argument(
        "--minor_empty_cache_steps",
        type=int,
        default=0,
        help="If >0, call torch.cuda.empty_cache() every N steps during MinorSFT (helps fragmentation; slower)",
    )

    parser.add_argument(
        "--iwsft_temp",
        type=float,
        default=1.0,
        help="iw-SFT temperature: iw = exp(temp * (NLL_ref - NLL_cur))",
    )
    parser.add_argument(
        "--iwsft_clamp_max",
        type=float,
        default=16.0,
        help="iw-SFT max clamp for importance weights (<=0 disables max clamp)",
    )

    parser.add_argument("--lilaw_init_alpha", type=float, default=10.0)
    parser.add_argument("--lilaw_init_beta", type=float, default=2.0)
    parser.add_argument("--lilaw_init_delta", type=float, default=6.0)
    parser.add_argument("--lilaw_meta_lr", type=float, default=1e-3)
    parser.add_argument(
        "--lilaw_meta_every",
        type=int,
        default=1,
        help="Run LiLAW meta-update every N optimizer steps (after grad accumulation).",
    )
    parser.add_argument(
        "--lilaw_meta_grad_clip",
        type=float,
        default=1.0,
        help="Clip grad norm for LiLAW (alpha,beta,delta) meta-update. 0 disables.",
    )

    parser.add_argument("--linupper_delta", type=float, default=1.0)
    parser.add_argument("--linupper_r_start", type=float, default=1.0)
    parser.add_argument("--linupper_r_end", type=float, default=0.1)
    parser.add_argument("--linupper_schedule", type=str.lower, default="linear", choices=["linear", "cosine"])
    parser.add_argument(
        "--linupper_burnout_steps",
        type=int,
        default=0,
        help="If >0, skip LinUpper reweighting for the first N optimizer steps (matches reference burnout_steps)",
    )
    parser.add_argument(
        "--linupper_eps",
        type=float,
        default=0.0,
        help="Optional weight smoothing in [0,1]. 0 means no smoothing.",
    )

    parser.add_argument("--eval_only", action="store_true", help="Only run evaluation, no training")
    parser.add_argument(
        "--eval_split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Which split to evaluate in eval-only mode",
    )
    parser.add_argument(
        "--eval_max_samples",
        type=int,
        default=0,
        help="0=all; otherwise evaluate on at most N samples",
    )

    parser.set_defaults(label_all_assistant_turns=DEFAULT_LABEL_ALL_ASSISTANT_TURNS)
    parser.add_argument(
        "--label_all_assistant_turns",
        dest="label_all_assistant_turns",
        action="store_true",
    )
    parser.add_argument(
        "--final_answer_only",
        dest="label_all_assistant_turns",
        action="store_false",
    )

    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--qlora", action="store_true", help="Enable 4-bit QLoRA + LoRA adapters")
    parser.add_argument("--bnb_4bit_quant_type", type=str, default="nf4", choices=["nf4", "fp4"])
    parser.add_argument("--bnb_4bit_double_quant", action="store_true", default=True)

    args = parser.parse_args()

    current_output_dir = args.output_dir

    print("=== CE Baseline Config ===")
    print(f"Data Ratio: {args.data_ratio * 100}%")
    print(f"Output Dir: {current_output_dir}")
    print(f"Epochs: {args.epochs}")
    print(f"Label All Assistant Turns: {args.label_all_assistant_turns}")
    print(f"Max Length: {args.max_length}")
    print(f"Batch Size: {args.per_device_train_batch_size}  Grad Accum: {args.gradient_accumulation_steps}")
    print(f"LR: {args.learning_rate}  Warmup: {args.warmup_steps}  MaxGradNorm: {args.max_grad_norm}")
    print(f"Optim: {args.optim}  Scheduler: {args.lr_scheduler_type}")
    print(f"Num Proc (train/val): {args.num_proc_train}/{args.num_proc_val}")
    print(f"Grad Checkpointing: {not args.no_gradient_checkpointing}")
    print(f"QLoRA (4bit): {args.qlora}")
    print(f"Loss Type: {args.loss_type}")
    if args.loss_type == "focal":
        print(f"Focal gamma: {args.focal_gamma}  alpha: {args.focal_alpha}")
    if args.loss_type == "minorsft":
        print(f"MinorSFT beta: {args.minor_beta}")
        if args.minor_empty_cache_steps and args.minor_empty_cache_steps > 0:
            print(f"MinorSFT empty_cache every N steps: {args.minor_empty_cache_steps}")
    if args.loss_type == "linupperreweightedce":
        print(
            "LinUpperReweightedCE: "
            f"delta={args.linupper_delta} r={args.linupper_r_start}->{args.linupper_r_end} schedule={args.linupper_schedule} "
            f"burnout_steps={args.linupper_burnout_steps} eps={args.linupper_eps}"
        )
    if args.loss_type == "iwsft":
        print(f"iw-SFT: temp={args.iwsft_temp} clamp_max={args.iwsft_clamp_max}")
    if args.loss_type == "lilaw":
        print(
            "LiLAW: "
            f"init_alpha={args.lilaw_init_alpha} init_beta={args.lilaw_init_beta} init_delta={args.lilaw_init_delta} "
            f"meta_lr={args.lilaw_meta_lr} meta_every={args.lilaw_meta_every} meta_grad_clip={args.lilaw_meta_grad_clip}"
        )
    print("==========================")

    if ENABLE_SDP_KERNEL_PREF and torch.cuda.is_available():
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)
            print("SDP kernel preference: flash+mem_efficient enabled (math fallback allowed)")
        except Exception:
            pass

    print(f"Loading tokenizer from {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load and preprocess datasets
    train_dataset = None
    val_dataset = None
    eval_only_dataset = None

    if args.eval_only:
        eval_path = VAL_PATH if args.eval_split == "val" else TEST_PATH
        print(f"[EvalOnly] Loading split={args.eval_split} from {eval_path}...")
        raw = load_dataset("json", data_files=eval_path, split="train")
        if args.eval_max_samples and args.eval_max_samples > 0 and len(raw) > args.eval_max_samples:
            raw = raw.shuffle(seed=42).select(range(int(args.eval_max_samples)))
            print(f"[EvalOnly] Subsampling eval set to {len(raw)} samples")

        eval_only_dataset = raw.map(
            lambda x: preprocess_for_ce(
                x,
                tokenizer,
                label_all_assistant_turns=args.label_all_assistant_turns,
                max_length=args.max_length,
            ),
            num_proc=args.num_proc_val,
            remove_columns=raw.column_names,
            desc=f"Tokenizing ({args.eval_split})",
        ).filter(lambda ex: len(ex.get("input_ids") or []) > 0)

        del raw
        gc.collect()
    else:
        print("Loading train/val datasets...")
        train_raw = load_dataset("json", data_files=TRAIN_PATH, split="train")
        val_raw_full = load_dataset("json", data_files=VAL_PATH, split="train")

        val_raw_for_eval = val_raw_full
        if VAL_EVAL_SUBSET_SIZE and len(val_raw_full) > int(VAL_EVAL_SUBSET_SIZE):
            n = int(VAL_EVAL_SUBSET_SIZE)
            val_raw_for_eval = val_raw_full.shuffle(seed=42).select(range(n))
            print(f"Subsampling val for eval_loss: {len(val_raw_full)} -> {len(val_raw_for_eval)} samples")

        if args.data_ratio < 1.0:
            train_raw = train_raw.shuffle(seed=42)
            sample_size = int(len(train_raw) * args.data_ratio)
            if sample_size < 1:
                raise ValueError("Dataset too small for this ratio!")
            print(f"Subsampling train: {len(train_raw)} -> {sample_size} samples")
            train_data = train_raw.select(range(sample_size))
        else:
            train_data = train_raw
            print(f"Using full train set: {len(train_data)} samples")

        print("Preprocessing train/val (CE labels only, no PSWA weighting)...")
        train_dataset = train_data.map(
            lambda x: preprocess_for_ce(
                x,
                tokenizer,
                label_all_assistant_turns=args.label_all_assistant_turns,
                max_length=args.max_length,
            ),
            num_proc=args.num_proc_train,
            remove_columns=train_data.column_names,
            desc="Tokenizing (train)",
        )
        val_dataset = val_raw_for_eval.map(
            lambda x: preprocess_for_ce(
                x,
                tokenizer,
                label_all_assistant_turns=args.label_all_assistant_turns,
                max_length=args.max_length,
            ),
            num_proc=args.num_proc_val,
            remove_columns=val_raw_for_eval.column_names,
            desc="Tokenizing (val)",
        )

        # filter out empties (robustness)
        train_dataset = train_dataset.filter(lambda ex: len(ex.get("input_ids") or []) > 0)
        val_dataset = val_dataset.filter(lambda ex: len(ex.get("input_ids") or []) > 0)

        try:
            del train_raw
        except Exception:
            pass
        try:
            del train_data
        except Exception:
            pass
        try:
            del val_raw_full
        except Exception:
            pass
        try:
            del val_raw_for_eval
        except Exception:
            pass
        gc.collect()

    # Load model
    if args.qlora:
        compute_dtype = torch.bfloat16 if BNB_COMPUTE_DTYPE == "bf16" else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=bool(args.bnb_4bit_double_quant),
            bnb_4bit_compute_dtype=compute_dtype,
        )
        resolved_device_map = _resolve_device_map(DEVICE_MAP_MODE)
        print(f"Loading model (4bit QLoRA, compute={BNB_COMPUTE_DTYPE.upper()})...")
        print(f"device_map: {DEVICE_MAP_MODE} -> {resolved_device_map}")
        model_kwargs = dict(
            device_map=resolved_device_map,
            quantization_config=bnb_config,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        if FORCE_ATTN_IMPL:
            model_kwargs["attn_implementation"] = FORCE_ATTN_IMPL
        try:
            model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
        except OSError as e:
            msg = str(e)
            if "os error 1455" in msg.lower() or "页面文件太小" in msg:
                print(
                    "[ERROR] Windows 虚拟内存(页面文件)太小，导致 safetensors 分片无法加载 (os error 1455)。\n"
                    "解决：把系统页面文件改为‘系统管理大小’，或手动调大（建议至少 64GB），并确保磁盘空间充足；然后重启再试。\n"
                    "额外建议：模型目录在 OneDrive 下可能更慢/易被扫描，必要时把 Qwen3-8B 复制到非 OneDrive 路径再加载。"
                )
            raise
        except TypeError:
            model_kwargs.pop("attn_implementation", None)
            try:
                model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
            except OSError as e:
                msg = str(e)
                if "os error 1455" in msg.lower() or "页面文件太小" in msg:
                    print(
                        "[ERROR] Windows 虚拟内存(页面文件)太小，导致 safetensors 分片无法加载 (os error 1455)。\n"
                        "解决：把系统页面文件改为‘系统管理大小’，或手动调大（建议至少 64GB），并确保磁盘空间充足；然后重启再试。\n"
                        "额外建议：模型目录在 OneDrive 下可能更慢/易被扫描，必要时把 Qwen3-8B 复制到非 OneDrive 路径再加载。"
                    )
                raise

        if hasattr(model, "config"):
            model.config.use_cache = False

        model = prepare_model_for_kbit_training(
            model,
            # We enable checkpointing ourselves to prefer the non-reentrant implementation when available.
            use_gradient_checkpointing=False,
        )

        if not args.no_gradient_checkpointing:
            mode = _enable_gradient_checkpointing(model)
            print(f"Grad checkpointing enabled ({mode})")
    else:
        print("Loading model (BF16)...")
        resolved_device_map = _resolve_device_map(DEVICE_MAP_MODE)
        print(f"device_map: {DEVICE_MAP_MODE} -> {resolved_device_map}")
        model_kwargs = dict(
            device_map=resolved_device_map,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        if FORCE_ATTN_IMPL:
            model_kwargs["attn_implementation"] = FORCE_ATTN_IMPL
        try:
            model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
        except OSError as e:
            msg = str(e)
            if "os error 1455" in msg.lower() or "页面文件太小" in msg:
                print(
                    "[ERROR] Windows 虚拟内存(页面文件)太小，导致 safetensors 分片无法加载 (os error 1455)。\n"
                    "解决：把系统页面文件改为‘系统管理大小’，或手动调大（建议至少 64GB），并确保磁盘空间充足；然后重启再试。\n"
                    "额外建议：模型目录在 OneDrive 下可能更慢/易被扫描，必要时把 Qwen3-8B 复制到非 OneDrive 路径再加载。"
                )
            raise
        except TypeError:
            model_kwargs.pop("attn_implementation", None)
            try:
                model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
            except OSError as e:
                msg = str(e)
                if "os error 1455" in msg.lower() or "页面文件太小" in msg:
                    print(
                        "[ERROR] Windows 虚拟内存(页面文件)太小，导致 safetensors 分片无法加载 (os error 1455)。\n"
                        "解决：把系统页面文件改为‘系统管理大小’，或手动调大（建议至少 64GB），并确保磁盘空间充足；然后重启再试。\n"
                        "额外建议：模型目录在 OneDrive 下可能更慢/易被扫描，必要时把 Qwen3-8B 复制到非 OneDrive 路径再加载。"
                    )
                raise
        if hasattr(model, "config"):
            model.config.use_cache = False
        if not args.no_gradient_checkpointing:
            mode = _enable_gradient_checkpointing(model)
            print(f"Grad checkpointing enabled ({mode})")

    try:
        attn_impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
        if attn_impl:
            print(f"attn_implementation: {attn_impl}")
    except Exception:
        pass

    dm = getattr(model, "hf_device_map", None) or getattr(model, "_hf_device_map", None)
    if isinstance(dm, dict) and dm:
        summary = _summarize_device_map(dm)
        if summary:
            print(f"hf_device_map: {summary}")

    if torch.cuda.is_available():
        try:
            alloc = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
            print(f"CUDA mem (GB): allocated={alloc:.2f} reserved={reserved:.2f}")
        except Exception:
            pass

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    resume_adapter_dir = find_latest_adapter_dir(current_output_dir)
    if resume_adapter_dir:
        print(f"Loading existing LoRA adapter from: {resume_adapter_dir}")
        model = PeftModel.from_pretrained(model, resume_adapter_dir, is_trainable=True)
    else:
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_args = SFTConfig(
        output_dir=current_output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        num_train_epochs=args.epochs,
        logging_steps=5,
        eval_steps=None,
        save_strategy="epoch",
        save_total_limit=2,
        max_length=args.max_length,
        packing=False,
        fp16=False,
        bf16=True,
        optim=args.optim,
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        disable_tqdm=bool(args.disable_tqdm),
        torch_empty_cache_steps=(
            int(args.minor_empty_cache_steps)
            if (args.loss_type == "minorsft" and args.minor_empty_cache_steps and args.minor_empty_cache_steps > 0)
            else None
        ),
    )

    # Enable epoch eval when val_dataset is present
    if val_dataset is not None:
        if hasattr(train_args, "eval_strategy"):
            setattr(train_args, "eval_strategy", "epoch")
        if hasattr(train_args, "evaluation_strategy"):
            setattr(train_args, "evaluation_strategy", "epoch")
        if hasattr(train_args, "do_eval"):
            setattr(train_args, "do_eval", True)

    data_collator = DataCollatorWithLabels(tokenizer=tokenizer)

    callbacks: List[TrainerCallback] = []
    callbacks.append(ExperimentLoggerCallback(current_output_dir))
    callbacks.append(CudaCleanupCallback())

    trainer = LossSwitchingSFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_only_dataset if args.eval_only else val_dataset,
        args=train_args,
        data_collator=data_collator,
        processing_class=tokenizer,
        callbacks=callbacks,
        loss_type=args.loss_type,
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha,
        minor_beta=args.minor_beta,
        iwsft_temp=args.iwsft_temp,
        iwsft_clamp_max=args.iwsft_clamp_max,
        lilaw_init_alpha=args.lilaw_init_alpha,
        lilaw_init_beta=args.lilaw_init_beta,
        lilaw_init_delta=args.lilaw_init_delta,
        lilaw_meta_lr=args.lilaw_meta_lr,
        lilaw_meta_every=args.lilaw_meta_every,
        lilaw_meta_grad_clip=args.lilaw_meta_grad_clip,
        linupper_delta=args.linupper_delta,
        linupper_r_start=args.linupper_r_start,
        linupper_r_end=args.linupper_r_end,
        linupper_schedule=args.linupper_schedule,
        linupper_burnout_steps=args.linupper_burnout_steps,
        linupper_eps=args.linupper_eps,
    )

    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    if args.eval_only:
        metrics = trainer.evaluate()
        eval_loss = metrics.get("eval_loss")
        print(f"[EvalOnly] split={args.eval_split} eval_loss={eval_loss}")
        _append_metrics(
            current_output_dir,
            {
                "step": 0,
                "epoch": None,
                "split": args.eval_split,
                "train_loss": None,
                "val_loss": eval_loss,
                "lr": None,
            },
        )
        return

    last_checkpoint = None
    if os.path.isdir(current_output_dir):
        try:
            last_checkpoint = get_last_checkpoint(current_output_dir)
        except Exception:
            pass

    if last_checkpoint and _is_full_trainer_checkpoint(last_checkpoint):
        print(f"Resuming trainer state from: {last_checkpoint}")
        trainer.train(resume_from_checkpoint=last_checkpoint)
    else:
        if last_checkpoint:
            print(f"Found checkpoint but missing trainer_state.json, skip trainer-state resume: {last_checkpoint}")
        trainer.train()

    final_save_path = f"{current_output_dir}_final"
    print(f"Saving final model to {final_save_path}...")
    trainer.save_model(final_save_path)
    tokenizer.save_pretrained(final_save_path)


if __name__ == "__main__":
    main()
