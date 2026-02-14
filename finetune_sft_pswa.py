import os
import sys
import gc

import argparse
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainerCallback,
    DataCollatorForLanguageModeling
)
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training, PeftModel
from transformers.trainer_utils import get_last_checkpoint
import json

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Union

# Runtime toggles (no CLI changes needed):
# - PSWA_SDP_PREF=1 enables SDP kernel preference hints (default: off for speed/compat).
# - PSWA_OOM_GUARD=1 enables the OOM-Guard retry/skip logic (default: on).
# - PSWA_ATTN_IMPL can set transformers attn_implementation, e.g. "sdpa" / "eager" (default: unset).
# - PSWA_BNB_COMPUTE_DTYPE can be "bf16" or "fp16" for QLoRA matmul compute (default: bf16).
# - PSWA_DEVICE_MAP can be:
#     - "auto" (default): let transformers/accelerate decide
#     - "gpu0": force everything onto cuda:0 (no CPU/disk offload)
ENABLE_SDP_KERNEL_PREF = os.environ.get("PSWA_SDP_PREF", "0") == "1"
ENABLE_OOM_GUARD = os.environ.get("PSWA_OOM_GUARD", "1") == "1"
FORCE_ATTN_IMPL = os.environ.get("PSWA_ATTN_IMPL", "").strip() or None
BNB_COMPUTE_DTYPE = os.environ.get("PSWA_BNB_COMPUTE_DTYPE", "bf16").strip().lower()
DEVICE_MAP_MODE = os.environ.get("PSWA_DEVICE_MAP", "auto").strip().lower() or "auto"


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
    # stable-ish ordering
    items = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return ", ".join([f"{k}:{v}" for k, v in items])


def _iter_regex_spans(text: str, pattern: str, group: int | None = None):
    """Yield (start, end) char spans for regex matches.

    If group is provided, yields that group's span; otherwise yields full match span.
    """
    if not isinstance(text, str) or not text:
        return
    for m in re.finditer(pattern, text, flags=re.DOTALL):
        try:
            if group is None:
                yield (m.start(), m.end())
            else:
                yield (m.start(group), m.end(group))
        except Exception:
            continue


def _iter_regex_spans_in_assistant(
    text: str,
    assistant_spans: List[tuple[int, int]],
    pattern: str,
    group: int | None = None,
):
    """Yield regex spans, but restricted to assistant spans when available."""
    if not isinstance(text, str) or not text:
        return
    if not assistant_spans:
        yield from _iter_regex_spans(text, pattern, group=group)
        return
    for span_start, span_end in assistant_spans:
        if span_end <= span_start:
            continue
        sub = text[span_start:span_end]
        for s0, s1 in _iter_regex_spans(sub, pattern, group=group) or []:
            yield (span_start + s0, span_start + s1)


def _apply_span_multiplier_to_tokens(
    token_weights: List[float],
    labels: List[int],
    offsets: List[Any],
    span_start: int,
    span_end: int,
    mult: float,
    max_token_weight: float,
    debug_categories: List[str] | None = None,
    debug_reasons: List[List[str]] | None = None,
    reason: str | None = None,
    set_category: str | None = None,
    max_reasons_per_token: int = 6,
):
    """Multiply token weights for tokens whose offset overlaps [span_start, span_end)."""
    if span_end <= span_start:
        return
    if mult == 1.0:
        return
    for idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_start is None or tok_end is None:
            continue
        # skip special tokens that often have (0, 0)
        if tok_end <= tok_start:
            continue
        if tok_start < span_end and tok_end > span_start:
            if labels[idx] != -100:
                token_weights[idx] = min(float(token_weights[idx]) * float(mult), float(max_token_weight))
                if debug_categories is not None and set_category:
                    debug_categories[idx] = set_category
                if debug_reasons is not None and reason:
                    lst = debug_reasons[idx]
                    if len(lst) < int(max_reasons_per_token):
                        lst.append(reason)


def _extract_violation_texts(violations: Any) -> str:
    """Flatten violations list (str/dict/other) into a single lowercase text blob."""
    if not isinstance(violations, list):
        return ""
    parts: List[str] = []
    for v in violations:
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, dict):
            # common keys
            for k in ("type", "name", "reason", "message", "detail", "constraint"):
                val = v.get(k)
                if isinstance(val, str) and val:
                    parts.append(val)
            # fallback: stringify dict
            if not parts or parts[-1] != str(v):
                try:
                    parts.append(json.dumps(v, ensure_ascii=False, default=_json_default_serializer))
                except Exception:
                    parts.append(str(v))
        else:
            parts.append(str(v))
    return "\n".join(parts).lower()


def _violation_categories_from_list(violations: Any) -> set[str]:
    """Map violations (typically a list of string codes) into coarse categories.

    This keeps the training pipeline robust when violations are strings like:
    - "energy_constraint"
    - "slew_constraint"
    - "storage_constraint"
    - "no_access_window" / "access_window"
    - "conflict" / "overlap"
    """
    cats: set[str] = set()
    if not isinstance(violations, list):
        return cats

    for v in violations:
        if isinstance(v, str):
            s = v.strip().lower()
        elif isinstance(v, dict):
            s = _extract_violation_texts([v])
        else:
            s = str(v).strip().lower()

        if not s:
            continue

        # ENERGY
        if any(k in s for k in ("energy", "battery", "soc")):
            cats.add("ENERGY")
        # STORAGE
        if any(k in s for k in ("storage", "memory", "buffer")):
            cats.add("STORAGE")
        # SLEW / ATTITUDE
        if any(k in s for k in ("slew", "attitude", "angle")):
            cats.add("SLEW")
        # TIME WINDOW
        if any(k in s for k in ("time", "window", "start", "end")):
            cats.add("TIME")
        # ACCESS
        if any(k in s for k in ("access", "no_access", "visibility", "no_window")):
            cats.add("ACCESS")
        # CONFLICT
        if any(k in s for k in ("conflict", "overlap", "collision")):
            cats.add("CONFLICT")

    if not cats and isinstance(violations, list) and len(violations) > 0:
        cats.add("UNKNOWN")
    return cats


def _format_compact_json(obj: Any, max_len: int = 500) -> str:
    try:
        s = json.dumps(obj, ensure_ascii=False, default=_json_default_serializer)
    except Exception:
        s = str(obj)
    s = s.replace("\n", " ")
    if max_len and len(s) > max_len:
        s = s[:max_len] + "..."
    return s
# ================= 主流程封装为 main() =================
class PhysicsDataCollator:
    """
    简单的 DataCollator，支持 loss_weight_mask 字段的 batch 拼接。
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        # features: List[Dict[str, Any]]
        # 注意：tokenizer.pad 期望的是“List[Dict]”，不要手动转成 dict-of-lists；否则可能不会正确 pad，
        # 进而在 convert_to_tensors 时因长度不一致报错。
        labels_list = [f.get("labels") for f in features]
        weights_list = [f.get("loss_weight_mask") for f in features]

        pad_features = []
        for f in features:
            item = {k: v for k, v in f.items() if k not in ("labels", "loss_weight_mask")}
            pad_features.append(item)

        batch = self.tokenizer.pad(
            pad_features,
            padding=True,
            return_tensors="pt",
        )

        max_len = int(batch["input_ids"].shape[1])

        # labels: padding positions should be ignored
        if any(l is not None for l in labels_list):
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

        # loss_weight_mask: padding positions should be 0.0 (do not contribute to loss)
        if any(w is not None for w in weights_list):
            padded_weights = []
            for w in weights_list:
                if w is None:
                    padded_weights.append([0.0] * max_len)
                    continue
                w = list(w)
                if len(w) > max_len:
                    w = w[:max_len]
                padded_weights.append(w + [0.0] * (max_len - len(w)))
            batch["loss_weight_mask"] = torch.tensor(padded_weights, dtype=torch.float32)

        return batch

class ExperimentLoggerCallback(TrainerCallback):
    """
    实时将训练指标写入独立的 JSONL 文件，确保即使进程中断数据也不丢失
    """
    def __init__(self, output_dir):
        self.log_file = os.path.join(output_dir, "experiment_metrics.jsonl")
        # 确保目录存在
        os.makedirs(output_dir, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            if (
                logs.get("loss", None) is None
                and logs.get("eval_loss", None) is None
                and logs.get("learning_rate", None) is None
            ):
                return
            # logs 是一个包含 loss, lr, epoch, step 的字典
            # 默认 logs 里的 'loss' 其实就是 Trainer 计算出来的 loss，也就是我们的 weighted_loss
            
            log_entry = {
                "step": state.global_step,
                "epoch": state.epoch,
                # 如果有 eval_loss 也会在这里被记录
                # Trainer 默认的 'loss' 就是我们在 compute_loss 里返回的 loss
                # 所以对于 PSWA 训练，这个 loss 已经是 weighted_loss 了
                "train_loss": logs.get("loss", None),
                "val_loss": logs.get("eval_loss", None),
                "lr": logs.get("learning_rate", None),
            }
            
            # 记录 Grad Norm (如果 args 里开启了 gradient norm 记录)
            # 这需要我们在 Trainer 中把 grad norm 塞进 logs，或者在这里很难拿到
            # 最简单的方法是在 TrainingArgs 里把 logging_strategy 设置好，
            # 只要 logs 里有，我们就记下来。通常 Trainer 只有在计算完后才会把 loss 放进 logs。
            
            # 追加写入
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

class ExitAfterEpochCallback(TrainerCallback):
    """
    每个 Epoch 结束后强制停止训练，以便外部脚本重启进程释放显存
    """
    def on_epoch_end(self, args, state, control, **kwargs):
        print(f"Epoch {state.epoch} completed. Interaction requested stop for restart.")
        control.should_training_stop = True


class CudaCleanupCallback(TrainerCallback):
    """Best-effort CUDA cache cleanup to reduce fragmentation-induced OOM near epoch boundaries."""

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

# --- 配置部分 ---

MODEL_PATH = "./Qwen3-8B"
# 新数据集路径
TRAIN_PATH = "./dataset/auto_balanced_samples.train.jsonl"
VAL_PATH = "./dataset/auto_balanced_samples.val.jsonl"
TEST_PATH = "./dataset/auto_balanced_samples.test.jsonl"

# 为了更快的验证（尤其是长序列 + QLoRA），这里固定只用验证集的一个子集来计算 eval_loss。
# 训练集不受影响；需要更严谨时可以把这个数改大或改成使用全量。
VAL_EVAL_SUBSET_SIZE = 200
OUTPUT_DIR = "./output/Qwen3-8B-sft-pswa"

# 默认对“所有 assistant turn（包含工具调用过程）”计算 loss。
# 如需只监督最终回答，用命令行参数 --final_answer_only。
DEFAULT_LABEL_ALL_ASSISTANT_TURNS = True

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
    """优先返回 output_dir 里的最新 checkpoint-*/ 或 output_dir 本身（若包含 adapter 文件）。"""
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


# PSWA 权重规则（可论文复现）
WEIGHT_RULES = [
    (r'"satellite"', 3.0),
    (r'"feasible"', 3.0),
    (r'"violations"', 4.0),
    (r'"status"', 4.0),
    (r'"start"', 2.0),
    (r'"end"', 2.0),
]

class PhysicsAwareTrainer(SFTTrainer):
    """
    修改 compute_loss，直接使用预计算好的 loss_weight_mask
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Reduction=none 才能手动加权
        self.loss_fct = nn.CrossEntropyLoss(reduction='none')
        self._warned_missing_mask = False
        self._oom_recovered_steps = 0
        self._oom_skipped_batches = 0

    @staticmethod
    def _is_cuda_oom_error(err: BaseException) -> bool:
        if isinstance(err, getattr(torch.cuda, "OutOfMemoryError", ())):
            return True
        msg = str(err).lower()
        return ("out of memory" in msg) or ("cuda" in msg and "oom" in msg)

    @staticmethod
    def _truncate_batch_to(inputs: Dict[str, Any], max_len: int) -> Dict[str, Any]:
        """Truncate sequence tensors in a batch dict to max_len (best-effort)."""
        if max_len is None:
            return inputs
        out: Dict[str, Any] = dict(inputs)
        for key in ("input_ids", "attention_mask", "labels", "loss_weight_mask", "position_ids", "token_type_ids"):
            val = out.get(key)
            if not isinstance(val, torch.Tensor):
                continue
            if val.ndim == 2:
                out[key] = val[:, :max_len]
            elif val.ndim == 1:
                out[key] = val[:max_len]
        return out

    def _oom_recover(self):
        try:
            if hasattr(self, "model") and self.model is not None:
                try:
                    self.model.zero_grad(set_to_none=True)
                except Exception:
                    self.model.zero_grad()
        except Exception:
            pass
        try:
            if getattr(self, "optimizer", None) is not None:
                try:
                    self.optimizer.zero_grad(set_to_none=True)
                except Exception:
                    self.optimizer.zero_grad()
        except Exception:
            pass

        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        gc.collect()

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Make training robust to rare OOM spikes by truncating the current batch and retrying."""
        if not ENABLE_OOM_GUARD:
            try:
                return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
            except TypeError:
                return super().training_step(model, inputs)

        input_ids = inputs.get("input_ids")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            try:
                return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
            except TypeError:
                return super().training_step(model, inputs)

        seq_len = int(input_ids.shape[1])
        # Retry lengths (keep as much as possible; only shrink on OOM)
        retry_lens = [seq_len]
        for delta in (64, 128, 192, 256, 320, 384, 448, 512):
            cand = seq_len - int(delta)
            if cand >= 256:
                retry_lens.append(cand)
        if 256 not in retry_lens:
            retry_lens.append(256)

        last_err = None
        for L in retry_lens:
            try:
                attempt_inputs = self._truncate_batch_to(inputs, L) if L != seq_len else dict(inputs)
                try:
                    out = super().training_step(model, attempt_inputs, num_items_in_batch=num_items_in_batch)
                except TypeError:
                    out = super().training_step(model, attempt_inputs)

                if last_err is not None:
                    self._oom_recovered_steps += 1
                    # Avoid spamming logs; show first few and then every 50.
                    if self._oom_recovered_steps <= 3 or (self._oom_recovered_steps % 50 == 0):
                        print(f"[OOM-Guard] Recovered a step by truncating seq_len {seq_len} -> {L} (recovered_steps={self._oom_recovered_steps})")
                return out
            except RuntimeError as e:
                if not self._is_cuda_oom_error(e):
                    raise
                last_err = e
                self._oom_recover()
                continue

        # As a last resort, skip this batch rather than crashing the whole run.
        if last_err is not None:
            self._oom_skipped_batches += 1
            print(f"[OOM-Guard] Skipping a batch after retries due to CUDA OOM: {last_err}")
        device = input_ids.device if isinstance(input_ids, torch.Tensor) else getattr(self.args, "device", None)
        return torch.tensor(0.0, device=device)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Make evaluation robust to rare OOM spikes by truncating the current batch and retrying."""
        if not ENABLE_OOM_GUARD:
            return super().prediction_step(
                model,
                inputs,
                prediction_loss_only=prediction_loss_only,
                ignore_keys=ignore_keys,
            )

        input_ids = inputs.get("input_ids")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            return super().prediction_step(
                model,
                inputs,
                prediction_loss_only=prediction_loss_only,
                ignore_keys=ignore_keys,
            )

        seq_len = int(input_ids.shape[1])
        retry_lens = [seq_len]
        for delta in (64, 128, 192, 256, 320, 384, 448, 512):
            cand = seq_len - int(delta)
            if cand >= 256:
                retry_lens.append(cand)
        if 256 not in retry_lens:
            retry_lens.append(256)

        last_err = None
        for L in retry_lens:
            try:
                attempt_inputs = self._truncate_batch_to(inputs, L) if L != seq_len else dict(inputs)
                out = super().prediction_step(
                    model,
                    attempt_inputs,
                    prediction_loss_only=prediction_loss_only,
                    ignore_keys=ignore_keys,
                )
                if last_err is not None:
                    self._oom_recovered_steps += 1
                    if self._oom_recovered_steps <= 3 or (self._oom_recovered_steps % 50 == 0):
                        print(f"[OOM-Guard] Recovered an eval step by truncating seq_len {seq_len} -> {L} (recovered_steps={self._oom_recovered_steps})")
                return out
            except RuntimeError as e:
                if not self._is_cuda_oom_error(e):
                    raise
                last_err = e
                self._oom_recover()
                continue

        if last_err is not None:
            self._oom_skipped_batches += 1
            print(f"[OOM-Guard] Skipping an eval batch after retries due to CUDA OOM: {last_err}")
        device = input_ids.device
        return torch.tensor(0.0, device=device), None, None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss_weight_mask = inputs.pop("loss_weight_mask", None)
        if loss_weight_mask is None and not self._warned_missing_mask:
            self._warned_missing_mask = True
            print(
                "[WARN] loss_weight_mask is missing in a batch. PSWA token-weighting is NOT applied for that batch. "
                "If you didn't expect this, check dataset preprocessing output and keep remove_unused_columns=False."
            )
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        # shift so that tokens < n predict n
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        if loss_weight_mask is not None:
            if isinstance(loss_weight_mask, torch.Tensor):
                shift_weights = loss_weight_mask.to(device=shift_labels.device, dtype=torch.float32)
            else:
                shift_weights = torch.tensor(loss_weight_mask, device=shift_labels.device, dtype=torch.float32)
            if shift_weights.ndim == 2:
                shift_weights = shift_weights[..., 1:]
            else:
                shift_weights = shift_weights[1:]
        else:
            shift_weights = torch.ones_like(shift_labels, dtype=torch.float32)
        loss = self.loss_fct(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        )
        loss = loss * shift_weights.reshape(-1)
        loss = loss.sum() / shift_weights.sum().clamp_min(1.0)
        if return_outputs:
            return loss, outputs
        return loss

# ================= 主流程封装为 main() =================
def main():
    import re
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument(
        '--max_steps',
        type=int,
        default=None,
        help=(
            'If set (>0), override epoch-based training and stop after this many optimizer steps. '
            'Useful for quick smoke runs without changing --epochs.'
        ),
    )
    parser.add_argument(
        '--eval_only',
        action='store_true',
        help='Only run evaluation (no training).'
    )
    parser.add_argument(
        '--eval_split',
        type=str,
        default='test',
        choices=['val', 'test'],
        help='Which split to evaluate when --eval_only is set.'
    )
    parser.add_argument(
        '--eval_max_samples',
        type=int,
        default=0,
        help='Max samples to evaluate when --eval_only is set (0 = all).'
    )
    parser.add_argument('--data_ratio', type=float, default=1.0)
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    parser.add_argument('--step_mode', action='store_true')
    parser.add_argument('--max_length', type=int, default=2048)
    parser.add_argument('--per_device_train_batch_size', type=int, default=1)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=16)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument(
        '--optim',
        type=str,
        default='paged_adamw_8bit',
        choices=['paged_adamw_8bit', 'paged_adamw_32bit', 'adamw_torch'],
        help='Optimizer to use. Recommended for QLoRA: paged_adamw_8bit.'
    )
    parser.add_argument(
        '--lr_scheduler_type',
        type=str,
        default='cosine',
        choices=['linear', 'cosine', 'cosine_with_restarts', 'polynomial', 'constant', 'constant_with_warmup'],
        help='Learning rate scheduler type.'
    )
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--max_grad_norm', type=float, default=0.3)
    parser.add_argument('--dataloader_num_workers', type=int, default=0 if os.name == 'nt' else 4)
    parser.add_argument('--num_proc_train', type=int, default=1 if os.name == 'nt' else 4)
    parser.add_argument('--num_proc_val', type=int, default=1 if os.name == 'nt' else 2)
    parser.add_argument('--no_gradient_checkpointing', action='store_true')
    parser.add_argument(
        '--disable_tqdm',
        action='store_true',
        help='Disable tqdm progress bars (force off). Default: show progress bars.'
    )

    parser.add_argument(
        '--pswa_mode',
        type=str,
        default='paper',
        choices=['paper', 'legacy'],
        help=(
            "Token-weighting mode. 'paper' approximates w_i=f_c(t_i)*f_s(t_i,S) with per-sample normalization; "
            "'legacy' keeps the previous sample-level multiplier + key-regex boosts."
        ),
    )
    parser.add_argument(
        '--no_pswa_normalize',
        action='store_true',
        help='Disable per-sample token-weight normalization (paper mode).'
    )

    parser.add_argument(
        '--debug_pswa_weights_only',
        action='store_true',
        help='Debug: print PSWA token weights for a single sample and exit (no preprocessing/training).'
    )
    parser.add_argument(
        '--debug_pswa_split',
        type=str,
        default='train',
        choices=['train', 'val'],
        help='Which split to use for --debug_pswa_weights_only.'
    )
    parser.add_argument(
        '--debug_pswa_sample_idx',
        type=int,
        default=0,
        help='Sample index within the chosen split for --debug_pswa_weights_only.'
    )
    parser.add_argument(
        '--debug_pswa_topk',
        type=int,
        default=80,
        help='Top-k supervised tokens to print by descending weight.'
    )

    parser.add_argument(
        '--length_stats_only',
        action='store_true',
        help='Only print token length statistics (percentiles + truncation ratio under --max_length) and exit.'
    )
    parser.add_argument(
        '--length_stats_max_samples',
        type=int,
        default=5000,
        help='Max samples per split for length stats (0 = use all). Default: 5000.'
    )
    parser.add_argument(
        '--length_stats_split',
        type=str,
        default='both',
        choices=['train', 'val', 'both'],
        help='Which split(s) to compute length stats for.'
    )

    parser.add_argument('--lora_r', type=int, default=64)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.05)
    parser.add_argument(
        '--qlora',
        action='store_true',
        help='Enable QLoRA: load base model in 4-bit (bitsandbytes) and train LoRA adapters.'
    )
    parser.add_argument('--bnb_4bit_quant_type', type=str, default='nf4', choices=['nf4', 'fp4'])
    parser.add_argument('--bnb_4bit_double_quant', action='store_true', default=True)
    parser.set_defaults(label_all_assistant_turns=DEFAULT_LABEL_ALL_ASSISTANT_TURNS)
    parser.add_argument(
        '--label_all_assistant_turns',
        dest='label_all_assistant_turns',
        action='store_true',
        help='Compute loss on all assistant turns (incl. tool-call JSON). Default: enabled.'
    )
    parser.add_argument(
        '--final_answer_only',
        dest='label_all_assistant_turns',
        action='store_false',
        help='Only compute loss on the final assistant answer (recommended for final-answer-only evaluation).' 
    )
    args = parser.parse_args()

    current_output_dir = args.output_dir

    print(f"=== Experiment Config ===")
    print(f"Data Ratio: {args.data_ratio * 100}%")
    print(f"Output Dir: {current_output_dir}")
    print(f"Target Epochs: {args.epochs}")
    if args.max_steps is not None:
        print(f"Max Steps: {args.max_steps}")
    if args.eval_only:
        print(f"Eval Only: True  Split: {args.eval_split}  MaxSamples: {args.eval_max_samples}")
    print(f"Label All Assistant Turns: {args.label_all_assistant_turns}")
    print(f"Max Length: {args.max_length}")
    print(f"Batch Size: {args.per_device_train_batch_size}  Grad Accum: {args.gradient_accumulation_steps}")
    print(f"LR: {args.learning_rate}")
    print(f"Optim: {args.optim}  Scheduler: {args.lr_scheduler_type}  Warmup: {args.warmup_steps}  MaxGradNorm: {args.max_grad_norm}")
    print(f"Num Proc (train/val): {args.num_proc_train}/{args.num_proc_val}")
    print(f"Grad Checkpointing: {not args.no_gradient_checkpointing}")
    print(f"QLoRA (4bit): {args.qlora}")
    print(f"PSWA Mode: {args.pswa_mode}  Normalize: {not args.no_pswa_normalize}")
    print(f"=========================")

    # 尽量使用更省显存的 SDPA kernel（Flash / Mem-Efficient），减少长序列下的峰值显存。
    # 不同 torch 版本 API 不同，这里 best-effort，不支持就忽略。
    if ENABLE_SDP_KERNEL_PREF and torch.cuda.is_available():
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            # 不要强行禁用 math：当 flash/mem_efficient 不可用时需要回退到 math。
            torch.backends.cuda.enable_math_sdp(True)
            print("SDP kernel preference: flash+mem_efficient enabled (math fallback allowed)")
        except Exception:
            pass

    # 加载 Tokenizer
    print(f"Loading tokenizer from {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载数据及预处理
    print("Loading train/val/test datasets...")
    train_raw = load_dataset("json", data_files=TRAIN_PATH, split="train")
    val_raw_full = load_dataset("json", data_files=VAL_PATH, split="train")
    test_raw = load_dataset("json", data_files=TEST_PATH, split="train")

    val_raw_for_eval = val_raw_full
    if VAL_EVAL_SUBSET_SIZE and len(val_raw_full) > int(VAL_EVAL_SUBSET_SIZE):
        n = int(VAL_EVAL_SUBSET_SIZE)
        val_raw_for_eval = val_raw_full.shuffle(seed=42).select(range(n))
        print(f"Subsampling val for eval_loss: {len(val_raw_full)} -> {len(val_raw_for_eval)} samples")
    else:
        print(f"Using full val for eval_loss: {len(val_raw_for_eval)} samples")

    # --- 数据切分 (Scaling Law 关键步骤) ---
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

    if args.debug_pswa_weights_only:
        split = (args.debug_pswa_split or "train").strip().lower()
        ds = train_data if split == "train" else val_raw_full
        idx = int(args.debug_pswa_sample_idx)
        if idx < 0 or idx >= len(ds):
            raise ValueError(f"debug_pswa_sample_idx out of range: {idx} (len={len(ds)} split={split})")
        ex = ds[idx]

        out = preprocess_and_weight(
            ex,
            tokenizer,
            label_all_assistant_turns=args.label_all_assistant_turns,
            max_length=args.max_length,
            pswa_mode=args.pswa_mode,
            pswa_normalize=not args.no_pswa_normalize,
            return_debug=True,
        )

        input_ids = out.get("input_ids") or []
        weights = out.get("loss_weight_mask") or []
        labels = out.get("labels") or []
        chat_text = out.get("debug_chat_text") or ""
        offsets = out.get("debug_offsets") or []
        dbg = out.get("debug_state") or {}
        dbg_cats = out.get("debug_categories") or []
        dbg_reasons = out.get("debug_reasons") or []
        viols = dbg.get("violations")
        viol_cats = dbg.get("violation_categories")

        print("=== PSWA Weight Debug (no training) ===")
        print(f"Split: {split}  Idx: {idx}  MaxLen: {args.max_length}")
        print(f"PSWA Mode: {args.pswa_mode}  Normalize: {not args.no_pswa_normalize}")
        print(f"Feasible: {dbg.get('feasible')}  Violations: {_format_compact_json(viols)}")
        if viol_cats:
            print(f"Violation Categories: {viol_cats}")
        print(f"Checks: {_format_compact_json(dbg.get('checks'))}")
        print(f"State Mods: global_mod={dbg.get('global_mod')}  norm_scale={dbg.get('norm_scale')}")
        print(f"ChatTextLen(chars): {len(chat_text)}")

        sup = []
        w_sum = 0.0
        w_max = 0.0
        w_min = None
        for i in range(min(len(input_ids), len(weights), len(labels))):
            if labels[i] == -100:
                continue
            w = float(weights[i])
            sup.append((w, i))
            w_sum += w
            w_max = max(w_max, w)
            w_min = w if w_min is None else min(w_min, w)

        if not sup:
            print("No supervised tokens found (all labels are -100).")
            print("=== Done ===")
            return

        sup.sort(key=lambda x: (-x[0], x[1]))
        mean_w = w_sum / max(1, len(sup))
        print(f"SupervisedTokens: {len(sup)}  weight(min/mean/max)={w_min:.4f}/{mean_w:.4f}/{w_max:.4f}")

        topk = max(1, int(args.debug_pswa_topk))
        top = sup[:topk]
        tokens = tokenizer.convert_ids_to_tokens(input_ids)

        print(f"--- Top {len(top)} weighted tokens ---")
        for rank, (w, i) in enumerate(top, start=1):
            tok = tokens[i] if i < len(tokens) else str(input_ids[i])
            cat = dbg_cats[i] if i < len(dbg_cats) and dbg_cats[i] else ""
            rs = dbg_reasons[i] if i < len(dbg_reasons) else []
            rs_str = " | ".join(rs) if rs else ""
            frag = ""
            if i < len(offsets):
                ts, te = offsets[i]
                if isinstance(ts, int) and isinstance(te, int) and te > ts and te <= len(chat_text):
                    frag = chat_text[ts:te]
            frag = frag.replace("\n", "\\n")
            if len(frag) > 80:
                frag = frag[:80] + "..."
            print(
                f"#{rank:03d}  w={w:7.4f}  i={i:4d}  cat={cat!s:<8}  tok={tok!r}  frag={frag!r}"
                + (f"  reasons={rs_str}" if rs_str else "")
            )

        print("=== Done (no training) ===")
        return

    if args.length_stats_only:
        def _percentile_from_sorted(sorted_vals: List[int], q: float) -> float:
            if not sorted_vals:
                return float("nan")
            if q <= 0:
                return float(sorted_vals[0])
            if q >= 100:
                return float(sorted_vals[-1])
            k = (len(sorted_vals) - 1) * (q / 100.0)
            f = int(math.floor(k))
            c = int(math.ceil(k))
            if f == c:
                return float(sorted_vals[f])
            d0 = float(sorted_vals[f]) * (c - k)
            d1 = float(sorted_vals[c]) * (k - f)
            return d0 + d1

        def _render_chat_text_for_stats(ex: Dict[str, Any]) -> str:
            messages = extract_messages(ex)
            chat_text = None
            if messages:
                chat_text = build_chat_text_from_messages(tokenizer, messages)
                if not chat_text:
                    chat_text, _ = build_plain_text_from_messages(messages)
            if not chat_text:
                chat_text = extract_last_assistant_content(ex)
            if not isinstance(chat_text, str):
                chat_text = str(chat_text) if chat_text is not None else ""
            return chat_text

        def _print_length_stats(ds, split_name: str):
            max_samples = int(args.length_stats_max_samples)
            if max_samples > 0 and len(ds) > max_samples:
                ds = ds.shuffle(seed=42).select(range(max_samples))

            lengths: List[int] = []
            empty = 0
            for ex in ds:
                text = _render_chat_text_for_stats(ex)
                if not text.strip():
                    empty += 1
                    continue
                ids = tokenizer(text, add_special_tokens=True)["input_ids"]
                lengths.append(int(len(ids)))

            if not lengths:
                print(f"[LengthStats] {split_name}: no valid samples (empty={empty}).")
                return

            lengths.sort()
            n = len(lengths)
            mean_len = float(sum(lengths)) / float(n)
            max_len = int(lengths[-1])
            p = [
                _percentile_from_sorted(lengths, 50),
                _percentile_from_sorted(lengths, 75),
                _percentile_from_sorted(lengths, 90),
                _percentile_from_sorted(lengths, 95),
                _percentile_from_sorted(lengths, 99),
            ]
            trunc_ratio = 0.0
            if args.max_length:
                thr = int(args.max_length)
                trunc_ratio = float(sum(1 for x in lengths if x > thr)) / float(n)
            print(
                f"[LengthStats] {split_name}: n={n} (empty={empty}) | "
                f"mean={mean_len:.1f} max={max_len} | "
                f"p50={p[0]:.0f} p75={p[1]:.0f} p90={p[2]:.0f} p95={p[3]:.0f} p99={p[4]:.0f} | "
                f"truncate@{args.max_length}={trunc_ratio*100:.2f}%"
            )

        print("=== Length Stats Only ===")
        if args.length_stats_split in ("train", "both"):
            _print_length_stats(train_data, "train")
        if args.length_stats_split in ("val", "both"):
            _print_length_stats(val_raw_full, "val")
        print("=== Done (no training) ===")
        return

    if args.eval_only:
        split = (args.eval_split or "test").strip().lower()
        eval_raw = val_raw_full if split == "val" else test_raw

        max_eval = int(args.eval_max_samples)
        if max_eval > 0 and len(eval_raw) > max_eval:
            eval_raw = eval_raw.shuffle(seed=42).select(range(max_eval))
            print(f"Subsampling {split} for eval_only: -> {len(eval_raw)} samples")
        else:
            print(f"Using full {split} for eval_only: {len(eval_raw)} samples")

        print(f"Preprocessing {split} set (generating weight masks) for eval_only...")
        val_dataset = eval_raw.map(
            lambda x: preprocess_and_weight(
                x,
                tokenizer,
                label_all_assistant_turns=args.label_all_assistant_turns,
                max_length=args.max_length,
                pswa_mode=args.pswa_mode,
                pswa_normalize=not args.no_pswa_normalize,
            ),
            num_proc=args.num_proc_val,
            remove_columns=eval_raw.column_names,
            desc=f"Generating Physics Masks ({split})",
        )
        train_dataset = None
    else:
        print("Preprocessing train set (generating weight masks)...")
        train_dataset = train_data.map(
            lambda x: preprocess_and_weight(
                x,
                tokenizer,
                label_all_assistant_turns=args.label_all_assistant_turns,
                max_length=args.max_length,
                pswa_mode=args.pswa_mode,
                pswa_normalize=not args.no_pswa_normalize,
            ),
            num_proc=args.num_proc_train,
            remove_columns=train_data.column_names,
            desc="Generating Physics Masks (train)"
        )
        print("Preprocessing val set (generating weight masks)...")
        val_dataset = val_raw_for_eval.map(
            lambda x: preprocess_and_weight(
                x,
                tokenizer,
                label_all_assistant_turns=args.label_all_assistant_turns,
                max_length=args.max_length,
                pswa_mode=args.pswa_mode,
                pswa_normalize=not args.no_pswa_normalize,
            ),
            num_proc=args.num_proc_val,
            remove_columns=val_raw_for_eval.column_names,
            desc="Generating Physics Masks (val)"
        )
        # test_raw 只做推理时用，不需要预处理权重

    # 释放原始数据集对象，尽量降低 Windows 下的常驻内存占用（JSONL/Arrow 缓存可能很大）。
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
    try:
        del test_raw
    except Exception:
        pass
    gc.collect()

    # 加载模型
    if args.qlora:
        # bitsandbytes 版本过老会导致 4-bit 模型被 accelerate 调用 .to() 时直接报错
        try:
            import importlib.metadata as _ilm
            from packaging import version as _pkg_version

            bnb_ver = _ilm.version("bitsandbytes")
            if _pkg_version.parse(bnb_ver) < _pkg_version.parse("0.43.2"):
                raise RuntimeError(
                    f"bitsandbytes=={bnb_ver} is too old for 4-bit QLoRA on this transformers/accelerate stack. "
                    "Please run: `python -m pip install -U bitsandbytes>=0.43.2`"
                )
            print(f"bitsandbytes version: {bnb_ver}")
        except Exception as e:
            raise RuntimeError(f"QLoRA precheck failed: {e}")

        print("Loading model (4bit QLoRA, compute=BF16)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=bool(args.bnb_4bit_double_quant),
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        # 默认不强制 attn_implementation（保持较快/较兼容的默认路径）。
        # 如需强制，可设置环境变量 PSWA_ATTN_IMPL=sdpa 或 eager。
        resolved_device_map = _resolve_device_map(DEVICE_MAP_MODE)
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
        except TypeError:
            # older transformers may not accept attn_implementation
            model_kwargs.pop("attn_implementation", None)
            model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
        if hasattr(model, "config"):
            model.config.use_cache = False
        # k-bit 训练准备（含 norm cast + gradient checkpointing 支持）
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=not args.no_gradient_checkpointing,
        )

        # 诊断：确认是否真的 4bit 加载（如果不是，显存会高很多）
        is_4bit = bool(getattr(model, "is_loaded_in_4bit", False))
        is_8bit = bool(getattr(model, "is_loaded_in_8bit", False))
        print(f"Quantization loaded: 4bit={is_4bit}  8bit={is_8bit}")
        try:
            attn_impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
            if attn_impl:
                print(f"attn_implementation: {attn_impl}")
        except Exception:
            pass
        # 诊断：device_map 如果把部分层 offload 到 CPU，会导致系统内存暴涨 & 训练巨慢（20-30s/it 常见）。
        dm = getattr(model, "hf_device_map", None) or getattr(model, "_hf_device_map", None)
        if isinstance(dm, dict) and dm:
            summary = _summarize_device_map(dm)
            if summary:
                print(f"hf_device_map: {summary}")
            offloaded = any(str(v).lower().startswith("cpu") or str(v).lower().startswith("disk") for v in dm.values())
            if offloaded:
                print(
                    "[WARN] Some modules are offloaded to CPU/disk by device_map='auto'. "
                    "This can cause very high host RAM and much slower iterations. "
                    "If you want speed, try to ensure the whole model stays on GPU (no offload)."
                )
        if not is_4bit and not is_8bit:
            print(
                "[WARN] QLoRA enabled but model does not report 4bit/8bit loading. "
                "If GPU memory stays ~23GB, you may not actually be running 4-bit quantization."
            )
    else:
        print("Loading model (BF16)...")
        resolved_device_map = _resolve_device_map(DEVICE_MAP_MODE)
        print(f"device_map: {DEVICE_MAP_MODE} -> {resolved_device_map}")
        model_kwargs = dict(
            device_map=resolved_device_map,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        if FORCE_ATTN_IMPL:
            model_kwargs["attn_implementation"] = FORCE_ATTN_IMPL
        try:
            model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
        except TypeError:
            model_kwargs.pop("attn_implementation", None)
            model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
        if hasattr(model, "config"):
            model.config.use_cache = False
        if not args.no_gradient_checkpointing:
            model.gradient_checkpointing_enable()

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

    # 诊断：打印当前 CUDA 显存占用（reserved 可能高于 allocated，这是正常的缓存行为）
    if torch.cuda.is_available():
        try:
            alloc = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
            print(f"CUDA mem (GB): allocated={alloc:.2f} reserved={reserved:.2f}")
        except Exception:
            pass

    # LoRA
    lora_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=args.lora_dropout, bias="none", task_type=TaskType.CAUSAL_LM,
    )

    # 如果 output_dir 里存在旧 adapter，优先加载它（即使 trainer_state.json 不完整也能续权重）
    resume_adapter_dir = find_latest_adapter_dir(current_output_dir)
    if resume_adapter_dir:
        print(f"Loading existing LoRA adapter from: {resume_adapter_dir}")
        model = PeftModel.from_pretrained(model, resume_adapter_dir, is_trainable=True)
    else:
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 训练参数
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
        max_steps=(int(args.max_steps) if args.max_steps is not None else -1),
        logging_steps=5,
        eval_steps=None,
        save_strategy="epoch",
        save_total_limit=2,
        max_length=args.max_length,
        packing=False, 
        fp16=False, bf16=True,
        optim=args.optim,
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        disable_tqdm=bool(args.disable_tqdm),
    )

    # 关键：开启验证评估，否则不会产生 eval_loss（你的 ExperimentLogger 里 val_loss 就会一直是空）
    # transformers 在不同版本里字段名可能是 eval_strategy 或 evaluation_strategy。
    if val_dataset is not None:
        if hasattr(train_args, "eval_strategy"):
            setattr(train_args, "eval_strategy", "epoch")
        if hasattr(train_args, "evaluation_strategy"):
            setattr(train_args, "evaluation_strategy", "epoch")
        if hasattr(train_args, "do_eval"):
            setattr(train_args, "do_eval", True)

    # 使用自定义 Collator
    data_collator = PhysicsDataCollator(tokenizer=tokenizer)

    callbacks = []
    if args.step_mode:
        print("Enable Step Mode: Training will stop after current epoch to clear memory.")
        callbacks.append(ExitAfterEpochCallback())
    # --- 新增：实验数据记录器 ---
    callbacks.append(ExperimentLoggerCallback(current_output_dir))
    callbacks.append(CudaCleanupCallback())

    if args.eval_only:
        split = (args.eval_split or "test").strip().lower()
        print(f"=== Eval Only: evaluating split={split} and exiting ===")
        trainer = PhysicsAwareTrainer(
            model=model,
            train_dataset=(train_dataset if train_dataset is not None else val_dataset),
            eval_dataset=val_dataset,
            args=train_args,
            data_collator=data_collator,
            processing_class=tokenizer,
            callbacks=callbacks,
        )
        metrics = trainer.evaluate()
        print(f"[EvalOnly] split={split} eval_loss={metrics.get('eval_loss')}")
        return

    use_max_steps = args.max_steps is not None and int(args.max_steps) > 0
    if use_max_steps:
        print(f"Starting training with max_steps={int(args.max_steps)} (chunked-by-epoch disabled).")
        trainer = PhysicsAwareTrainer(
            model=model,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            args=train_args,
            data_collator=data_collator,
            processing_class=tokenizer,
            callbacks=callbacks,
        )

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

        print("Saving checkpoint after max_steps run...")
        trainer.save_model(current_output_dir)
        tokenizer.save_pretrained(current_output_dir)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    else:
        # 分批次微调参数（按 epoch 分块，减少 epoch 边界碎片化 OOM 风险）
        total_epochs = args.epochs
        num_chunks = 4
        chunk_epochs = total_epochs // num_chunks
        remainder = total_epochs % num_chunks

        print(f"Starting chunked training: {num_chunks} chunks, {chunk_epochs} epochs each, remainder {remainder}")
        epochs_run = 0
        for chunk in range(num_chunks):
            this_chunk_epochs = chunk_epochs + (1 if chunk < remainder else 0)
            if this_chunk_epochs == 0:
                continue
            print(f"\n=== Training chunk {chunk+1}/{num_chunks} ({this_chunk_epochs} epochs) ===")
            # 更新训练参数
            train_args.num_train_epochs = epochs_run + this_chunk_epochs
            trainer = PhysicsAwareTrainer(
                model=model,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                args=train_args,
                data_collator=data_collator,
                processing_class=tokenizer,
                callbacks=callbacks
            )
            # 自动断点续训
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
            epochs_run += this_chunk_epochs
            # 每批次后保存
            print(f"Saving checkpoint after chunk {chunk+1}...")
            trainer.save_model(current_output_dir)
            tokenizer.save_pretrained(current_output_dir)

            # 手动保存不会触发 Trainer 的 on_save，这里主动清一下缓存，减少碎片化导致的随机 OOM。
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    # 最终保存
    final_save_path = f"{current_output_dir}_final"
    print(f"Saving final model to {final_save_path}...")
    trainer.save_model(final_save_path)
    tokenizer.save_pretrained(final_save_path)

def extract_last_assistant_content(example):
    """自动提取最后一个 assistant 的 content"""
    if "messages" in example:
        for msg in reversed(example["messages"]):
            if msg.get("role") == "assistant" and "content" in msg:
                return msg["content"]
    # 兜底
    if "output" in example:
        return example["output"]
    if "text" in example:
        return example["text"]
    return ""

def extract_messages(example):
    msgs = example.get("messages")
    return msgs if isinstance(msgs, list) else None

def _json_default_serializer(obj):
    """用于 json.dumps(default=...)：尽量把复杂对象转成可读字符串。"""
    # datetime/date 等通常提供 isoformat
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

def normalize_messages_for_render(messages):
    """将数据集中不规范的 messages 归一化成至少包含 role/content 的结构。

    你的数据里 assistant 可能只有 function_call 没有 content；tool 里是 observation。
    这里把它们转成可渲染的 content 字符串，避免 chat template 报错。
    """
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
            # 旧式 function_call → 文本化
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
    """将多轮 messages 渲染为模型可训练的 chat template 文本。"""
    if not hasattr(tokenizer, "apply_chat_template"):
        # 兜底：退回到最后 assistant 内容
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
    """自定义渲染：把全对话上下文串成一个纯文本 prompt，并返回最后 assistant 的 span。

    返回：text, assistant_spans
    - assistant_spans 只标注“最后一个 assistant 的最终回答 content”对应区间
    """
    norm = normalize_messages_for_render(messages)
    if not norm:
        return None, []

    last_assistant_index = None
    for i in range(len(norm) - 1, -1, -1):
        if norm[i].get("role") == "assistant" and isinstance(norm[i].get("content"), str) and norm[i]["content"].strip():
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

def iter_assistant_spans_in_chat_text(chat_text):
    """尽力从渲染后的 chat_text 中找出 assistant 内容片段的字符区间。

    说明：不同模型 chat template 的标记不同；这里采用“最常见”的 Qwen/ChatML 样式：
    - <|im_start|>assistant\n ... <|im_end|>
    找不到时就返回空列表，退化为全忽略（训练样本会被过滤掉）。
    """
    spans = []
    if not isinstance(chat_text, str) or not chat_text:
        return spans
    # 常见 ChatML/Qwen 模式
    pattern = r"<\|im_start\|>assistant\s*\n(.*?)<\|im_end\|>"
    for m in re.finditer(pattern, chat_text, flags=re.DOTALL):
        spans.append((m.start(1), m.end(1)))
    return spans

def _safe_json_loads(maybe_json):
    if isinstance(maybe_json, dict):
        return maybe_json
    if not isinstance(maybe_json, str):
        return None
    try:
        return json.loads(maybe_json)
    except Exception:
        return None

def extract_validate_constraints_observation(example):
    """从 messages 中提取最后一次 validate_constraints 的 observation（dict）。"""
    messages = example.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in reversed(messages):
        if msg.get("role") == "tool" and msg.get("name") == "validate_constraints":
            obs = msg.get("observation")
            parsed = _safe_json_loads(obs)
            if isinstance(parsed, dict):
                return parsed
    return None

def extract_query_access_observation(example):
    """兜底：从 query_access_and_conflicts 提取 battery/soc 等（dict）。"""
    messages = example.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in reversed(messages):
        if msg.get("role") == "tool" and msg.get("name") == "query_access_and_conflicts":
            obs = msg.get("observation")
            parsed = _safe_json_loads(obs)
            if isinstance(parsed, dict):
                return parsed
    return None

def extract_physics_observation(example):
    """统一抽取物理观测：优先 validate_constraints，其次顶层 observation，最后 query_access_and_conflicts。"""
    obs = extract_validate_constraints_observation(example)
    if isinstance(obs, dict):
        return obs
    if "observation" in example:
        obs = _safe_json_loads(example.get("observation"))
        if isinstance(obs, dict):
            return obs
    obs = extract_query_access_observation(example)
    if isinstance(obs, dict):
        return obs
    return None

def preprocess_and_weight(
    example,
    tokenizer,
    label_all_assistant_turns: bool = DEFAULT_LABEL_ALL_ASSISTANT_TURNS,
    max_length: int = 2048,
    pswa_mode: str = 'paper',
    pswa_normalize: bool = True,
    return_debug: bool = False,
):
    """
    预处理函数：Tokenize + 规则加权生成 Mask
    """
    messages = extract_messages(example)
    chat_text = None
    assistant_spans = []
    if messages:
        # 优先使用 chat template（更贴近模型预训练格式），失败则退回自定义渲染
        chat_text = build_chat_text_from_messages(tokenizer, messages)
        if chat_text:
            assistant_spans = iter_assistant_spans_in_chat_text(chat_text)
        if not chat_text or not assistant_spans:
            chat_text, assistant_spans = build_plain_text_from_messages(messages)

    if assistant_spans and not label_all_assistant_turns:
        assistant_spans = [assistant_spans[-1]]

    if not chat_text:
        # fallback: 旧数据格式
        chat_text = extract_last_assistant_content(example)
        assistant_spans = [(0, len(chat_text))] if isinstance(chat_text, str) else []
    if not isinstance(chat_text, str):
        chat_text = str(chat_text) if chat_text is not None else ""
    if not chat_text.strip():
        return {
            "input_ids": [],
            "attention_mask": [],
            "loss_weight_mask": [],
            "labels": []
        }
    encoding = tokenizer(chat_text, return_offsets_mapping=True, add_special_tokens=True)
    input_ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]
    token_weights = [0.0] * len(input_ids)
    labels = [-100] * len(input_ids)

    debug_categories = None
    debug_reasons = None
    if return_debug:
        debug_categories = [""] * len(input_ids)
        debug_reasons = [[] for _ in range(len(input_ids))]

    # 只在 assistant 内容区间计算 loss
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
                token_weights[i] = 1.0
                if debug_categories is not None:
                    debug_categories[i] = "SUP"
                break

    # ====== PSWA: paper-style token weighting (w_i = f_c(t_i) * f_s(t_i, S)) ======
    # S is extracted from validate_constraints observation.
    obs = extract_physics_observation(example)
    checks = obs.get("checks") if isinstance(obs, dict) else None
    if not isinstance(checks, dict):
        checks = {}

    feasible = obs.get("feasible") if isinstance(obs, dict) else None
    violations = obs.get("violations") if isinstance(obs, dict) else None
    if not isinstance(violations, list):
        violations = []

    soc = checks.get("soc")
    if soc is None and isinstance(obs, dict):
        soc = obs.get("soc")
    energy_ok = checks.get("energy_ok")
    storage_ok = checks.get("storage_ok")
    slew_ok = checks.get("slew_ok")
    slew_required_deg = checks.get("slew_required_deg")
    slew_max_deg = checks.get("slew_max_deg")

    MAX_TOKEN_WEIGHT = 50.0

    pswa_mode = (pswa_mode or "paper").strip().lower()
    if pswa_mode not in ("paper", "legacy"):
        pswa_mode = "paper"

    if pswa_mode == "legacy":
        # --- Legacy behavior: sample-level multiplier + key-regex boosts ---
        w_soc = 1.0
        if soc is not None:
            try:
                soc_f = float(soc)
                if soc_f < 0.3:
                    w_soc = math.exp(1.0 - soc_f)
            except Exception:
                w_soc = 1.0

        w_slew = 1.0
        if slew_ok is False or slew_ok == 0:
            w_slew = 2.5
        else:
            try:
                if slew_required_deg is not None and slew_max_deg is not None:
                    req = float(slew_required_deg)
                    mx = float(slew_max_deg)
                    if mx > 0 and req / mx >= 0.9:
                        w_slew = 1.2
            except Exception:
                pass

        w_feasible = 1.0
        if feasible is False or feasible == 0:
            w_feasible = 3.0

        w_energy = 2.0 if (energy_ok is False or energy_ok == 0) else 1.0
        w_storage = 1.5 if (storage_ok is False or storage_ok == 0) else 1.0
        w_viol = 1.0 + 0.3 * float(len(violations))

        w_total = w_soc * w_slew * w_feasible * w_energy * w_storage * w_viol
        for i in range(len(token_weights)):
            if labels[i] != -100:
                token_weights[i] = min(float(token_weights[i]) * float(w_total), MAX_TOKEN_WEIGHT)

        KEY_TOKEN_RULES = [
            (r'"feasible"\s*:\s*(true|false|null)', 2.0),
            (r'"violations"\s*:\s*\[', 2.5),
            (r'"decision_tag"\s*:\s*"', 1.4),
            (r'"checks"\s*:\s*\{', 1.2),
            (r'"soc"\s*:\s*[0-9\.]+', 1.6),
            (r'"energy_ok"\s*:\s*(true|false)', 1.8),
            (r'"storage_ok"\s*:\s*(true|false)', 1.4),
            (r'"slew_ok"\s*:\s*(true|false)', 1.8),
            (r'"slew_required_deg"\s*:\s*[0-9\.]+', 1.4),
            (r'"slew_max_deg"\s*:\s*[0-9\.]+', 1.2),
        ]
        for rule, mult in KEY_TOKEN_RULES:
            for s0, s1 in _iter_regex_spans_in_assistant(chat_text, assistant_spans, rule, group=None) or []:
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    mult,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason=f"legacy:key_rule*{mult}",
                )
    else:
        # --- Paper-style behavior: token-level base weights (f_c) + token-level state modulation (f_s) ---
        # f_c: category priors (approx. via field/value span matching)
        BASE_PHYSICAL = 1.6
        BASE_TIME = 1.15
        BASE_LOGICAL = 1.3
        BASE_GENERAL = 1.0

        # Start from base=1 on supervised tokens, 0 otherwise
        for i in range(len(token_weights)):
            if labels[i] != -100:
                token_weights[i] = BASE_GENERAL
                if debug_categories is not None:
                    debug_categories[i] = "GENERAL"
                if debug_reasons is not None:
                    debug_reasons[i].append(f"base:GENERAL={BASE_GENERAL}")

        # PHYSICAL spans: numeric physical quantities (SOC/angles/etc.)
        physical_value_rules = [
            # group(1) spans the numeric value
            (r'"soc"\s*:\s*([0-9]+(?:\.[0-9]+)?)', BASE_PHYSICAL, 1),
            (r'"slew_required_deg"\s*:\s*([0-9]+(?:\.[0-9]+)?)', BASE_PHYSICAL, 1),
            (r'"slew_max_deg"\s*:\s*([0-9]+(?:\.[0-9]+)?)', BASE_PHYSICAL, 1),
        ]
        for rule, mult, grp in physical_value_rules:
            for s0, s1 in _iter_regex_spans_in_assistant(chat_text, assistant_spans, rule, group=grp) or []:
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    mult,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason=f"f_c:PHYSICAL*{mult}",
                    set_category="PHYSICAL",
                )

        # TIME spans: time window values are important, but should not dominate unless time-related failures occur.
        time_value_rules = [
            (r'"start"\s*:\s*"([^"]+)"', BASE_TIME, 1),
            (r'"end"\s*:\s*"([^"]+)"', BASE_TIME, 1),
        ]
        for rule, mult, grp in time_value_rules:
            for s0, s1 in _iter_regex_spans_in_assistant(chat_text, assistant_spans, rule, group=grp) or []:
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    mult,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason=f"f_c:TIME*{mult}",
                    set_category="TIME",
                )

        # LOGICAL spans: feasibility / ok flags / violations markers
        logical_rules = [
            (r'"feasible"\s*:\s*(true|false|null)', BASE_LOGICAL, None),
            (r'"energy_ok"\s*:\s*(true|false|null)', BASE_LOGICAL, None),
            (r'"storage_ok"\s*:\s*(true|false|null)', BASE_LOGICAL, None),
            (r'"slew_ok"\s*:\s*(true|false|null)', BASE_LOGICAL, None),
            (r'"violations"\s*:\s*\[', BASE_LOGICAL, None),
            (r'"status"\s*:\s*"', BASE_LOGICAL, None),
            # decision_tag: prefer weighting the VALUE span
            (r'"decision_tag"\s*:\s*"([^"]+)"', BASE_LOGICAL, 1),
            # fallback: key marker (in case value is not quoted)
            (r'"decision_tag"\s*:\s*"', BASE_LOGICAL, None),
        ]
        for rule, mult, grp in logical_rules:
            for s0, s1 in _iter_regex_spans_in_assistant(chat_text, assistant_spans, rule, group=grp) or []:
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    mult,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason=f"f_c:LOGICAL*{mult}",
                    set_category="LOGICAL",
                )

        # violations list elements: weight each quoted entry VALUE (e.g., "energy_fail")
        for vs0, vs1 in _iter_regex_spans_in_assistant(
            chat_text,
            assistant_spans,
            r'"violations"\s*:\s*\[([^\]]*)\]',
            group=1,
        ) or []:
            inner = chat_text[vs0:vs1]
            # Find quoted strings within the list
            for m in re.finditer(r'"([^"]+)"', inner):
                s0 = vs0 + m.start(1)
                s1 = vs0 + m.end(1)
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    BASE_LOGICAL,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason=f"f_c:VIOL_VALUE*{BASE_LOGICAL}",
                    set_category="LOGICAL",
                )

        # f_s: state modulation (1 + Δ), applied primarily to PHYSICAL/LOGICAL related spans.
        # 1) Global modulation strength based on (in)feasibility and number of violations
        is_infeasible = (feasible is False) or (feasible == 0)
        viol_count = int(len(violations))
        global_mod = 1.0
        if is_infeasible:
            global_mod *= 1.15
        if viol_count > 0:
            global_mod *= (1.0 + min(0.05 * float(viol_count), 0.25))

        # Apply a light global_mod only to already-weighted (supervised) tokens to keep signal consistent.
        if global_mod != 1.0:
            for i in range(len(token_weights)):
                if labels[i] != -100:
                    token_weights[i] = min(float(token_weights[i]) * float(global_mod), MAX_TOKEN_WEIGHT)
        debug_global_mod = float(global_mod)

        # 2) Constraint-specific modulation: boost tokens related to failed constraints.
        if energy_ok is False or energy_ok == 0:
            for s0, s1 in _iter_regex_spans_in_assistant(
                chat_text,
                assistant_spans,
                r'"energy_ok"\s*:\s*(true|false|null)',
                group=None,
            ) or []:
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    1.6,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason="f_s:energy_ok_failed*1.6",
                    set_category="LOGICAL",
                )
            for s0, s1 in _iter_regex_spans_in_assistant(
                chat_text,
                assistant_spans,
                r'"soc"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
                group=1,
            ) or []:
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    1.25,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason="f_s:energy_ok_failed_soc*1.25",
                    set_category="PHYSICAL",
                )

        if storage_ok is False or storage_ok == 0:
            for s0, s1 in _iter_regex_spans_in_assistant(
                chat_text,
                assistant_spans,
                r'"storage_ok"\s*:\s*(true|false|null)',
                group=None,
            ) or []:
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    1.4,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason="f_s:storage_ok_failed*1.4",
                    set_category="LOGICAL",
                )

        if slew_ok is False or slew_ok == 0:
            for s0, s1 in _iter_regex_spans_in_assistant(
                chat_text,
                assistant_spans,
                r'"slew_ok"\s*:\s*(true|false|null)',
                group=None,
            ) or []:
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    1.6,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason="f_s:slew_ok_failed*1.6",
                    set_category="LOGICAL",
                )
            for s0, s1 in _iter_regex_spans_in_assistant(
                chat_text,
                assistant_spans,
                r'"slew_required_deg"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
                group=1,
            ) or []:
                _apply_span_multiplier_to_tokens(
                    token_weights,
                    labels,
                    offsets,
                    s0,
                    s1,
                    1.25,
                    MAX_TOKEN_WEIGHT,
                    debug_categories=debug_categories,
                    debug_reasons=debug_reasons,
                    reason="f_s:slew_ok_failed_req*1.25",
                    set_category="PHYSICAL",
                )

        # 3) Continuous sensitivity for low SOC (boost only the SOC numeric tokens, bounded)
        if soc is not None:
            try:
                soc_f = float(soc)
                if soc_f < 0.3:
                    soc_mult = float(min(math.exp(1.0 - soc_f), 3.0))
                    for s0, s1 in _iter_regex_spans_in_assistant(
                        chat_text,
                        assistant_spans,
                        r'"soc"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
                        group=1,
                    ) or []:
                        _apply_span_multiplier_to_tokens(
                            token_weights,
                            labels,
                            offsets,
                            s0,
                            s1,
                            soc_mult,
                            MAX_TOKEN_WEIGHT,
                            debug_categories=debug_categories,
                            debug_reasons=debug_reasons,
                            reason=f"f_s:soc_low*{soc_mult:.3f}",
                            set_category="PHYSICAL",
                        )
            except Exception:
                pass

        # 4) If violations hint a specific failure type, boost related fields.
        viol_cats = _violation_categories_from_list(violations)
        if viol_cats:
            # time-window/access/conflict → emphasize time window fields
            if any(c in viol_cats for c in ("TIME", "ACCESS", "CONFLICT")):
                for s0, s1 in _iter_regex_spans_in_assistant(
                    chat_text,
                    assistant_spans,
                    r'"start"\s*:\s*"([^"]+)"',
                    group=1,
                ) or []:
                    _apply_span_multiplier_to_tokens(
                        token_weights,
                        labels,
                        offsets,
                        s0,
                        s1,
                        1.45,
                        MAX_TOKEN_WEIGHT,
                        debug_categories=debug_categories,
                        debug_reasons=debug_reasons,
                        reason="f_s:time_related*1.45",
                        set_category="TIME",
                    )
                for s0, s1 in _iter_regex_spans_in_assistant(
                    chat_text,
                    assistant_spans,
                    r'"end"\s*:\s*"([^"]+)"',
                    group=1,
                ) or []:
                    _apply_span_multiplier_to_tokens(
                        token_weights,
                        labels,
                        offsets,
                        s0,
                        s1,
                        1.45,
                        MAX_TOKEN_WEIGHT,
                        debug_categories=debug_categories,
                        debug_reasons=debug_reasons,
                        reason="f_s:time_related*1.45",
                        set_category="TIME",
                    )

            # energy → emphasize soc + energy_ok
            if "ENERGY" in viol_cats:
                for s0, s1 in _iter_regex_spans_in_assistant(
                    chat_text,
                    assistant_spans,
                    r'"energy_ok"\s*:\s*(true|false|null)',
                    group=None,
                ) or []:
                    _apply_span_multiplier_to_tokens(
                        token_weights,
                        labels,
                        offsets,
                        s0,
                        s1,
                        1.25,
                        MAX_TOKEN_WEIGHT,
                        debug_categories=debug_categories,
                        debug_reasons=debug_reasons,
                        reason="f_s:viol_cat=ENERGY*1.25",
                        set_category="LOGICAL",
                    )
                for s0, s1 in _iter_regex_spans_in_assistant(
                    chat_text,
                    assistant_spans,
                    r'"soc"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
                    group=1,
                ) or []:
                    _apply_span_multiplier_to_tokens(
                        token_weights,
                        labels,
                        offsets,
                        s0,
                        s1,
                        1.25,
                        MAX_TOKEN_WEIGHT,
                        debug_categories=debug_categories,
                        debug_reasons=debug_reasons,
                        reason="f_s:viol_cat=ENERGY_soc*1.25",
                        set_category="PHYSICAL",
                    )

            # storage → emphasize storage_ok
            if "STORAGE" in viol_cats:
                for s0, s1 in _iter_regex_spans_in_assistant(
                    chat_text,
                    assistant_spans,
                    r'"storage_ok"\s*:\s*(true|false|null)',
                    group=None,
                ) or []:
                    _apply_span_multiplier_to_tokens(
                        token_weights,
                        labels,
                        offsets,
                        s0,
                        s1,
                        1.15,
                        MAX_TOKEN_WEIGHT,
                        debug_categories=debug_categories,
                        debug_reasons=debug_reasons,
                        reason="f_s:viol_cat=STORAGE*1.15",
                        set_category="LOGICAL",
                    )

            # slew/attitude → emphasize slew_required + slew_ok
            if "SLEW" in viol_cats:
                for s0, s1 in _iter_regex_spans_in_assistant(
                    chat_text,
                    assistant_spans,
                    r'"slew_ok"\s*:\s*(true|false|null)',
                    group=None,
                ) or []:
                    _apply_span_multiplier_to_tokens(
                        token_weights,
                        labels,
                        offsets,
                        s0,
                        s1,
                        1.15,
                        MAX_TOKEN_WEIGHT,
                        debug_categories=debug_categories,
                        debug_reasons=debug_reasons,
                        reason="f_s:viol_cat=SLEW*1.15",
                        set_category="LOGICAL",
                    )
                for s0, s1 in _iter_regex_spans_in_assistant(
                    chat_text,
                    assistant_spans,
                    r'"slew_required_deg"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
                    group=1,
                ) or []:
                    _apply_span_multiplier_to_tokens(
                        token_weights,
                        labels,
                        offsets,
                        s0,
                        s1,
                        1.15,
                        MAX_TOKEN_WEIGHT,
                        debug_categories=debug_categories,
                        debug_reasons=debug_reasons,
                        reason="f_s:viol_cat=SLEW_req*1.15",
                        set_category="PHYSICAL",
                    )

        # 5) Per-sample normalization: keep average supervised weight ~ 1.0
        if pswa_normalize:
            w_sum = 0.0
            n_sup = 0
            for i in range(len(token_weights)):
                if labels[i] != -100:
                    n_sup += 1
                    w_sum += float(token_weights[i])
            if n_sup > 0 and w_sum > 0:
                scale = float(n_sup) / float(w_sum)
                for i in range(len(token_weights)):
                    if labels[i] != -100:
                        token_weights[i] = min(float(token_weights[i]) * scale, MAX_TOKEN_WEIGHT)
        debug_norm_scale = float(scale) if (pswa_normalize and 'scale' in locals()) else 1.0

    # ====== 兼容原有正则加权（可选，论文消融实验可用） ======
    # for rule, w in WEIGHT_RULES:
    #     for match in re.finditer(rule, output_text):
    #         span_start, span_end = match.start(), match.end()
    #         for idx, (tok_start, tok_end) in enumerate(offsets):
    #             if tok_start < span_end and tok_end > span_start:
    #                 token_weights[idx] = w

    # 长序列会导致显存按 O(L^2) 爆炸；这里做截断。
    # 为了保留“最终回答/过程”在末尾的监督信号，采用 left-truncate：保留最后 max_length tokens。
    if max_length and len(input_ids) > max_length:
        input_ids = input_ids[-max_length:]
        encoding["attention_mask"] = encoding["attention_mask"][-max_length:]
        offsets = offsets[-max_length:]
        token_weights = token_weights[-max_length:]
        labels = labels[-max_length:]

    result = {
        "input_ids": input_ids,
        "attention_mask": encoding["attention_mask"],
        "loss_weight_mask": token_weights,
        "labels": labels
    }

    if return_debug:
        try:
            viol_cats = sorted(_violation_categories_from_list(violations))
        except Exception:
            viol_cats = []
        result["debug_chat_text"] = chat_text
        result["debug_offsets"] = offsets
        result["debug_categories"] = debug_categories
        result["debug_reasons"] = debug_reasons
        result["debug_state"] = {
            "feasible": feasible,
            "checks": checks,
            "violations": violations,
            "violation_categories": viol_cats,
            "pswa_mode": pswa_mode,
            "pswa_normalize": bool(pswa_normalize),
            "global_mod": float(locals().get('debug_global_mod', 1.0)),
            "norm_scale": float(locals().get('debug_norm_scale', 1.0)),
        }

    return result

if __name__ == "__main__":
    main()
