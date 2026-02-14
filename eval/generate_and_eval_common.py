from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .jsonl_io import (
    build_prompt_messages,
    compute_sample_id,
    extract_reference_text,
    extract_validate_constraints_map,
    normalize_messages_for_render,
)
from .metrics import extract_task_fields, try_parse_json_object


@dataclass
class Sample:
    sample_id: str
    prompt_text: str
    reference_text: str
    validate_map: Dict[Tuple[str, str, str, str], Any]
    raw_example: Dict[str, Any]


def _get_tqdm():
    try:
        from tqdm import tqdm  # type: ignore

        return tqdm
    except Exception:
        return None


def build_prompt_text(tokenizer, example: Dict[str, Any]) -> Optional[str]:
    prompt_msgs = build_prompt_messages(example)
    if not prompt_msgs:
        return None
    norm = normalize_messages_for_render(prompt_msgs)
    if not norm:
        return None
    try:
        return tokenizer.apply_chat_template(norm, tokenize=False, add_generation_prompt=True)
    except Exception:
        return None


def load_samples(tokenizer, dataset_path: str) -> List[Sample]:
    from .jsonl_io import read_jsonl

    samples: List[Sample] = []
    for ex in read_jsonl(dataset_path):
        sid = compute_sample_id(ex)
        ref = extract_reference_text(ex)
        prompt_text = build_prompt_text(tokenizer, ex)
        if not isinstance(prompt_text, str) or not prompt_text.strip():
            continue
        if not isinstance(sid, str) or not sid:
            continue
        vmap = extract_validate_constraints_map(ex)
        samples.append(
            Sample(
                sample_id=sid,
                prompt_text=prompt_text,
                reference_text=ref,
                validate_map=vmap,
                raw_example=ex,
            )
        )
    return samples


def load_model(
    base_model_path: str,
    adapter_path: str,
    load_in_4bit: bool = True,
    torch_dtype: str = "float16",
    attn_implementation: Optional[str] = "sdpa",
    force_cuda: bool = False,
):
    tok = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dtype = getattr(torch, torch_dtype)

    device_map = {"": 0} if force_cuda else "auto"
    kwargs = {
        "trust_remote_code": True,
        "device_map": device_map,
        "torch_dtype": dtype,
        "load_in_4bit": load_in_4bit,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    try:
        model = AutoModelForCausalLM.from_pretrained(base_model_path, **kwargs)
    except TypeError:
        # Some transformers versions may not support attn_implementation
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(base_model_path, **kwargs)

    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    # Warn if any modules are offloaded to CPU/disk (can make generation extremely slow)
    devmap = getattr(model, "hf_device_map", None)
    if isinstance(devmap, dict):
        offloaded = sorted({str(v) for v in devmap.values() if str(v) in ("cpu", "disk")})
        if offloaded:
            print(
                f"[warn] hf_device_map has offloaded modules to {offloaded}; generation may be slow. "
                f"Try --force_cuda or reduce batch/length."
            )

    return model, tok


def batched_generate(
    model,
    tokenizer,
    prompts: List[str],
    batch_size: int,
    max_input_tokens: int,
    max_new_tokens: int,
    stop_strings: Optional[List[str]] = None,
    return_stats: bool = False,
):
    out_texts: List[str] = []
    device = model.device
    tqdm = _get_tqdm()

    total_new_tokens = 0
    t0 = time.perf_counter()

    with torch.inference_mode():
        it = range(0, len(prompts), batch_size)
        if tqdm is not None:
            it = tqdm(it, desc="generate", total=(len(prompts) + batch_size - 1) // batch_size)
        for i in it:
            batch_prompts = prompts[i : i + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
                add_special_tokens=True,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            attn = enc.get("attention_mask")
            input_lens = (
                attn.sum(dim=1).tolist()
                if attn is not None
                else [enc["input_ids"].shape[1]] * len(batch_prompts)
            )

            gen_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if stop_strings:
                gen_kwargs["stop_strings"] = stop_strings

            try:
                gen_ids = model.generate(**enc, **gen_kwargs)
            except TypeError:
                # Older transformers may not support stop_strings
                gen_kwargs.pop("stop_strings", None)
                gen_ids = model.generate(**enc, **gen_kwargs)

            for row, in_len in zip(gen_ids, input_lens):
                new_tokens = row[int(in_len) :]
                total_new_tokens += int(new_tokens.numel())
                text = tokenizer.decode(new_tokens, skip_special_tokens=True)
                out_texts.append(text)

    dt = time.perf_counter() - t0
    tok_s = (total_new_tokens / dt) if (dt > 0 and total_new_tokens > 0) else 0.0
    if dt > 0 and total_new_tokens > 0:
        print(f"[gen] new_tokens={total_new_tokens}  time={dt:.1f}s  tok/s={tok_s:.1f}")

    if return_stats:
        return out_texts, {
            "new_tokens": int(total_new_tokens),
            "time_s": float(dt),
            "tok_per_s": float(tok_s),
        }
    return out_texts


def load_predictions_map(pred_path: str | Path) -> Dict[str, str]:
    """Load predictions jsonl written by run_main_table_341.py.

    Returns: sample_id -> prediction
    """

    p = Path(pred_path)
    if not p.exists():
        return {}
    out: Dict[str, str] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            sid = obj.get("sample_id")
            pred = obj.get("prediction")
            if isinstance(sid, str) and sid and isinstance(pred, str):
                out[sid] = pred
    return out


def evaluate_exec_and_violations(
    pred_text: str,
    validate_map: Dict[Tuple[str, str, str, str], Any],
):
    """Return (exec_ok, violations_codes, coverage).

    - coverage: whether we can map (satellite,target,start,end) to a validate_constraints entry.
    - exec_ok: True iff mapped feasible=True.
    """

    pred_obj = try_parse_json_object(pred_text)
    if pred_obj is None:
        return False, [], False

    fields = extract_task_fields(pred_obj)
    if fields is None:
        # Can't align to validate_map; fall back to self-reported feasible/violations if present.
        feasible = pred_obj.get("feasible")
        exec_ok = bool(feasible) if isinstance(feasible, (bool, int)) else False
        viols = pred_obj.get("violations")
        codes = [v for v in viols if isinstance(v, str)] if isinstance(viols, list) else []
        return exec_ok, codes, False

    satellite = fields["satellite"]
    target_id = fields["target_id"]
    start = fields["start"]
    end = fields["end"]

    key = (satellite, target_id, start, end)
    entry = validate_map.get(key)
    if entry is None:
        feasible = pred_obj.get("feasible")
        exec_ok = bool(feasible) if isinstance(feasible, (bool, int)) else False
        viols = pred_obj.get("violations")
        codes = [v for v in viols if isinstance(v, str)] if isinstance(viols, list) else []
        return exec_ok, codes, False

    feasible = getattr(entry, "feasible", None)
    violations = getattr(entry, "violations", [])
    return bool(feasible) if feasible is not None else False, list(violations or []), True


def save_jsonl(path: str | Path, rows: List[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
