import os
import json
import argparse
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers import DataCollatorForLanguageModeling

from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training


MODEL_PATH = "./Qwen3-8B"
TRAIN_PATH = "./dataset/auto_balanced_samples.train.jsonl"
VAL_PATH = "./dataset/auto_balanced_samples.val.jsonl"
OUTPUT_DIR = "./output/Qwen3-8B-sft-minimal"


def _json_default(obj: Any):
    try:
        return str(obj)
    except Exception:
        return repr(obj)


def _safe_json_loads(x: Any):
    if isinstance(x, dict):
        return x
    if not isinstance(x, str):
        return None
    try:
        return json.loads(x)
    except Exception:
        return None


def _normalize_messages(messages: Any) -> List[Dict[str, Any]] | None:
    if not isinstance(messages, list):
        return None
    out: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        name = msg.get("name")
        content = msg.get("content")
        if not isinstance(content, str):
            content = None

        # Handle legacy function_call/tool observation shapes
        if content is None and role == "assistant" and isinstance(msg.get("function_call"), dict):
            content = json.dumps({"function_call": msg.get("function_call")}, ensure_ascii=False, default=_json_default)
        elif content is None and role == "tool":
            obs = msg.get("observation")
            if isinstance(obs, str):
                content = obs
            else:
                content = json.dumps(obs, ensure_ascii=False, default=_json_default) if obs is not None else ""
        elif content is None:
            content = "" if msg.get("content") is None else str(msg.get("content"))

        nm: Dict[str, Any] = {"role": role, "content": content}
        if role == "tool" and isinstance(name, str) and name:
            nm["name"] = name
        out.append(nm)
    return out or None


def render_to_text(example: Dict[str, Any], tokenizer: AutoTokenizer) -> str:
    messages = _normalize_messages(example.get("messages"))
    if messages and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except Exception:
            pass

    # Fallbacks
    for k in ("text", "output"):
        v = example.get(k)
        if isinstance(v, str) and v.strip():
            return v
    # Last assistant content
    if isinstance(example.get("messages"), list):
        for msg in reversed(example["messages"]):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                c = msg.get("content")
                if isinstance(c, str) and c.strip():
                    return c
    return ""


def tokenize_example(example: Dict[str, Any], tokenizer: AutoTokenizer, max_length: int) -> Dict[str, Any]:
    text = render_to_text(example, tokenizer)
    if not isinstance(text, str) or not text.strip():
        return {"input_ids": [], "attention_mask": []}
    enc = tokenizer(text, truncation=True, max_length=max_length, padding=False, add_special_tokens=True)
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}


def main():
    parser = argparse.ArgumentParser(description="Minimal baseline: QLoRA(4bit) + LoRA + SFT (no PSWA/masks/guards)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--data_ratio", type=float, default=1.0)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--optim", type=str, default="paged_adamw_8bit")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--no_gradient_checkpointing", action="store_true")

    # Simple toggles (env)
    # - MIN_DEVICE_MAP=gpu0: force device_map={"":0}
    # - MIN_ATTN_IMPL=sdpa/eager
    device_map_mode = os.environ.get("MIN_DEVICE_MAP", "auto").strip().lower() or "auto"
    attn_impl = os.environ.get("MIN_ATTN_IMPL", "").strip() or None

    args = parser.parse_args()

    if device_map_mode in ("gpu0", "cuda0", "cuda:0", "0"):
        device_map = {"": 0}
    else:
        device_map = "auto"

    print("=== Minimal SFT Config ===")
    print(f"epochs={args.epochs} data_ratio={args.data_ratio}")
    print(f"max_length={args.max_length} batch={args.per_device_train_batch_size} accum={args.gradient_accumulation_steps}")
    print(f"lr={args.learning_rate} warmup={args.warmup_steps} optim={args.optim}")
    print(f"lora_r={args.lora_r} lora_alpha={args.lora_alpha} lora_dropout={args.lora_dropout}")
    print(f"grad_checkpointing={not args.no_gradient_checkpointing}")
    print(f"device_map={device_map_mode} -> {device_map}")
    if attn_impl:
        print(f"attn_implementation(forced)={attn_impl}")
    print("=========================")

    print(f"Loading tokenizer: {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading datasets...")
    train_raw = load_dataset("json", data_files=TRAIN_PATH, split="train")
    val_raw = load_dataset("json", data_files=VAL_PATH, split="train")

    if args.data_ratio < 1.0:
        train_raw = train_raw.shuffle(seed=42)
        n = max(1, int(len(train_raw) * args.data_ratio))
        train_raw = train_raw.select(range(n))
        print(f"Subsampled train: n={len(train_raw)}")

    print("Tokenizing train/val...")
    train_ds = train_raw.map(
        lambda ex: tokenize_example(ex, tokenizer, args.max_length),
        num_proc=1 if os.name == "nt" else 4,
        remove_columns=train_raw.column_names,
        desc="Tokenize (train)",
    )
    val_ds = val_raw.map(
        lambda ex: tokenize_example(ex, tokenizer, args.max_length),
        num_proc=1 if os.name == "nt" else 2,
        remove_columns=val_raw.column_names,
        desc="Tokenize (val)",
    )

    print("Loading model (4bit QLoRA, BF16 compute)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model_kwargs: Dict[str, Any] = dict(
        device_map=device_map,
        quantization_config=bnb_config,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if attn_impl:
        model_kwargs["attn_implementation"] = attn_impl

    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)
    except TypeError:
        model_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, **model_kwargs)

    if hasattr(model, "config"):
        model.config.use_cache = False

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_gradient_checkpointing)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        print(f"CUDA mem (GB): allocated={alloc:.2f} reserved={reserved:.2f}")

    train_args = SFTConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        logging_steps=5,
        save_strategy="no",
        eval_strategy="no",
        max_length=args.max_length,
        packing=False,
        fp16=False,
        bf16=True,
        optim=args.optim,
        remove_unused_columns=False,
        disable_tqdm=False,
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = SFTTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=None,
        data_collator=collator,
        processing_class=tokenizer,
    )

    trainer.train()


if __name__ == "__main__":
    main()
