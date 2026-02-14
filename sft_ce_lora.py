import os
import sys
import argparse
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainerCallback
)
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, TaskType, get_peft_model
import json

class PhysicsDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
    def __call__(self, features):
        batch = {}
        for k in features[0]:
            batch[k] = [f[k] for f in features]
        batch = self.tokenizer.pad(
            batch,
            padding=True,
            return_tensors="pt"
        )
        return batch

class ExperimentLoggerCallback(TrainerCallback):
    def __init__(self, output_dir):
        self.log_file = os.path.join(output_dir, "experiment_metrics.jsonl")
        os.makedirs(output_dir, exist_ok=True)
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            log_entry = {
                "step": state.global_step,
                "epoch": state.epoch,
                "train_loss": logs.get("loss", None),
                "val_loss": logs.get("eval_loss", None),
                "lr": logs.get("learning_rate", None),
            }
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")

MODEL_PATH = "./Qwen3-8B"
TRAIN_PATH = "./dataset/auto_balanced_samples.train.jsonl"
VAL_PATH = "./dataset/auto_balanced_samples.val.jsonl"
TEST_PATH = "./dataset/auto_balanced_samples.test.jsonl"
OUTPUT_DIR = "./output/Qwen3-8B-sft-ce-lora"

class StandardSFTTrainer(SFTTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fct = nn.CrossEntropyLoss(reduction='mean')
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = self.loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        if return_outputs:
            return loss, outputs
        return loss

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

def preprocess(example, tokenizer):
    output_text = extract_last_assistant_content(example)
    if not isinstance(output_text, str):
        output_text = str(output_text) if output_text is not None else ""
    if not output_text.strip():
        return {
            "input_ids": [],
            "attention_mask": [],
            "labels": []
        }
    encoding = tokenizer(output_text, add_special_tokens=True)
    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]
    max_len = 2048
    if len(input_ids) > max_len:
        input_ids = input_ids[:max_len]
        attention_mask = attention_mask[:max_len]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": input_ids.copy()
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--data_ratio', type=float, default=1.0)
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    args = parser.parse_args()
    current_output_dir = args.output_dir
    print(f"=== SFT+CE+LoRA Config ===")
    print(f"Data Ratio: {args.data_ratio * 100}%")
    print(f"Output Dir: {current_output_dir}")
    print(f"Target Epochs: {args.epochs}")
    print(f"=========================")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_raw = load_dataset("json", data_files=TRAIN_PATH, split="train")
    val_raw = load_dataset("json", data_files=VAL_PATH, split="train")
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
    print("Preprocessing train set...")
    train_dataset = train_data.map(
        lambda x: preprocess(x, tokenizer),
        num_proc=4,
        remove_columns=train_data.column_names,
        desc="Preprocessing (train)"
    )
    print("Preprocessing val set...")
    val_dataset = val_raw.map(
        lambda x: preprocess(x, tokenizer),
        num_proc=2,
        remove_columns=val_raw.column_names,
        desc="Preprocessing (val)"
    )
    print(f"Loading model (BF16)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    model.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        r=64, lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    train_args = SFTConfig(
        output_dir=current_output_dir,
        per_device_train_batch_size=1, 
        gradient_accumulation_steps=16, 
        learning_rate=1e-4,
        num_train_epochs=args.epochs,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        max_length=2048,
        packing=False, 
        fp16=False, bf16=True,
        optim="paged_adamw_32bit",
        remove_unused_columns=False,
        dataloader_num_workers=4, 
    )
    data_collator = PhysicsDataCollator(tokenizer=tokenizer)
    callbacks = [ExperimentLoggerCallback(current_output_dir)]
    # 分4次chunk训练，防止显存溢出
    import math
    from transformers.trainer_utils import get_last_checkpoint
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
        train_args.num_train_epochs = epochs_run + this_chunk_epochs
        trainer = StandardSFTTrainer(
            model=model,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            args=train_args,
            data_collator=data_collator,
            processing_class=tokenizer,
            callbacks=callbacks
        )
        last_checkpoint = None
        if os.path.isdir(current_output_dir):
            try:
                last_checkpoint = get_last_checkpoint(current_output_dir)
            except Exception:
                pass
        if last_checkpoint:
            print(f"Resuming from: {last_checkpoint}")
            trainer.train(resume_from_checkpoint=last_checkpoint)
        else:
            trainer.train()
        epochs_run += this_chunk_epochs
        print(f"Saving checkpoint after chunk {chunk+1}...")
        trainer.save_model(current_output_dir)
        tokenizer.save_pretrained(current_output_dir)
    print(f"Saving final model to {current_output_dir}_final...")
    trainer.save_model(f"{current_output_dir}_final")
    tokenizer.save_pretrained(f"{current_output_dir}_final")

if __name__ == "__main__":
    main()
