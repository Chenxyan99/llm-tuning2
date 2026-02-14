import torch
import sys
import os
from transformers.trainer_utils import get_last_checkpoint
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    # BitsAndBytesConfig # 不再需要量化配置
)
from peft import LoraConfig, TaskType, get_peft_model
from trl import SFTTrainer, SFTConfig

# --- 1. 配置路径与参数 ---
MODEL_PATH = "./Qwen3-8B"
DATA_PATH = "paper_experiment_sft.jsonl"
OUTPUT_DIR = "./output/Qwen3-8B-sft-bf16"

# --- 2. 彻底移除量化配置，改用 BFloat16 全精度 ---
# bnb_config = ... (Deleted)

# --- 3. LoRA 参数 ---
LORA_CONFIG = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

# --- 4. 训练参数 (24G 显存极限适配版) ---
TRAIN_ARGS = SFTConfig(
    output_dir=OUTPUT_DIR,
    # 因为是全精度加载(占16G)，训练空间只剩8G。
    # Batch Size 设为 2 是安全线，配合梯度检查点
    per_device_train_batch_size=2,      
    gradient_accumulation_steps=8,      # 累积8次 = BS 16
    learning_rate=2e-4,                 
    num_train_epochs=3,                 
    logging_steps=10,                   
    save_strategy="epoch",              # 改为每个 epoch 保存一次
    save_total_limit=2,                 # 只保留最近的2个检查点，防止磁盘爆满
    max_length=2048,                    # <--- 限制最大长度为 2048 (原4096)，防止长样本导致OOM
    packing=False,
    dataset_text_field="text",
    
    fp16=False,
    bf16=True,                          
    optim="paged_adamw_32bit",          # 关键！使用分页优化器，防止显存 OOM
    
    # 必须开启！因为全精度模型太大，不换显存根本跑不动
    gradient_checkpointing=True,       
    
    report_to="tensorboard",
    dataloader_num_workers=0, 
    group_by_length=False,              # <--- 关闭长度分组，让 Batch 显存分配更平滑
)

def main():
    # 允许通过命令行参数覆盖 epochs: python finetune.py <total_epochs>
    if len(sys.argv) > 1:
        try:
            TRAIN_ARGS.num_train_epochs = int(sys.argv[1])
            print(f"Override: Setting num_train_epochs to {TRAIN_ARGS.num_train_epochs}")
        except ValueError:
            pass

    print(f"Loading tokenizer from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    print(f"Loading dataset from {DATA_PATH}...")
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")

    print(f"Loading model (BFloat16 Full Precision)...")
    # 不使用任何量化，直接加载半精度模型
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        # quantization_config=bnb_config, 
        device_map="auto",
        torch_dtype=torch.bfloat16,     # 显式指定 bf16
        trust_remote_code=True,
    )
    
    # 全精度下开启梯度检查点需要这样调用
    model.gradient_checkpointing_enable() 
    
    # 显式应用 LoRA
    print("Applying LoRA adapters...")
    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()

    print("Initializing trainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=TRAIN_ARGS,
        processing_class=tokenizer,
    )

    print("Starting training (BF16 Mode)...")
    
    # 自动检测断点
    last_checkpoint = None
    if os.path.isdir(OUTPUT_DIR):
        try:
            last_checkpoint = get_last_checkpoint(OUTPUT_DIR)
        except Exception:
            pass
            
    if last_checkpoint:
        print(f"Resuming training from checkpoint: {last_checkpoint}")
        trainer.train(resume_from_checkpoint=last_checkpoint)
    else:
        trainer.train()

    print(f"Saving final model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()