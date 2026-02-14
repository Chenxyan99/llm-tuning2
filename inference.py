import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# --- 配置路径 ---
BASE_MODEL_PATH = "./Qwen3-8B"
ADAPTER_PATH = "./output/Qwen3-8B-sft-bf16"

def main():
    print("="*50)
    print(f"正在加载基础模型: {BASE_MODEL_PATH}")
    print("="*50)
    
    # 1. 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
    
    # 2. 加载基础模型 (BFloat16, 无量化)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    print("="*50)
    print(f"正在加载 LoRA 微调权重: {ADAPTER_PATH}")
    print("="*50)
    
    # 3. 加载 LoRA 适配器
    # 这一步会把训练好的 LoRA 层合并(或挂载)到基础模型上
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval() # 切换到推理模式

    print("\n✅ 模型加载成功！可以在下方输入对话内容进行测试 (输入 'exit' 或 'quit' 退出)。\n")

    # 4. 进入对话循环
    while True:
        try:
            query = input("User >> ").strip()
            if query.lower() in ["exit", "quit"]:
                print("Bye!")
                break
            if not query:
                continue

            # 使用聊天模板构建输入
            # Qwen 系列通常支持 chat template
            messages = [
                {"role": "user", "content": query}
            ]
            
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

            print("Assistant >> ", end="", flush=True)

            with torch.no_grad():
                generated_ids = model.generate(
                    model_inputs.input_ids,
                    max_new_tokens=512,
                    do_sample=True,
                    temperature=0.7,  # 控制创造性，越低越保守
                    top_p=0.9,       # 采样阈值
                )
            
            # 获取生成的 token (去掉输入的 token)
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]

            response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
            print(response)
            print("-" * 30)

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()
