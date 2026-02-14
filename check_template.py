from transformers import AutoTokenizer

model_id = "./Qwen3-8B"
try:
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello world"}
    ]
    
    # Check if chat template is available
    if tokenizer.chat_template:
        print("Chat template found.")
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        print("Formatted prompt example:")
        print(prompt)
    else:
        print("No chat template found in tokenizer_config.json.")
        
except Exception as e:
    print(f"Error loading tokenizer: {e}")
