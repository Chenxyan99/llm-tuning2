import json
import random
import os

SRC_PATH = './dataset/auto_balanced_samples.train.jsonl'
DPO_OUT_PATH = './dataset/auto_balanced_samples.dpo.train.jsonl'
PPO_OUT_PATH = './dataset/auto_balanced_samples.ppo.train.jsonl'

# 读取所有样本，提取prompt和assistant回复
samples = []
with open(SRC_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line)
        messages = data.get('messages', [])
        # 找到第一个user和最后一个assistant
        prompt = None
        chosen = None
        for msg in messages:
            if msg.get('role') == 'user' and prompt is None:
                prompt = msg.get('content', '')
        # 取最后一个assistant的content
        for msg in reversed(messages):
            if msg.get('role') == 'assistant' and 'content' in msg:
                chosen = msg['content']
                break
        if prompt and chosen:
            samples.append({'prompt': prompt, 'chosen': chosen})

# DPO格式：prompt, chosen, rejected
with open(DPO_OUT_PATH, 'w', encoding='utf-8') as f:
    for i, s in enumerate(samples):
        # 随机采样一个不同的assistant回复作为rejected
        idx = random.choice([j for j in range(len(samples)) if j != i])
        rejected = samples[idx]['chosen']
        dpo_item = {
            'prompt': s['prompt'],
            'chosen': s['chosen'],
            'rejected': rejected
        }
        f.write(json.dumps(dpo_item, ensure_ascii=False) + '\n')

# PPO格式：prompt, response, reward
with open(PPO_OUT_PATH, 'w', encoding='utf-8') as f:
    for s in samples:
        ppo_item = {
            'prompt': s['prompt'],
            'response': s['chosen'],
            'reward': 1.0  # 真实PPO训练时reward需由奖励模型/规则生成
        }
        f.write(json.dumps(ppo_item, ensure_ascii=False) + '\n')

print(f'DPO数据已保存到: {DPO_OUT_PATH}')
print(f'PPO数据已保存到: {PPO_OUT_PATH}')
