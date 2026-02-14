# Evaluation scripts (3.4.1 / 3.4.2)

本目录提供两套独立脚本：

- `run_main_table_341.py`：生成 3.4.1 主表指标（ROUGE-L / BLEU-4 / VJR / Exec-Acc / Micro-F1）。
- `run_scenario_analysis_342.py`：生成 3.4.2 场景分层 Exec-Acc（分组柱状图，统一 warmcool 风格）。

## 依赖

脚本依赖你现有训练环境（`torch`, `transformers`, `peft`）。绘图需要 `matplotlib`。

## 用法示例

### 一次统计所有模型（推荐）

默认会自动扫描 `./output` 下的 `*_final` 目录（要求目录内有 `adapter_config.json`），一次性评测全部模型。

```bash
python -m eval.run_main_table_341
python -m eval.run_scenario_analysis_342
```

如需包含非 final 的输出目录：

```bash
python -m eval.run_main_table_341 --models_glob "*"
```

### 3.4.1 主表

```bash
python -m eval.run_main_table_341 \
  --base_model ./Qwen3-8B \
  --dataset ./dataset/auto_balanced_samples.test.jsonl \
  --model CE=./output/Qwen3-8B-sft-ce_final \
  --model Focal=./output/Qwen3-8B-sft-focal_final \
  --model LinUpper=./output/Qwen3-8B-sft-linupperreweightedce_final \
  --model IWSFT=./output/Qwen3-8B-sft-iwsft_final \
  --model LiLAW=./output/Qwen3-8B-sft-lilaw_final
```

输出：`eval_results/341_main_table/main_table_341.csv`。

### 3.4.2 场景分析

```bash
python -m eval.run_scenario_analysis_342 \
  --base_model ./Qwen3-8B \
  --scenes_dir ./dataset/scenes \
  --scene_ids 0,1,2,3,4 \
  --model CE=./output/Qwen3-8B-sft-ce_final \
  --model CAWCE=./output/Qwen3-8B-sft-linupperreweightedce_final
```

输出：

- `eval_results/342_scenes/scenario_exec_acc_342.csv`
- `eval_results/342_scenes/scenario_exec_acc_342.png`

## 关于 Exec-Acc

当前实现会尽量把模型输出解析成 JSON，并从样本对话中提取 `validate_constraints` 的 tool 结果做“可执行性判定”。
如果模型输出的 (satellite,target,start,end) 无法对应到样本中的 `validate_constraints` 记录，会回退到使用模型自报的 `feasible/violations` 字段（若存在）。
