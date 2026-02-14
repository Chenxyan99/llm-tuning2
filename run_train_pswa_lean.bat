@echo off
setlocal EnableDelayedExpansion

REM ===== Edit these knobs =====
set CONDA_ENV=agent
set EPOCHS=1
set MAX_STEPS=30
set DATA_RATIO=0.02
set MAX_LENGTH=1024
set BATCH=1
set ACCUM=16
set NO_GC=0
set LR=1e-4
set LORA_R=32
set LORA_ALPHA=8
set LORA_DROPOUT=0.05

REM ===== Optional env toggles =====
REM Force single GPU (no offload): set PSWA_DEVICE_MAP=gpu0
set PSWA_DEVICE_MAP=gpu0
REM Attention impl (sdpa/eager). Leave empty to use default.
set PSWA_ATTN_IMPL=sdpa

echo === RUN PSWA LEAN (QLoRA+SFT+MASK+LOGGER) ===
echo CONDA_ENV=%CONDA_ENV%
echo EPOCHS=%EPOCHS% DATA_RATIO=%DATA_RATIO%
echo MAX_STEPS=%MAX_STEPS%
echo MAX_LENGTH=%MAX_LENGTH% BATCH=%BATCH% ACCUM=%ACCUM%
echo NO_GC=%NO_GC%
echo LR=%LR% LORA_R=%LORA_R% LORA_ALPHA=%LORA_ALPHA% LORA_DROPOUT=%LORA_DROPOUT%
echo PSWA_DEVICE_MAP=%PSWA_DEVICE_MAP% PSWA_ATTN_IMPL=%PSWA_ATTN_IMPL%
echo ============================================

call conda activate %CONDA_ENV%

set EXTRA_ARGS=
if "%NO_GC%"=="1" set EXTRA_ARGS=--no_gradient_checkpointing

python finetune_sft_pswa_lean.py ^
  --epochs %EPOCHS% ^
  --max_steps %MAX_STEPS% ^
  --data_ratio %DATA_RATIO% ^
  --qlora ^
  --max_length %MAX_LENGTH% ^
  --per_device_train_batch_size %BATCH% ^
  --gradient_accumulation_steps %ACCUM% ^
  --learning_rate %LR% ^
  --logging_steps 1 ^
  --lora_r %LORA_R% ^
  --lora_alpha %LORA_ALPHA% ^
  --lora_dropout %LORA_DROPOUT% ^
  --pswa_mode paper ^
  %EXTRA_ARGS% ^
  --disable_tqdm

endlocal
