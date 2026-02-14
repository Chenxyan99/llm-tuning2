@echo off
setlocal enableextensions

REM ===== PSWA/Qwen3 SFT Runner (Windows .bat) =====
REM This script activates conda env, sets runtime toggles, then launches training.
REM
REM If conda is not found, open an Anaconda/Miniconda Prompt or run:
REM   C:\ProgramData\miniconda3\Scripts\activate.bat
REM first, then rerun this script.

where conda >nul 2>nul
if errorlevel 1 (
  echo [ERROR] conda not found in PATH.
  echo Please run this from an Anaconda/Miniconda Prompt, or add conda to PATH.
  exit /b 1
)

call conda activate agent
if errorlevel 1 (
  echo [ERROR] Failed to activate conda env: agent
  echo Please check that the env exists: conda env list
  exit /b 1
)

REM Runtime toggles (no CLI changes needed)
set PSWA_DEVICE_MAP=gpu0
set PSWA_ATTN_IMPL=sdpa
set PSWA_SDP_PREF=1
set PSWA_OOM_GUARD=1

REM Optional (try if still slow): bitsandbytes 4bit compute dtype
REM set PSWA_BNB_COMPUTE_DTYPE=fp16

REM Ensure single-GPU visibility (harmless if you only have one GPU)
set CUDA_VISIBLE_DEVICES=0

echo ===== Launch config =====
echo PSWA_DEVICE_MAP=%PSWA_DEVICE_MAP%
echo PSWA_ATTN_IMPL=%PSWA_ATTN_IMPL%
echo PSWA_SDP_PREF=%PSWA_SDP_PREF%
echo PSWA_BNB_COMPUTE_DTYPE=%PSWA_BNB_COMPUTE_DTYPE%
echo CUDA_VISIBLE_DEVICES=%CUDA_VISIBLE_DEVICES%
echo =========================

REM ===== Training knobs =====
REM SMOKE=1: quick sanity run (few steps + small data_ratio)
set SMOKE=0

set EPOCHS=1
set DATA_RATIO=
set MAX_LENGTH=1280
set MAX_STEPS=30
set WARMUP_STEPS=
set OUTPUT_DIR=
set BATCH=1
set ACCUM=16
set LORA_R=32
set LORA_ALPHA=8

REM Speed/Memory trade-off:
REM - GC (gradient checkpointing) saves VRAM but can be ~1.5-2x slower.
REM   If you can fit in 24GB with MAX_LENGTH=1280 and LoRA_R=32, try disabling GC:
set DISABLE_GC=0

REM Smoke-mode defaults (set vars first; build EXTRA_ARGS later)
if "%SMOKE%"=="1" (
  if "%DATA_RATIO%"=="" set DATA_RATIO=0.02
  set WARMUP_STEPS=0
  if "%OUTPUT_DIR%"=="" set OUTPUT_DIR=./output/Qwen3-8B-sft-pswa-smoke
)

if not "%SMOKE%"=="1" (
  if "%OUTPUT_DIR%"=="" set OUTPUT_DIR=./output/Qwen3-8B-sft-pswa
)

set EXTRA_ARGS=
if not "%DATA_RATIO%"=="" set EXTRA_ARGS=%EXTRA_ARGS% --data_ratio %DATA_RATIO%
if "%DISABLE_GC%"=="1" set EXTRA_ARGS=%EXTRA_ARGS% --no_gradient_checkpointing
if "%SMOKE%"=="1" set EXTRA_ARGS=%EXTRA_ARGS% --max_steps %MAX_STEPS%
if not "%WARMUP_STEPS%"=="" set EXTRA_ARGS=%EXTRA_ARGS% --warmup_steps %WARMUP_STEPS%

echo ===== Training args =====
echo smoke=%SMOKE% max_steps=%MAX_STEPS%
echo epochs=%EPOCHS% data_ratio=%DATA_RATIO% max_length=%MAX_LENGTH% batch=%BATCH% accum=%ACCUM%
echo lora_r=%LORA_R% lora_alpha=%LORA_ALPHA% disable_gc=%DISABLE_GC%
echo output_dir=%OUTPUT_DIR%
echo =========================

python finetune_sft_pswa.py --output_dir %OUTPUT_DIR% --epochs %EPOCHS% --qlora --max_length %MAX_LENGTH% --per_device_train_batch_size %BATCH% --gradient_accumulation_steps %ACCUM% --pswa_mode paper --lora_r %LORA_R% --lora_alpha %LORA_ALPHA% %EXTRA_ARGS%

endlocal
