@echo off
setlocal enableextensions

REM ===== CE/Focal SFT Runner (Windows .bat) =====
REM Mirrors run_train_pswa.bat flow: conda activate + runtime toggles + SMOKE/full knobs.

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

REM Optional: bitsandbytes 4bit compute dtype (bf16 or fp16)
REM set PSWA_BNB_COMPUTE_DTYPE=bf16

REM Optional: reduce CUDA allocator fragmentation (can help mid-epoch OOM)
REM set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

REM Ensure single-GPU visibility (harmless if you only have one GPU)
set CUDA_VISIBLE_DEVICES=0

REM ===== Training knobs =====
REM SMOKE=1: quick sanity run
set SMOKE=0

REM Eval-only mode (no training)
set EVAL_ONLY=0
set EVAL_SPLIT=test
set EVAL_MAX_SAMPLES=0

REM Loss switch: ce | focal | minorsft | linupperreweightedce | iwsft | lilaw
set LOSS_TYPE=lilaw
set FOCAL_GAMMA=2.0
set FOCAL_ALPHA=0.5
set MINOR_BETA=0.04
set MINOR_EMPTY_CACHE_STEPS=10

REM iw-SFT params (importance weighted CE using reference=no-adapter forward)
set IWSFT_TEMP=1.0
set IWSFT_CLAMP_MAX=16.0

REM LiLAW params (meta-learn alpha/beta/delta using one val mini-batch per optimizer step)
set LILAW_INIT_ALPHA=10.0
set LILAW_INIT_BETA=2.0
set LILAW_INIT_DELTA=6.0
set LILAW_META_LR=1e-3
set LILAW_META_EVERY=1
set LILAW_META_GRAD_CLIP=1.0

REM LinUpperReweightedCE params
set LINUPPER_DELTA=1.0
set LINUPPER_R_START=1.0
set LINUPPER_R_END=0.1
set LINUPPER_SCHEDULE=linear
REM Burn-in: for 1200 total steps, a good default is ~100 (about 8%)
set LINUPPER_BURNOUT_STEPS=100
set LINUPPER_EPS=0.0

REM Supervision switch
set FINAL_ANSWER_ONLY=0

REM QLoRA switch
set USE_QLORA=1

REM Core hyperparams (match PSWA-ish)
set EPOCHS=1
set DATA_RATIO=
set MAX_LENGTH=1024
set WARMUP_STEPS=
set OUTPUT_DIR=
set BATCH=2
set ACCUM=8
set LR=
set OPTIM=paged_adamw_8bit
set SCHED=cosine

REM LoRA params
set LORA_R=32
set LORA_ALPHA=8
set LORA_DROPOUT=0.05

REM Speed/Memory trade-off
set DISABLE_GC=0
set DISABLE_TQDM=0

REM MinorSFT tends to be the most VRAM-hungry (2x forward).
REM Prefer BF16 compute on modern GPUs unless you explicitly override it.
if /I "%LOSS_TYPE%"=="minorsft" (
  if "%PSWA_BNB_COMPUTE_DTYPE%"=="" set PSWA_BNB_COMPUTE_DTYPE=bf16
  if "%PYTORCH_CUDA_ALLOC_CONF%"=="" set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:True
)

echo ===== Launch config =====
echo PSWA_DEVICE_MAP=%PSWA_DEVICE_MAP%
echo PSWA_ATTN_IMPL=%PSWA_ATTN_IMPL%
echo PSWA_SDP_PREF=%PSWA_SDP_PREF%
echo PSWA_BNB_COMPUTE_DTYPE=%PSWA_BNB_COMPUTE_DTYPE%
echo PYTORCH_CUDA_ALLOC_CONF=%PYTORCH_CUDA_ALLOC_CONF%
echo CUDA_VISIBLE_DEVICES=%CUDA_VISIBLE_DEVICES%
echo =========================

REM Smoke-mode defaults
if "%SMOKE%"=="1" (
  if "%DATA_RATIO%"=="" set DATA_RATIO=0.02
  set WARMUP_STEPS=0
)

if "%OUTPUT_DIR%"=="" (
  if /I "%LOSS_TYPE%"=="focal" (
    if "%SMOKE%"=="1" (set OUTPUT_DIR=./output/Qwen3-8B-sft-focal-smoke) else (set OUTPUT_DIR=./output/Qwen3-8B-sft-focal)
  ) else if /I "%LOSS_TYPE%"=="minorsft" (
    if "%SMOKE%"=="1" (set OUTPUT_DIR=./output/Qwen3-8B-sft-minorsft-smoke) else (set OUTPUT_DIR=./output/Qwen3-8B-sft-minorsft)
  ) else if /I "%LOSS_TYPE%"=="linupperreweightedce" (
    if "%SMOKE%"=="1" (set OUTPUT_DIR=./output/Qwen3-8B-sft-linupperreweightedce-smoke) else (set OUTPUT_DIR=./output/Qwen3-8B-sft-linupperreweightedce)
  ) else if /I "%LOSS_TYPE%"=="iwsft" (
    if "%SMOKE%"=="1" (set OUTPUT_DIR=./output/Qwen3-8B-sft-iwsft-smoke) else (set OUTPUT_DIR=./output/Qwen3-8B-sft-iwsft)
  ) else if /I "%LOSS_TYPE%"=="lilaw" (
    if "%SMOKE%"=="1" (set OUTPUT_DIR=./output/Qwen3-8B-sft-lilaw-smoke) else (set OUTPUT_DIR=./output/Qwen3-8B-sft-lilaw)
  ) else (
    if "%SMOKE%"=="1" (set OUTPUT_DIR=./output/Qwen3-8B-sft-ce-smoke) else (set OUTPUT_DIR=./output/Qwen3-8B-sft-ce)
  )
)

REM Default LR per loss type (can be overridden by setting LR above)
if "%LR%"=="" (
  if /I "%LOSS_TYPE%"=="minorsft" (
    set LR=2e-5
  ) else (
    set LR=1e-4
  )
)

set EXTRA_ARGS=
if not "%DATA_RATIO%"=="" set EXTRA_ARGS=%EXTRA_ARGS% --data_ratio %DATA_RATIO%
if not "%WARMUP_STEPS%"=="" set EXTRA_ARGS=%EXTRA_ARGS% --warmup_steps %WARMUP_STEPS%
if "%DISABLE_GC%"=="1" set EXTRA_ARGS=%EXTRA_ARGS% --no_gradient_checkpointing
if "%DISABLE_TQDM%"=="1" set EXTRA_ARGS=%EXTRA_ARGS% --disable_tqdm

if "%FINAL_ANSWER_ONLY%"=="1" (
  set EXTRA_ARGS=%EXTRA_ARGS% --final_answer_only
) else (
  set EXTRA_ARGS=%EXTRA_ARGS% --label_all_assistant_turns
)

set LOSS_ARGS=--loss_type %LOSS_TYPE%
if /I "%LOSS_TYPE%"=="focal" (
  set LOSS_ARGS=--loss_type focal --focal_gamma %FOCAL_GAMMA% --focal_alpha %FOCAL_ALPHA%
) else if /I "%LOSS_TYPE%"=="minorsft" (
  set LOSS_ARGS=--loss_type minorsft --minor_beta %MINOR_BETA%
  if not "%MINOR_EMPTY_CACHE_STEPS%"=="0" set LOSS_ARGS=%LOSS_ARGS% --minor_empty_cache_steps %MINOR_EMPTY_CACHE_STEPS%
) else if /I "%LOSS_TYPE%"=="linupperreweightedce" (
  set LOSS_ARGS=--loss_type linupperreweightedce --linupper_delta %LINUPPER_DELTA% --linupper_r_start %LINUPPER_R_START% --linupper_r_end %LINUPPER_R_END% --linupper_schedule %LINUPPER_SCHEDULE% --linupper_burnout_steps %LINUPPER_BURNOUT_STEPS% --linupper_eps %LINUPPER_EPS%
) else if /I "%LOSS_TYPE%"=="iwsft" (
  set LOSS_ARGS=--loss_type iwsft --iwsft_temp %IWSFT_TEMP% --iwsft_clamp_max %IWSFT_CLAMP_MAX%
) else if /I "%LOSS_TYPE%"=="lilaw" (
  set LOSS_ARGS=--loss_type lilaw --lilaw_init_alpha %LILAW_INIT_ALPHA% --lilaw_init_beta %LILAW_INIT_BETA% --lilaw_init_delta %LILAW_INIT_DELTA% --lilaw_meta_lr %LILAW_META_LR% --lilaw_meta_every %LILAW_META_EVERY% --lilaw_meta_grad_clip %LILAW_META_GRAD_CLIP%
)

if "%EVAL_ONLY%"=="1" (
  set EXTRA_ARGS=%EXTRA_ARGS% --eval_only --eval_split %EVAL_SPLIT% --eval_max_samples %EVAL_MAX_SAMPLES%
)

set QLORA_ARG=
if "%USE_QLORA%"=="1" set QLORA_ARG=--qlora

echo ===== Training args =====
echo smoke=%SMOKE% eval_only=%EVAL_ONLY% loss_type=%LOSS_TYPE%
echo epochs=%EPOCHS% data_ratio=%DATA_RATIO% max_length=%MAX_LENGTH% batch=%BATCH% accum=%ACCUM%
echo lr=%LR% warmup=%WARMUP_STEPS% optim=%OPTIM% sched=%SCHED%
if /I "%LOSS_TYPE%"=="minorsft" echo minor_beta=%MINOR_BETA%
if /I "%LOSS_TYPE%"=="minorsft" echo minor_empty_cache_steps=%MINOR_EMPTY_CACHE_STEPS%
if /I "%LOSS_TYPE%"=="linupperreweightedce" echo linupper_delta=%LINUPPER_DELTA% r=%LINUPPER_R_START%-%LINUPPER_R_END% schedule=%LINUPPER_SCHEDULE% burnout=%LINUPPER_BURNOUT_STEPS% eps=%LINUPPER_EPS%
if /I "%LOSS_TYPE%"=="iwsft" echo iwsft_temp=%IWSFT_TEMP% iwsft_clamp_max=%IWSFT_CLAMP_MAX%
if /I "%LOSS_TYPE%"=="lilaw" echo lilaw_init_alpha=%LILAW_INIT_ALPHA% lilaw_init_beta=%LILAW_INIT_BETA% lilaw_init_delta=%LILAW_INIT_DELTA% meta_lr=%LILAW_META_LR% meta_every=%LILAW_META_EVERY% meta_grad_clip=%LILAW_META_GRAD_CLIP%
echo loss_args=%LOSS_ARGS%
echo lora_r=%LORA_R% lora_alpha=%LORA_ALPHA% lora_dropout=%LORA_DROPOUT% disable_gc=%DISABLE_GC%
echo final_answer_only=%FINAL_ANSWER_ONLY% disable_tqdm=%DISABLE_TQDM% use_qlora=%USE_QLORA%
echo output_dir=%OUTPUT_DIR%
echo =========================

echo CMD: python finetune_sft_ce_baseline.py --output_dir %OUTPUT_DIR% --epochs %EPOCHS% %QLORA_ARG% --max_length %MAX_LENGTH% --per_device_train_batch_size %BATCH% --gradient_accumulation_steps %ACCUM% --learning_rate %LR% --optim %OPTIM% --lr_scheduler_type %SCHED% --lora_r %LORA_R% --lora_alpha %LORA_ALPHA% --lora_dropout %LORA_DROPOUT% %LOSS_ARGS% %EXTRA_ARGS%
python finetune_sft_ce_baseline.py --output_dir %OUTPUT_DIR% --epochs %EPOCHS% %QLORA_ARG% --max_length %MAX_LENGTH% --per_device_train_batch_size %BATCH% --gradient_accumulation_steps %ACCUM% --learning_rate %LR% --optim %OPTIM% --lr_scheduler_type %SCHED% --lora_r %LORA_R% --lora_alpha %LORA_ALPHA% --lora_dropout %LORA_DROPOUT% %LOSS_ARGS% %EXTRA_ARGS%
if errorlevel 1 exit /b %errorlevel%

endlocal
