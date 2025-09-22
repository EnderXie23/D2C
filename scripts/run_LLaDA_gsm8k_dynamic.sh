#!/bin/bash
# Usage example:
#   ./run_eval.sh False 16 True 0.05

# ----------------------------
# Parse CLI arguments
# ----------------------------
dynamic_abandon=${1:-False}        # default False
abandon_layer_index=${2:-16}       # default 16
abandon_cosine_threshold=${3:-0.99} # default 0.99
pre_abandon_enabled=${4:-True}     # default True
pre_abandon_ratio=${5:-0.05}       # default 0.05

# ----------------------------
# Command
# ----------------------------
accelerate launch --config_file accelerate_config.yaml evaluation_script.py \
  -m lm_eval \
  --model LLaDA \
  --tasks gsm8k \
  --batch_size 4 \
  --model_args "pretrained=/datadisk/LLaDA-8B-Base,\
prompt_interval_steps=25,\
gen_interval_steps=5,\
transfer_ratio=0.25,\
cache_order=0,\
is_feature_cache=True,\
is_cfg_cache=False,\
abandon_layer_index=${abandon_layer_index},\
dynamic_abandon=${dynamic_abandon},\
abandon_cosine_threshold=${abandon_cosine_threshold},\
pre_abandon_enabled=${pre_abandon_enabled},\
pre_abandon_ratio=${pre_abandon_ratio}" \
  --gen_kwargs "block_length=256,gen_length=256,steps=256,cfg_scale=0 " \
  --num_fewshot 4 \
  --output_path ./gsm8k_log \
  --log_samples \
  --limit 800
