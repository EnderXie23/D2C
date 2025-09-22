#!/bin/bash

# ----------------------------
# Parse CLI arguments
# ----------------------------
abandon_layer_index=${1:-16}       # default 16
lowest_transfer_ratio=${2:-0.03125}  # default 8/256
highest_transfer_ratio=${3:-0.25}  # default 0.25
model_path=${4:-/datadisk/LLaDA-8B-Instruct}  # default /datadisk/LLaDA-8B-Instruct

# ----------------------------
# Command
# ----------------------------
accelerate launch --config_file accelerate_config.yaml evaluation_script.py \
  -m lm_eval \
  --model LLaDA \
  --tasks gpqa_main_generative_n_shot \
  --batch_size 8 \
--model_args "pretrained=$model_path,\
prompt_interval_steps=50,\
gen_interval_steps=6,\
cfg_interval_steps=1,\
is_feature_cache=True,\
is_cfg_cache=False,\
abandon_layer_index=${abandon_layer_index},\
lowest_transfer_ratio=${lowest_transfer_ratio},\
highest_transfer_ratio=${highest_transfer_ratio}" \
  --gen_kwargs "block_length=64,gen_length=128,steps=128,cfg_scale=0 " \
  --num_fewshot 5 \
  --output_path ./gpqa_log \
  --log_samples \
  --confirm_run_unsafe_code \
  --trust_remote_code \
  --apply_chat_template \
  --fewshot_as_multiturn \
