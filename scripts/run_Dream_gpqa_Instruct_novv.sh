#!/bin/bash

model="/nvme0n1/xmy/Dream-7B-Instruct"

export HF_ALLOW_CODE_EVAL=1

ACCEL_CONFIG="accelerate_config.yaml"
MAIN_PORT="20658"

echo "Starting evaluation for gpqa"

# --- Task Specific Parameters for gsm8k_cot ---
TASK="gpqa_main_generative_n_shot"
NUM_FEWSHOT=5     # From tasks="gsm8k_cot ...", nshots="8 ..."
MAX_NEW_TOKENS=256 # From tasks="gsm8k_cot ...", lengths="256 ..."
DIFFUSION_STEPS=256 # Note: based on original script (equal to max_new_tokens)
TEMPERATURE=0.2    # From tasks="gsm8k_cot ...", temperatures="0 ..."
LOW_TRANSFER_RATIO=${1:-0.015625}
HIGH_TRANSFER_RATIO=${2:-0.0625}
TOP_P=0.95        # Constant in the original loop's model_args
ADD_BOS_TOKEN="true" # Constant in the original loop's model_args
# Note: original loop did NOT include escape_until=true

OUTPUT_PATH="./${TASK}_log"

# accelerate launch --config_file ${ACCEL_CONFIG} --main_process_port ${MAIN_PORT} evaluation_script.py --model dream \
#     --model_args pretrained=${model},max_new_tokens=${MAX_NEW_TOKENS},diffusion_steps=${DIFFUSION_STEPS},temperature=${TEMPERATURE},top_p=${TOP_P},alg="entropy",alg_temp=0.0,prompt_interval_steps=-1,gen_interval_steps=-1,cfg_interval_steps=-1,transfer_ratio=0,is_feature_cache=False,is_cfg_cache=False \
#     --tasks ${TASK} \
#     --num_fewshot ${NUM_FEWSHOT} \
#     --batch_size 2 \
#     --output_path ${OUTPUT_PATH} \
#     --log_samples \
#     --confirm_run_unsafe_code

accelerate launch --config_file ${ACCEL_CONFIG} --main_process_port ${MAIN_PORT} evaluation_script.py --model dream \
    --model_args pretrained=${model},max_new_tokens=${MAX_NEW_TOKENS},diffusion_steps=${DIFFUSION_STEPS},temperature=${TEMPERATURE},top_p=${TOP_P},alg="entropy",alg_temp=0.0,prompt_interval_steps=20,gen_interval_steps=8,cfg_interval_steps=1,lowest_transfer_ratio=${LOW_TRANSFER_RATIO},highest_transfer_ratio=${HIGH_TRANSFER_RATIO},is_feature_cache=True,is_cfg_cache=False \
    --tasks ${TASK} \
    --num_fewshot ${NUM_FEWSHOT} \
    --batch_size 4 \
    --output_path ${OUTPUT_PATH} \
    --log_samples \
    --confirm_run_unsafe_code

echo "Completed evaluation for ${TASK}"