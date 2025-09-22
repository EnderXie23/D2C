#!/bin/bash

export PYTHONWARNINGS="ignore"
MODEL_PATH="/datadisk/LLaDA-8B-Instruct"

echo "============== BBH =============="
echo "$(date '+%Y-%m-%d %H:%M:%S') - Running BBH baseline..."
echo
bash scripts/run_LLaDA_bbh_Instruct.sh $MODEL_PATH

echo "$(date '+%Y-%m-%d %H:%M:%S') - Running BBH testing..."
echo
bash scripts/run_LLaDA_bbh_novv.sh 20 0.0625 0.125 $MODEL_PATH


echo "============== GPQA =============="
echo "$(date '+%Y-%m-%d %H:%M:%S') - Running GPQA baseline..."
echo
bash scripts/run_LLaDA_gpqa_Instruct.sh $MODEL_PATH

echo "$(date '+%Y-%m-%d %H:%M:%S') - Running GPQA testing..."
echo
bash scripts/run_LLaDA_gpqa_novv.sh 20 0.125 0.25 $MODEL_PATH


echo "============== HumanEval =============="
echo "$(date '+%Y-%m-%d %H:%M:%S') - Running HumanEval baseline..."
echo
bash scripts/run_LLaDA_humaneval_Instruct.sh $MODEL_PATH

echo "$(date '+%Y-%m-%d %H:%M:%S') - Running HumanEval testing..."
echo
bash scripts/run_LLaDA_humaneval_novv.sh 20 0.0625 0.125 $MODEL_PATH


echo "============== MBPP =============="
echo "$(date '+%Y-%m-%d %H:%M:%S') - Running MBPP baseline..."
echo
bash scripts/run_LLaDA_mbpp_Instruct.sh $MODEL_PATH

echo "$(date '+%Y-%m-%d %H:%M:%S') - Running MBPP testing..."
echo
bash scripts/run_LLaDA_mbpp_novv.sh 20 0.0625 0.125 $MODEL_PATH


echo "============== MMLU-Pro =============="
echo "$(date '+%Y-%m-%d %H:%M:%S') - Running MMLU-Pro baseline..."
echo
bash scripts/run_LLaDA_mmlu_pro_Instruct.sh $MODEL_PATH

echo "$(date '+%Y-%m-%d %H:%M:%S') - Running MMLU-Pro testing..."
echo
bash scripts/run_LLaDA_mmlu_pro_novv.sh 16 0.03125 0.125 $MODEL_PATH

