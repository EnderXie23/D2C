#!/bin/bash

export PYTHONWARNINGS="ignore"

# echo "============== BBH =============="
# echo "$(date '+%Y-%m-%d %H:%M:%S') - Running BBH testing..."
# echo
# bash scripts/run_Dream_bbh_Instruct_novv.sh


# echo "============== GPQA =============="
# echo "$(date '+%Y-%m-%d %H:%M:%S') - Running GPQA testing..."
# echo
# bash scripts/run_Dream_gpqa_Instruct_novv.sh


echo "============== HumanEval =============="
echo "$(date '+%Y-%m-%d %H:%M:%S') - Running HumanEval testing..."
echo
bash scripts/run_Dream_humaneval_Instruct_novv.sh


# echo "============== GSM8K =============="
# echo "$(date '+%Y-%m-%d %H:%M:%S') - Running GSM8K testing..."
# echo
# bash scripts/run_Dream_gsm8k_Instruct_novv.sh


# echo "============== MMLU-Pro =============="
# echo "$(date '+%Y-%m-%d %H:%M:%S') - Running MMLU-Pro baseline..."
# echo
# bash scripts/run_LLaDA_mmlu_pro_Instruct.sh $MODEL_PATH

# echo "$(date '+%Y-%m-%d %H:%M:%S') - Running MMLU-Pro testing..."
# echo
# bash scripts/run_LLaDA_mmlu_pro_novv.sh 16 0.03125 0.125 $MODEL_PATH

