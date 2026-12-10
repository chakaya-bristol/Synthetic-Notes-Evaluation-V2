#!/bin/bash
#SBATCH --job-name=cbert_xai
#SBATCH --partition=workq
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --output=/projects/b6v/logs/cbert_xai_%j.log

module load cray-python/3.11.7
source ~/mimic_nlp/bin/activate
export HF_HOME=/projects/b6v/hf_cache

CB=$(find ~/Synthetic-Notes-Evaluation-V2 -name clinicalbert_xai.py | head -1)
echo "Running $CB"
DO_GLOBAL=0 ~/mimic_nlp/bin/python -u "$CB"