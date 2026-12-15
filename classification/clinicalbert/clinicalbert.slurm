#!/bin/bash
#SBATCH --job-name=clinicalbert
#SBATCH --partition=workq
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --output=/projects/b6v/logs/clinicalbert_%j.log

module load cray-python/3.11.7
source ~/mimic_nlp/bin/activate
export HF_HOME=/projects/b6v/hf_cache

cd ~/Synthetic-Notes-Evaluation-V2/classification/clinicalbert
~/mimic_nlp/bin/python -u clinicalbert.py "$@"
