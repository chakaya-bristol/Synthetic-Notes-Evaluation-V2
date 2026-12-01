#!/bin/bash
#SBATCH --job-name=gen
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=12:00:00
#SBATCH --output=/projects/b6v/logs/gen_%x_%j.log

module load cray-python/3.11.7
source ~/mimic_nlp/bin/activate

export TP_SIZE=${SLURM_GPUS_ON_NODE:-4}   # tensor-parallel = GPUs allocated
export PP_SIZE=1
python generate_vllm.py $1 $2 $3