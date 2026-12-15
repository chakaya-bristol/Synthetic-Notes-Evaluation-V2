#!/bin/bash
#SBATCH --job-name=gen
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --time=12:00:00
#SBATCH --output=/projects/b6v/logs/gen_%x_%j.log

module load cray-python/3.11.7
source ~/mimic_nlp/bin/activate

export TMPDIR=/projects/b6v/tmp/$SLURM_JOB_ID
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export TRITON_CACHE_DIR=$TMPDIR/triton
export XDG_CACHE_HOME=$TMPDIR/cache
export VLLM_CACHE_ROOT=$TMPDIR/vllm
export HF_HOME=/projects/b6v/hf_home
mkdir -p $TORCHINDUCTOR_CACHE_DIR $TRITON_CACHE_DIR $XDG_CACHE_HOME $VLLM_CACHE_ROOT $HF_HOME

export TP_SIZE=${SLURM_GPUS_ON_NODE:-4}   # tensor-parallel = GPUs allocated
export PP_SIZE=1

echo "PYTHON: $(~/mimic_nlp/bin/python -c 'import sys; print(sys.executable)')"
~/mimic_nlp/bin/python -c "import tiktoken; print('tiktoken', tiktoken.__version__)" || echo "NO TIKTOKEN IN JOB ENV"

~/mimic_nlp/bin/python generation_refined.py $1 $2 $3