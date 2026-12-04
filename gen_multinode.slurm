#!/bin/bash
#SBATCH --job-name=gen_big
#SBATCH --partition=workq
#SBATCH --nodes=3
#SBATCH --gpus-per-node=4
#SBATCH --time=24:00:00
#SBATCH --output=/projects/b6v/logs/gen_%x_%j.log

module load cray-python/3.11.7
source ~/mimic_nlp/bin/activate

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET

export TMPDIR=/projects/b6v/tmp/$SLURM_JOB_ID
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export TRITON_CACHE_DIR=$TMPDIR/triton
export XDG_CACHE_HOME=$TMPDIR/xdg
export VLLM_CACHE_ROOT=$TMPDIR/vllm
export HF_HOME=/projects/b6v/hf_cache
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT"

# --- start Ray across the allocated nodes ---
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
head=$(echo "$nodes" | head -n1)
head_ip=$(srun --nodes=1 --ntasks=1 -w "$head" hostname --ip-address)
port=6379

srun --nodes=1 --ntasks=1 -w "$head" \
  ray start --head --node-ip-address="$head_ip" --port=$port --block &
sleep 20
for node in $(echo "$nodes" | tail -n +2); do
  srun --nodes=1 --ntasks=1 -w "$node" \
    ray start --address="$head_ip:$port" --block &
done
sleep 20


export TP_SIZE=4                  # GPUs per node (NVLink)
export PP_SIZE=$SLURM_NNODES  
    # pipeline stages = number of nodes
~/mimic_nlp/bin/python generation.py $1 $2 $3