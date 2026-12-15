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

export RAY_AUTH_MODE=disabled
export TMPDIR=/projects/b6v/tmp/$SLURM_JOB_ID
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export TRITON_CACHE_DIR=$TMPDIR/triton
export XDG_CACHE_HOME=$TMPDIR/xdg
export VLLM_CACHE_ROOT=$TMPDIR/vllm
export HF_HOME=/projects/b6v/hf_cache

RAYTMP=/dev/shm/ray_$SLURM_JOB_ID

mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$VLLM_CACHE_ROOT" "$RAYTMP"

# env string re-exported on every node (batch expands these to literal Lustre paths)
ENVSET="export RAY_AUTH_MODE=disabled RAY_raylet_start_wait_time_s=120 TMPDIR=$TMPDIR TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR=$TRITON_CACHE_DIR XDG_CACHE_HOME=$XDG_CACHE_HOME VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT HF_HOME=$HF_HOME"


# --- start Ray across the allocated nodes ---
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
head=$(echo "$nodes" | head -n1)
head_ip=$(srun --overlap --nodes=1 --ntasks=1 -w "$head" hostname --ip-address)
port=6379

srun --overlap --nodes=1 --ntasks=1 -w "$head" \
  bash -c "$ENVSET; mkdir -p $RAYTMP; ray start --head --node-ip-address=$head_ip --port=$port --temp-dir=$RAYTMP --block" &
sleep 20
for node in $(echo "$nodes" | tail -n +2); do
  srun --overlap --nodes=1 --ntasks=1 -w "$node" \
    bash -c "$ENVSET; mkdir -p $RAYTMP; ray start --address=$head_ip:$port --temp-dir=$RAYTMP --block" &
  sleep 10
done
sleep 60

export RAY_ADDRESS=$head_ip:$port
~/mimic_nlp/bin/ray status || true

export TP_SIZE=4
export PP_SIZE=$SLURM_NNODES
~/mimic_nlp/bin/python generation_refined.py $1 $2 $3