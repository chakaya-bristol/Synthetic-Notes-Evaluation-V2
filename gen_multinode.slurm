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