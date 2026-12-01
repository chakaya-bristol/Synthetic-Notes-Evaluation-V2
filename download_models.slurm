#!/bin/bash
#SBATCH --job-name=hf_download
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=/projects/b6v/logs/download_%x_%j.log

module load cray-python/3.11.7
source ~/mimic_nlp/bin/activate

export HF_HUB_ENABLE_HF_TRANSFER=1

REPO="$1"
NAME="$2"

python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    '$REPO',
    local_dir='/projects/b6v/models/$NAME',
    token=True,
)
print('Download complete: $REPO')
"