#!/bin/bash
#SBATCH --job-name=hf_download
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=/projects/b6v/logs/download_%x_%j.log

source ~/miniforge3/bin/activate
conda activate mimic_nlp

pip install -q huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1

REPO="$1"
NAME="$2"

python -c "
from huggingface_hub import snapshot_download
import os
snapshot_download(
    '$REPO',
    local_dir='/projects/b6v/models/$NAME',
    token=os.environ['HF_TOKEN'],
)
print('Download complete: $REPO')
"