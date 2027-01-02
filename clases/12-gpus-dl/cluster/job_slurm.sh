#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/12-gpus-dl/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=node211
#SBATCH --job-name=gpus_dl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=gpus_dl_%j.out

source ../../entorno.sh python    # CUDA y Python (CuPy) del cluster: ver clases/entorno.sh

echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

python3 ../dl_medir.py --csv
