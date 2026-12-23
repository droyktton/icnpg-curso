#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/12-gpus-dl/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=compute-6-9
#SBATCH --job-name=gpus_dl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=gpus_dl_%j.out

module load cuda        # versiones disponibles: module avail cuda

# Que CUDA numere las GPUs igual que nvidia-smi (por bus PCI).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# SLURM ya fija CUDA_VISIBLE_DEVICES con la GPU asignada.
echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

# CuPy: el entorno "icnpg" de la guía del cluster, creado una vez desde el frontend.
module load miniconda 2>/dev/null && source activate icnpg 2>/dev/null || true
python3 ../dl_medir.py --csv
