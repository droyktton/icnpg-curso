#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/01-primer-kernel/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=compute-6-9
#SBATCH --job-name=suma
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=suma_%j.out

module load cuda        # versiones disponibles: module avail cuda

# Que CUDA numere las GPUs igual que nvidia-smi (por bus PCI).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# SLURM ya fija CUDA_VISIBLE_DEVICES con la GPU asignada.
echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

./barrido.sh 12 27
