#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/14-portar/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=compute-6-9
#SBATCH --job-name=portar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4          # para la versión de CPU con OpenMP
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=portar_%j.out

module load cuda        # versiones disponibles: module avail cuda

# Que CUDA numere las GPUs igual que nvidia-smi (por bus PCI).
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

# SLURM ya fija CUDA_VISIBLE_DEVICES con la GPU asignada.
echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname), $OMP_NUM_THREADS hilos de CPU"

./medir.sh 8 11 500                 # N = 2^8 ... 2^11, 500 pasos, y el barrido de (F, k)
