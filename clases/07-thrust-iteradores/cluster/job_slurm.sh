#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/07-thrust-iteradores/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=compute-6-9
#SBATCH --job-name=sir
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=sir_%j.out

module load cuda        # versiones disponibles: module avail cuda

# Que CUDA numere las GPUs igual que nvidia-smi (por bus PCI).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# SLURM ya fija CUDA_VISIBLE_DEVICES con la GPU asignada.

# La versión CPU usa OpenMP: tantos hilos como núcleos pedidos con --cpus-per-task.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname), $OMP_NUM_THREADS hilos de CPU"

./barrido.sh 10 24
