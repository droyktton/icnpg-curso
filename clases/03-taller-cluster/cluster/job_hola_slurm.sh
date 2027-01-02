#!/bin/bash
# Primer job del taller: ¿qué GPU me tocó y qué puede dar? Enviar desde esta carpeta:
#     sbatch job_hola_slurm.sh
# Para pedir un nodo (y así un modelo de GPU):  sbatch --nodelist=node211 job_hola_slurm.sh
#SBATCH --job-name=hola_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=hola_%j.out

module load cuda                         # CUDA 13.1 (module avail cuda)
export CUDA_DEVICE_ORDER=PCI_BUS_ID      # misma numeración que nvidia-smi

echo "nodo: $(hostname)   job: $SLURM_JOB_ID   GPU asignada: $CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv

# Se compila en el nodo, donde está la GPU: -arch=native elige su arquitectura.
nvcc -arch=native ../../01-primer-kernel/propiedades.cu -o propiedades_$(hostname -s)
./propiedades_$(hostname -s)
