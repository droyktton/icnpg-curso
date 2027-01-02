#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/14-portar/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=node211
#SBATCH --job-name=portar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4          # para la versión de CPU con OpenMP
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=portar_%j.out

source ../../entorno.sh    # CUDA del cluster: ver clases/entorno.sh

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname), $OMP_NUM_THREADS hilos de CPU"

./medir.sh ${1:-8} ${2:-11} ${3:-500}   # N = 2^8 ... 2^11, 500 pasos, y el barrido de (F, k)
                                        # (otros: sbatch job_slurm.sh 8 12 500 / qsub job_sge.sh 8 12 500)
