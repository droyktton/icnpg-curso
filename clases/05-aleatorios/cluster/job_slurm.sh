#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/05-aleatorios/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=node211
#SBATCH --job-name=aleatorios
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=aleatorios_%j.out

source ../../entorno.sh    # CUDA del cluster: ver clases/entorno.sh

echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

./barrido.sh 14 28                  # pi: N = 2^14 ... 2^28 puntos
PROG=ising ./barrido.sh 6 13        # Ising: L = 2^6 ... 2^13
