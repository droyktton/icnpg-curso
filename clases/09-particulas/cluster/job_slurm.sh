#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/09-particulas/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=node211
#SBATCH --job-name=particulas
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=particulas_%j.out

source ../../entorno.sh    # CUDA del cluster: ver clases/entorno.sh

echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

./barrido.sh 10 17                  # N cuerpos: N = 2^10 ... 2^17
PROG=md ./barrido.sh 10 20          # dinámica molecular: N = 2^10 ... 2^20
