#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/13-red-desde-cero/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=node211
#SBATCH --job-name=red-desde-cero
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=red-desde-cero_%j.out

source ../../entorno.sh    # CUDA del cluster: ver clases/entorno.sh

echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

./barrido.sh 5 12                   # mlp.cu: ancho H = 2^5 ... 2^12, lote B = 4096
