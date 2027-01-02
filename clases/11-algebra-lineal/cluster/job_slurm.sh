#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/11-algebra-lineal/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=node211
#SBATCH --job-name=algebra-lineal
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=algebra-lineal_%j.out

source ../../entorno.sh python    # CUDA y Python (CuPy) del cluster: ver clases/entorno.sh

echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

./barrido.sh 16 23                  # spmv.cu: n = 2^16 ... 2^23 filas

if python3 -c "import cupy" 2>/dev/null; then
    mkdir -p resultados
    (cd resultados && python3 ../../densa_medir.py 8192 && mv resultados/*_densa.csv . && rmdir resultados)
else
    echo "CuPy no está instalado: salteo densa_medir.py" >&2
fi
