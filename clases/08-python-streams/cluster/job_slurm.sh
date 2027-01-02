#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/08-python-streams/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=node211
#SBATCH --job-name=streams
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=streams_%j.out

source ../../entorno.sh python    # CUDA y Python (CuPy) del cluster: ver clases/entorno.sh

echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

./barrido.sh 16 26                  # streams.cu (CUDA C++)

if python3 -c "import cupy" 2>/dev/null; then
    python3 ../cupy_medir.py 16 26 --csv
else
    echo "CuPy no está instalado: salteo cupy_medir.py" >&2
fi
