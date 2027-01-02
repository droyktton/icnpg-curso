#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/10-edps-fft/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=node211
#SBATCH --job-name=edps-fft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=edps-fft_%j.out

source ../../entorno.sh python    # CUDA y Python (CuPy) del cluster: ver clases/entorno.sh

echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

./barrido.sh 8 13                   # calor.cu: grillas de 2^8 x 2^8 ... 2^13 x 2^13

if python3 -c "import cupy" 2>/dev/null; then
    mkdir -p resultados
    (cd resultados && python3 ../../fft_medir.py 7 13 && mv resultados/*_fft.csv . && rmdir resultados)
else
    echo "CuPy no está instalado: salteo fft_medir.py" >&2
fi
