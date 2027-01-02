#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/10-edps-fft/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-4
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N edps-fft
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=4G
#$ -l h_rt=01:00:00

source ../../entorno.sh python    # CUDA y Python (CuPy) del cluster: ver clases/entorno.sh

echo "GPU asignada: $SGE_GPU en $(hostname)"

./barrido.sh 8 13                   # calor.cu: grillas de 2^8 x 2^8 ... 2^13 x 2^13

if python3 -c "import cupy" 2>/dev/null; then
    mkdir -p resultados
    (cd resultados && python3 ../../fft_medir.py 7 13 && mv resultados/*_fft.csv . && rmdir resultados)
else
    echo "CuPy no está instalado: salteo fft_medir.py" >&2
fi
