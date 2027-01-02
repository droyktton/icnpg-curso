#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/11-algebra-lineal/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-4
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N algebra-lineal
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=4G
#$ -l h_rt=01:00:00

source ../../entorno.sh python    # CUDA y Python (CuPy) del cluster: ver clases/entorno.sh

echo "GPU asignada: $SGE_GPU en $(hostname)"

./barrido.sh 16 23                  # spmv.cu: n = 2^16 ... 2^23 filas

if python3 -c "import cupy" 2>/dev/null; then
    mkdir -p resultados
    (cd resultados && python3 ../../densa_medir.py 8192 && mv resultados/*_densa.csv . && rmdir resultados)
else
    echo "CuPy no está instalado: salteo densa_medir.py" >&2
fi
