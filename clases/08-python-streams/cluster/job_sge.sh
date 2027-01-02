#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/08-python-streams/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-4
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N streams
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=8G
#$ -l h_rt=01:00:00

source ../../entorno.sh python    # CUDA y Python (CuPy) del cluster: ver clases/entorno.sh

echo "GPU asignada: $SGE_GPU en $(hostname)"

./barrido.sh 16 26                  # streams.cu (CUDA C++)

if python3 -c "import cupy" 2>/dev/null; then
    python3 ../cupy_medir.py 16 26 --csv
else
    echo "CuPy no está instalado: salteo cupy_medir.py" >&2
fi
