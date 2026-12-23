#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/08-python-streams/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-9
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N streams
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=8G
#$ -l h_rt=01:00:00

module load cuda        # versiones disponibles: module avail cuda

# Que CUDA numere las GPUs igual que nvidia-smi (por bus PCI).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# SGE informa la GPU asignada en $SGE_GPU; la hacemos la única visible para el programa.
export CUDA_VISIBLE_DEVICES=$SGE_GPU
echo "GPU asignada: $SGE_GPU en $(hostname)"

./barrido.sh 16 26                  # streams.cu (CUDA C++)

# NumPy vs CuPy, si CuPy está instalado: el entorno "icnpg" de la guía del cluster
# (con CuPy), creado una vez desde el frontend.
module load miniconda 2>/dev/null && source activate icnpg 2>/dev/null || true
if python3 -c "import cupy" 2>/dev/null; then
    python3 ../cupy_medir.py 16 26 --csv
else
    echo "CuPy no está instalado: salteo cupy_medir.py" >&2
fi
