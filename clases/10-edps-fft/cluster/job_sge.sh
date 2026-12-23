#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/10-edps-fft/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-9
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N edps-fft
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=4G
#$ -l h_rt=01:00:00

module load cuda        # versiones disponibles: module avail cuda

# Que CUDA numere las GPUs igual que nvidia-smi (por bus PCI).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# SGE informa la GPU asignada en $SGE_GPU; la hacemos la única visible para el programa.
export CUDA_VISIBLE_DEVICES=$SGE_GPU
echo "GPU asignada: $SGE_GPU en $(hostname)"

./barrido.sh 8 13                   # calor.cu: grillas de 2^8 x 2^8 ... 2^13 x 2^13

# FFT de distintos tamaños con CuPy, si está instalado: el entorno "icnpg" de la guía del
# cluster (con CuPy), creado una vez desde el frontend.
module load miniconda 2>/dev/null && source activate icnpg 2>/dev/null || true
if python3 -c "import cupy" 2>/dev/null; then
    mkdir -p resultados
    (cd resultados && python3 ../../fft_medir.py 7 13 && mv resultados/*_fft.csv . && rmdir resultados)
else
    echo "CuPy no está instalado: salteo fft_medir.py" >&2
fi
