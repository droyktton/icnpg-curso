#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/12-gpus-dl/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-9
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N gpus_dl
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=4G
#$ -l h_rt=00:30:00

module load cuda        # versiones disponibles: module avail cuda

# Que CUDA numere las GPUs igual que nvidia-smi (por bus PCI).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# SGE informa la GPU asignada en $SGE_GPU; la hacemos la única visible para el programa.
export CUDA_VISIBLE_DEVICES=$SGE_GPU
echo "GPU asignada: $SGE_GPU en $(hostname)"

# CuPy: el entorno "icnpg" de la guía del cluster, creado una vez desde el frontend.
module load miniconda 2>/dev/null && source activate icnpg 2>/dev/null || true
python3 ../dl_medir.py --csv
