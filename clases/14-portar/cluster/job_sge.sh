#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/14-portar/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-9
# Para la versión de CPU con OpenMP conviene pedir varios núcleos con -pe (consultar el
# nombre del entorno paralelo con qconf -spl); si no, corre con 1 hilo.
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N portar
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=4G
#$ -l h_rt=00:30:00

module load cuda        # versiones disponibles: module avail cuda

# Que CUDA numere las GPUs igual que nvidia-smi (por bus PCI).
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=${NSLOTS:-1}

# SGE informa la GPU asignada en $SGE_GPU; la hacemos la única visible para el programa.
export CUDA_VISIBLE_DEVICES=$SGE_GPU
echo "GPU asignada: $SGE_GPU en $(hostname), $OMP_NUM_THREADS hilos de CPU"

./medir.sh 8 11 500                 # N = 2^8 ... 2^11, 500 pasos, y el barrido de (F, k)
