#!/bin/bash
# Primer job del taller, versión SGE (mientras dure la migración). Enviar desde esta carpeta:
#     qsub job_hola_sge.sh
# Para pedir un nodo:  qsub -l h=compute-6-9 job_hola_sge.sh
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N hola_gpu
#$ -q gpushort
#$ -l gpu=1
#$ -l memoria_a_usar=2G

module load cuda
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$SGE_GPU     # SGE informa la GPU; la dejamos como única visible

echo "nodo: $(hostname)   job: $JOB_ID   GPU asignada: $SGE_GPU"
nvidia-smi -i 0 --query-gpu=name,memory.total,clocks.max.sm --format=csv

nvcc -arch=native ../../01-primer-kernel/propiedades.cu -o propiedades_$(hostname -s)
./propiedades_$(hostname -s)
