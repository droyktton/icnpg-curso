#!/bin/bash
# Primer job del taller, versión SGE (mientras dure la migración). Enviar desde esta carpeta:
#     qsub job_hola_sge.sh
# Para pedir un nodo:  qsub -l h=compute-6-4 job_hola_sge.sh
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N hola_gpu
#$ -q gpushort
#$ -l gpu=1
#$ -l memoria_a_usar=2G

# En Rocks el "cuda" por defecto es la 11.4 (no conoce -arch=native): pedir la 12.2, que
# necesita un gcc moderno. Los jobs de cada clase hacen esto con ../../entorno.sh.
module load gcc/11.1.0 cuda/12.2.1-gcc-11.1.0-fvljoe5
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH   # el módulo no lo hace
export CUDA_DEVICE_ORDER=PCI_BUS_ID      # misma numeración que nvidia-smi
export CUDA_VISIBLE_DEVICES=$SGE_GPU     # SGE informa la GPU; la dejamos como única visible

echo "nodo: $(hostname)   job: $JOB_ID   GPU asignada: $SGE_GPU"
nvidia-smi -i 0 --query-gpu=name,memory.total,clocks.max.sm --format=csv

nvcc -arch=native ../../01-primer-kernel/propiedades.cu -o propiedades_$(hostname -s)
./propiedades_$(hostname -s)
