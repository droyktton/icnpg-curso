#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/07-thrust-iteradores/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-4
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N sir
#$ -q gpu
#$ -l gpu=1
#$ -pe smp 4
#$ -l memoria_a_usar=4G
#$ -l h_rt=01:00:00

source ../../entorno.sh    # CUDA del cluster: ver clases/entorno.sh

# La versión CPU usa OpenMP: tantos hilos como núcleos asignados por SGE (-pe smp 4 arriba).
export OMP_NUM_THREADS=${NSLOTS:-1}

echo "GPU asignada: $SGE_GPU en $(hostname), $OMP_NUM_THREADS hilos de CPU"

./barrido.sh 10 24
