#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/14-portar/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-4
# La versión de CPU con OpenMP usa los núcleos pedidos con -pe smp (abajo): $NSLOTS hilos.
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N portar
#$ -q gpu
#$ -l gpu=1
#$ -pe smp 4
#$ -l memoria_a_usar=4G
#$ -l h_rt=00:30:00

source ../../entorno.sh    # CUDA del cluster: ver clases/entorno.sh

export OMP_NUM_THREADS=${NSLOTS:-1}

echo "GPU asignada: $SGE_GPU en $(hostname), $OMP_NUM_THREADS hilos de CPU"

./medir.sh ${1:-8} ${2:-11} ${3:-500}   # N = 2^8 ... 2^11, 500 pasos, y el barrido de (F, k)
                                        # (otros: sbatch job_slurm.sh 8 12 500 / qsub job_sge.sh 8 12 500)
