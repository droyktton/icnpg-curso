#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/01-primer-kernel/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-4
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N suma
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=8G
#$ -l h_rt=01:00:00

source ../../entorno.sh    # CUDA del cluster: ver clases/entorno.sh

echo "GPU asignada: $SGE_GPU en $(hostname)"

./barrido.sh 12 27
