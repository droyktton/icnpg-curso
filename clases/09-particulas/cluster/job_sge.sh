#!/bin/bash
# Job para SGE (qsub). Enviar desde clases/09-particulas/cluster:
#     qsub job_sge.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  -l h=compute-6-4
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N particulas
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=4G
#$ -l h_rt=01:00:00

source ../../entorno.sh    # CUDA del cluster: ver clases/entorno.sh

echo "GPU asignada: $SGE_GPU en $(hostname)"

./barrido.sh 10 17                  # N cuerpos: N = 2^10 ... 2^17
PROG=md ./barrido.sh 10 20          # dinámica molecular: N = 2^10 ... 2^20
