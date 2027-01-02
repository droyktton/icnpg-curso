#!/bin/bash
# escalar.sh — ¿el tiempo crece como N², como dice la cuenta? Barrido largo en N para la charla.
#
# Cada paso actualiza N² celdas: si la GPU está llena, el tiempo por paso tiene que crecer
# como N² (pendiente 1 contra el número de celdas, en escala log-log). Con N chico la GPU
# queda medio vacía y el tiempo casi no cambia: lo limita la latencia de lanzar el kernel.
#
#   GPU (residente, float):  N = 2^5 ... 2^14   (si entra en la memoria de la GPU)
#   CPU (serial, OpenMP) y GPU ingenua:  N = 2^5 ... 2^KCPU   (por defecto 2^12: tardan)
#
# Enviar desde clases/14-portar/charla:
#     sbatch escalar.sh            qsub escalar.sh            (KCPU=13 sbatch escalar.sh)
# Deja resultados/<gpu>_<host>_<fecha>_escala.csv, con las mismas columnas que medir.sh.
#SBATCH --job-name=gs_escala
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=escala_%j.out
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N gs_escala
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=8G
#$ -l h_rt=01:30:00
set -euo pipefail
source ../../entorno.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-${NSLOTS:-4}}}
KCPU=${KCPU:-12}
PASOS=${PASOS:-500}

DIR=$(pwd); SRC="$DIR/.."
GPU_ID=${CUDA_VISIBLE_DEVICES:-0}; GPU_ID=${GPU_ID%%,*}
NOMBRE=$(nvidia-smi -i "$GPU_ID" --query-gpu=name --format=csv,noheader | tr ' ' '_')
MEM_MB=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.total --format=csv,noheader,nounits)
TAG="${NOMBRE}_$(hostname -s)_$(date +%Y%m%d-%H%M%S)_escala"
mkdir -p resultados
TMP=$(mktemp -d); cd "$TMP"
g++ -O3 "$SRC/gs_serial.cpp" -o gs_serial
g++ -O3 -march=native -fopenmp "$SRC/gs_cpu.cpp" -o gs_cpu
nvcc -O3 -arch=native "$SRC/gs_gpu.cu" -o gs_gpu
nvcc -O3 -arch=native "$SRC/gs_gpu_ingenuo.cu" -o gs_gpu_ingenuo
{
    echo "fecha: $(date -Iseconds)  host: $(hostname)  job: ${SLURM_JOB_ID:-${JOB_ID:-?}}  pasos: $PASOS"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2) (OMP_NUM_THREADS=$OMP_NUM_THREADS)"
    nvcc --version | tail -n 1
    nvidia-smi -i "$GPU_ID" --query-gpu=name,driver_version,memory.total --format=csv
} > "$DIR/resultados/$TAG.txt"

CSV="$DIR/resultados/$TAG.csv"
echo "gpu,cc,log2n,version,pasos,s_total,s_act,s_obs,s_foto,mceldas,err,vfin" > "$CSV"
for k in $(seq 5 14); do
    # 4 campos de N² doubles (u, v y sus copias nuevas): que entren con margen
    bytes=$(( 32 << (2 * k) ))
    if [ $(( bytes / 1048576 )) -gt $(( MEM_MB * 8 / 10 )) ]; then echo "N = 2^$k no entra en la GPU" >&2; break; fi
    echo "N = 2^$k" >&2
    if [ "$k" -le "$KCPU" ]; then
        ./gs_serial "$k" "$PASOS" --csv >> "$CSV"
        ./gs_cpu "$k" "$PASOS" --csv >> "$CSV"
        ./gs_gpu_ingenuo "$k" "$PASOS" --csv >> "$CSV"
    fi
    ./gs_gpu "$k" "$PASOS" --csv >> "$CSV"
    rm -f final_serial.bin foto_*.bin
done
cd "$DIR" && rm -rf "$TMP"
echo "Listo: $CSV" >&2
