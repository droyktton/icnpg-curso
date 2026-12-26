#!/bin/bash
# Mide las cinco versiones de Gray-Scott. Corre igual en Colab y en el cluster.
#
#   ./medir.sh [log2N_min] [log2N_max] [pasos]        (por defecto N = 2^8 ... 2^11, 500 pasos)
#
# Para cada N corre primero el serial (que deja final_serial.bin, la referencia), después la
# CPU con OpenMP, la GPU ingenua y la GPU residente (double y float). Al final, el barrido de
# 64 sistemas de 128 x 128, uno por uno y todos juntos. Deja un CSV y un .txt con el entorno.
set -euo pipefail

KMIN=${1:-8}
KMAX=${2:-11}
PASOS=${3:-500}
DIR=$(cd "$(dirname "$0")" && pwd)
SRC="$DIR/.."
[ -f "$SRC/gs_serial.cpp" ] || SRC="$DIR"           # en Colab todo queda en la misma carpeta

export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
GPU_ID=${CUDA_VISIBLE_DEVICES:-0}
GPU_ID=${GPU_ID%%,*}
NOMBRE=$(nvidia-smi -i "$GPU_ID" --query-gpu=name --format=csv,noheader | tr ' ' '_')
HOST=$(hostname -s)
TAG="${NOMBRE}_${HOST}_$(date +%Y%m%d-%H%M%S)_gs"
OUT="$DIR/resultados"
TMP=$(mktemp -d)                                    # las fotos y la referencia, aparte
mkdir -p "$OUT"
# Hilos de OpenMP: los núcleos que el sistema de colas asignó al trabajo.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-${NSLOTS:-$(nproc)}}}

g++ -O3 "$SRC/gs_serial.cpp" -o "$TMP/gs_serial"
g++ -O3 -march=native -fopenmp "$SRC/gs_cpu.cpp" -o "$TMP/gs_cpu"
if nvcc -O3 -arch=native "$SRC/gs_gpu.cu" -o "$TMP/gs_gpu" 2>/dev/null; then
    ARCH=native
    nvcc -O3 -arch=native "$SRC/gs_gpu_ingenuo.cu" -o "$TMP/gs_gpu_ingenuo"
else
    ARCH=sm_$(nvidia-smi -i "$GPU_ID" --query-gpu=compute_cap --format=csv,noheader | tr -d '.')
    nvcc -O3 -arch="$ARCH" "$SRC/gs_gpu.cu" -o "$TMP/gs_gpu"
    nvcc -O3 -arch="$ARCH" "$SRC/gs_gpu_ingenuo.cu" -o "$TMP/gs_gpu_ingenuo"
fi

{
    echo "fecha:    $(date -Iseconds)"
    echo "host:     $(hostname)"
    echo "job:      ${JOB_ID:-${SLURM_JOB_ID:-interactivo}}"
    echo "arch:     $ARCH"
    echo "g++:      $(g++ --version | head -n 1)"
    nvcc --version | tail -n 2
    echo "cpu:      $(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2 | sed 's/^ //') ($(nproc) núcleos disponibles, OMP_NUM_THREADS=$OMP_NUM_THREADS)"
    nvidia-smi -i "$GPU_ID" --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv
} > "$OUT/$TAG.txt"

CSV="$OUT/$TAG.csv"
echo "gpu,cc,log2n,version,pasos,s_total,s_act,s_obs,s_foto,mceldas,err,vfin" > "$CSV"
cd "$TMP"
for k in $(seq "$KMIN" "$KMAX"); do
    echo "N = 2^$k" >&2
    for p in gs_serial gs_cpu gs_gpu_ingenuo gs_gpu; do
        "./$p" "$k" "$PASOS" --csv >> "$CSV"
    done
done
echo "barrido de parámetros" >&2
./gs_gpu --barrido 7 10000 --csv >> "$CSV"
cp mapa.bin "$OUT/${TAG}_mapa.bin"
cp mapa_fk.txt "$OUT/${TAG}_mapa_fk.txt"
cd "$DIR" && rm -rf "$TMP"
echo "Listo: $CSV" >&2
