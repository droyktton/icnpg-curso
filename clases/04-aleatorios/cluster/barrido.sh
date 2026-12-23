#!/bin/bash
# Barrido de tamaños. Corre igual en Colab y en el cluster.
#
#   ./barrido.sh [log2N_min] [log2N_max]
#
# Compila el programa de la clase para la GPU que tiene asignada, lo corre para N = 2^k y
# deja un CSV con una fila por (tamaño, versión) más un .txt con el entorno de la medición.
# Este archivo es igual en todas las clases salvo por estas líneas:
PROG=${PROG:-aleatorios}        # programa: $PROG.cu (aleatorios o ising: PROG=ising ./barrido.sh 6 13)
LIBS="-lcurand"                 # bibliotecas a enlazar
if [ "$PROG" = ising ]; then    # log2n = log2 L, red de L x L; tasa: spins por ns
    CABECERA="gpu,cc,log2n,version,ms,ms_sd,ms_min,tasa,m,e,err_rel"; KMIN_DEF=6; KMAX_DEF=13
else                            # log2n = log2 N puntos; gps: Gpuntos/s
    CABECERA="gpu,cc,log2n,version,ms,ms_sd,ms_min,gps,pi,err_sigma"; KMIN_DEF=14; KMAX_DEF=28
fi
# ---------------------------------------------------------------------------------------
set -euo pipefail

KMIN=${1:-$KMIN_DEF}
KMAX=${2:-$KMAX_DEF}
DIR=$(cd "$(dirname "$0")" && pwd)
SRC="$DIR/../$PROG.cu"
[ -f "$SRC" ] || SRC="$DIR/$PROG.cu"            # en Colab todo queda en la misma carpeta

export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}   # misma numeración que nvidia-smi
# GPU asignada: el sistema de colas la expone como dispositivo 0 con CUDA_VISIBLE_DEVICES.
GPU_ID=${CUDA_VISIBLE_DEVICES:-0}
GPU_ID=${GPU_ID%%,*}
NOMBRE=$(nvidia-smi -i "$GPU_ID" --query-gpu=name --format=csv,noheader | tr ' ' '_')
HOST=$(hostname -s)
TAG="${NOMBRE}_${HOST}_$(date +%Y%m%d-%H%M%S)_${PROG}"
OUT="$DIR/resultados"
mkdir -p "$OUT"

# Arquitectura: -arch=native si el nvcc lo soporta (CUDA >= 11.6); si no, la capacidad de
# cómputo que informa nvidia-smi; si tampoco, un binario para varias generaciones.
BIN="$OUT/${PROG}_${HOST}"
if nvcc -O3 -arch=native "$SRC" -o "$BIN" $LIBS 2>/dev/null; then
    ARCH=native
else
    CC=$(nvidia-smi -i "$GPU_ID" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '.') || CC=""
    if [ -n "$CC" ]; then
        ARCH="sm_$CC"
        nvcc -O3 -arch="$ARCH" "$SRC" -o "$BIN" $LIBS
    else
        ARCH="fatbin 61/75/86"
        nvcc -O3 -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 \
             -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86 \
             "$SRC" -o "$BIN" $LIBS
    fi
fi

# Entorno: sin esto los números no se pueden comparar ni reproducir.
{
    echo "fecha:    $(date -Iseconds)"
    echo "host:     $(hostname)"
    echo "job:      ${JOB_ID:-${SLURM_JOB_ID:-interactivo}}"
    echo "arch:     $ARCH"
    nvcc --version | tail -n 2
    echo "cpu:      $(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2 | sed 's/^ //') ($(nproc) núcleos disponibles, OMP_NUM_THREADS=${OMP_NUM_THREADS:-sin fijar})"
    nvidia-smi -i "$GPU_ID" --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv
} > "$OUT/$TAG.txt"

CSV="$OUT/$TAG.csv"
echo "$CABECERA" > "$CSV"
for k in $(seq "$KMIN" "$KMAX"); do
    echo "N = 2^$k" >&2
    "$BIN" "$k" --csv >> "$CSV"
done
echo "Listo: $CSV" >&2
