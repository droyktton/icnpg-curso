#!/bin/bash
# probar_todo.sh — prueba rápida de TODOS los códigos del curso en la GPU que toque.
# Para la cátedra: antes de cada cuatrimestre (o cuando cambia el cluster), correr en cada
# modelo de GPU y mirar la tabla. El mismo archivo sirve para los dos sistemas de colas:
#
#   SLURM:  sbatch --nodelist=node211 pruebas/probar_todo.sh
#   SGE:    qsub -l h=compute-6-4 pruebas/probar_todo.sh
#   (o todos los nodos de una vez: pruebas/lanzar_pruebas.sh)
#
# Para cada programa: compila como lo hace barrido.sh (-arch=native, o sm_XX si el nvcc es
# viejo), lo corre con un tamaño chico y marca FALLA si no compila, si termina con error o si
# la salida dice "¡MAL!" o "nan". Deja la tabla y las salidas en pruebas/resultados/.
#
#SBATCH --job-name=probar_todo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=resultados/probar_%j.log
#$ -cwd
#$ -j y
#$ -S /bin/bash
#$ -N probar_todo
#$ -q gpu
#$ -l gpu=1
#$ -l memoria_a_usar=8G          # compute-6-2 (TITAN X) tiene 11.6 GB
#$ -l h_rt=00:40:00
#$ -o resultados/

RAIZ=$(cd "${SLURM_SUBMIT_DIR:-${SGE_O_WORKDIR:-$(dirname "$0")}}" && git rev-parse --show-toplevel 2>/dev/null) \
    || RAIZ=$(cd "$(dirname "$0")/.." && pwd)
C="$RAIZ/clases"
source "$C/entorno.sh" python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-${NSLOTS:-4}}

GPU_ID=${CUDA_VISIBLE_DEVICES:-0}; GPU_ID=${GPU_ID%%,*}
GPU=$(nvidia-smi -i "$GPU_ID" --query-gpu=name --format=csv,noheader)
CC=$(nvidia-smi -i "$GPU_ID" --query-gpu=compute_cap --format=csv,noheader | tr -d '.')
HOST=$(hostname -s)
TAG="${ICNPG_CLUSTER}_$(echo "$GPU" | tr ' ' '_')_${HOST}"
OUT="$RAIZ/pruebas/resultados/$TAG"
BIN=$(mktemp -d)
rm -rf "$OUT"; mkdir -p "$OUT"
TABLA="$OUT/tabla.txt"

if nvcc -arch=native -x cu /dev/null -c -o /dev/null 2>/dev/null; then ARCH="-arch=native"; else ARCH="-arch=sm_$CC"; fi
{
    echo "# $GPU (sm_$CC) en $HOST, $ICNPG_CLUSTER, job ${SLURM_JOB_ID:-${JOB_ID:-?}}, $(date -Iseconds)"
    echo "# $(nvcc --version | grep release), $ARCH, driver $(nvidia-smi -i "$GPU_ID" --query-gpu=driver_version --format=csv,noheader), $(python3 --version 2>&1)"
    printf "%-8s %-22s %-40s %s\n" ESTADO CLASE PRUEBA SEGUNDOS
} > "$TABLA"
NOK=0; NFALLA=0

# correr CLASE NOMBRE comando...  (el comando corre en $BIN; su salida queda en $OUT/NOMBRE.txt)
correr() {
    local clase=$1 nombre=$2; shift 2
    local log="$OUT/${clase}__${nombre// /_}.txt" t0=$SECONDS estado=OK
    ( cd "$BIN" && timeout 600 "$@" ) > "$log" 2>&1 || estado=FALLA
    grep -qE '¡MAL!|(^|[ ,])-?nan([ ,]|$)|no kernel image|CUDA error|Error|Traceback' "$log" && estado=FALLA
    [ $estado = OK ] && NOK=$((NOK+1)) || NFALLA=$((NFALLA+1))
    printf "%-8s %-22s %-40s %d\n" "$estado" "$clase" "$nombre" $((SECONDS-t0)) | tee -a "$TABLA"
}
# compilar CLASE fuente.cu [flags...]  -> binario con el nombre del fuente, en $BIN
compilar() {
    local clase=$1 src=$2; shift 2
    local b; b=$(basename "${src%.*}")
    correr "$clase" "compilar $b $*" nvcc -O3 $ARCH "$C/$clase/$src" -o "$BIN/$b" "$@"
}

c=01-primer-kernel
compilar $c propiedades.cu;            correr $c "propiedades" ./propiedades
compilar $c suma.cu;                   correr $c "suma 20" ./suma 20
c=02-matrices
compilar $c matmul.cu -lcublas;        correr $c "matmul 9" ./matmul 9
c=03-reduccion
compilar $c reduccion.cu;              correr $c "reduccion 22" ./reduccion 22
c=04-patrones
compilar $c patrones.cu;               correr $c "patrones 20" ./patrones 20
compilar $c ocupacion.cu;              correr $c "ocupacion 22" ./ocupacion 22
compilar $c transpuesta.cu;            correr $c "transpuesta 11" ./transpuesta 11
c=05-aleatorios
compilar $c aleatorios.cu -lcurand;    correr $c "aleatorios 20" ./aleatorios 20
compilar $c ising.cu;                  correr $c "ising 8" ./ising 8
                                       correr $c "ising --sim 7 2.0 200 50" ./ising --sim 7 2.0 200 50
c=06-thrust
compilar $c fusion.cu -Xcompiler -fopenmp;  correr $c "fusion 20" ./fusion 20
compilar $c portable.cu;               correr $c "portable_gpu 22" ./portable 22
INC=$(dirname "$(dirname "$(echo '#include <thrust/version.h>' | nvcc -x cu -M -E - | grep -o '[^ ]*thrust/version.h' | head -1)")")
correr $c "portable_omp (g++)" bash -c "g++ -O3 -fopenmp -x c++ -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_OMP -I$INC $C/$c/portable.cu -o portable_omp && ./portable_omp 22"
correr $c "portable_cpp (g++)" bash -c "g++ -O3 -x c++ -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CPP -I$INC $C/$c/portable.cu -o portable_cpp && ./portable_cpp 22"
c=07-thrust-iteradores
compilar $c iteradores.cu;             correr $c "iteradores" ./iteradores
compilar $c sir.cu -Xcompiler -fopenmp; correr $c "sir 14" ./sir 14
c=08-python-streams
compilar $c streams.cu;                correr $c "streams 20" ./streams 20
                                       correr $c "cupy_medir.py 20" python3 "$C/$c/cupy_medir.py" 20
c=09-particulas
compilar $c nbody.cu;                  correr $c "nbody 12" ./nbody 12
correr $c "compilar nbody_ftz" nvcc -O3 $ARCH -ftz=true -DFTZ "$C/$c/nbody.cu" -o "$BIN/nbody_ftz"
                                       correr $c "nbody_ftz 12" ./nbody_ftz 12
compilar $c md.cu;                     correr $c "md 13" ./md 13
                                       correr $c "md --sim 12 200" ./md --sim 12 200
c=10-edps-fft
compilar $c calor.cu -lcufft;          correr $c "calor 9" ./calor 9
                                       correr $c "fft_medir.py 7 9" python3 "$C/$c/fft_medir.py" 7 9
c=11-algebra-lineal
compilar $c spmv.cu -lcusparse;        correr $c "spmv 18" ./spmv 18
                                       correr $c "densa_medir.py 1024" python3 "$C/$c/densa_medir.py" 1024
c=12-gpus-dl
                                       correr $c "dl_medir.py --d 2048" python3 "$C/$c/dl_medir.py" --d 2048
c=13-red-desde-cero
compilar $c mlp.cu -lcublas;           correr $c "mlp 7" ./mlp 7
                                       correr $c "mlp --entrenar 6 500 100" ./mlp --entrenar 6 500 100
c=14-portar
correr $c "compilar gs_serial (g++)" g++ -O3 "$C/$c/gs_serial.cpp" -o "$BIN/gs_serial"
correr $c "compilar gs_cpu (g++ OpenMP)" g++ -O3 -march=native -fopenmp "$C/$c/gs_cpu.cpp" -o "$BIN/gs_cpu"
compilar $c gs_gpu_ingenuo.cu
compilar $c gs_gpu.cu
correr $c "gs_serial 7 200" ./gs_serial 7 200
correr $c "gs_cpu 7 200" ./gs_cpu 7 200
correr $c "gs_gpu_ingenuo 7 200" ./gs_gpu_ingenuo 7 200
correr $c "gs_gpu 7 200" ./gs_gpu 7 200
correr $c "gs_gpu --barrido 6 200" ./gs_gpu --barrido 6 200

echo "# $NOK OK, $NFALLA FALLA" | tee -a "$TABLA"
rm -rf "$BIN"
