# entorno.sh — carga CUDA (y, si se pide, el Python del curso) según el cluster.
# Lo usan todos los job_slurm.sh y job_sge.sh, desde la carpeta cluster/ de cada clase:
#
#     source ../../entorno.sh           # compilador y bibliotecas de CUDA
#     source ../../entorno.sh python    # lo mismo + Python con NumPy, CuPy (y PyTorch en SLURM)
#
# Si cambian los módulos del cluster, se cambian acá y no en cada job.
#
#                  SLURM (cluster nuevo)                SGE (Rocks, mientras dure)
#   CUDA           module load cuda      (13.1)         module load gcc/11.1.0 cuda/12.2.1-...
#                                                       (el "cuda" por defecto es 11.4: sin -arch=native)
#   Python         conda: entorno "icnpg"               venv: ~/venvs/icnpg-sge
#                  (module load miniconda3)             (module load python-3.10.8-gcc-11.1.0)
#
# Cómo crear cada entorno de Python: ver clases/03-taller-cluster (slides del taller).

export CUDA_DEVICE_ORDER=PCI_BUS_ID           # misma numeración de GPUs que nvidia-smi

if [ -n "${SGE_ROOT:-}" ]; then
    # --- Rocks / SGE. Driver 550: CUDA <= 12.4 en tiempo de ejecución; el toolkit 12.2 sirve
    #     para todas sus GPUs (Maxwell sm_52, Turing sm_75).
    module load gcc/11.1.0 cuda/12.2.1-gcc-11.1.0-fvljoe5
    # Este módulo no agrega las bibliotecas (cuBLAS, cuFFT...) al LD_LIBRARY_PATH: sin esto,
    # "error while loading shared libraries: libcublas.so.12".
    export LD_LIBRARY_PATH=$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    # SGE informa la GPU asignada en $SGE_GPU: que sea la única visible (dispositivo 0).
    [ -n "${SGE_GPU:-}" ] && export CUDA_VISIBLE_DEVICES=$SGE_GPU
    ICNPG_CLUSTER=sge
    if [ "${1:-}" = python ]; then
        module load python-3.10.8-gcc-11.1.0 2>/dev/null
        if [ -f "$HOME/venvs/icnpg-sge/bin/activate" ]; then
            source "$HOME/venvs/icnpg-sge/bin/activate"
        else
            echo "entorno.sh: no encuentro ~/venvs/icnpg-sge (ver el taller del cluster)" >&2
        fi
    fi
else
    # --- SLURM. Driver 610 (CUDA 13); las GPUs van de Ampere (sm_86) a Blackwell (sm_120).
    module load cuda
    ICNPG_CLUSTER=slurm
    # SLURM ya deja en CUDA_VISIBLE_DEVICES solo la GPU asignada.
    if [ "${1:-}" = python ]; then
        module load miniconda3
        # "source activate icnpg" no hace nada con el conda 26 del cluster (y no da error):
        # hay que pasar por el "hook" de conda.
        eval "$(conda shell.bash hook 2>/dev/null)"
        if ! conda activate icnpg 2>/dev/null; then
            echo "entorno.sh: no encuentro el entorno de conda 'icnpg' (ver el taller del cluster)" >&2
        fi
    fi
fi
export ICNPG_CLUSTER

# (ojo: un "source" sin argumentos ve los del job que lo llama; por eso se compara con "python")
ICNPG_PY=""; [ "${1:-}" = python ] && ICNPG_PY=", $(python3 --version 2>&1)"
echo "entorno: $ICNPG_CLUSTER en $(hostname -s), GPU ${CUDA_VISIBLE_DEVICES:-?}," \
     "$(nvcc --version | grep -o 'release [0-9.]*')$ICNPG_PY" >&2
unset ICNPG_PY
