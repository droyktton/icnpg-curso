#!/bin/bash
# Job para SLURM (sbatch). Enviar desde clases/08-python-streams/cluster:
#     sbatch job_slurm.sh
# Para elegir un nodo (y así un modelo de GPU) agregar, por ejemplo:  --nodelist=compute-6-9
#SBATCH --job-name=streams
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=streams_%j.out

module load cuda        # versiones disponibles: module avail cuda

# Que CUDA numere las GPUs igual que nvidia-smi (por bus PCI).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# SLURM ya fija CUDA_VISIBLE_DEVICES con la GPU asignada.
echo "GPU asignada: $CUDA_VISIBLE_DEVICES en $(hostname)"

./barrido.sh 16 26                  # streams.cu (CUDA C++)

# NumPy vs CuPy, si CuPy está instalado: el entorno "icnpg" de la guía del cluster
# (con CuPy), creado una vez desde el frontend.
module load miniconda 2>/dev/null && source activate icnpg 2>/dev/null || true
if python3 -c "import cupy" 2>/dev/null; then
    python3 ../cupy_medir.py 16 26 --csv
else
    echo "CuPy no está instalado: salteo cupy_medir.py" >&2
fi
