#!/bin/bash
# probar_notebooks.sh — ejecuta todos los notebooks de Colab en una GPU de SLURM (necesita el
# entorno "icnpg" con CuPy, PyTorch, transformers, nbclient e ipykernel). Enviar desde pruebas/:
#     sbatch probar_notebooks.sh                       # o --nodelist=node213
#SBATCH --job-name=probar_nb
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=resultados/notebooks_%j.log
source ../clases/entorno.sh python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MPLBACKEND=Agg
python3 probar_notebooks.py "$@"
