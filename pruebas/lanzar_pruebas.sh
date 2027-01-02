#!/bin/bash
# lanzar_pruebas.sh — encola probar_todo.sh en un nodo de cada modelo de GPU, en los dos
# clusters. Correr desde el frontend de SLURM (el de Rocks se alcanza por ssh; el disco es
# el mismo en los dos):
#
#   pruebas/lanzar_pruebas.sh              # todos los nodos de las listas de abajo
#   pruebas/lanzar_pruebas.sh slurm        # solo SLURM   (o: sge)
#
# Al terminar:  pruebas/resumen.sh   (junta las tablas)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p resultados

ROCKS=${ROCKS:-10.73.25.223}
# Un nodo por modelo de GPU. Actualizar si cambia el cluster (sinfo -N -o "%N %G" / qhost -F gpu).
NODOS_SLURM="node210 node211 node212 node213"     # RTX 3080, RTX 5070 Ti, RTX 3080 Ti, A10
NODOS_SGE="compute-6-2 compute-6-4 compute-6-5"   # GTX TITAN X (gpushort), RTX 2080 Ti, RTX 2070

que=${1:-todos}
if [ "$que" != sge ]; then
    for n in $NODOS_SLURM; do sbatch --nodelist="$n" probar_todo.sh; done
fi
if [ "$que" != slurm ]; then
    DIR=$(pwd)
    for n in $NODOS_SGE; do
        q=gpu; [ "$n" = compute-6-2 ] && q=gpushort   # la TITAN X está solo en gpushort (20 min)
        rt=00:40:00; [ $q = gpushort ] && rt=00:19:00
        ssh -o BatchMode=yes "$ROCKS" "cd '$DIR' && qsub -q $q -l h=$n -l h_rt=$rt probar_todo.sh"
    done
fi
