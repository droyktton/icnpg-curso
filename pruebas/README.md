# Pruebas del curso en los clusters

Para la cátedra: comprobar que **todos** los códigos, jobs y notebooks del curso andan en
cada GPU de los dos clusters del CAB, antes de cada cuatrimestre o cuando cambia algo
(módulos, drivers, nodos). Los alumnos no necesitan esta carpeta.

| Archivo | Qué hace |
|---|---|
| `probar_todo.sh` | job (SLURM y SGE a la vez): compila cada `.cu`/`.cpp` como `barrido.sh`, lo corre con un tamaño chico y corre los `.py` de CuPy. Marca FALLA si no compila, si sale con error o si la salida dice `¡MAL!`/`nan`. |
| `lanzar_pruebas.sh` | encola `probar_todo.sh` en un nodo de cada modelo de GPU, en SLURM y (por `ssh`) en Rocks |
| `resumen.sh` | junta las tablas: una columna por GPU, solo las filas con alguna FALLA (`-a`: todas) |
| `probar_notebooks.sh`, `probar_notebooks.py` | ejecuta los notebooks de Colab de principio a fin en una GPU de SLURM, con los archivos del repo local en lugar de los `wget` de GitHub |

```bash
cd pruebas
./lanzar_pruebas.sh            # 4 nodos SLURM + 3 nodos SGE
sbatch probar_notebooks.sh     # los 14 notebooks (~25 min en una A10)
./resumen.sh                   # cuando terminen
```

Los jobs de cada clase (`clases/*/cluster/job_slurm.sh` y `job_sge.sh`) se prueban aparte,
encolándolos como lo haría un alumno (`sbatch job_slurm.sh` / `qsub job_sge.sh`); después,
`python graficar.py resultados/*.csv` en cada carpeta `cluster/`.

Necesita los entornos de Python del curso (ver las slides del
[taller del cluster](../clases/03-taller-cluster/index.qmd)): `icnpg` en SLURM, con
`nbclient`, `ipykernel` y `transformers` además para los notebooks; `~/venvs/icnpg-sge` en Rocks.

## Última corrida: enero de 2027

| Cluster | GPU | Nodo | `probar_todo.sh` | jobs de las clases |
|---|---|---|---|---|
| SGE | GTX TITAN X (sm_52) | compute-6-2 | 58/58 | 03 (hola), 14 |
| SGE | RTX 2070 (sm_75) | compute-6-5 | 58/58 | 03, 04, 08, 11, 14 |
| SGE | RTX 2080 Ti (sm_75) | compute-6-4 | 58/58 | 01, 02, 05, 06, 07, 09, 10, 12, 13, 14 |
| SLURM | RTX 3080 Ti (sm_86) | node212 | 58/58 | las 14 clases (01 a 14) |
| SLURM | A10 (sm_86) | node213 | 58/58 | notebooks: 14/14 |
| SLURM | RTX 3080 (sm_86) | node210 | 58/58 | 14 (Gray–Scott) |
| SLURM | RTX 5070 Ti (sm_120) | node211 | 58/58 | 14 (Gray–Scott); notebooks: 14/14 |

Problemas del cluster encontrados (para los administradores):

- `compute-6-3` (SGE): los jobs fallan antes de empezar, `unable to find prolog file "/share/apps/gpu_prolog.sh"`, y vuelven a la cola una y otra vez.
- `compute-6-5` (SGE): los jobs con `-pe smp N` no arrancan (sin `-pe`, sí).
- El módulo `miniconda` de Rocks no se puede usar (`/share/apps/miniconda3`: permission denied).
