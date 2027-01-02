"""probar_notebooks.py — ejecuta los notebooks de Colab en un nodo del cluster (SLURM).

Cada notebook corre de principio a fin en una carpeta temporal, con dos cambios:
  - los `!wget .../icnpg-curso/main/RUTA` se reemplazan por una copia del archivo local, así
    se prueba el repo tal como está (no lo publicado en GitHub);
  - se saltean las celdas de Colab (`from google.colab import files`: descargar resultados).
Se usa desde probar_notebooks.sh, que carga CUDA y el entorno de Python:

    python3 probar_notebooks.py [notebook.ipynb ...]      (por defecto, todos)

Deja cada notebook ejecutado (con sus salidas) y una tabla en resultados/notebooks_<gpu>/.
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ADREDE = re.compile(r"-arch=sm_90|racecheck|apt-get|^!cat ", re.M)   # errores adrede, solo-Colab o código impreso
URL = re.compile(r"https://raw\.githubusercontent\.com/droyktton/icnpg-curso/main/(\S+?)(?=[\s\"')]|$)")

gpu = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=name", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip().replace(" ", "_") or "sin_gpu"
salida = os.path.join(RAIZ, "pruebas", "resultados", f"notebooks_{gpu}_{os.uname().nodename.split('.')[0]}")
os.makedirs(salida, exist_ok=True)



def preparar(nb):
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        if "google.colab" in c.source:
            c.source = "# (celda de Colab salteada en la prueba)\n" + "\n".join("# " + l for l in c.source.splitlines())
            continue
        c.source = "\n".join(local_wget(l) for l in c.source.splitlines())
    return nb


def local_wget(linea):
    """`wget -q [-O destino] URL [URL...]` (del repo)  ->  `cp ARCHIVO... destino|.`"""
    def cambiar(m):
        o = re.search(r"-O\s+(\$\([^)]*\)|\S+)", m.group(0))
        dest = o.group(1) if o else "."
        srcs = [os.path.join(RAIZ, u.group(1)) for u in URL.finditer(m.group(0))]
        return f"cp {' '.join(srcs)} {dest}" if srcs else m.group(0)
    return re.sub(r"wget\s[^;&|]*", cambiar, linea)


notebooks = sys.argv[1:] or sorted(glob.glob(os.path.join(RAIZ, "clases", "*", "*.ipynb")))
tabla = []
for ruta in notebooks:
    nombre = os.path.relpath(ruta, os.path.join(RAIZ, "clases"))
    nb = preparar(nbformat.read(ruta, as_version=4))
    tmp = tempfile.mkdtemp(prefix="nb_")
    t0 = time.time()
    estado, detalle = "OK", ""
    try:
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": tmp}}).execute()
    except CellExecutionError as e:
        estado, detalle = "FALLA", str(e).strip().splitlines()[-1][:150]
    except Exception as e:                      # timeout, kernel muerto...
        estado, detalle = "FALLA", f"{type(e).__name__}: {e}"[:150]
    # Errores que no cortan la ejecución: salidas de "!comando" que fallaron. Se saltean las
    # celdas que muestran un error a propósito (compilar para sm_90 en el encuentro 1).
    if estado == "OK":
        avisos = []
        for c in nb.cells:
            if c.cell_type != "code" or ADREDE.search(c.source):
                continue
            for o in c.get("outputs", []):
                txt = o.get("text", "") if o.get("output_type") == "stream" else ""
                m = re.search(r".*(¡MAL!|error:|fatal|No such file|command not found|no kernel image).*", txt)
                if m and "Broken pipe" not in m.group(0):      # "| head" corta el grep: no es error
                    avisos.append(m.group(0).strip()[:100])
        if avisos:
            estado, detalle = "AVISO", " | ".join(avisos)[:300]
    nbformat.write(nb, os.path.join(salida, nombre.replace("/", "__")))
    shutil.rmtree(tmp, ignore_errors=True)
    linea = f"{estado:6s} {nombre:45s} {time.time() - t0:6.0f} s  {detalle}"
    print(linea, flush=True)
    tabla.append(linea)

with open(os.path.join(salida, "tabla.txt"), "w") as f:
    f.write("\n".join(tabla) + "\n")
