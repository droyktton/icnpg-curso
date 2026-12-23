"""dl_medir.py — ICNPG, encuentro 12: una capa de una red neuronal es un GEMM

Una capa densa aplicada a un lote de B vectores (B ejemplos, o B tokens):

    Y = W X        W: d x d (los pesos)   X: d x B   Y: d x B

    FLOPs  = 2 d² B
    bytes  = (d² + 2 d B) * s          (s = 4 en float32, 2 en float16)
    intensidad = FLOPs / bytes  ≈  2B/s   para B << d

Con B = 1 es un producto matriz-vector (GEMV): hay que leer todos los pesos para hacer
2 FLOPs por peso, y la cuenta está limitada por la memoria. Es lo que pasa al generar
texto con un LLM, un token a la vez. Al crecer B, los mismos pesos sirven para más
vectores, la intensidad crece y la cuenta pasa a estar limitada por el cómputo
(en float16, por los Tensor Cores).

Se verifica contra float64 en las primeras columnas: error relativo máximo.

    python dl_medir.py                 # d = 8192, tabla en pantalla
    python dl_medir.py --csv           # CSV y entorno en resultados/ (para el cluster)
    python dl_medir.py --d 4096        # otro tamaño de capa
"""
import os
import socket
import subprocess
import sys
from datetime import datetime

import numpy as np
import cupy as cp

CABECERA = "gpu,cc,dtype,d,B,ms,ms_sd,ms_min,tflops,gbs,intensidad,err_rel"


def medir(lanzar, lotes=5):
    """Calienta, elige cuántas repeticiones entran en ~50 ms, mide lotes con eventos."""
    lanzar()
    cp.cuda.Device().synchronize()
    t0, t1 = cp.cuda.Event(), cp.cuda.Event()
    t0.record(); lanzar(); t1.record(); t1.synchronize()
    reps = int(np.clip(50 / max(cp.cuda.get_elapsed_time(t0, t1), 1e-3), 3, 200))
    t = []
    for _ in range(lotes):
        t0.record()
        for _ in range(reps):
            lanzar()
        t1.record()
        t1.synchronize()
        t.append(cp.cuda.get_elapsed_time(t0, t1) / reps)
    return np.array(t)


def correr(d, csv):
    prop = cp.cuda.runtime.getDeviceProperties(0)
    gpu, cc = prop["name"].decode(), f"{prop['major']}.{prop['minor']}"
    filas = []
    for dtype in (cp.float32, cp.float16):
        s = np.dtype(dtype).itemsize
        rng = cp.random.default_rng(1)
        W = (rng.standard_normal((d, d), dtype=cp.float32) / np.sqrt(d)).astype(dtype)
        W64 = W.astype(cp.float64)
        if not csv:
            print(f"\n{gpu}   capa de {d} x {d} en {np.dtype(dtype).name} "
                  f"({d * d * s / 1e6:.0f} MB de pesos)")
            print(f"{'B':>6} {'ms':>9} {'TFLOP/s':>8} {'GB/s':>7} {'FLOP/byte':>9} {'err rel':>8}")
        for k in range(0, 14):
            B = 1 << k
            X = rng.standard_normal((d, B), dtype=cp.float32).astype(dtype)
            Y = cp.empty((d, B), dtype=dtype)
            t = medir(lambda: cp.matmul(W, X, out=Y))
            c = min(B, 8)
            ref = W64 @ X[:, :c].astype(cp.float64)
            err = float(cp.abs(Y[:, :c] - ref).max() / cp.abs(ref).max())
            m = t.mean()
            flops, nbytes = 2.0 * d * d * B, (d * d + 2.0 * d * B) * s
            fila = (gpu, cc, np.dtype(dtype).name, d, B, m, t.std(ddof=1), t.min(),
                    flops / m / 1e9, nbytes / m / 1e6, flops / nbytes, err)
            filas.append(fila)
            if not csv:
                print(f"{B:6d} {m:9.3f} {fila[8]:8.2f} {fila[9]:7.0f} {fila[10]:9.1f} {err:8.1e}")
        W = W64 = X = Y = ref = None
        cp.get_default_memory_pool().free_all_blocks()
    return filas


if __name__ == "__main__":
    csv = "--csv" in sys.argv
    d = int(sys.argv[sys.argv.index("--d") + 1]) if "--d" in sys.argv else 8192
    if not csv:
        correr(d, False)
        sys.exit(0)

    nombre = cp.cuda.runtime.getDeviceProperties(0)["name"].decode().replace(" ", "_")
    host = socket.gethostname().split(".")[0]
    tag = f"{nombre}_{host}_{datetime.now():%Y%m%d-%H%M%S}_gemm"
    os.makedirs("resultados", exist_ok=True)
    with open(os.path.join("resultados", tag + ".txt"), "w") as e:
        e.write(f"fecha:    {datetime.now().isoformat(timespec='seconds')}\n")
        e.write(f"host:     {socket.gethostname()}\n")
        e.write(f"job:      {os.environ.get('SLURM_JOB_ID', os.environ.get('JOB_ID', 'interactivo'))}\n")
        e.write(f"cupy:     {cp.__version__}   CUDA runtime: {cp.cuda.runtime.runtimeGetVersion()}\n")
        e.write(subprocess.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                                "--query-gpu=name,driver_version,memory.total,clocks.max.sm,"
                                "clocks.max.mem,power.limit", "--format=csv"],
                               capture_output=True, text=True).stdout)
    destino = os.path.join("resultados", tag + ".csv")
    with open(destino, "w") as f:
        f.write(CABECERA + "\n")
        for fila in correr(d, True):
            f.write("{},{},{},{},{},{:.6f},{:.6f},{:.6f},{:.3f},{:.1f},{:.2f},{:.2e}\n".format(*fila))
    print(f"Listo: {destino}", file=sys.stderr)
