"""cupy_medir.py — ICNPG, encuentro 8: NumPy vs CuPy, y cuánto cuesta no fusionar

La misma cuenta elemento a elemento, y = exp(-x²/2) cos(3x) + 0.1 x, de varias formas:

    numpy (CPU)              referencia en la CPU, un núcleo (NumPy no usa más para esto)
    cupy sin fusionar        la misma línea que en NumPy: cada operación es un kernel que lee
                             y escribe un arreglo temporal en la memoria global
    cupy fuse                @cp.fuse: CuPy junta todo en un solo kernel
    cupy ElementwiseKernel   el cuerpo del kernel escrito en C++, CuPy arma el resto
    cupy RawKernel           el kernel entero en CUDA C++, como en las clases anteriores
    cupy con copias          sin fusionar, pero con x en la CPU: copia, calcula, trae
    ref copia D2D            copiar un arreglo en la GPU: el techo de la memoria

GB/s útiles: 8N bytes (leer x, escribir y) / tiempo. Se verifica contra NumPy en float64.

    python cupy_medir.py                    # N = 2^24, tabla en pantalla
    python cupy_medir.py 16 26 --csv        # barrido, CSV en resultados/ (para el cluster)
"""
import os
import socket
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import cupy as cp

CABECERA = "gpu,cc,log2n,version,ms,ms_sd,ms_min,gbs,errores"


def f_numpy(x):
    return np.exp(-0.5 * x * x) * np.cos(3 * x) + 0.1 * x


def f_cupy(x):                       # idéntica a la de NumPy, con cp en lugar de np
    return cp.exp(-0.5 * x * x) * cp.cos(3 * x) + 0.1 * x


f_fuse = cp.fuse(f_cupy)             # lo mismo, en un solo kernel

f_elem = cp.ElementwiseKernel(
    "float32 x", "float32 y",
    "y = expf(-0.5f * x * x) * cosf(3.0f * x) + 0.1f * x;",
    "f_elem")

f_raw = cp.RawKernel(r"""
extern "C" __global__ void f_raw(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = expf(-0.5f * v * v) * cosf(3.0f * v) + 0.1f * v;
    }
}""", "f_raw")


def medir_gpu(lanzar, reps=20, lotes=5):
    """Calienta, mide lotes de reps llamadas con eventos de CUDA. Devuelve ms por llamada."""
    lanzar()
    cp.cuda.Device().synchronize()
    t = []
    for _ in range(lotes):
        t0, t1 = cp.cuda.Event(), cp.cuda.Event()
        t0.record()
        for _ in range(reps):
            lanzar()
        t1.record()
        t1.synchronize()
        t.append(cp.cuda.get_elapsed_time(t0, t1) / reps)
    return np.array(t)


def medir_cpu(lanzar, reps=3, lotes=5):
    lanzar()
    t = []
    for _ in range(lotes):
        t0 = time.perf_counter()
        for _ in range(reps):
            lanzar()
        t.append((time.perf_counter() - t0) * 1e3 / reps)
    return np.array(t)


def correr(log2n, csv):
    n = 1 << log2n
    prop = cp.cuda.runtime.getDeviceProperties(0)
    gpu = prop["name"].decode()
    cc = f"{prop['major']}.{prop['minor']}"
    bytes_utiles = 8.0 * n

    rng = np.random.default_rng(1)
    x_h = rng.uniform(-3, 3, n).astype(np.float32)
    ref = f_numpy(x_h.astype(np.float64))
    x = cp.asarray(x_h)
    y = cp.empty_like(x)
    bloques = (n + 255) // 256

    def errores(y_h):
        return int(np.sum(np.abs(y_h - ref) > 1e-5 * (1 + np.abs(ref))))

    salida = {}
    versiones = [
        ("numpy (CPU)", "cpu", lambda: salida.__setitem__("y", f_numpy(x_h))),
        ("cupy sin fusionar", "gpu", lambda: salida.__setitem__("y", f_cupy(x))),
        ("cupy fuse", "gpu", lambda: salida.__setitem__("y", f_fuse(x))),
        ("cupy ElementwiseKernel", "gpu", lambda: f_elem(x, y)),
        ("cupy RawKernel", "gpu", lambda: f_raw((bloques,), (256,), (x, y, np.int32(n)))),
        ("cupy con copias", "gpu", lambda: salida.__setitem__("y", cp.asnumpy(f_cupy(cp.asarray(x_h))))),
        ("ref copia D2D", "gpu", lambda: cp.copyto(y, x)),
    ]
    if not csv:
        print(f"GPU: {gpu}   N = 2^{log2n} = {n}   ({4 * n / 1e6:.0f} MB por arreglo)")
        print("(GB/s útiles: 8N bytes / tiempo)\n")
    for nombre, donde, lanzar in versiones:
        salida.clear()
        t = medir_cpu(lanzar) if donde == "cpu" else medir_gpu(lanzar, reps=5 if "copias" in nombre else 20)
        if nombre.startswith("ref"):
            malos = 0
        else:
            r = salida.get("y", y)
            malos = errores(cp.asnumpy(r) if isinstance(r, cp.ndarray) else r)
        m, s, tmin = t.mean(), t.std(ddof=1), t.min()
        if csv:
            print(f"{gpu},{cc},{log2n},{nombre},{m:.6f},{s:.6f},{tmin:.6f},"
                  f"{bytes_utiles / m / 1e6:.2f},{malos}")
        else:
            print(f"{nombre:24s} {m:9.3f} ms {bytes_utiles / m / 1e6:8.1f} GB/s   "
                  + ("ok" if malos == 0 else f"¡MAL! ({malos})"))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    csv = "--csv" in sys.argv
    kmin = int(args[0]) if args else 24
    kmax = int(args[1]) if len(args) > 1 else kmin
    if not csv:
        for k in range(kmin, kmax + 1):
            correr(k, False)
            cp.get_default_memory_pool().free_all_blocks()
            print()
        sys.exit(0)

    # Barrido: CSV y entorno en resultados/, con el mismo formato que barrido.sh.
    nombre = cp.cuda.runtime.getDeviceProperties(0)["name"].decode().replace(" ", "_")
    host = socket.gethostname().split(".")[0]
    tag = f"{nombre}_{host}_{datetime.now():%Y%m%d-%H%M%S}_cupy"
    out = "resultados"               # en la carpeta desde donde se corre, como barrido.sh
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, tag + ".txt"), "w") as e:
        e.write(f"fecha:    {datetime.now().isoformat(timespec='seconds')}\n")
        e.write(f"host:     {socket.gethostname()}\n")
        e.write(f"job:      {os.environ.get('SLURM_JOB_ID', os.environ.get('JOB_ID', 'interactivo'))}\n")
        e.write(f"numpy:    {np.__version__}   cupy: {cp.__version__}   "
                f"CUDA runtime: {cp.cuda.runtime.runtimeGetVersion()}\n")
        cpu = subprocess.run(["grep", "-m1", "model name", "/proc/cpuinfo"],
                             capture_output=True, text=True).stdout.split(":")[-1].strip()
        e.write(f"cpu:      {cpu} ({os.cpu_count()} núcleos)\n")
        e.write(subprocess.run(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                                "--query-gpu=name,driver_version,memory.total,clocks.max.sm,"
                                "clocks.max.mem,power.limit", "--format=csv"],
                               capture_output=True, text=True).stdout)
    destino = os.path.join(out, tag + ".csv")
    with open(destino, "w") as f:
        sys.stdout = f
        print(CABECERA)
        for k in range(kmin, kmax + 1):
            print(f"N = 2^{k}", file=sys.stderr)
            correr(k, True)
            cp.get_default_memory_pool().free_all_blocks()
            f.flush()
        sys.stdout = sys.__stdout__
    print(f"Listo: {destino}", file=sys.stderr)
