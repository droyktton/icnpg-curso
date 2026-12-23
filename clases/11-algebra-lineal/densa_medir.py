"""densa_medir.py — ICNPG, encuentro 11: álgebra lineal densa con CuPy (cuBLAS y cuSOLVER).

Para matrices de n x n, en float32 y float64:

    matmul     C = A B               cuBLAS gemm            2 n³ FLOPs
    solve      A x = b  (LU)         cuSOLVER getrf/getrs   2/3 n³
    cholesky   A = L Lᵀ (A SPD)      cuSOLVER potrf         1/3 n³
    eigh       A v = λ v (A simétr.) cuSOLVER syevd         ~ 9 n³ (autovalores y vectores;
                                                             una convención, para comparar)

Informa ms, GFLOP/s y un error relativo (residuo) para comprobar que la cuenta está bien.
Lo interesante: la relación entre float64 y float32 depende MUCHO de la GPU.

Uso:   python densa_medir.py [nmax]     (por defecto 8192)
Deja resultados/<gpu>_<host>_<fecha>_densa.csv
"""
import datetime
import os
import socket
import sys
import time

import cupy as cp
import numpy as np

FLOPS = {"matmul": lambda n: 2 * n**3, "solve": lambda n: 2 / 3 * n**3,
         "cholesky": lambda n: 1 / 3 * n**3, "eigh": lambda n: 9 * n**3}
# Tamaño máximo por operación y tipo (las de float64 en GPUs de consumo son lentas).
NMAX = {("matmul", "float32"): 8192, ("matmul", "float64"): 4096,
        ("solve", "float32"): 8192, ("solve", "float64"): 4096,
        ("cholesky", "float32"): 8192, ("cholesky", "float64"): 4096,
        ("eigh", "float32"): 4096, ("eigh", "float64"): 2048}


def cronometrar(f, max_s=2.0):
    """Tiempos en ms de f() con eventos: un calentamiento y entre 3 y 20 repeticiones."""
    f()
    cp.cuda.Device().synchronize()
    ini, fin = cp.cuda.Event(), cp.cuda.Event()
    tiempos = []
    while len(tiempos) < 3 or (len(tiempos) < 20 and sum(tiempos) < max_s * 1e3):
        ini.record()
        f()
        fin.record()
        fin.synchronize()
        tiempos.append(cp.cuda.get_elapsed_time(ini, fin))
    return np.array(tiempos)


def medir(op, n, dt):
    rng = cp.random.default_rng(0)
    R = rng.standard_normal((n, n), dtype=dt)
    nr = lambda m: float(cp.linalg.norm(m))
    if op == "matmul":
        B = rng.standard_normal((n, n), dtype=dt)
        t = cronometrar(lambda: R @ B)
        C = R @ B
        if n <= 2048:
            ref = R.astype(cp.float64) @ B.astype(cp.float64)
            err = nr(C - ref) / nr(ref)
        else:
            err = float("nan")
    elif op == "solve":
        A = R + n**0.5 * cp.eye(n, dtype=dt)           # bien condicionada
        b = rng.standard_normal(n, dtype=dt)
        t = cronometrar(lambda: cp.linalg.solve(A, b))
        x = cp.linalg.solve(A, b)
        err = nr(A @ x - b) / (nr(A) * nr(x))
    elif op == "cholesky":
        A = R @ R.T / n + cp.eye(n, dtype=dt)          # simétrica definida positiva
        t = cronometrar(lambda: cp.linalg.cholesky(A))
        L = cp.linalg.cholesky(A)
        err = nr(L @ L.T - A) / nr(A)
    else:
        A = (R + R.T) / 2
        t = cronometrar(lambda: cp.linalg.eigh(A))
        w, V = cp.linalg.eigh(A)
        err = nr(A @ V - V * w) / nr(A)
    cp.get_default_memory_pool().free_all_blocks()
    return t, err


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    prop = cp.cuda.runtime.getDeviceProperties(0)
    gpu = prop["name"].decode()
    dev = cp.cuda.Device(0)
    cc = f"{dev.compute_capability[0]}.{dev.compute_capability[1]}"
    os.makedirs("resultados", exist_ok=True)
    tag = f"{gpu.replace(' ', '_')}_{socket.gethostname().split('.')[0]}_" \
          f"{datetime.datetime.now():%Y%m%d-%H%M%S}_densa"
    nombre = os.path.join("resultados", tag + ".csv")
    print(f"GPU: {gpu}\n")
    print(f"{'op':9s} {'tipo':8s} {'n':>5s} {'ms':>10s} {'GFLOP/s':>9s} {'err':>9s}")
    with open(nombre, "w") as f:
        f.write("gpu,cc,op,dtype,n,ms,ms_sd,ms_min,gflops,err\n")
        for op in FLOPS:
            for dt in (cp.float32, cp.float64):
                n = 1024
                while n <= min(nmax, NMAX[(op, np.dtype(dt).name)]):
                    t, err = medir(op, n, dt)
                    gf = FLOPS[op](n) / t.mean() / 1e6
                    nombre_dt = np.dtype(dt).name
                    f.write(f"{gpu},{cc},{op},{nombre_dt},{n},{t.mean():.4f},{t.std(ddof=1):.4f},"
                            f"{t.min():.4f},{gf:.1f},{err:.2e}\n")
                    print(f"{op:9s} {nombre_dt:8s} {n:5d} {t.mean():10.3f} {gf:9.1f} {err:9.1e}")
                    n *= 2
            print()
    # Referencia en la CPU (numpy, con los núcleos que tenga), un solo tamaño.
    n = 2048
    A = np.random.default_rng(0).standard_normal((n, n)).astype(np.float32)
    for nombre_op, g in [("matmul", lambda: A @ A), ("eigh", lambda: np.linalg.eigh(A + A.T))]:
        t0 = time.perf_counter()
        g()
        t = time.perf_counter() - t0
        print(f"numpy (CPU, {os.cpu_count()} núcleos) {nombre_op} float32 n = {n}: {t * 1e3:.0f} ms, "
              f"{FLOPS[nombre_op](n) / t / 1e9:.1f} GFLOP/s")
    print(f"\nListo: {nombre}")


if __name__ == "__main__":
    main()
