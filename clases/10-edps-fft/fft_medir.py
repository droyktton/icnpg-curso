"""fft_medir.py — ICNPG, encuentro 10: cuánto cuesta una FFT según el tamaño.

Mide la FFT real 2D (cp.fft.rfft2, que usa cuFFT) de una grilla L x L de float32, para
cuatro familias de tamaños cerca de cada potencia de 2:

    potencia de 2    L = 2^k
    2^k + 1          L = 2^k + 1   (un punto más: suele factorizar en primos grandes)
    suave 3·5·7      el menor L > 2^k cuyos únicos factores primos son 2, 3, 5 y 7
    primo            el menor primo > 2^k

Informa ms por transformada, GFLOP/s "nominales" (la convención 2.5 N log2 N para una FFT
real de N = L² puntos, aunque el algoritmo haga otra cuenta) y GB/s (leer L² float32 y
escribir L (L/2+1) complex64, una vez).

Uso:   python fft_medir.py [kmin] [kmax]      (por defecto 7 a 12)
Deja resultados/<gpu>_<host>_<fecha>_fft.csv
"""
import datetime
import math
import os
import socket
import sys

import cupy as cp
import numpy as np
from cupyx.profiler import benchmark


def es_primo(n):
    if n < 2:
        return False
    for p in range(2, int(n ** 0.5) + 1):
        if n % p == 0:
            return False
    return True


def suave(n):
    for p in (2, 3, 5, 7):
        while n % p == 0:
            n //= p
    return n == 1


def factores(n):
    f, p = [], 2
    while p * p <= n:
        while n % p == 0:
            f.append(p)
            n //= p
        p += 1
    if n > 1:
        f.append(n)
    return "·".join(map(str, f))


def tamaños(k):
    b = 2 ** k
    s = b + 1
    while not suave(s):
        s += 1
    p = b + 1
    while not es_primo(p):
        p += 1
    return [("potencia de 2", b), ("2^k + 1", b + 1), ("suave 3·5·7", s), ("primo", p)]


def medir(L):
    x = cp.random.random((L, L), dtype=cp.float32)
    r = benchmark(cp.fft.rfft2, (x,), n_warmup=3, n_repeat=20)
    t = r.gpu_times[0] * 1e3                     # ms, uno por repetición
    del x
    cp.get_default_memory_pool().free_all_blocks()
    cp.fft.config.get_plan_cache().clear()
    return t.mean(), t.std(ddof=1), t.min()


def main():
    kmin = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    kmax = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    dev = cp.cuda.Device(0)
    prop = cp.cuda.runtime.getDeviceProperties(0)
    gpu = prop["name"].decode()
    cc = f"{dev.compute_capability[0]}.{dev.compute_capability[1]}"
    os.makedirs("resultados", exist_ok=True)
    tag = f"{gpu.replace(' ', '_')}_{socket.gethostname().split('.')[0]}_" \
          f"{datetime.datetime.now():%Y%m%d-%H%M%S}_fft"
    nombre = os.path.join("resultados", tag + ".csv")
    print(f"GPU: {gpu}\n")
    print(f"{'L':>6s} {'factores':>12s} {'tipo':>14s} {'ms':>9s} {'GFLOP/s':>9s} {'GB/s':>7s}")
    with open(nombre, "w") as f:
        f.write("gpu,cc,k,L,factores,tipo,ms,ms_sd,ms_min,gflops,gbs\n")
        for k in range(kmin, kmax + 1):
            for tipo, L in tamaños(k):
                ms, sd, mn = medir(L)
                n = L * L
                gflops = 2.5 * n * math.log2(n) / ms / 1e6
                gbs = (4 * n + 8 * L * (L // 2 + 1)) / ms / 1e6
                f.write(f"{gpu},{cc},{k},{L},{factores(L)},{tipo},{ms:.5f},{sd:.5f},"
                        f"{mn:.5f},{gflops:.1f},{gbs:.1f}\n")
                print(f"{L:6d} {factores(L):>12s} {tipo:>14s} {ms:9.4f} {gflops:9.1f} {gbs:7.1f}")
            print()
    # Referencia en CPU (numpy, un hilo), solo para el tamaño más chico y el de 2^10.
    for L in sorted({2 ** kmin, 2 ** min(10, kmax)}):
        x = np.random.random((L, L)).astype(np.float32)
        r = benchmark(np.fft.rfft2, (x,), n_warmup=1, n_repeat=5)
        print(f"numpy (CPU) L = {L}: {r.cpu_times.mean() * 1e3:.2f} ms")
    print(f"\nListo: {nombre}")


if __name__ == "__main__":
    main()
