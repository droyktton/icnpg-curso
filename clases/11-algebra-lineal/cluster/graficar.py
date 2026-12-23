"""Grafica los barridos del encuentro 11. Una fila por GPU, dos paneles:

  SpMV    GB/s útiles vs n (filas) para los kernels escalar, vector y cuSPARSE, en el
          laplaciano 2D (línea llena) y la matriz irregular (punteada), con la copia D2D
  densa   GFLOP/s vs n para matmul, solve, cholesky y eigh, float32 (llena) y float64
          (punteada)

    python graficar.py resultados/*.csv            # muestra y guarda barrido.png

Los CSV de spmv.cu (columna "version") y de densa_medir.py (columna "op") se reconocen solos.
"""
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh y densa_medir.py")
tablas = [pd.read_csv(a) for a in archivos]
rala = [t for t in tablas if "version" in t.columns]
densa = [t for t in tablas if "op" in t.columns]
rala = pd.concat(rala, ignore_index=True) if rala else pd.DataFrame(columns=["gpu"])
densa = pd.concat(densa, ignore_index=True) if densa else pd.DataFrame(columns=["gpu"])
if len(rala):
    rala = rala.groupby(["gpu", "log2n", "version"], sort=False).mean(numeric_only=True).reset_index()
    rala["n"] = 2.0 ** rala["log2n"]
    rala["matriz"] = rala["version"].str.split(" ").str[0]
    rala["kernel"] = rala["version"].str.split(" ", n=1).str[1]
if len(densa):
    densa = densa.groupby(["gpu", "op", "dtype", "n"], sort=False).mean(numeric_only=True).reset_index()

COLOR = {"escalar": "C0", "vector": "C1", "cusparse": "C2", "ref copia D2D": "gray"}
gpus = sorted(set(rala["gpu"]) | set(densa["gpu"]))
fig, axes = plt.subplots(len(gpus), 2, figsize=(12, 4.4 * len(gpus)), squeeze=False)
for (ax1, ax2), gpu in zip(axes, gpus):
    d = rala[rala["gpu"] == gpu]
    for (m, k), g in d.groupby(["matriz", "kernel"], sort=False):
        ax1.errorbar(g["n"], g["gbs"], yerr=g["gbs"] * g["ms_sd"] / g["ms"], marker="o", ms=3,
                     capsize=2, color=COLOR.get(k, "k"), ls="-" if m == "laplaciano" else ":",
                     label=f"{m} {k}")
    ax1.set_title(f"SpMV en CSR (llena: laplaciano; punteada: irregular)\n{gpu}", fontsize=10)
    ax1.set_ylabel("GB/s útiles")
    ax1.set_xlabel("n (filas)")
    ax1.set_xscale("log", base=2)

    d = densa[densa["gpu"] == gpu]
    for i, op in enumerate(d["op"].unique() if len(d) else []):
        for dt, g in d[d["op"] == op].groupby("dtype"):
            ax2.plot(g["n"], g["gflops"], marker="o", ms=3, color=f"C{i}",
                     ls="-" if dt == "float32" else ":", label=f"{op} {dt}")
    ax2.set_title(f"Álgebra densa (cuBLAS / cuSOLVER vía CuPy)\n{gpu}", fontsize=10)
    ax2.set_ylabel("GFLOP/s")
    ax2.set_xlabel("n")
    ax2.set_xscale("log", base=2)
    for ax in (ax1, ax2):
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        if ax.has_data():
            ax.legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

if len(rala):
    k = rala.groupby("gpu")["log2n"].transform("max")
    t = rala[rala["log2n"] == k].pivot_table(index="version", columns="gpu", values="gbs")
    t = t.reindex([v for v in rala["version"].unique() if v in t.index])
    print(f"\nSpMV: GB/s útiles en el n más grande medido:\n{t.round(0).to_string()}")
    e = rala[~rala["version"].str.contains("ref")].pivot_table(index="version", columns="gpu",
                                                               values="err_rel", aggfunc="max")
    print(f"\nError relativo máximo contra la CPU:\n{e.to_string()}")
if len(densa):
    k = densa.groupby(["gpu", "op", "dtype"])["n"].transform("max")
    t = densa[densa["n"] == k].pivot_table(index=["op", "dtype"], columns="gpu", values="gflops")
    print(f"\nDensa: GFLOP/s en el n más grande medido de cada operación:\n{t.round(0).to_string()}")
    r = densa.pivot_table(index=["gpu", "op", "n"], columns="dtype", values="ms").dropna()
    if {"float32", "float64"} <= set(r.columns):
        print(f"\nCuántas veces más lento es float64:\n"
              f"{(r['float64'] / r['float32']).unstack('gpu').round(1).to_string()}")
plt.show()
