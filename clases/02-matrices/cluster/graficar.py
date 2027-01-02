"""Grafica los barridos del encuentro 2: GFLOP/s vs N, una curva por versión.

GFLOP/s = 2 N^3 / tiempo. La línea gris es el pico teórico FP32 (sin Tensor Cores): la
versión TF32 de cuBLAS usa Tensor Cores y puede pasarlo.

    python graficar.py resultados/*.csv            # muestra y guarda barrido.png

Cada CSV es una corrida de barrido.sh (una GPU). Si hay varias GPUs, un panel por GPU.
"""
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt

# Pico teórico FP32 (GFLOP/s) = 2 x núcleos x reloj máximo. Lo calcula ./propiedades de la
# encuentro 1; agregar las que falten.
PICO = {
    "Tesla T4": 8141,
    "NVIDIA GeForce RTX 2070": 7465,
    "NVIDIA GeForce RTX 2080 Ti": 13448,
    "NVIDIA GeForce RTX 3080": 29768,
    "NVIDIA GeForce RTX 3080 Ti": 34100,
    "NVIDIA GeForce GTX 1080 Ti": 11340,
    "NVIDIA GeForce GTX TITAN X": 6605,
    "NVIDIA RTX A4000": 19170,
    "NVIDIA RTX A4000 Laptop GPU": 15514,   # 40 SM x 128 x 2 x 1.515 GHz (reloj de CUDA; nvidia-smi da 1.71)
    "NVIDIA L4": 30290,
    "NVIDIA A100-SXM4-40GB": 19500,
    "NVIDIA A10": 31240,
    "NVIDIA GeForce RTX 5070 Ti": 43940,   # 70 SM x 128 x 2 x 2.45 GHz
}

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh")
df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)

gpus = sorted(df["gpu"].unique())
fig, axes = plt.subplots(1, len(gpus), figsize=(6.5 * len(gpus), 4.8), sharey=True, squeeze=False)
for ax, gpu in zip(axes[0], gpus):
    d = df[df["gpu"] == gpu]
    for version, g in d.groupby("version", sort=False):
        g = g.groupby("log2n").mean(numeric_only=True).reset_index()   # promedia corridas repetidas
        estilo = dict(ls=":") if version.startswith("CPU") else {}
        ax.errorbar(2.0 ** g["log2n"], g["gflops"], yerr=g["gflops"] * g["ms_sd"] / g["ms"],
                    marker="o", ms=3, capsize=2, label=version, **estilo)
    if gpu in PICO:
        ax.axhline(PICO[gpu], color="gray", lw=1)
        ax.text(2.0 ** d["log2n"].min(), PICO[gpu] * 1.1, f"pico FP32 {PICO[gpu] / 1000:.1f} TFLOP/s",
                color="gray", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("N (matrices de N x N)")
    ax.set_title(gpu)
    ax.grid(alpha=0.3, which="both")
techo = max([PICO.get(g, 0) for g in gpus] + [df["gflops"].max()])
axes[0][0].set_ylim(None, 2.5 * techo)
axes[0][0].set_ylabel("GFLOP/s")
axes[0][-1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

# Tablas para el informe: el N más grande medido de cada versión en cada GPU
# (la CPU se mide solo hasta N = 1024).
orden = list(df["version"].unique())
kmax = df.groupby(["gpu", "version"])["log2n"].transform("max")
grande = df[df["log2n"] == kmax]
tabla = grande.pivot_table(index="version", columns="gpu", values="gflops").reindex(orden)
print(f"\nGFLOP/s en el N más grande medido de cada versión:\n{tabla.round(0).to_string()}")
for gpu in gpus:
    if gpu in PICO:
        gpu_solo = tabla[~tabla.index.str.startswith("CPU")]
        print(f"\n% del pico FP32 en {gpu}:\n{(100 * gpu_solo[gpu] / PICO[gpu]).round(0).to_string()}")
print(f"\nError relativo máximo por versión:\n{df.groupby('version', sort=False)['err_rel'].max().map('{:.1e}'.format).to_string()}")
if plt.get_backend().lower() != "agg":   # sin pantalla (cluster): solo guardar
    plt.show()
