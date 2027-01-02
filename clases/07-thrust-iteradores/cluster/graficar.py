"""Grafica los barridos del encuentro 7: pasos de Euler por segundo vs número de poblaciones.

    python graficar.py resultados/*.csv     # guarda barrido.png

Cada CSV es una corrida de barrido.sh (una GPU). Si hay varias GPUs, un panel por GPU.
Un "paso" es avanzar una población un dt: N poblaciones x T pasos por integración.
"""
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt

# Pico teórico de la memoria (GB/s), de las hojas de datos. Agregar las que falten.
PICO = {
    "Tesla T4": 320,
    "NVIDIA GeForce RTX 2070": 448,
    "NVIDIA GeForce RTX 2080 Ti": 616,
    "NVIDIA GeForce RTX 3080": 760,
    "NVIDIA GeForce RTX 3080 Ti": 912,
    "NVIDIA GeForce GTX 1080 Ti": 484,
    "NVIDIA GeForce GTX TITAN X": 336,
    "NVIDIA RTX A4000": 448,
    "NVIDIA RTX A4000 Laptop GPU": 352,
    "NVIDIA L4": 300,
    "NVIDIA A100-SXM4-40GB": 1555,
    "NVIDIA A10": 600,
    "NVIDIA GeForce RTX 5070 Ti": 896,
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
        ax.errorbar(2.0 ** g["log2n"], g["gps"], yerr=g["gps"] * g["ms_sd"] / g["ms"],
                    marker="o", ms=3, capsize=2, label=version, **estilo)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("N (poblaciones)")
    ax.set_title(gpu)
    ax.grid(alpha=0.3, which="both")
axes[0][0].set_ylabel("Gpasos / s")
axes[0][-1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

# Tablas para el informe: el N más grande medido de cada versión en cada GPU
# (la versión CPU se mide solo hasta 2^22).
kmax = df.groupby(["gpu", "version"])["log2n"].transform("max")
grande = df[df["log2n"] == kmax]
orden = list(df["version"].unique())   # el orden en que el programa mide las versiones
tabla = grande.pivot_table(index="version", columns="gpu", values="gps").reindex(orden)
print(f"\nGpasos/s en el N más grande medido:\n{tabla.round(2).to_string()}")
bw = grande.pivot_table(index="version", columns="gpu", values="gbs").reindex(orden)
print(f"\nGB/s (bytes que cada versión mueve de verdad):\n{bw.round(1).to_string()}")
for gpu in gpus:
    if gpu in PICO:
        gpu_solo = bw[~bw.index.str.startswith("CPU")]
        print(f"\n% del pico teórico de memoria en {gpu}:\n{(100 * gpu_solo[gpu] / PICO[gpu]).round(0).to_string()}")
print(f"\nError máximo contra la referencia en doble precisión: {df['err_max'].max():.1e}")
if plt.get_backend().lower() != "agg":   # sin pantalla (cluster): solo guardar
    plt.show()
