"""Grafica los barridos de la clase 4: puntos por segundo y error de pi vs N.

    python graficar.py resultados/*.csv     # guarda barrido.png y error.png

Cada CSV es una corrida de barrido.sh (una GPU). Si hay varias GPUs, un panel por GPU.
"""
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh")
df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
df["N"] = 2.0 ** df["log2n"]

# 1. Rendimiento: giga-puntos por segundo, un panel por GPU.
gpus = sorted(df["gpu"].unique())
fig, axes = plt.subplots(1, len(gpus), figsize=(6.5 * len(gpus), 4.8), sharey=True, squeeze=False)
for ax, gpu in zip(axes[0], gpus):
    d = df[df["gpu"] == gpu]
    for version, g in d.groupby("version", sort=False):
        g = g.groupby("log2n").mean(numeric_only=True).reset_index()
        estilo = dict(ls="--") if version.startswith("host") else {}
        ax.errorbar(2.0 ** g["log2n"], g["gps"], yerr=g["gps"] * g["ms_sd"] / g["ms"],
                    marker="o", ms=3, capsize=2, label=version, **estilo)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("N (puntos)")
    ax.set_title(gpu)
    ax.grid(alpha=0.3, which="both")
axes[0][0].set_ylabel("Gpuntos / s")
axes[0][-1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

# 2. Física: el error de pi tiene que caer como N^(-1/2), con cualquier generador.
fig2, ax2 = plt.subplots(figsize=(6.5, 4.8))
for version, g in df.groupby("version", sort=False):   # cada corrida por separado: no promediar
    ax2.plot(g["N"], np.abs(g["pi"] - np.pi), "o", ms=3, label=version)
N = np.logspace(np.log10(df["N"].min()), np.log10(df["N"].max()), 50)
p = np.pi / 4
ax2.plot(N, 4 * np.sqrt(p * (1 - p) / N), "k-", lw=1, label=r"$\sigma = 4\sqrt{p(1-p)/N}$")
ax2.set_xscale("log", base=2)
ax2.set_yscale("log")
ax2.set_xlabel("N (puntos)")
ax2.set_ylabel(r"$|\hat\pi - \pi|$")
ax2.grid(alpha=0.3, which="both")
ax2.legend(fontsize=8)
fig2.tight_layout()
fig2.savefig("error.png", dpi=150)

# Tablas para el informe.
kmax = df.groupby("gpu")["log2n"].transform("max")
tabla = df[df["log2n"] == kmax].pivot_table(index="version", columns="gpu", values="gps", sort=False)
print(f"\nGpuntos/s en el N más grande medido:\n{tabla.round(2).to_string()}")
estad = df.groupby("version", sort=False)["err_sigma"].agg(["mean", "max"])
print("\n|pi_est - pi| en unidades de sigma (sobre todos los N y GPUs).")
print("Si el generador es bueno: media ~0.8 y casi nunca más de 3.")
print(estad.round(2).to_string())
if plt.get_backend().lower() != "agg":   # sin pantalla (cluster): solo guardar
    plt.show()
