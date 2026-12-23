"""Grafica los barridos del encuentro 5.

    python graficar.py resultados/*.csv     # guarda barrido.png, error.png e ising.png

  barrido.png   pi con dardos: Gpuntos/s vs N, un panel por GPU
  error.png     |pi_est - pi| vs N, contra sigma ∝ N^(-1/2)
  ising.png     Ising: spins actualizados por ns vs L, un panel por GPU

Cada CSV es una corrida de barrido.sh (una GPU); los de pi y los de Ising se reconocen solos.
"""
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh")
tablas = [pd.read_csv(a) for a in archivos]
ising = [t for t in tablas if "tasa" in t.columns]
tablas = [t for t in tablas if "gps" in t.columns]
if ising:
    di = pd.concat(ising, ignore_index=True)
    gi = sorted(di["gpu"].unique())
    fig, axes = plt.subplots(1, len(gi), figsize=(6.5 * len(gi), 4.8), sharey=True, squeeze=False)
    for ax, gpu in zip(axes[0], gi):
        for version, g in di[di["gpu"] == gpu].groupby("version", sort=False):
            g = g.groupby("log2n").mean(numeric_only=True).reset_index()
            ax.errorbar(2.0 ** g["log2n"], g["tasa"], yerr=g["tasa"] * g["ms_sd"] / g["ms"],
                        marker="o", ms=3, capsize=2, label=version)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("L (red de L x L)")
        ax.set_title(f"Ising 2D, Metropolis en tablero\n{gpu}", fontsize=10)
        ax.grid(alpha=0.3, which="both")
    axes[0][0].set_ylabel("spins actualizados / ns")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("ising.png", dpi=150)
    k = di.groupby("gpu")["log2n"].transform("max")
    t = di[di["log2n"] == k].pivot_table(index="version", columns="gpu", values="tasa", sort=False)
    print(f"\nIsing: spins por ns en el L más grande medido:\n{t.round(2).to_string()}")
    e = di.pivot_table(index="version", columns="gpu", values="err_rel", aggfunc="max", sort=False)
    print(f"\nIsing: error relativo máximo contra Onsager (T = 2; tiene que ser < 0.02):\n"
          f"{e.to_string()}")
if not tablas:
    if plt.get_backend().lower() != "agg":
        plt.show()
    sys.exit(0)
df = pd.concat(tablas, ignore_index=True)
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
