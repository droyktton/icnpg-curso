"""Grafica los barridos del encuentro 13 (mlp.cu). Una fila por GPU, dos paneles:

  tiempo    ms por paso de entrenamiento vs el ancho H, para cada versión
  GFLOP/s   los FLOPs de los GEMMs de un paso, divididos por el tiempo del paso completo

    python graficar.py resultados/*.csv            # muestra y guarda barrido.png
"""
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh")
d = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
d = d.groupby(["gpu", "log2n", "version"], sort=False).mean(numeric_only=True).reset_index()
d["H"] = 2 ** d["log2n"]

COLOR = {"gemm propio": "C0", "cublas fp32": "C1", "cublas tf32": "C2"}
gpus = sorted(d["gpu"].unique())
fig, axes = plt.subplots(len(gpus), 2, figsize=(12, 4.2 * len(gpus)), squeeze=False)
for (ax1, ax2), gpu in zip(axes, gpus):
    for v, g in d[d["gpu"] == gpu].groupby("version", sort=False):
        c = COLOR.get(v, "k")
        ax1.errorbar(g["H"], g["ms"], yerr=g["ms_sd"], marker="o", ms=3, capsize=2, color=c, label=v)
        ax2.plot(g["H"], g["gflops"], marker="o", ms=3, color=c, label=v)
    ax1.set_ylabel("ms por paso")
    ax1.set_yscale("log")
    ax2.set_ylabel("GFLOP/s (GEMMs / paso completo)")
    ax1.set_title(f"Un paso de entrenamiento, B = 4096\n{gpu}", fontsize=10)
    ax2.set_title(f"Rendimiento\n{gpu}", fontsize=10)
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("ancho H")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

k = d.groupby("gpu")["log2n"].transform("max")
t = d[d["log2n"] == k].pivot_table(index="version", columns="gpu", values="gflops")
print(f"\nGFLOP/s en el H más grande medido:\n{t.round(0).to_string()}")
t = d[d["log2n"] == d["log2n"].min()].pivot_table(index="version", columns="gpu", values="ms")
print(f"\nms por paso en el H más chico (¿qué lo fija?):\n{t.round(3).to_string()}")
e = d.pivot_table(index="version", columns="gpu", values="err_rel", aggfunc="max")
print(f"\nError relativo máximo del gradiente contra double:\n{e.to_string(float_format='%.1e')}")
plt.show()
