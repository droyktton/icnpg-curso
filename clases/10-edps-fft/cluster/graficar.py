"""Grafica los barridos del encuentro 10. Una fila por GPU, dos paneles:

  calor   GB/s útiles por paso (8 L² bytes / tiempo) vs L, para el esténcil global, el
          de memoria compartida y el paso espectral, con la copia D2D como techo
  FFT     ms de una rfft2 de L x L vs L, por familia de tamaños (potencia de 2, 2^k + 1,
          suave 3·5·7, primo), con la recta L² log L de referencia

    python graficar.py resultados/*.csv            # muestra y guarda barrido.png

Los CSV de calor.cu (columna "version") y de fft_medir.py (columna "tipo") se reconocen solos.
"""
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh y fft_medir.py")
tablas = [pd.read_csv(a) for a in archivos]
calor = [t for t in tablas if "version" in t.columns]
fft = [t for t in tablas if "tipo" in t.columns]
calor = pd.concat(calor, ignore_index=True) if calor else pd.DataFrame(columns=["gpu"])
fft = pd.concat(fft, ignore_index=True) if fft else pd.DataFrame(columns=["gpu"])
if len(calor):
    calor = calor.groupby(["gpu", "log2n", "version"], sort=False).mean(numeric_only=True).reset_index()
    calor["L"] = 2 ** calor["log2n"]
if len(fft):
    fft = fft.groupby(["gpu", "L", "tipo"], sort=False).mean(numeric_only=True).reset_index()

gpus = sorted(set(calor["gpu"]) | set(fft["gpu"]))
fig, axes = plt.subplots(len(gpus), 2, figsize=(12, 4.4 * len(gpus)), squeeze=False)
for (ax1, ax2), gpu in zip(axes, gpus):
    d = calor[calor["gpu"] == gpu]
    for i, (v, g) in enumerate(d.groupby("version", sort=False)):
        ref = v.startswith("ref")
        ax1.errorbar(g["L"], g["gbs"], yerr=g["gbs"] * g["ms_sd"] / g["ms"], marker="o", ms=3,
                     capsize=2, label=v, color="gray" if ref else f"C{i}", ls="--" if ref else "-")
    ax1.set_title(f"Calor 2D, un paso\n{gpu}", fontsize=10)
    ax1.set_ylabel("GB/s útiles (8 L² bytes por paso)")

    d = fft[fft["gpu"] == gpu]
    for i, (tipo, g) in enumerate(d.groupby("tipo", sort=False)):
        g = g.sort_values("L")
        ax2.plot(g["L"], g["ms"], marker="o", ms=3, label=tipo, color=f"C{i}",
                 ls="-" if tipo == "potencia de 2" else ":")
    p2 = d[d["tipo"] == "potencia de 2"].sort_values("L")
    if len(p2):
        L = p2["L"].to_numpy(float)
        n = L * L
        ley = n * np.log2(n)
        ax2.plot(L, ley * p2["ms"].iloc[-1] / ley[-1], color="gray", lw=1, label="∝ L² log L")
    ax2.set_title(f"rfft2 de L x L (cuFFT vía CuPy)\n{gpu}", fontsize=10)
    ax2.set_ylabel("ms")
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("L")
        ax.grid(alpha=0.3, which="both")
        if ax.has_data():
            ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

if len(calor):
    k = calor.groupby("gpu")["log2n"].transform("max")
    t = calor[calor["log2n"] == k].pivot_table(index="version", columns="gpu", values="gbs")
    print(f"\nCalor: GB/s útiles en la grilla más grande medida:\n{t.round(0).to_string()}")
    ref = calor[calor["version"].str.startswith("ref") & (calor["log2n"] == k)]
    if len(ref):
        r = ref.set_index("gpu")["gbs"]
        print(f"\n% de la copia D2D:\n{(100 * t / r).round(0).to_string()}")
    e = calor[~calor["version"].str.startswith("ref")].pivot_table(index="version", columns="gpu",
                                                                     values="err_rel", aggfunc="max")
    print(f"\nError relativo máximo (contra el factor exacto, 50 pasos):\n{e.to_string()}")
if len(fft):
    for gpu, g in fft.groupby("gpu"):
        t = g.pivot_table(index="k", columns="tipo", values="ms")
        t = t[[c for c in ("potencia de 2", "2^k + 1", "suave 3·5·7", "primo") if c in t.columns]]
        t.index = [f"2^{int(k)}" for k in t.index]
        base = t["potencia de 2"] if "potencia de 2" in t else None
        if base is not None:
            print(f"\nFFT en {gpu}: tiempo relativo a la potencia de 2 más cercana (por abajo):\n"
                  f"{t.div(base, axis=0).round(1).to_string()}")
plt.show()
