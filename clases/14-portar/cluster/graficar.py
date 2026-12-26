"""Grafica las mediciones del encuentro 14 (Gray-Scott). Una fila por corrida (CSV):

  tiempo     en qué se va el tiempo de cada versión, en el N más grande: qué fracción es
             actualizar, observar y guardar, y el total (Amdahl: lo que no se acelera
             termina mandando)
  velocidad  Mceldas/s actualizadas vs N, para cada versión
  mapa       si está el *_mapa.bin del barrido: la u final de los 64 sistemas (F, k)

    python graficar.py resultados/*.csv            # muestra y guarda medicion.png y mapa.png

Imprime la aceleración de cada versión respecto del serial (en tiempo total), el error
contra la referencia y el ancho de banda efectivo de la actualización (el techo).
"""
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero medir.sh")

COLOR = {"0 serial": "C7", "1 cpu": "C0", "2 gpu ingenuo": "C3", "3 gpu residente": "C2", "4 gpu float": "C1"}
corridas = []
for a in archivos:
    d = pd.read_csv(a)
    gpu = d.loc[pd.to_numeric(d["cc"]) != 0, "gpu"]
    corridas.append((a, gpu.iloc[0] if len(gpu) else a, d))

fig, axes = plt.subplots(len(corridas), 2, figsize=(13, 4.2 * len(corridas)), squeeze=False)
for (ax1, ax2), (archivo, gpu, d) in zip(axes, corridas):
    una = d[~d["version"].str.startswith("5")]
    k = una["log2n"].max()
    g = una[una["log2n"] == k].set_index("version")
    abajo = np.zeros(len(g))
    for parte, col, c in (("actualizar", "s_act", "C0"), ("observar", "s_obs", "C1"), ("guardar", "s_foto", "C3")):
        f = 100 * g[col] / g["s_total"]
        ax1.barh(g.index, f, left=abajo, color=c, label=parte)
        abajo += f.values
    for y, t in enumerate(g["s_total"]):
        ax1.text(101, y, f"{t:.3g} s", va="center", fontsize=9)
    ax1.set_xlim(0, 118)
    ax1.invert_yaxis()
    ax1.set_xlabel("% del tiempo total (a la derecha, el total)")
    ax1.set_title(f"N = {2**k}, {int(g['pasos'].iloc[0])} pasos\n{gpu}", fontsize=10)
    ax1.legend(fontsize=8)
    for v, h in una.groupby("version"):
        ax2.loglog(2 ** h["log2n"], h["mceldas"], "o-", color=COLOR.get(v, "k"), label=v)
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("N (grilla de N x N)")
    ax2.set_ylabel("Mceldas/s (actualizar)")
    ax2.set_title(f"Velocidad de la actualización\n{gpu}", fontsize=10)
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig("medicion.png", dpi=150)

for archivo, gpu, d in corridas:
    una = d[~d["version"].str.startswith("5")]
    t = una.pivot_table(index="log2n", columns="version", values="s_total")
    if "0 serial" in t:
        print(f"\n{gpu}: aceleración en tiempo total respecto del serial (N = 2^log2n)")
        print((t.rdiv(t["0 serial"], axis=0)).round(1).to_string())
    e = una[una["err"] >= 0].pivot_table(index="log2n", columns="version", values="err")
    print(f"\nmax |u - u_serial|:\n{e.to_string(float_format='%.1e')}")
    # Contra un techo: por celda y por paso se leen u, v y se escriben u, v nuevas (los
    # vecinos vienen de la caché): 4 valores, 32 bytes en double y 16 en float.
    bw = una.assign(GBs=una["mceldas"] * 1e6 * np.where(una["version"].str.contains("float"), 16, 32) / 1e9)
    print(f"\nAncho de banda efectivo de la actualización (GB/s); comparar con el pico de la memoria:")
    print(bw.pivot_table(index="log2n", columns="version", values="GBs").round(0).to_string())
    b = d[d["version"].str.startswith("5")]
    if len(b):
        print(f"\nBarrido de (F, k), 64 sistemas:\n{b[['version', 'log2n', 's_total', 'mceldas']].to_string(index=False)}")

for archivo, gpu, d in corridas:
    m = archivo.replace(".csv", "_mapa.bin")
    b = d[d["version"].str.startswith("5")]
    if len(b) and glob.glob(m):
        N = 2 ** int(b["log2n"].iloc[0])
        u = np.fromfile(m, dtype=np.float32).reshape(8, 8, N, N)
        fk = np.loadtxt(m.replace("_mapa.bin", "_mapa_fk.txt")).reshape(8, 8, 2)
        fig, axs = plt.subplots(8, 8, figsize=(9, 9.6))
        for a in range(8):
            for c in range(8):
                F, k = fk[a, c]
                ax = axs[a, c]
                ax.imshow(u[a, c], cmap="magma", vmin=0.2, vmax=1)
                ax.set_title(f"F={F:.3f} k={k:.4f}", fontsize=5.5, pad=2)
                ax.axis("off")
        fig.subplots_adjust(wspace=0.05, hspace=0.25, top=0.94)
        fig.suptitle(f"Gray-Scott: u después de {int(b['pasos'].iloc[0])} pasos ({gpu})", fontsize=10)
        fig.savefig("mapa.png", dpi=120, bbox_inches="tight")
        break
plt.show()
