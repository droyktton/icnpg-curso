"""Grafica los barridos del encuentro 8. Una fila por GPU, dos paneles:

  CuPy      GB/s útiles (8N bytes / tiempo) vs N: NumPy en la CPU, CuPy sin fusionar,
            fusionado, ElementwiseKernel, RawKernel, con copias; la copia D2D de referencia
  Streams   GB/s por el PCIe (2 x 4N bytes / tiempo total) vs N: secuencial pageable y
            pinned, con S streams; en gris, el techo con superposición perfecta (la etapa
            más lenta) y, punteado, sin superposición (la suma de las tres etapas)

    python graficar.py resultados/*.csv            # muestra y guarda barrido.png

Cada CSV es una corrida de barrido.sh (streams) o de cupy_medir.py (cupy).
"""
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh o cupy_medir.py")
df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
df = df.groupby(["gpu", "log2n", "version"], sort=False).mean(numeric_only=True).reset_index()

df["cupy"] = df["version"].str.startswith(("numpy", "cupy", "ref"))
ETAPAS = ["solo H2D", "solo kernel", "solo D2H"]

gpus = sorted(df["gpu"].unique())
fig, axes = plt.subplots(len(gpus), 2, figsize=(12, 4.4 * len(gpus)), squeeze=False)
for (ax1, ax2), gpu in zip(axes, gpus):
    d = df[df["gpu"] == gpu]

    # CuPy
    for i, (version, g) in enumerate(d[d["cupy"]].groupby("version", sort=False)):
        estilo = dict(color="k", ls=":") if version.startswith("ref") else dict(color=f"C{i}")
        ax1.errorbar(2.0 ** g["log2n"], g["gbs"], yerr=g["gbs"] * g["ms_sd"] / g["ms"],
                     marker="o", ms=3, capsize=2, label=version, **estilo)
    ax1.set_title(f"NumPy vs CuPy (8N bytes útiles)\n{gpu}", fontsize=10)
    ax1.set_ylabel("GB/s útiles")

    # Streams
    s = d[~d["cupy"]]
    for i, (version, g) in enumerate(s[~s["version"].isin(ETAPAS)].groupby("version", sort=False)):
        ax2.errorbar(2.0 ** g["log2n"], g["gbs"], yerr=g["gbs"] * g["ms_sd"] / g["ms"],
                     marker="o", ms=3, capsize=2, label=version, color=f"C{i}")
    etapas = s[s["version"].isin(ETAPAS)].pivot_table(index="log2n", columns="version", values="ms")
    if len(etapas.columns) == 3:
        bytes_pcie = 8.0 * 2.0 ** etapas.index
        ax2.plot(2.0 ** etapas.index, bytes_pcie / etapas.max(axis=1) / 1e6, color="gray",
                 lw=3, alpha=0.5, label="techo: etapa más lenta")
        ax2.plot(2.0 ** etapas.index, bytes_pcie / etapas.sum(axis=1) / 1e6, "k:",
                 label="sin superponer: suma")
    ax2.set_title(f"Copias y cómputo con streams (2 x 4N bytes por el PCIe)\n{gpu}", fontsize=10)
    ax2.set_ylabel("GB/s por el PCIe")

    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("N")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

# Tablas para el informe, en el N más grande medido.
kmax = df.groupby("gpu")["log2n"].transform("max")
grande = df[df["log2n"] == kmax]
c = grande[grande["cupy"]].pivot_table(index="version", columns="gpu", values="ms", sort=False)
if len(c):
    print(f"\nCuPy: ms en el N más grande medido:\n{c.round(3).to_string()}")
    if "numpy (CPU)" in c.index:
        print(f"\nAceleración respecto de NumPy (CPU):\n{(c.loc['numpy (CPU)'] / c).round(1).to_string()}")
s = grande[~grande["cupy"]].pivot_table(index="version", columns="gpu", values="ms", sort=False)
if len(s):
    print(f"\nStreams: ms en el N más grande medido:\n{s.round(3).to_string()}")
    if all(e in s.index for e in ETAPAS):
        print(f"\nTecho con superposición perfecta (etapa más lenta), ms:\n"
              f"{s.loc[ETAPAS].max().round(3).to_string()}")
        print(f"Sin superposición (suma de las etapas), ms:\n{s.loc[ETAPAS].sum().round(3).to_string()}")
malos = df.groupby("version", sort=False)["errores"].max()
print("\nResultados incorrectos: " + ("ninguno" if malos.max() == 0 else f"\n{malos[malos > 0].to_string()}"))
if plt.get_backend().lower() != "agg":   # sin pantalla (cluster): solo guardar
    plt.show()
