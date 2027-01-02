"""Grafica los barridos del encuentro 9. Una fila por GPU, dos paneles:

  N cuerpos   GFLOP/s (20 FLOPs por interacción) vs N, con el pico FP32 de la GPU
  MD (LJ)     millones de partículas-paso por segundo vs N: todos los pares (O(N²): la tasa
              cae como 1/N) contra listas de celdas (O(N): la tasa queda constante)

    python graficar.py resultados/*.csv            # muestra y guarda barrido.png
"""
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt

# Pico teórico FP32 (TFLOP/s), de las hojas de datos. Agregar las que falten.
PICO_FP32 = {
    "Tesla T4": 8.1,
    "NVIDIA GeForce RTX 2070": 7.5,
    "NVIDIA GeForce RTX 2080 Ti": 13.4,
    "NVIDIA GeForce RTX 3080": 29.8,
    "NVIDIA GeForce GTX 1080 Ti": 11.3,
    "NVIDIA RTX A4000": 19.2,
    "NVIDIA RTX A4000 Laptop GPU": 15.5,
    "NVIDIA GeForce RTX 3080 Ti": 34.1,
    "NVIDIA GeForce GTX TITAN X": 6.6,
    "NVIDIA A10": 31.2,
    "NVIDIA GeForce RTX 5070 Ti": 43.9,
}
FLOPS_POR_INTERACCION = 20

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh")
df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
df = df.groupby(["gpu", "log2n", "version"], sort=False).mean(numeric_only=True).reset_index()
df["N"] = 2.0 ** df["log2n"]

gpus = sorted(df["gpu"].unique())
fig, axes = plt.subplots(len(gpus), 2, figsize=(12, 4.4 * len(gpus)), squeeze=False)
for (ax1, ax2), gpu in zip(axes, gpus):
    d = df[df["gpu"] == gpu]
    for i, (v, g) in enumerate(d[d["version"].str.startswith("nbody")].groupby("version", sort=False)):
        gf = g["tasa"] * FLOPS_POR_INTERACCION
        ax1.errorbar(g["N"], gf, yerr=gf * g["ms_sd"] / g["ms"], marker="o", ms=3, capsize=2,
                     label=v.removeprefix("nbody "), color=f"C{i}")
    if gpu in PICO_FP32:
        ax1.axhline(PICO_FP32[gpu] * 1e3, color="gray", lw=1, label="pico FP32")
    ax1.set_title(f"N cuerpos, todos los pares\n{gpu}", fontsize=10)
    ax1.set_ylabel("GFLOP/s")

    for i, (v, g) in enumerate(d[d["version"].str.startswith("md")].groupby("version", sort=False)):
        ax2.errorbar(g["N"], g["tasa"], yerr=g["tasa"] * g["ms_sd"] / g["ms"], marker="o", ms=3,
                     capsize=2, label=v.removeprefix("md "), color=f"C{i}",
                     ls=":" if "armar" in v or "fuerzas" in v else "-")
    ax2.set_title(f"Lennard-Jones, rho = 0.8, rc = 2.5\n{gpu}", fontsize=10)
    ax2.set_ylabel("millones de partículas-paso / s")
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("N")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

orden = list(df["version"].unique())
nb = df[df["version"].str.startswith("nbody")]
if len(nb):
    k = nb.groupby("gpu")["log2n"].transform("max")
    t = nb[nb["log2n"] == k].pivot_table(index="version", columns="gpu", values="tasa") * FLOPS_POR_INTERACCION
    t = t.reindex([v for v in orden if v in t.index])
    print(f"\nN cuerpos: GFLOP/s en el N más grande medido:\n{t.round(0).to_string()}")
    pico = pd.Series({g: PICO_FP32.get(g, float("nan")) * 1e3 for g in t.columns})
    print(f"\n% del pico FP32:\n{(100 * t / pico).round(0).to_string()}")
    cpu = nb[nb["version"].str.contains("CPU")]
    if len(cpu):
        k = cpu["log2n"].max()
        x = nb[nb["log2n"] == k].pivot_table(index="version", columns="gpu", values="ms")
        print(f"\nN cuerpos con N = 2^{k}: aceleración respecto de la CPU (1 hilo):\n"
              f"{(x.loc[cpu['version'].iloc[0]] / x).round(0).to_string()}")
md = df[df["version"].str.startswith("md")]
if len(md):
    for gpu, g in md.groupby("gpu"):
        t = g.pivot_table(index="log2n", columns="version", values="ms")
        t = t[[c for c in ("md todos los pares", "md celdas: total") if c in t.columns]]
        print(f"\nMD en {gpu}: ms por paso\n{t.round(3).to_string()}")
err = df.groupby("version", sort=False)["err_rel"].max()
print(f"\nError relativo máximo (fuerzas):\n{err.map('{:.1e}'.format).to_string()}")
if plt.get_backend().lower() != "agg":
    plt.show()
