"""Grafica los barridos del encuentro 4: GB/s útiles vs N, un panel por patrón.

Bytes útiles: histograma 4N (leer), scan 8N (leer y escribir), compactación 4N + 4M
(leer todo, escribir lo que queda). En cada panel, la copia de referencia en negro.

    python graficar.py resultados/*.csv            # muestra y guarda barrido.png

Cada CSV es una corrida de barrido.sh (una GPU). Si hay varias GPUs, una fila por GPU.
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
PATRONES = [("hist", "Histograma (4N bytes)"), ("scan", "Scan (8N bytes)"),
            ("compactar", "Compactación (4N + 4M bytes)")]

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh")
df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)

gpus = sorted(df["gpu"].unique())
fig, axes = plt.subplots(len(gpus), len(PATRONES), figsize=(5.5 * len(PATRONES), 4.2 * len(gpus)),
                         sharey=True, squeeze=False)
for fila, gpu in zip(axes, gpus):
    d = df[df["gpu"] == gpu]
    ref = d[d["version"].str.startswith("ref")].groupby("log2n").mean(numeric_only=True)
    for ax, (pref, titulo) in zip(fila, PATRONES):
        colores = {}   # el mismo método, el mismo color; datos concentrados, en línea cortada
        for version, g in d[d["version"].str.startswith(pref)].groupby("version", sort=False):
            g = g.groupby("log2n").mean(numeric_only=True).reset_index()   # promedia corridas
            metodo = version.split(" (")[0]
            colores.setdefault(metodo, f"C{len(colores)}")
            estilo = dict(color=colores[metodo], ls="--" if "concentrado" in version else "-")
            ax.errorbar(2.0 ** g["log2n"], g["gbs"], yerr=g["gbs"] * g["ms_sd"] / g["ms"],
                        marker="o", ms=3, capsize=2, label=version.removeprefix(pref).strip(),
                        **estilo)
        ax.plot(2.0 ** ref.index, ref["gbs"], "k:", label="copia D2D")
        if gpu in PICO:
            ax.axhline(PICO[gpu], color="gray", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"{titulo}\n{gpu}", fontsize=10)
        ax.set_xlabel("N")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fila[0].set_ylabel("GB/s útiles")
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

# Tablas para el informe: el N más grande medido, y el % de la copia de referencia.
orden = list(df["version"].unique())
kmax = df.groupby("gpu")["log2n"].transform("max")
grande = df[df["log2n"] == kmax]
tabla = grande.pivot_table(index="version", columns="gpu", values="gbs").reindex(orden)
print(f"\nGB/s en el N más grande medido:\n{tabla.round(1).to_string()}")
copia = tabla.loc[[v for v in tabla.index if v.startswith("ref")]].iloc[0]
print(f"\n% de la copia D2D:\n{(100 * tabla / copia).round(0).to_string()}")
malos = df.groupby("version", sort=False)["errores"].max()
print("\nResultados incorrectos: " + ("ninguno" if malos.max() == 0 else f"\n{malos[malos > 0].to_string()}"))
if plt.get_backend().lower() != "agg":   # sin pantalla (cluster): solo guardar
    plt.show()
