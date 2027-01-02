"""Grafica los barridos del encuentro 1: ancho de banda útil vs N, una curva por versión.

Ancho de banda útil = 12 bytes por elemento (leer a y b, escribir c) / tiempo. Las versiones
"con copias" cuentan también el viaje por PCIe; la copia de referencia mueve 8 bytes.

    python graficar.py resultados/*.csv            # muestra y guarda barrido.png

Cada CSV es una corrida de barrido.sh (una GPU). Si hay varias GPUs, un panel por GPU.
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
    "NVIDIA RTX A4000 Laptop GPU": 352,   # 256 bits x 11 Gbps (reloj de memoria de nvidia-smi)
    "NVIDIA L4": 300,
    "NVIDIA A100-SXM4-40GB": 1555,
    "NVIDIA A10": 600,
    "NVIDIA GeForce RTX 5070 Ti": 896,
}

archivos = sys.argv[1:] or glob.glob("resultados/*.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero barrido.sh")
df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
df["N"] = 2.0 ** df["log2n"]

gpus = sorted(df["gpu"].unique())
fig, axes = plt.subplots(1, len(gpus), figsize=(6.5 * len(gpus), 4.8), sharey=True, squeeze=False)
for ax, gpu in zip(axes[0], gpus):
    d = df[df["gpu"] == gpu]
    for version, g in d.groupby("version", sort=False):
        g = g.groupby("log2n").mean(numeric_only=True).reset_index()   # promedia corridas repetidas
        if version.startswith("ref"):
            estilo = dict(color="k", ls="--")
        elif version.startswith("CPU"):
            estilo = dict(ls=":")
        else:
            estilo = {}
        ax.errorbar(2.0 ** g["log2n"], g["gbs"], yerr=g["gbs"] * g["ms_sd"] / g["ms"],
                    marker="o", ms=3, capsize=2, label=version, **estilo)
    if gpu in PICO:
        ax.axhline(PICO[gpu], color="gray", lw=1)
        ax.text(2.0 ** d["log2n"].min(), PICO[gpu] * 1.04, f"pico teórico {PICO[gpu]} GB/s",
                color="gray", fontsize=8)
    ax.set_yscale("log")   # "1 hilo" y "1 bloque" quedan muy abajo
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N (elementos de cada vector)")
    ax.set_title(gpu)
    ax.grid(alpha=0.3)
# Eje y compartido: el tope lo da el pico o el dato más alto de todas las GPUs.
techo = max([PICO.get(g, 0) for g in gpus] + [df["gbs"].max()])
axes[0][0].set_ylim(None, 1.6 * techo)
axes[0][0].set_ylabel("ancho de banda útil (GB/s)")
axes[0][-1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("barrido.png", dpi=150)

# Tabla para el informe: el N más grande medido de cada versión en cada GPU
# ("1 hilo" se mide solo hasta 2^20).
orden = list(df["version"].unique())
kmax = df.groupby(["gpu", "version"])["log2n"].transform("max")
tabla = df[df["log2n"] == kmax].pivot_table(index="version", columns="gpu", values="gbs").reindex(orden)
print(f"\nGB/s en el N más grande medido de cada versión:\n{tabla.round(1).to_string()}")
for gpu in gpus:
    if gpu in PICO:
        gpu_solo = tabla[~tabla.index.str.startswith(("CPU", "con copias"))]   # el pico es de la memoria de la GPU
        print(f"\n% del pico teórico en {gpu}:\n{(100 * gpu_solo[gpu] / PICO[gpu]).map('{:.2g}'.format).to_string()}")
print(f"\nError máximo contra la CPU: {df['err_max'].max():.1e} (la suma de floats es exacta: debería ser 0)")
if plt.get_backend().lower() != "agg":   # sin pantalla (cluster): solo guardar
    plt.show()
