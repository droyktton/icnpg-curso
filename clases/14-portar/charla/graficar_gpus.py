"""graficar_gpus.py — el mismo Gray-Scott en todas las GPUs del cluster (y la laptop).

Junta los CSV de medir.sh de varias GPUs (uno por GPU) y hace los gráficos de la charla:

  gpus_velocidad.png   Mceldas/s de la versión residente (double) y float vs N, una curva
                       por GPU: ¿cuánto cambia el resultado de la charla con otra GPU?
  gpus_techo.png       contra el techo de cada GPU, en el N más grande: double contra el pico
                       de FP64 y float contra el pico de memoria. Qué limita a cada una.
  gpus_barrido.png     los 64 sistemas (F, k): uno por uno vs todos juntos, en cada GPU

    python graficar_gpus.py datos/*_gs.csv datos/cluster/*_gs.csv

Imprime también la tabla de la slide "El mismo código en siete GPUs".
"""
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Picos de las hojas de datos: memoria (GB/s), FP32 (TFLOP/s) y fracción FP64/FP32.
PICO = {
    "NVIDIA GeForce GTX TITAN X":  (336, 6.6, 1 / 32),
    "NVIDIA GeForce RTX 2070":     (448, 7.5, 1 / 32),
    "NVIDIA GeForce RTX 2080 Ti":  (616, 13.4, 1 / 32),
    "NVIDIA GeForce RTX 3080":     (760, 29.8, 1 / 64),
    "NVIDIA GeForce RTX 3080 Ti":  (912, 34.1, 1 / 64),
    "NVIDIA A10":                  (600, 31.2, 1 / 64),
    "NVIDIA GeForce RTX 5070 Ti":  (896, 43.9, 1 / 64),
    "NVIDIA RTX A4000 Laptop GPU": (352, 15.5, 1 / 64),
    "Tesla T4":                    (320, 8.1, 1 / 32),
}
FLOPS_CELDA = 26                   # por celda y por paso (contadas en gs_gpu.cu)
BYTES_CELDA = {"3 gpu residente": 32, "4 gpu float": 16}   # leer u, v y escribir u, v

archivos = sys.argv[1:] or glob.glob("datos/*_gs.csv") + glob.glob("datos/cluster/*_gs.csv")
if not archivos:
    sys.exit("No hay CSV: correr medir.sh en cada GPU y copiar los *_gs.csv a datos/")
filas = []
for a in archivos:
    d = pd.read_csv(a)
    g = d.loc[pd.to_numeric(d["cc"]) != 0, "gpu"]
    d["gpu_corrida"] = g.iloc[0] if len(g) else a
    filas.append(d)
df = pd.concat(filas, ignore_index=True)
# Si hay varias corridas de la misma GPU, el promedio.
df = df.groupby(["gpu_corrida", "log2n", "version"], sort=False).mean(numeric_only=True).reset_index()
# Orden: por ancho de banda pico (de la más lenta a la más rápida)
gpus = sorted(df["gpu_corrida"].unique(), key=lambda g: PICO.get(g, (0,))[0])
corto = {g: g.replace("NVIDIA ", "").replace("GeForce ", "").replace(" Laptop GPU", " Laptop") for g in gpus}
color = {g: plt.cm.viridis(i / max(1, len(gpus) - 1)) for i, g in enumerate(gpus)}

# --- 1. Velocidad vs N -----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, v, titulo in ((axes[0], "3 gpu residente", "double (versión 3, residente)"),
                      (axes[1], "4 gpu float", "float (versión 4)")):
    for g in gpus:
        h = df[(df["gpu_corrida"] == g) & (df["version"] == v)]
        ax.plot(2 ** h["log2n"], h["mceldas"], "o-", color=color[g], label=corto[g])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("N (grilla de N x N)")
    ax.set_title(titulo)
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("Mceldas/s (actualizar)")
axes[1].legend(fontsize=8, loc="lower right")
fig.suptitle("Gray-Scott: el mismo código en cada GPU", fontsize=12)
fig.tight_layout()
fig.savefig("gpus_velocidad.png", dpi=150)

# --- 2. Contra el techo, en el N más grande ----------------------------------------------
tabla = []
for g in gpus:
    dg = df[df["gpu_corrida"] == g]
    k = dg[dg["version"] == "3 gpu residente"]["log2n"].max()
    r = dg[dg["log2n"] == k].set_index("version")["mceldas"]
    bw, fp32, f64 = PICO.get(g, (np.nan, np.nan, np.nan))
    fila = {"gpu": corto[g], "N": 2 ** int(k)}
    for v in ("0 serial", "1 cpu", "2 gpu ingenuo", "3 gpu residente", "4 gpu float"):
        fila[v] = r.get(v, np.nan)
    fila["GFLOPs_double"] = fila["3 gpu residente"] * FLOPS_CELDA / 1e3
    fila["%FP64"] = 100 * fila["GFLOPs_double"] / (fp32 * f64 * 1e3)
    fila["GBs_double"] = fila["3 gpu residente"] * 32 / 1e3
    fila["%mem_double"] = 100 * fila["GBs_double"] / bw
    fila["GBs_float"] = fila["4 gpu float"] * 16 / 1e3
    fila["%mem_float"] = 100 * fila["GBs_float"] / bw
    fila["float/double"] = fila["4 gpu float"] / fila["3 gpu residente"]
    tabla.append(fila)
t = pd.DataFrame(tabla)

fig, ax = plt.subplots(figsize=(11, 4.6))
x = np.arange(len(t))
ax.bar(x - 0.27, t["%FP64"], 0.27, color="C3", label="double: % del pico FP64")
ax.bar(x, t["%mem_double"], 0.27, color="C1", label="double: % del pico de memoria")
ax.bar(x + 0.27, t["%mem_float"], 0.27, color="C0", label="float: % del pico de memoria")
ax.axhline(100, color="k", lw=0.8)
ax.set_xticks(x, [f"{a}\nN={n}" for a, n in zip(t["gpu"], t["N"])], fontsize=8)
ax.set_ylabel("% del pico teórico")
ax.set_title("¿Qué limita a cada GPU? (el techo más cercano al 100 % es el que manda)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig("gpus_techo.png", dpi=150)

# --- 3. Barrido de (F, k) ----------------------------------------------------------------
b = df[df["version"].str.startswith("5")]
if len(b):
    p = b.pivot_table(index="gpu_corrida", columns="version", values="s_total").reindex(gpus).dropna()
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(p))
    ax.bar(x - 0.2, p["5 uno por uno"], 0.4, color="C7", label="uno por uno (64 lanzamientos por paso)")
    ax.bar(x + 0.2, p["5 todos juntos"], 0.4, color="C2", label="todos juntos (blockIdx.z = sistema)")
    for i, (u, j) in enumerate(zip(p["5 uno por uno"], p["5 todos juntos"])):
        ax.text(i + 0.2, j, f"{u / j:.1f}×", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [corto[g] for g in p.index], fontsize=8)
    ax.set_ylabel("segundos (64 sistemas de 128², 10⁴ pasos)")
    ax.set_title("Barrido de (F, k): juntar sistemas chicos en un lanzamiento")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("gpus_barrido.png", dpi=150)

pd.set_option("display.width", 200)
print("Mceldas/s en el N más grande, y contra los techos:")
print(t.round(1).to_string(index=False))
if len(b):
    print("\nBarrido (F, k), segundos:")
    print(p.round(2).to_string())
