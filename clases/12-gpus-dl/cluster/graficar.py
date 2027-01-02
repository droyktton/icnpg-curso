"""Grafica las corridas de dl_medir.py: el roofline de una capa densa.

  izquierda  TFLOP/s vs intensidad aritmética (FLOP/byte), un punto por tamaño de lote B,
             con el techo de memoria (pendiente = ancho de banda) y los de cómputo
  derecha    TFLOP/s vs B

Al final, la cota de velocidad de un LLM al generar texto: con B = 1 cada token lee todos
los pesos, así que tokens/s <= (GB/s medidos en el GEMV) / (GB de pesos).

    python graficar.py resultados/*.csv            # muestra y guarda roofline.png
"""
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Picos teóricos de las hojas de datos: memoria (GB/s), FP32 y FP16 con Tensor Cores
# acumulando en FP32 (TFLOP/s, sin "sparsity"). Agregar las que falten.
PICO = {
    "Tesla T4":                    (320, 8.1, 65),
    "NVIDIA GeForce RTX 2080 Ti":  (616, 13.4, 53.8),
    "NVIDIA GeForce RTX 3080":     (760, 29.8, 59.5),
    "NVIDIA RTX A4000":            (448, 19.2, 76.7),
    "NVIDIA A100-SXM4-40GB":       (1555, 19.5, 312),
    "NVIDIA GeForce RTX 2070":     (448, 7.5, 29.9),
    "NVIDIA GeForce RTX 3080 Ti":  (912, 34.1, 68.2),
    "NVIDIA A10":                  (600, 31.2, 125),
    "NVIDIA GeForce RTX 5070 Ti":  (896, 43.9, 87.9),  # FP16 con acumulación FP32: la mitad que con FP16 (GeForce)
}

archivos = sys.argv[1:] or glob.glob("resultados/*_gemm.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero dl_medir.py --csv")
df = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
df = df.groupby(["gpu", "dtype", "B"], sort=False).mean(numeric_only=True).reset_index()

gpus = sorted(df["gpu"].unique())
fig, axes = plt.subplots(len(gpus), 2, figsize=(12, 4.6 * len(gpus)), squeeze=False)
for (ax1, ax2), gpu in zip(axes, gpus):
    d = df[df["gpu"] == gpu]
    for i, (dtype, g) in enumerate(d.groupby("dtype", sort=False)):
        ax1.plot(g["intensidad"], g["tflops"], "o-", color=f"C{i}", label=dtype)
        for _, f in g.iterrows():
            if int(f["B"]) in (1, 16, 256, 4096):
                ax1.annotate(f"B={int(f['B'])}", (f["intensidad"], f["tflops"]),
                             fontsize=7, xytext=(4, -10), textcoords="offset points")
        ax2.plot(g["B"], g["tflops"], "o-", color=f"C{i}", label=dtype)
    if gpu in PICO:
        bw, p32, p16 = PICO[gpu]
        I = np.logspace(-1, 4, 200)
        ax1.plot(I, np.minimum(bw * I / 1e3, p16), color="gray", lw=1)
        ax1.plot(I, np.minimum(bw * I / 1e3, p32), color="gray", lw=1, ls="--")
        for ax in (ax1, ax2):
            ax.axhline(p16, color="C1", lw=0.8, alpha=0.5)
            ax.axhline(p32, color="C0", lw=0.8, alpha=0.5)
    ax1.set_xlabel("intensidad aritmética (FLOP/byte)")
    ax2.set_xlabel("B (tamaño del lote)")
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2 if ax is ax2 else 10)
        ax.set_yscale("log")
        ax.set_ylabel("TFLOP/s")
        ax.set_title(f"Capa densa de {int(d['d'].iloc[0])} x {int(d['d'].iloc[0])}\n{gpu}", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("roofline.png", dpi=150)

print("\nTFLOP/s por tamaño de lote:")
print(df.pivot_table(index="B", columns=["gpu", "dtype"], values="tflops").round(2).to_string())
print("\nError relativo máximo respecto de float64:")
print(df.groupby(["gpu", "dtype"])["err_rel"].max().map("{:.1e}".format).to_string())

# La cota de un LLM: un modelo de 7 mil millones de parámetros, generando de a un token.
gemv = df[(df["B"] == 1) & (df["dtype"] == "float16")].set_index("gpu")["gbs"]
print("\nCota de velocidad al generar texto (B = 1) para un modelo de 7e9 parámetros,")
print("con el ancho de banda medido en el GEMV en float16:")
for gpu, gbs in gemv.items():
    cotas = ", ".join(f"{nombre} ({gb:.1f} GB): {gbs / gb:.0f} tokens/s"
                      for nombre, gb in [("fp16", 14), ("int8", 7), ("int4", 3.5)])
    print(f"  {gpu} ({gbs:.0f} GB/s): {cotas}")
if plt.get_backend().lower() != "agg":
    plt.show()
