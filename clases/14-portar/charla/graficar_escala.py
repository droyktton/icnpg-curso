"""graficar_escala.py — ¿el tiempo por paso crece como N², como dice la cuenta?

Lee los CSV de escalar.sh y hace gpus_escala.png:

  izquierda   una GPU, todas las versiones: tiempo por paso vs número de celdas (N²).
              La línea de trazos es "tiempo ∝ N²" (pendiente 1): lo que predice la cuenta.
  derecha     la versión residente (double) y float en cada GPU: con N chico el tiempo
              casi no cambia (la GPU está medio vacía: manda la latencia del lanzamiento);
              con N grande, pendiente 1.

    python graficar_escala.py datos/cluster/*_escala.csv

Imprime la pendiente ajustada en log-log para N >= 2^10 (tiene que dar ~1) y el tiempo por
paso con la N más chica (la latencia).
"""
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

archivos = sys.argv[1:] or glob.glob("datos/cluster/*_escala.csv")
if not archivos:
    sys.exit("No hay CSV: correr primero escalar.sh")
filas = []
for a in archivos:
    d = pd.read_csv(a)
    g = d.loc[pd.to_numeric(d["cc"]) != 0, "gpu"]
    d["gpu_corrida"] = (g.iloc[0] if len(g) else a).replace("NVIDIA ", "").replace("GeForce ", "")
    filas.append(d)
df = pd.concat(filas, ignore_index=True)
df["celdas"] = 4.0 ** df["log2n"]
df["us_paso"] = 1e6 * df["s_act"] / df["pasos"]          # solo actualizar: sin observar ni fotos
# La GPU con más versiones medidas (la de N más grande en CPU) va a la izquierda.
ref = df[df["version"] == "0 serial"].groupby("gpu_corrida")["log2n"].max().idxmax()
ETIQ = {"0 serial": "serial (1 núcleo)", "2 gpu ingenuo": "GPU ingenua (copias por PCIe)",
        "3 gpu residente": "GPU residente (double)", "4 gpu float": "GPU float"}
COLOR = {"0 serial": "C7", "1 cpu": "C0", "2 gpu ingenuo": "C3", "3 gpu residente": "C2", "4 gpu float": "C1"}


def pendiente(h):
    h = h[h["log2n"] >= 10]
    return np.polyfit(np.log(h["celdas"]), np.log(h["us_paso"]), 1)[0] if len(h) >= 2 else np.nan


fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
d = df[df["gpu_corrida"] == ref]
for v, h in d.groupby("version"):
    hilos = h["gpu"].iloc[0].replace("CPU ", "CPU, ") if v == "1 cpu" else ""
    a1.loglog(h["celdas"], h["us_paso"], "o-", color=COLOR.get(v, "k"),
              label=f"{ETIQ.get(v, hilos or v)}   pendiente {pendiente(h):.2f}")
# Referencia: tiempo ∝ N², anclada en el serial más grande
s = d[d["version"] == "0 serial"].iloc[-1]
x = np.array([df["celdas"].min(), df["celdas"].max()])
a1.loglog(x, s["us_paso"] * x / s["celdas"], "k--", lw=1, label="∝ N²  (pendiente 1)")
a1.set_title(f"Todas las versiones en {ref}")
a1.set_ylabel("tiempo por paso (µs, solo actualizar)")

gpus = sorted(df["gpu_corrida"].unique())
for i, g in enumerate(gpus):
    c = plt.cm.viridis(i / max(1, len(gpus) - 1))
    for v, m in (("3 gpu residente", "o-"), ("4 gpu float", "s--")):
        h = df[(df["gpu_corrida"] == g) & (df["version"] == v)]
        a2.loglog(h["celdas"], h["us_paso"], m, color=c, ms=4,
                  label=f"{g} {'double' if '3' in v else 'float'}")
h = df[(df["gpu_corrida"] == ref) & (df["version"] == "3 gpu residente")].iloc[-1]
x2 = np.array([1e5, df["celdas"].max()])
a2.loglog(x2, h["us_paso"] * x2 / h["celdas"], "k--", lw=1, label="∝ N²")
# Cuántos hilos caben a la vez en la GPU: con menos celdas, parte de la GPU está ociosa.
RESIDENTES = {"RTX 3080 Ti": 80 * 1536, "A10": 72 * 1536, "RTX 2080 Ti": 68 * 1024}
if ref in RESIDENTES:
    a2.axvline(RESIDENTES[ref], color="0.5", ls=":", lw=1)
    a2.text(RESIDENTES[ref] * 1.15, 1.5e3, f"{ref} llena:\n{RESIDENTES[ref]:,} hilos\nresidentes".replace(",", " "),
            fontsize=8, color="0.3")
a2.set_title("GPU: con N chico manda la latencia, con N grande la cuenta")
for a in (a1, a2):
    a.set_xlabel("celdas (N²)")
    a.grid(alpha=0.3, which="both")
    sec = a.secondary_xaxis("top", functions=(np.sqrt, np.square))
    sec.set_xlabel("N")
a1.legend(fontsize=8)
a2.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig("gpus_escala.png", dpi=150)

print("Pendiente log-log del tiempo por paso vs N², con N >= 2^10 (la cuenta dice 1):")
p = df.groupby(["gpu_corrida", "version"]).apply(pendiente, include_groups=False).unstack()
print(p.round(2).to_string())
print("\nTiempo por paso con la N más chica (µs): la latencia de un paso")
chico = df[df["log2n"] == df["log2n"].min()].pivot_table(index="gpu_corrida", columns="version", values="us_paso")
print(chico.round(1).to_string())
print("\nN más grande medida por versión:")
print(df.groupby(["gpu_corrida", "version"])["log2n"].max().unstack().to_string())
