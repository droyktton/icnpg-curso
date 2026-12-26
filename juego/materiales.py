"""Materiales imprimibles para "La GPU humana" (ver juego.qmd).

    python materiales.py              # 32 alumnos: 4 mesas x 2 warps x 4 hilos
    python materiales.py --mesas 2    # 16 alumnos

Genera materiales.pdf (A4): carteles de los hilos, tarjetas con datos, rótulos de los sobres,
hojas de resultados, la hoja del perfilador, la plantilla del roofline y las respuestas.
Los datos salen de una semilla fija: las respuestas de la última página corresponden a las
tarjetas impresas. Las tarjetas no se gastan: se imprimen una vez y sirven todos los años.
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

p = argparse.ArgumentParser()
p.add_argument("--mesas", type=int, default=4, help="mesas (bloques) de 8 alumnos")
p.add_argument("--salida", default="materiales.pdf")
args = p.parse_args()

W = 4                       # hilos por warp
WB = 2                      # warps por mesa
H = args.mesas * WB * W     # hilos en total
rng = np.random.default_rng(2027)

VERDE, CLARO, GRIS = "#0f3d26", "#d9eee1", "#666666"
A4 = (8.27, 11.69)

# ------------------------------------------------------------------ datos de cada ronda
a = rng.integers(1, 10, H)                      # ronda 1: c = a + b
b = rng.integers(1, 10, H)
x = rng.integers(1, 10, 4 * H)                  # ronda 2: c = 2 x[i] y c = 2 x[4 i]
y = rng.integers(2, 97, H)                      # ronda 3: 5 veces y -> y^2 mod 97
w = rng.integers(1, 6, (args.mesas, 8))         # ronda 4: c = x_i * (w_0 + ... + w_7)
z = rng.integers(1, 6, H)
mez = rng.integers(2, 30, H)                    # ronda 5: si par 7n + 3, si impar 5n - 2
ordn = np.concatenate([np.sort(mez[mez % 2 == 0]), np.sort(mez[mez % 2 == 1])])


def cuadrado_mod(v, k=5):
    for _ in range(k):
        v = v * v % 97
    return v


def collatz7(v):
    return np.where(v % 2 == 0, 7 * v + 3, 5 * v - 2)


# ------------------------------------------------------------------ utilidades de dibujo
def pagina(titulo=None):
    fig = plt.figure(figsize=A4)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 210); ax.set_ylim(297, 0); ax.axis("off")
    if titulo:
        ax.text(105, 12, titulo, ha="center", fontsize=13, weight="bold", color=VERDE)
    return fig, ax


def tarjetas(pdf, items, titulo, cols=3, filas=7, ancho=62, alto=36):
    """items: lista de (etiqueta chica, valor grande, color de fondo)."""
    x0 = (210 - cols * ancho) / 2
    y0 = 22
    for k in range(0, len(items), cols * filas):
        fig, ax = pagina(titulo + "   (cortar por las líneas)")
        for n, (etq, val, fondo) in enumerate(items[k:k + cols * filas]):
            c, f = n % cols, n // cols
            X, Y = x0 + c * ancho, y0 + f * alto
            ax.add_patch(Rectangle((X, Y), ancho, alto, fill=True, fc=fondo, ec=GRIS, lw=0.6, ls="--"))
            ax.text(X + 4, Y + 7, etq, fontsize=9, color=GRIS, va="center")
            ax.text(X + ancho / 2, Y + alto / 2 + 3, str(val), fontsize=26 if len(str(val)) < 6 else 15,
                    ha="center", va="center", weight="bold", color=VERDE)
        pdf.savefig(fig); plt.close(fig)


def sobres(nombre, v, ronda, fondo="#ffffff"):
    """Tarjetas de un vector, de a 4 por sobre, con el rótulo del sobre."""
    items = []
    for s in range(0, len(v), 4):
        items.append((f"ronda {ronda} · rótulo", f"SOBRE {nombre}[{s}–{s + 3}]", "#fff3c4"))
        items += [(f"ronda {ronda} · {nombre}[{s + i}]", int(v[s + i]), fondo) for i in range(4)]
    return items


# ------------------------------------------------------------------ el PDF
with PdfPages(args.salida) as pdf:
    # carteles de los hilos: 4 por página
    for k in range(0, H, 4):
        fig, ax = pagina()
        for n, h in enumerate(range(k, min(k + 4, H))):
            Y = 8 + n * 72
            ax.add_patch(Rectangle((10, Y), 190, 66, fc=CLARO, ec=VERDE, lw=1.5))
            ax.text(105, Y + 30, f"hilo {h}", ha="center", fontsize=48, weight="bold", color=VERDE)
            ax.text(105, Y + 54, f"warp {h // W}  ·  mesa (bloque) {h // (W * WB)}  ·  lugar {h % W} en el warp",
                    ha="center", fontsize=15, color=VERDE)
        pdf.savefig(fig); plt.close(fig)

    tarjetas(pdf, sobres("A", a, 1) + sobres("B", b, 1, "#f4f4f4"), "Ronda 1 · suma de vectores")
    tarjetas(pdf, sobres("X", x, 2), "Ronda 2 · coalescing (los primeros sobres sirven también para 2a)")
    tarjetas(pdf, sobres("Y", y, 3), "Ronda 3 · mucho cálculo por dato")
    items = []
    for m in range(args.mesas):
        for s in (0, 4):
            items.append(("ronda 4 · rótulo", f"SOBRE W{m}[{s}–{s + 3}]", "#fff3c4"))
            items += [(f"ronda 4 · mesa {m} · W[{s + i}]", int(w[m, s + i]), "#e8e0f3") for i in range(4)]
    tarjetas(pdf, items + sobres("Z", z, 4), "Ronda 4 · memoria compartida")
    tarjetas(pdf, sobres("M", mez, 5) + sobres("O", ordn, 5, "#f4f4f4"),
             "Ronda 5 · divergencia (M: mezclados, O: ordenados)")

    # hojas de resultados: una por warp y ronda
    fig, ax = None, None
    n = 0
    for r in range(1, 6):
        for wp in range(H // W):
            if n % 8 == 0:
                if fig: pdf.savefig(fig); plt.close(fig)
                fig, ax = pagina("Hojas de resultados (una por warp y por ronda; vuelven a la memoria global)")
            X, Y = 12 + (n % 2) * 95, 22 + ((n % 8) // 2) * 68
            ax.add_patch(Rectangle((X, Y), 90, 62, fc="#fff", ec=GRIS, lw=0.6, ls="--"))
            ax.text(X + 45, Y + 9, f"ronda {r} · resultados del warp {wp}", ha="center", fontsize=10, weight="bold")
            for i in range(W):
                h = wp * W + i
                ax.text(X + 6, Y + 22 + i * 10, f"hilo {h}:  C[{h}] = ________", fontsize=10)
            n += 1
    pdf.savefig(fig); plt.close(fig)

    # hoja del perfilador
    fig, ax = pagina("Hoja del perfilador")
    cols = ["ronda", "tiempo\n(min)", "operaciones", "tarjetas\nleídas", "tarjetas\nescritas", "viajes",
            "P\n(ops/min)", "I\n(ops/tarjeta)"]
    filas = ["1  suma", "2a contiguo", "2b salteado", "3  cálculo", "4a sin compartida", "4b compartida",
             "5a mezclados", "5b ordenados"]
    xs = np.linspace(10, 200, len(cols) + 1)
    for j, c in enumerate(cols):
        ax.text((xs[j] + xs[j + 1]) / 2, 30, c, ha="center", va="center", fontsize=9, weight="bold")
    for i, f in enumerate(filas):
        Y = 40 + i * 14
        ax.plot([10, 200], [Y, Y], color=GRIS, lw=0.6)
        ax.text(12, Y + 8, f, fontsize=9, va="center")
    ax.plot([10, 200], [40 + len(filas) * 14] * 2, color=GRIS, lw=0.6)
    for xv in xs:
        ax.plot([xv, xv], [22, 40 + len(filas) * 14], color=GRIS, lw=0.6)
    txt = ("Tarjetas leídas: todas las que llegan en los sobres, se usen o no.  Tarjetas escritas: "
           "los resultados que vuelven.\nP = operaciones / tiempo.  I = operaciones / (leídas + escritas).\n"
           "Techo de memoria B: tarjetas por minuto que mueve el repartidor (de la ronda 1).\n"
           "Techo de cálculo F: operaciones por minuto de la clase con los datos ya en la mesa (de la ronda 3).")
    ax.text(12, 40 + len(filas) * 14 + 12, txt, fontsize=9.5, va="top", linespacing=1.6)
    pdf.savefig(fig); plt.close(fig)

    # plantilla del roofline
    fig = plt.figure(figsize=A4)
    ax = fig.add_axes([0.13, 0.3, 0.8, 0.55])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.03, 30); ax.set_ylim(1, 1000)
    ax.grid(True, which="both", alpha=0.4)
    ax.set_xlabel("I  (operaciones por tarjeta movida)", fontsize=12)
    ax.set_ylabel("P  (operaciones por minuto)", fontsize=12)
    ax.set_title("El roofline de la GPU humana", fontsize=15, color=VERDE, weight="bold")
    fig.text(0.13, 0.2, "1. Trazar la rampa de la memoria: P = I × B (una recta a 45°).\n"
             "2. Trazar el techo de cálculo: P = F (una recta horizontal).\n"
             "3. Ubicar cada ronda con su I y su P. ¿Cuál limita a cada una?",
             fontsize=11, linespacing=1.7, va="top")
    pdf.savefig(fig); plt.close(fig)

    # respuestas para el docente
    fig, ax = pagina("Respuestas (para el docente)")
    lineas = []
    lineas.append("Ronda 1, C = A + B:  " + " ".join(map(str, a + b)))
    lineas.append("Ronda 2a, C[i] = 2 X[i]:  " + " ".join(map(str, 2 * x[:H])))
    lineas.append("Ronda 2b, C[i] = 2 X[4i]:  " + " ".join(map(str, 2 * x[::4][:H])))
    lineas.append("Ronda 3, Y -> Y² mod 97, 5 veces:  " + " ".join(map(str, cuadrado_mod(y))))
    sw = w.sum(axis=1)
    lineas.append("Ronda 4, sumas de W por mesa:  " + " ".join(map(str, sw)))
    lineas.append("Ronda 4, C[i] = Z[i] × suma(W de su mesa):  "
                  + " ".join(str(int(z[i] * sw[i // (W * WB)])) for i in range(H)))
    lineas.append("Ronda 5a (M), par: 7n+3, impar: 5n-2:  " + " ".join(map(str, collatz7(mez))))
    lineas.append("Ronda 5b (O):  " + " ".join(map(str, collatz7(ordn))))
    mixtos = sum(len(set(mez[k:k + W] % 2)) > 1 for k in range(0, H, W))
    lineas.append(f"Ronda 5: warps con divergencia en M: {mixtos} de {H // W};  en O: "
                  f"{sum(len(set(ordn[k:k + W] % 2)) > 1 for k in range(0, H, W))} de {H // W}.")
    import textwrap
    Y = 26
    for l in lineas:
        for s in textwrap.wrap(l, 95):
            ax.text(12, Y, s, fontsize=9, family="monospace"); Y += 5.2
        Y += 3
    pdf.savefig(fig); plt.close(fig)

print(f"{args.salida}: {H} hilos, {args.mesas} mesas")
