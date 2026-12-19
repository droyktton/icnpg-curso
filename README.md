# ICNPG — Introducción al Cálculo Numérico en Procesadores Gráficos

Slides y códigos del curso. Las slides se escriben en [Quarto](https://quarto.org)
(Markdown con código y LaTeX) y se publican en GitHub Pages:
<https://droyktton.github.io/icnpg-curso/>

## Estructura

```
clases/NN-tema/index.qmd   slides de la clase (reveal.js)
clases/NN-tema/*.cu, *.py  códigos de la clase
clases/NN-tema/*.ipynb     notebook para Google Colab (explorar)
clases/NN-tema/cluster/    barrido.sh, jobs SLURM (y SGE, mientras dure) y graficar.py (medir en serio)
cluster.qmd                guía de uso del cluster
plantillas/                plantilla del informe de performance (entrega de cada clase)
estilo/icnpg.scss          estilo común de las slides
index.qmd                  página principal con el temario
```

## Trabajar localmente

Instalar Quarto (https://quarto.org/docs/get-started/) y, desde la raíz del repo:

```bash
quarto preview clases/03-reduccion/index.qmd   # una clase, se recarga al editar
quarto render                                  # todo el sitio, en _site/
```

Para exportar una clase a PDF: abrir las slides en el navegador, apretar `E` y
luego imprimir a PDF.

## Publicación

Cada push a `main` renderiza el sitio y lo publica en GitHub Pages
(ver `.github/workflows/publish.yml`).
