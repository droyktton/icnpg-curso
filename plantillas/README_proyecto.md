# TÍTULO DEL PROYECTO

**Autor:** …  **Fecha:** …

> Plantilla del `README.md` de la carpeta del proyecto. Pautas completas: <https://droyktton.github.io/icnpg-curso/proyecto.html>

## Qué calcula

Dos o tres líneas: el problema, la ecuación o el algoritmo, y qué cantidad física (o de ingeniería) se obtiene.

## Contenido de la carpeta

```
serial/        versión serial (fuente y Makefile)
gpu/           versión GPU (fuente y Makefile)
barrido.sh     barrido en N de ambas versiones
job_slurm.sh   job que compila y corre el barrido
graficar.py    gráficos a partir de resultados/
resultados/    CSV, entorno (.txt) y gráficos
charla/        slides
```

## Cómo compilar y correr

```bash
sbatch job_slurm.sh
```

Para correr a mano: comandos de compilación (con flags) y de ejecución, con los parámetros que aceptan y un ejemplo.

## Cómo se verifica

Contra qué se compara la versión GPU (la serial), con qué tolerancia o con qué estadística, y cómo correr esa comparación.

## Resultados

- GPU(s), CPU y núcleos usados: ver `resultados/*.txt`.
- Para el N más grande: tiempo serial (1 núcleo y todos), tiempo GPU, aceleración y % del pico de la GPU.
- Gráficos: `resultados/tiempo_vs_N.png`, `resultados/roofline.png`.

## Uso de IA

Para qué se usó (por ejemplo: primera versión del kernel, script de SLURM, gráficos), qué se aceptó, qué se descartó o corrigió y cómo se detectó (verificación contra la serial, medición, documentación). Si no se usó, decirlo.
