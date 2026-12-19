# Informe de performance · Clase N: TEMA

**Autor/a:** …  **Fecha:** …

> Entrega para la clase siguiente. Extensión: 1 página más el gráfico.
> Se mide con el `barrido.sh` de la carpeta `cluster/` de la clase, en Colab (T4) y en
> al menos una GPU del cluster.
> El cluster solo se accede desde el CAB: el barrido se corre en clase (o en el instituto) y,
> antes de irse, se copian a la propia máquina los `.csv` y `.txt` de `resultados/`.

## 1. Qué se midió

- Código: `clases/NN-tema/…` (commit: `git rev-parse --short HEAD`).
- Versiones comparadas: …
- Rango de tamaños: …  Repeticiones: …

## 2. Entorno

Pegar el `.txt` que deja `barrido.sh` para cada GPU (GPU, driver, CUDA, nodo, arquitectura).

## 3. Resultados

- Gráfico de `graficar.py` con todas las GPUs.
- Tabla con la métrica de la clase (GB/s, GFLOP/s, pasos/s…) y el **% del pico teórico** para el N más grande.

## 4. Análisis

Responder con los datos, no de memoria:

1. ¿Dónde está el régimen dominado por la latencia y dónde el dominado por ancho de banda o cómputo? ¿A partir de qué N?
2. ¿Qué limita a cada versión? ¿Cuál es la primera que llega cerca del techo y por qué las siguientes ya no mejoran?
3. ¿La diferencia entre GPUs es la que predicen sus hojas de datos (ancho de banda, núcleos, frecuencia)? Si no, ¿qué la explica?
4. ¿Algo inesperado? (por ejemplo, superar el pico por efecto de la caché, mucha dispersión o una versión más lenta en la GPU más nueva).

## 5. Conclusión

Tres líneas: qué versión usarían en un código real y por qué.
