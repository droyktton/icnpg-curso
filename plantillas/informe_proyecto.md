# Proyecto final · TÍTULO

**Autor/es:** …  **Fecha:** …  **Repositorio:** …

> Extensión: 3 a 5 páginas más los gráficos. Guía completa: <https://droyktton.github.io/icnpg-curso/proyecto.html>

## 1. El problema

Qué se calcula y por qué interesa, en un par de párrafos. Ecuaciones principales y el algoritmo serial.

## 2. La versión serial

- Lenguaje, compilador y flags (`-O3`, …). Estructura de datos.
- **Perfil**: dónde se va el tiempo (tabla o gráfico). Qué fracción $p$ es paralelizable.
- **Amdahl**: aceleración máxima esperable, $1 / ((1-p) + p/S)$.
- Si hay versión multihilo (OpenMP, NumPy/BLAS): cuántos hilos y cuánto gana.

## 3. La versión GPU

- Qué se paralelizó y cómo: qué hace cada hilo, tamaño de bloque y de grilla, uso de memoria compartida, atómicos, bibliotecas.
- El kernel propio, con la justificación de las decisiones.
- Copias CPU ↔ GPU: cuántas, de qué tamaño, cuándo.

## 4. Verificación

- Cómo se comparó con la versión serial y con qué tolerancia (o, si es estocástico, con qué estadística).
- Resultado de la comparación.

## 5. Mediciones

- Entorno: GPUs, nodo, driver, versión de CUDA, CPU y núcleos (pegar el `.txt` del barrido).
- **Gráfico 1**: tiempo (o aceleración) contra $N$, serial 1 núcleo, serial multihilo y GPU.
- **Gráfico 2**: el kernel principal en el roofline de la GPU (intensidad aritmética contra GB/s o GFLOP/s).
- **Tabla**: para el $N$ más grande, tiempos, aceleración contra 1 núcleo y contra todos, y % del pico de la GPU.

## 6. Análisis

1. ¿Qué limita a la versión GPU: memoria, cómputo, lanzamientos, copias?
2. ¿Se acercó a lo que predecía Amdahl? Si no, ¿por qué?
3. ¿Desde qué $N$ conviene la GPU? ¿Y en las distintas GPUs?
4. ¿Qué harían con más tiempo?

## 7. Conclusión

Tres líneas: ¿vale la pena usar una GPU para este problema, y para qué tamaños?
