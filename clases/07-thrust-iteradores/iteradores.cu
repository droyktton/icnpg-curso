// iteradores.cu — ICNPG, encuentro 7: ejemplos cortos de fancy iterators y algoritmos por clave
//
// Compilar:  nvcc -O3 -arch=native iteradores.cu -o iteradores
// Correr:    ./iteradores
//
// Usa solo Thrust: también compila para la CPU (ver portable.cu del encuentro 6).

#include <cmath>
#include <cstdio>

#include <thrust/adjacent_difference.h>
#include <thrust/binary_search.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif

// 1. counting_iterator: integral por punto medio, sin un solo arreglo en memoria.
//    pi = int_0^1 4 / (1 + x^2) dx  ~  h * sum_i f((i + 1/2) h)
struct integrando {
    double h;
    __host__ __device__ double operator()(long long i) const {
        double x = (i + 0.5) * h;
        return 4.0 / (1.0 + x * x);
    }
};

// 2. transform_iterator: aplica f al leer. Sirve para alimentar cualquier algoritmo.
struct cuadrado {
    __host__ __device__ float operator()(float x) const { return x * x; }
};

// 3. Histograma: a cada valor le corresponde un "bin" (la clave).
struct bin_de {
    float ancho;
    __host__ __device__ int operator()(float x) const { return int(x / ancho); }
};

int main() {
    // --- 1. counting_iterator -----------------------------------------------------
    long long n = 1LL << 24;
    integrando f{1.0 / n};
    double pi = f.h * thrust::transform_reduce(thrust::device, thrust::make_counting_iterator(0LL),
                                               thrust::make_counting_iterator(n), f, 0.0,
                                               thrust::plus<double>());
    // El error del punto medio es ~h^2/12 ~ 3e-16: con N = 2^24 ya está por debajo de la
    // precisión de double y el error puede dar 0. Para verlo caer, probar con N chico.
    printf("1. counting_iterator:   pi ~ %.12f  (error %.1e, con N = 2^24 y sin memoria)\n", pi,
           std::fabs(pi - M_PI));

    // --- 2. transform_iterator ----------------------------------------------------
    thrust::device_vector<float> v(4);
    v[0] = 1; v[1] = 2; v[2] = 3; v[3] = 4;
    float s2 = thrust::reduce(thrust::make_transform_iterator(v.begin(), cuadrado()),
                              thrust::make_transform_iterator(v.end(), cuadrado()));
    printf("2. transform_iterator:  1 + 4 + 9 + 16 = %g\n", s2);

    // --- 3. permutation_iterator: sumar solo algunos elementos, en el orden de un mapa --
    thrust::device_vector<float> fuente(6);
    thrust::sequence(fuente.begin(), fuente.end(), 10.0f, 10.0f);   // 10 20 30 40 50 60
    thrust::device_vector<int> mapa(3);
    mapa[0] = 5; mapa[1] = 0; mapa[2] = 2;                          // fuente[5], fuente[0], fuente[2]
    float sp = thrust::reduce(thrust::make_permutation_iterator(fuente.begin(), mapa.begin()),
                              thrust::make_permutation_iterator(fuente.begin(), mapa.end()));
    printf("3. permutation_iterator: 60 + 10 + 30 = %g\n", sp);

    // --- 4. zip_iterator: ordenar dos arreglos a la vez por el primero ----------------
    thrust::device_vector<int> clave(4);
    thrust::device_vector<float> valor(4);
    clave[0] = 3; clave[1] = 1; clave[2] = 2; clave[3] = 0;
    valor[0] = 0.3f; valor[1] = 0.1f; valor[2] = 0.2f; valor[3] = 0.0f;
    thrust::sort_by_key(clave.begin(), clave.end(), valor.begin());
    printf("4. sort_by_key:         claves 0 1 2 3 -> valores %g %g %g %g\n", float(valor[0]),
           float(valor[1]), float(valor[2]), float(valor[3]));

    // --- 5. Histograma: ordenar los bins y buscar dónde termina cada uno ---------------
    float datos_h[10] = {0.05f, 0.92f, 0.33f, 0.31f, 0.58f, 0.37f, 0.12f, 0.95f, 0.36f, 0.61f};
    thrust::device_vector<float> datos(datos_h, datos_h + 10);
    thrust::device_vector<int> bins(10);
    thrust::transform(datos.begin(), datos.end(), bins.begin(), bin_de{0.25f});  // 4 bins
    thrust::sort(bins.begin(), bins.end());                    // 0 0 1 1 1 1 2 2 3 3
    const int nbins = 4;
    thrust::device_vector<int> hist(nbins);
    // hist[b] = cuántos elementos son <= b (búsqueda binaria de los nbins valores a la vez) ...
    thrust::upper_bound(bins.begin(), bins.end(), thrust::make_counting_iterator(0),
                        thrust::make_counting_iterator(nbins), hist.begin());
    // ... y la diferencia entre vecinos es la cuenta de cada bin (incluye los bins vacíos).
    thrust::adjacent_difference(hist.begin(), hist.end(), hist.begin());
    printf("5. histograma:          ");
    for (int b = 0; b < nbins; b++) printf("bin %d: %d   ", b, int(hist[b]));
    printf("\n");

    // --- 6. reduce_by_key: sumar valores con la misma clave (p. ej. energía por celda) ---
    int celda_h[6] = {2, 0, 2, 1, 0, 2};
    float energia_h[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    thrust::device_vector<int> celda(celda_h, celda_h + 6);
    thrust::device_vector<float> energia(energia_h, energia_h + 6);
    thrust::sort_by_key(celda.begin(), celda.end(), energia.begin());   // claves contiguas
    thrust::device_vector<int> celda_out(3);
    thrust::device_vector<float> energia_out(3);
    thrust::reduce_by_key(celda.begin(), celda.end(), energia.begin(), celda_out.begin(),
                          energia_out.begin());
    printf("6. reduce_by_key:       celda 0: %g   celda 1: %g   celda 2: %g\n",
           float(energia_out[0]), float(energia_out[1]), float(energia_out[2]));
    return 0;
}
