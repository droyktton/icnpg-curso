// portable.cu — ICNPG, encuentro 6: el mismo código Thrust en GPU, CPU multinúcleo y CPU serial
//
// Calcula la norma de un vector de N floats y mide cuánto tarda. No usa nada de CUDA:
// solo Thrust. Por eso se puede compilar para tres "backends" sin cambiar una línea.
//
//   GPU:          nvcc -O3 -arch=native portable.cu -o portable_gpu
//   CPU OpenMP:   g++ -O3 -fopenmp -x c++ -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_OMP \
//                     -I$INC portable.cu -o portable_omp
//   CPU serial:   g++ -O3 -x c++ -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CPP \
//                     -I$INC portable.cu -o portable_cpp
//
// $INC es la carpeta donde están los headers de Thrust. Depende de la versión de CUDA
// (desde CUDA 13 están en include/cccl) y de cómo se instaló (/usr/local/cuda, un módulo,
// el HPC SDK...). Lo más seguro es preguntarle a nvcc:
//   INC=$(dirname $(dirname $(echo '#include <thrust/version.h>' | nvcc -x cu -M -E - \
//         | grep -o '[^ ]*thrust/version.h' | head -1)))
//
// Correr:   ./portable_gpu [log2N]      (por defecto N = 2^26)
//
// Ojo con la CPU serial: suma los N cuadrados en float, de a uno. Cuando la suma pasa de
// 2^24, cada término (< 1) es menor que medio ulp y se pierde (como en el encuentro 3).

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#ifndef __host__            // g++ sin los headers de CUDA: las marcas no significan nada
#define __host__
#endif
#ifndef __device__
#define __device__
#endif

struct seno {
    __host__ __device__ float operator()(float i) const { return sinf(i); }
};

struct cuadrado {
    __host__ __device__ float operator()(float x) const { return x * x; }
};

int main(int argc, char** argv) {
    int log2n = (argc > 1) ? atoi(argv[1]) : 26;
    long long n = 1LL << log2n;

    // "device" es la GPU con nvcc, o la CPU si se eligió otro backend.
    thrust::device_vector<float> x(n);
    thrust::sequence(x.begin(), x.end());                         // 0, 1, 2, ...
    thrust::transform(x.begin(), x.end(), x.begin(), seno());     // sin(0), sin(1), ...

    const int reps = 10;
    float norma = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++)
        norma = std::sqrt(thrust::transform_reduce(x.begin(), x.end(), cuadrado(), 0.0f,
                                                   thrust::plus<float>()));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;

    // Para sin(i) con i entero, <sin^2> = 1/2: la norma es ~sqrt(N/2).
    printf("N = 2^%d   norma = %.2f (esperado ~%.2f)   %.3f ms   %.1f GB/s\n", log2n, norma,
           std::sqrt(n / 2.0), ms, n * sizeof(float) / (ms * 1e6));
    return 0;
}
