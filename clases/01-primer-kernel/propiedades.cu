// propiedades.cu — ICNPG, encuentro 1: ¿qué GPU tengo y cuánto puede dar?
//
// Lista las GPUs visibles, sus propiedades y los dos números que vamos a usar todo el curso
// como techo: el ancho de banda pico de la memoria y el pico de operaciones de punto flotante.
//
// Compilar:  nvcc propiedades.cu -o propiedades
// Correr:    ./propiedades

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// Núcleos FP32 por SM según la capacidad de cómputo (de la CUDA C++ Programming Guide).
int nucleos_por_sm(int major, int minor) {
    if (major == 3) return 192;                       // Kepler (K20Xm)
    if (major == 5) return 128;                       // Maxwell (GTX TITAN X)
    if (major == 6) return (minor == 0) ? 64 : 128;   // Pascal: P100 64, GTX 10xx 128
    if (major == 7) return 64;                        // Volta, Turing
    if (major == 8) return (minor == 0) ? 64 : 128;   // Ampere: A100 64, RTX 30xx 128; Ada 8.9: 128
    if (major >= 9) return 128;                       // Hopper, Blackwell
    return 0;                                         // desconocida
}

int main() {
    int ngpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ngpus));
    printf("GPUs visibles: %d\n", ngpus);

    for (int d = 0; d < ngpus; d++) {
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, d));
        // Los relojes se piden aparte: en CUDA 13 ya no están en cudaDeviceProp.
        int reloj_khz = 0, reloj_mem_khz = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&reloj_khz, cudaDevAttrClockRate, d));
        CUDA_CHECK(cudaDeviceGetAttribute(&reloj_mem_khz, cudaDevAttrMemoryClockRate, d));

        // Memoria: 2 transferencias por ciclo (DDR) x ancho del bus en bytes.
        double gbs = 2.0 * reloj_mem_khz * 1e3 * (p.memoryBusWidth / 8) / 1e9;
        // Cómputo: cada núcleo hace una FMA (2 operaciones) por ciclo.
        int nucleos = nucleos_por_sm(p.major, p.minor) * p.multiProcessorCount;
        double gflops = 2.0 * nucleos * reloj_khz * 1e3 / 1e9;

        printf("\n[%d] %s   (capacidad de cómputo %d.%d, compilar con -arch=sm_%d%d)\n", d, p.name,
               p.major, p.minor, p.major, p.minor);
        printf("  multiprocesadores (SM)          %d  x %d núcleos = %d núcleos\n",
               p.multiProcessorCount, nucleos_por_sm(p.major, p.minor), nucleos);
        printf("  reloj de los SM                 %.0f MHz\n", reloj_khz / 1e3);
        printf("  hilos por warp                  %d\n", p.warpSize);
        printf("  máx. hilos por bloque           %d   (x,y,z <= %d, %d, %d)\n", p.maxThreadsPerBlock,
               p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]);
        printf("  máx. bloques en la grilla       %d, %d, %d\n", p.maxGridSize[0], p.maxGridSize[1],
               p.maxGridSize[2]);
        printf("  máx. hilos residentes por SM    %d   (en toda la GPU: %d)\n",
               p.maxThreadsPerMultiProcessor, p.maxThreadsPerMultiProcessor * p.multiProcessorCount);
        printf("  memoria global                  %.1f GiB\n", p.totalGlobalMem / 1073741824.0);
        printf("  caché L2                        %.1f MiB\n", p.l2CacheSize / 1048576.0);
        printf("  memoria compartida por bloque   %zu KiB\n", p.sharedMemPerBlock / 1024);
        printf("  bus de memoria                  %d bits a %.0f MHz\n", p.memoryBusWidth,
               reloj_mem_khz / 1e3);
        printf("  --> ancho de banda pico         %.0f GB/s\n", gbs);
        if (nucleos > 0)
            printf("  --> pico FP32                   %.0f GFLOP/s\n", gflops);
        else
            printf("  --> pico FP32                   (arquitectura desconocida para este programa)\n");
    }
    return 0;
}
