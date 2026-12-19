// ocupacion.cu — ICNPG, encuentro 4: ¿cuántos hilos hacen falta para esconder la latencia?
//
// Un kernel que solo copia (limitado por la memoria) lanzado de dos maneras:
//   1. variando el tamaño de bloque, sin memoria compartida;
//   2. con bloques de 256 hilos, pidiendo cada vez más memoria compartida por bloque
//      (que el kernel no usa): entran menos bloques por SM y baja la ocupación.
// Para cada caso informa la ocupación teórica que calcula CUDA y el ancho de banda medido.
//
// Compilar:  nvcc -O3 -arch=native ocupacion.cu -o ocupacion
// Correr:    ./ocupacion [log2N]             (por defecto N = 2^26 floats)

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

__global__ void copiar(const float* a, float* b, int n) {
    extern __shared__ float reserva[];   // pedida al lanzar, no se usa: solo ocupa lugar
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}

int main(int argc, char** argv) {
    int log2n = (argc > 1) ? atoi(argv[1]) : 26;
    int n = 1 << log2n;
    size_t bytes = size_t(n) * sizeof(float);
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s   %d SMs, hasta %d hilos y %d bloques por SM, %zu KiB de compartida por SM\n",
           p.name, p.multiProcessorCount, p.maxThreadsPerMultiProcessor,
           p.maxBlocksPerMultiProcessor, p.sharedMemPerMultiprocessor / 1024);
    printf("Copia de N = 2^%d floats (GB/s = 2 x 4N bytes / tiempo)\n\n", log2n);

    float *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMemset(d_a, 0, bytes));

    auto medir = [&](int hilos, size_t shm) {
        int bloques_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bloques_sm, copiar, hilos, shm));
        double ocup = double(bloques_sm * hilos) / p.maxThreadsPerMultiProcessor;
        int bloques = (n + hilos - 1) / hilos;
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        copiar<<<bloques, hilos, shm>>>(d_a, d_b, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        const int reps = 20;
        CUDA_CHECK(cudaEventRecord(t0));
        for (int r = 0; r < reps; r++) copiar<<<bloques, hilos, shm>>>(d_a, d_b, n);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        ms /= reps;
        printf("%6d hilos  %5zu KiB   %3d bloques/SM   ocupación %4.0f%%   %8.1f GB/s\n", hilos,
               shm / 1024, bloques_sm, 100 * ocup, 2.0 * bytes / ms / 1e6);
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
    };

    printf("1. Tamaño de bloque, sin memoria compartida\n");
    for (int h = 32; h <= 1024; h *= 2) medir(h, 0);

    printf("\n2. Bloques de 256 hilos, con memoria compartida reservada\n");
    for (size_t kb : {0, 4, 8, 16, 24, 32, 48}) medir(256, kb * 1024);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    return 0;
}
