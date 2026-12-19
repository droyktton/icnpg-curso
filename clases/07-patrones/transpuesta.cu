// transpuesta.cu — ICNPG, encuentro 4: coalescencia y conflictos de bancos
//
// Transponer una matriz no hace cuentas: solo mueve datos. El techo es una copia.
// Cuatro versiones, todas con tiles de 32 x 32 y bloques de 32 x 8 hilos (cada hilo
// mueve 4 elementos):
//   copia               lee y escribe por filas: la referencia
//   ingenua             lee por filas y escribe por columnas (escritura no coalescente)
//   shared              pasa por un tile en compartida: lee y escribe por filas, pero al
//                       leer el tile por columnas los 32 hilos caen en el mismo banco
//   shared sin conflictos  el mismo tile con una columna de relleno (32 x 33)
//
// Compilar:  nvcc -O3 -arch=native transpuesta.cu -o transpuesta
// Correr:    ./transpuesta [log2N]          (matriz de N x N floats; por defecto N = 2^13)
// Ver los conflictos:
//   ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum -k regex:tr_ ./transpuesta 12

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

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

constexpr int T = 32;      // lado del tile
constexpr int FILAS = 8;   // filas de hilos por bloque: cada hilo hace T / FILAS = 4 elementos

__global__ void tr_copia(const float* a, float* b, int n) {
    int j = blockIdx.x * T + threadIdx.x;
    int i0 = blockIdx.y * T + threadIdx.y;
    for (int k = 0; k < T; k += FILAS) b[(i0 + k) * n + j] = a[(i0 + k) * n + j];
}

__global__ void tr_ingenua(const float* a, float* b, int n) {
    int j = blockIdx.x * T + threadIdx.x;
    int i0 = blockIdx.y * T + threadIdx.y;
    for (int k = 0; k < T; k += FILAS) b[j * n + i0 + k] = a[(i0 + k) * n + j];
}

template <int ANCHO>   // ANCHO = 32: con conflictos; 33: sin conflictos
__global__ void tr_shared(const float* a, float* b, int n) {
    __shared__ float tile[T][ANCHO];
    int j = blockIdx.x * T + threadIdx.x;
    int i0 = blockIdx.y * T + threadIdx.y;
    for (int k = 0; k < T; k += FILAS) tile[threadIdx.y + k][threadIdx.x] = a[(i0 + k) * n + j];
    __syncthreads();
    // El bloque (bx, by) de A va al bloque (by, bx) de B. Se lee el tile por columnas.
    j = blockIdx.y * T + threadIdx.x;
    i0 = blockIdx.x * T + threadIdx.y;
    for (int k = 0; k < T; k += FILAS) b[(i0 + k) * n + j] = tile[threadIdx.x][threadIdx.y + k];
}

int main(int argc, char** argv) {
    int log2n = (argc > 1) ? atoi(argv[1]) : 13;
    int n = 1 << log2n;   // múltiplo de 32: los kernels no chequean bordes
    if (n < T) { fprintf(stderr, "N tiene que ser al menos %d\n", T); return 1; }
    size_t bytes = size_t(n) * n * sizeof(float);
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s   matriz de %d x %d floats (%.0f MB)\n\n", p.name, n, n, bytes / 1e6);

    std::vector<float> a(size_t(n) * n), b(size_t(n) * n);
    for (size_t k = 0; k < a.size(); k++) a[k] = float(k % 1000003);
    float *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));

    dim3 bloque(T, FILAS), grilla(n / T, n / T);
    auto medir = [&](const char* nombre, auto lanzar, bool transpone) {
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaMemset(d_b, 0, bytes));
        lanzar();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        const int reps = 20;
        CUDA_CHECK(cudaEventRecord(t0));
        for (int r = 0; r < reps; r++) lanzar();
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        ms /= reps;
        CUDA_CHECK(cudaMemcpy(b.data(), d_b, bytes, cudaMemcpyDeviceToHost));
        long long malos = 0;
        for (int i = 0; i < n; i += 7)
            for (int j = 0; j < n; j += 5)
                malos += b[size_t(i) * n + j] != (transpone ? a[size_t(j) * n + i] : a[size_t(i) * n + j]);
        printf("%-24s %8.3f ms %8.1f GB/s   %s\n", nombre, ms, 2.0 * bytes / ms / 1e6,
               malos ? "¡MAL!" : "ok");
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
    };
    medir("copia (techo)", [&] { tr_copia<<<grilla, bloque>>>(d_a, d_b, n); }, false);
    medir("ingenua", [&] { tr_ingenua<<<grilla, bloque>>>(d_a, d_b, n); }, true);
    medir("shared (32 x 32)", [&] { tr_shared<32><<<grilla, bloque>>>(d_a, d_b, n); }, true);
    medir("shared sin conflictos", [&] { tr_shared<33><<<grilla, bloque>>>(d_a, d_b, n); }, true);
    printf("\nGB/s = 2 x 4N^2 bytes (leer A y escribir B) / tiempo.\n");

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    return 0;
}
