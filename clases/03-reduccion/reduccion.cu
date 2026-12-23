// reduccion.cu — ICNPG, encuentro 3: reducción en paralelo
//
// Suma N floats en la GPU con siete versiones, de la más ingenua a la de biblioteca,
// y mide tiempo y ancho de banda efectivo de cada una.
//
// Compilar:  nvcc -O3 -arch=native reduccion.cu -o reduccion
//            (en Colab con T4: -arch=sm_75; en las RTX 30xx del cluster: -arch=sm_86)
// Correr:    ./reduccion [log2N] [--csv]   (por defecto N = 2^26; --csv para barrido.sh)
// Perfilar:  nsys profile --stats=true ./reduccion
//            ncu --section SpeedOfLight -k reduce4_shuffle -c 1 ./reduccion 24
//            compute-sanitizer --tool racecheck ./reduccion 20

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <algorithm>
#include <vector>

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>

namespace cg = cooperative_groups;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

constexpr int BLOCK = 256;  // potencia de 2 y múltiplo de 32

// v0: un atomicAdd por elemento, todos sobre la misma dirección.
__global__ void reduce0_atomic(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

// v1: árbol en shared memory, direccionamiento intercalado (Harris #1).
//     El if (tid % (2*stride) == 0) deja hilos ociosos dentro de cada warp.
__global__ void reduce1_interleaved(const float* x, float* out, int n) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, s[0]);
}

// v2: direccionamiento secuencial: los hilos activos son contiguos.
__global__ void reduce2_sequential(const float* x, float* out, int n) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, s[0]);
}

// v3: cada hilo acumula muchos elementos (grid-stride loop) antes del árbol.
__global__ void reduce3_gridstride(const float* x, float* out, int n) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x)
        acc += x[i];
    s[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, s[0]);
}

// v4: dentro del warp, los hilos se pasan valores por registros (warp shuffle).
__device__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    return v;  // el lane 0 tiene la suma del warp
}

__global__ void reduce4_shuffle(const float* x, float* out, int n) {
    __shared__ float s[32];  // una entrada por warp (máximo 1024/32 warps)
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        acc += x[i];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    acc = warp_sum(acc);
    if (lane == 0) s[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        acc = (lane < blockDim.x / 32) ? s[lane] : 0.0f;
        acc = warp_sum(acc);
        if (lane == 0) atomicAdd(out, acc);
    }
}

// v5: lo mismo, expresado con cooperative groups.
__global__ void reduce5_cg(const float* x, float* out, int n) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        acc += x[i];
    acc = cg::reduce(warp, acc, cg::plus<float>());
    if (warp.thread_rank() == 0) atomicAdd(out, acc);
}

// Modo de salida: texto para leer (por defecto) o CSV para el barrido en el cluster.
static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

// Mide una versión: un lanzamiento de calentamiento y luego `lotes` lotes de `reps`
// lanzamientos. Reporta el tiempo medio por lanzamiento, su desviación entre lotes y el
// mejor lote. `bytes` es lo que hay que mover de/hacia memoria global.
template <typename F>
void medir(const char* nombre, F lanzar, const float* d_out, double exacto, double bytes,
           int reps = 20, int lotes = 5) {
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    lanzar();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double suma = 0.0, suma2 = 0.0, mejor = 1e30;
    for (int l = 0; l < lotes; l++) {
        CUDA_CHECK(cudaEventRecord(t0));
        for (int r = 0; r < reps; r++) lanzar();
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        double t = double(ms) / reps;
        suma += t;
        suma2 += t * t;
        mejor = std::min(mejor, t);
    }
    double ms = suma / lotes;
    double sd = std::sqrt(std::max(0.0, suma2 / lotes - ms * ms));
    double err = 0.0;
    if (d_out) {
        float res = 0.0f;
        CUDA_CHECK(cudaMemcpy(&res, d_out, sizeof(float), cudaMemcpyDeviceToHost));
        err = std::fabs(res - exacto) / exacto;
    }
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.2f,%.3e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre, ms, sd, mejor, bytes / ms / 1e6, err);
    else if (d_out)
        printf("%-22s %9.3f ms %9.1f GB/s   error rel. %.1e\n", nombre, ms, bytes / ms / 1e6,
               err);
    else
        printf("%-22s %9.3f ms %9.1f GB/s\n", nombre, ms, bytes / ms / 1e6);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

int main(int argc, char** argv) {
    // Uso: ./reduccion [log2N] [--csv]
    int log2n = (argc > 1) ? atoi(argv[1]) : 26;
    g_csv = (argc > 2) && std::string(argv[2]) == "--csv";
    g_log2n = log2n;
    int n = 1 << log2n;
    double bytes = double(n) * sizeof(float);

    // Dispositivo 0 de los visibles: el sistema de colas elige cuál con CUDA_VISIBLE_DEVICES.
    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    const cudaDeviceProp& prop = g_prop;
    if (!g_csv) printf("GPU: %s  (%d SMs)   N = 2^%d = %d floats (%.0f MB)\n\n", prop.name,
           prop.multiProcessorCount, log2n, n, bytes / 1e6);

    // Datos en [0,1) con semilla fija. Suma de referencia en double.
    std::vector<float> h_x(n);
    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    for (auto& v : h_x) v = U(gen);
    double exacto = 0.0;
    for (float v : h_x) exacto += v;

    // Suma secuencial en float, para comparar la precisión.
    float cpu = 0.0f;
    for (float v : h_x) cpu += v;
    if (!g_csv) printf("%-22s %24s   error rel. %.1e\n\n", "CPU secuencial (float)", "",
           std::fabs(cpu - exacto) / exacto);

    float *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));

    int bloques = (n + BLOCK - 1) / BLOCK;           // un hilo por elemento
    int bloques_gs = prop.multiProcessorCount * 8;   // grid-stride: pocos bloques
    size_t shm = BLOCK * sizeof(float);

    medir("v0 atomicAdd", [&] {
        cudaMemsetAsync(d_out, 0, sizeof(float));
        reduce0_atomic<<<bloques, BLOCK>>>(d_x, d_out, n);
    }, d_out, exacto, bytes);

    medir("v1 shared intercalada", [&] {
        cudaMemsetAsync(d_out, 0, sizeof(float));
        reduce1_interleaved<<<bloques, BLOCK, shm>>>(d_x, d_out, n);
    }, d_out, exacto, bytes);

    medir("v2 shared secuencial", [&] {
        cudaMemsetAsync(d_out, 0, sizeof(float));
        reduce2_sequential<<<bloques, BLOCK, shm>>>(d_x, d_out, n);
    }, d_out, exacto, bytes);

    medir("v3 grid-stride", [&] {
        cudaMemsetAsync(d_out, 0, sizeof(float));
        reduce3_gridstride<<<bloques_gs, BLOCK, shm>>>(d_x, d_out, n);
    }, d_out, exacto, bytes);

    medir("v4 warp shuffle", [&] {
        cudaMemsetAsync(d_out, 0, sizeof(float));
        reduce4_shuffle<<<bloques_gs, BLOCK>>>(d_x, d_out, n);
    }, d_out, exacto, bytes);

    medir("v5 cooperative groups", [&] {
        cudaMemsetAsync(d_out, 0, sizeof(float));
        reduce5_cg<<<bloques_gs, BLOCK>>>(d_x, d_out, n);
    }, d_out, exacto, bytes);

    // CUB: primera llamada pide memoria temporal, segunda reduce.
    void* d_tmp = nullptr;
    size_t tmp_bytes = 0;
    CUDA_CHECK(cub::DeviceReduce::Sum(d_tmp, tmp_bytes, d_x, d_out, n));
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    medir("v6 CUB DeviceReduce", [&] {
        cub::DeviceReduce::Sum(d_tmp, tmp_bytes, d_x, d_out, n);
    }, d_out, exacto, bytes);

    // Thrust devuelve el resultado al host (sincroniza).
    medir("v6 Thrust reduce", [&] {
        float s = thrust::reduce(thrust::device, d_x, d_x + n, 0.0f);
        cudaMemcpy(d_out, &s, sizeof(float), cudaMemcpyHostToDevice);
    }, d_out, exacto, bytes);

    // Referencia práctica: una copia device->device lee N y escribe N floats (2x bytes).
    float* d_y;
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    medir("ref memcpy D2D", [&] {
        cudaMemcpyAsync(d_y, d_x, bytes, cudaMemcpyDeviceToDevice);
    }, nullptr, 0.0, 2 * bytes);
    CUDA_CHECK(cudaFree(d_y));

    if (!g_csv)
        printf("\nAncho de banda pico teórico de la memoria: consultar la hoja de datos de la GPU.\n");

    CUDA_CHECK(cudaFree(d_tmp));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
