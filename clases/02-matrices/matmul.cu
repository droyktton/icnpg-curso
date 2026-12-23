// matmul.cu — ICNPG, encuentro 2: multiplicación de matrices, C = A B
//
// Matrices cuadradas de N x N floats guardadas por filas (row-major). Cinco versiones:
//   1. CPU, un núcleo, con el orden de lazos i-k-j            (solo hasta N = 1024)
//   2. GPU ingenua, un hilo por C[i][j], con los hilos de un warp a lo largo de i
//   3. GPU ingenua, con los hilos de un warp a lo largo de j  (accesos coalescentes)
//   4. GPU con tiles en memoria compartida
//   5. cuBLAS (sgemm), en FP32 y, en GPUs Ampere o más nuevas, con Tensor Cores en TF32
//
// Compilar:  nvcc -O3 -arch=native matmul.cu -o matmul -lcublas
//            (en Colab con T4: -arch=sm_75; en las RTX 30xx del cluster: -arch=sm_86)
// Correr:    ./matmul [log2N] [--csv]   (por defecto N = 2^11 = 2048; --csv para barrido.sh)
// Perfilar:  nsys profile --stats=true ./matmul 11
//            ncu --section SpeedOfLight --section MemoryWorkloadAnalysis -k regex:mm_ ./matmul 10

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <cublas_v2.h>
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

#define CUBLAS_CHECK(call)                                                          \
    do {                                                                            \
        cublasStatus_t s_ = (call);                                                 \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                          \
            fprintf(stderr, "cuBLAS error %d (%s:%d)\n", int(s_), __FILE__, __LINE__); \
            exit(1);                                                                \
        }                                                                           \
    } while (0)

constexpr int TILE = 16;   // bloques de 16 x 16 = 256 hilos

// --- Los kernels ----------------------------------------------------------------------
// El elemento (i, j) de una matriz N x N guardada por filas está en M[i * n + j].

// 2. Un hilo por elemento de C. threadIdx.x recorre las FILAS: los 32 hilos de un warp
//    leen A[i][k] en 32 filas distintas (direcciones separadas por N floats).
__global__ void mm_ingenua_filas(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n) {
        float s = 0.0f;
        for (int k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j];
        C[i * n + j] = s;
    }
}

// 3. El mismo cálculo, pero threadIdx.x recorre las COLUMNAS: un warp lee 32 floats
//    contiguos de B[k][...] (una sola transacción) y un mismo A[i][k] para todos.
__global__ void mm_ingenua(const float* A, const float* B, float* C, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n) {
        float s = 0.0f;
        for (int k = 0; k < n; k++) s += A[i * n + k] * B[k * n + j];
        C[i * n + j] = s;
    }
}

// 4. Cada bloque calcula un tile de TILE x TILE de C. Recorre la franja de A y la de B
//    de a un tile: lo copia a memoria compartida entre todos los hilos del bloque y cada
//    hilo lo usa TILE veces. Las lecturas de memoria global bajan un factor TILE.
__global__ void mm_shared(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int j = blockIdx.x * TILE + tx;
    int i = blockIdx.y * TILE + ty;
    float s = 0.0f;
    for (int t = 0; t < n; t += TILE) {
        // cada hilo trae un elemento de A y uno de B (0 si cae fuera de la matriz)
        As[ty][tx] = (i < n && t + tx < n) ? A[i * n + t + tx] : 0.0f;
        Bs[ty][tx] = (t + ty < n && j < n) ? B[(t + ty) * n + j] : 0.0f;
        __syncthreads();                      // el tile está completo
        for (int k = 0; k < TILE; k++) s += As[ty][k] * Bs[k][tx];
        __syncthreads();                      // todos terminaron de usarlo
    }
    if (i < n && j < n) C[i * n + j] = s;
}

// --- Medición -------------------------------------------------------------------------

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

void reportar(const char* nombre, const std::vector<double>& t, double flops, double err) {
    double m = 0, s = 0;
    for (double x : t) m += x;
    m /= t.size();
    for (double x : t) s += (x - m) * (x - m);
    s = std::sqrt(s / (t.size() - 1));
    double tmin = *std::min_element(t.begin(), t.end());
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.2f,%.1e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre, m, s, tmin, flops / m / 1e6, err);
    else
        printf("%-30s %10.3f ms %10.1f GFLOP/s   error rel. %.1e\n", nombre, m, flops / m / 1e6,
               err);
}

// Calienta con una llamada y mide lotes de reps llamadas con eventos de CUDA.
template <typename F, typename V>
void medir(const char* nombre, F lanzar, V verificar, double flops, int reps, int lotes = 5) {
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    lanzar();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> t;
    for (int l = 0; l < lotes; l++) {
        CUDA_CHECK(cudaEventRecord(t0));
        for (int r = 0; r < reps; r++) lanzar();
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        t.push_back(ms / reps);
    }
    CUDA_CHECK(cudaGetLastError());
    reportar(nombre, t, flops, verificar());
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

int main(int argc, char** argv) {
    g_log2n = (argc > 1) ? atoi(argv[1]) : 11;
    g_csv = (argc > 2) && std::string(argv[2]) == "--csv";
    int n = 1 << g_log2n;
    size_t bytes = size_t(n) * n * sizeof(float);
    double flops = 2.0 * double(n) * n * n;      // N^3 multiplicaciones y N^3 sumas

    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (!g_csv)
        printf("GPU: %s (%d SMs)   N = 2^%d = %d   (%.0f MB por matriz, %.2g GFLOP)\n\n",
               g_prop.name, g_prop.multiProcessorCount, g_log2n, n, bytes / 1e6, flops / 1e9);

    std::vector<float> A(size_t(n) * n), B(size_t(n) * n), C(size_t(n) * n);
    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (auto& x : A) x = u(gen);
    for (auto& x : B) x = u(gen);

    // Para verificar alcanza con unos cientos de elementos de C, calculados en double.
    std::vector<int> fi(256), fj(256);
    std::vector<double> ref(256);
    for (int m = 0; m < 256; m++) {
        fi[m] = gen() % n;
        fj[m] = gen() % n;
        double s = 0;
        for (int k = 0; k < n; k++) s += double(A[size_t(fi[m]) * n + k]) * B[size_t(k) * n + fj[m]];
        ref[m] = s;
    }
    auto error_de = [&](const std::vector<float>& M) {
        double e = 0;
        for (int m = 0; m < 256; m++)
            e = std::max(e, std::fabs(M[size_t(fi[m]) * n + fj[m]] - ref[m]) / std::fabs(ref[m]));
        return e;
    };

    // 1. CPU, un núcleo. El orden i-k-j recorre B y C por filas: accesos contiguos.
    if (g_log2n <= 10) {
        std::vector<double> t;
        for (int l = 0; l < 4; l++) {             // el primer lote es de calentamiento
            auto t0 = std::chrono::steady_clock::now();
            std::fill(C.begin(), C.end(), 0.0f);
            for (int i = 0; i < n; i++)
                for (int k = 0; k < n; k++) {
                    float a = A[size_t(i) * n + k];
                    for (int j = 0; j < n; j++) C[size_t(i) * n + j] += a * B[size_t(k) * n + j];
                }
            t.push_back(std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count());
        }
        t.erase(t.begin());
        reportar("CPU i-k-j (1 núcleo)", t, flops, error_de(C));
    } else if (!g_csv) {
        printf("%-30s %10s    (solo con N <= 2^10)\n", "CPU i-k-j (1 núcleo)", "-");
    }

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, bytes));

    auto verificar = [&]() {
        CUDA_CHECK(cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemset(d_C, 0, bytes));   // que la versión siguiente no herede C
        return error_de(C);
    };
    // Repeticiones: unas 10 GFLOP por lote, entre 1 y 20 llamadas.
    int reps = std::max(1, std::min(20, int(1e10 / flops)));

    // Grilla 2D: bloques de 16 x 16 hilos, tantos como hagan falta para cubrir C.
    dim3 bloque(TILE, TILE);
    dim3 grilla((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);

    medir("ingenua (no coalescente)", [&] { mm_ingenua_filas<<<grilla, bloque>>>(d_A, d_B, d_C, n); },
          verificar, flops, reps);
    medir("ingenua (coalescente)", [&] { mm_ingenua<<<grilla, bloque>>>(d_A, d_B, d_C, n); },
          verificar, flops, reps);
    medir("shared (tiles de 16)", [&] { mm_shared<<<grilla, bloque>>>(d_A, d_B, d_C, n); },
          verificar, flops, reps);

    // cuBLAS guarda las matrices por columnas (como Fortran). Para cuBLAS, nuestra A por
    // filas es A^T. Como C^T = B^T A^T, pidiendo "B por A" sale C por filas.
    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    const float uno = 1.0f, cero = 0.0f;
    auto sgemm = [&] {
        CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &uno, d_B, n, d_A, n,
                                 &cero, d_C, n));
    };
    medir("cuBLAS (FP32)", sgemm, verificar, flops, reps);

    // TF32: los Tensor Cores multiplican con 10 bits de mantisa y suman en FP32.
    if (g_prop.major >= 8) {
        CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
        medir("cuBLAS (TF32 Tensor Cores)", sgemm, verificar, flops, reps);
    } else if (!g_csv) {
        printf("%-30s %10s    (TF32 necesita capacidad de cómputo >= 8.0)\n",
               "cuBLAS (TF32 Tensor Cores)", "-");
    }
    CUBLAS_CHECK(cublasDestroy(h));

    if (!g_csv)
        printf("\nGFLOP/s = 2 N^3 / tiempo. El pico teórico de la GPU lo da ./propiedades.\n");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    return 0;
}
