// spmv.cu — ICNPG, encuentro 11: producto de matriz rala por vector (SpMV) en formato CSR
//
//     y = A x,   A de n x n con nnz elementos no nulos guardados en CSR:
//         fila[i] .. fila[i+1]-1   rango de la fila i en col[] y val[]
//
// Dos matrices, para ver cómo la estructura cambia qué kernel conviene:
//
//   laplaciano   el laplaciano 2D de 5 puntos en una grilla Lx x Ly (bordes de Dirichlet):
//                todas las filas tienen ~5 elementos, y las columnas están cerca de la diagonal
//   irregular    filas con una cantidad de elementos muy desigual (cola larga: unas pocas
//                filas con miles), columnas al azar. Como un grafo real (encuentro de grafos).
//
// Tres versiones de y = A x para cada una:
//
//   escalar      un hilo por fila (la traducción directa del lazo serial)
//   vector       un warp por fila: los 32 hilos se reparten los elementos y suman con
//                __shfl_down_sync (encuentro 4)
//   cusparse     cusparseSpMV, la biblioteca de NVIDIA
//   ref copia D2D  copiar los bytes que una SpMV tiene que leer como mínimo: el techo
//
// GB/s útiles = bytes mínimos / tiempo, con bytes = 8 nnz (val + col) + 4 (n+1) (fila)
//               + 4 n (leer x una vez) + 4 n (escribir y).  GFLOP/s = 2 nnz / tiempo.
// Se verifica contra la CPU en double.
//
// Compilar:  nvcc -O3 -arch=native spmv.cu -o spmv -lcusparse
// Correr:    ./spmv [log2n] [--csv]      (por defecto n = 2^22 filas)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cusparse.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)
#define CUSPARSE_CHECK(call)                                                    \
    do {                                                                        \
        cusparseStatus_t e_ = (call);                                           \
        if (e_ != CUSPARSE_STATUS_SUCCESS) {                                    \
            fprintf(stderr, "cuSPARSE error: %s (%s:%d)\n",                     \
                    cusparseGetErrorString(e_), __FILE__, __LINE__);            \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

constexpr int BLOCK = 256;

// --- Kernels --------------------------------------------------------------------------

// Un hilo por fila. Hilos vecinos recorren filas distintas: sus lecturas de val[] y col[]
// no son contiguas (no coalescen), y si una fila es larga, todo el warp la espera.
__global__ void spmv_escalar(int n, const int* fila, const int* col, const float* val,
                             const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int k = fila[i]; k < fila[i + 1]; k++) s += val[k] * x[col[k]];
    y[i] = s;
}

// Un warp por fila. Los 32 hilos leen 32 elementos contiguos (coalescen) y después
// suman sus resultados parciales con shuffles. Con filas de 5 elementos, 27 hilos no hacen nada.
__global__ void spmv_vector(int n, const int* fila, const int* col, const float* val,
                            const float* x, float* y) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;     // fila de este warp
    int lane = threadIdx.x % 32;
    if (i >= n) return;                                       // el warp entero sale junto
    float s = 0.0f;
    for (int k = fila[i] + lane; k < fila[i + 1]; k += 32) s += val[k] * x[col[k]];
    for (int d = 16; d > 0; d /= 2) s += __shfl_down_sync(0xffffffff, s, d);
    if (lane == 0) y[i] = s;
}

// --- Matrices -------------------------------------------------------------------------

struct CSR {
    int n = 0;
    std::vector<int> fila, col;
    std::vector<float> val;
    long long nnz() const { return (long long)val.size(); }
};

CSR laplaciano(int log2n) {
    int lx = 1 << ((log2n + 1) / 2), ly = 1 << (log2n / 2);
    CSR a;
    a.n = lx * ly;
    a.fila.reserve(a.n + 1);
    a.fila.push_back(0);
    for (int y = 0; y < ly; y++)
        for (int x = 0; x < lx; x++) {
            int i = y * lx + x;                                  // columnas en orden creciente
            if (y > 0)      { a.col.push_back(i - lx); a.val.push_back(-1); }
            if (x > 0)      { a.col.push_back(i - 1);  a.val.push_back(-1); }
            a.col.push_back(i); a.val.push_back(4);
            if (x < lx - 1) { a.col.push_back(i + 1);  a.val.push_back(-1); }
            if (y < ly - 1) { a.col.push_back(i + lx); a.val.push_back(-1); }
            a.fila.push_back((int)a.col.size());
        }
    return a;
}

// Cantidad de elementos por fila con cola larga: k = 4 u^(-0.7), con u uniforme en (0, 1],
// hasta 4096 (media ~13). Columnas al azar, ordenadas dentro de cada fila.
CSR irregular(int log2n) {
    CSR a;
    a.n = 1 << log2n;
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::uniform_int_distribution<int> c(0, a.n - 1);
    a.fila.reserve(a.n + 1);
    a.fila.push_back(0);
    std::vector<int> cols;
    for (int i = 0; i < a.n; i++) {
        int k = std::min(4096, std::min(a.n, int(4.0 * std::pow(1.0 - u(rng), -0.7))));
        cols.resize(k);
        for (int& j : cols) j = c(rng);
        std::sort(cols.begin(), cols.end());
        for (int j : cols) { a.col.push_back(j); a.val.push_back(float(2 * u(rng) - 1)); }
        a.fila.push_back((int)a.col.size());
    }
    return a;
}

// --- Medición -------------------------------------------------------------------------

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

template <typename F>
void medir(const std::string& nombre, F lanzar, double bytes, double flops, double err) {
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    lanzar();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float ms;
    CUDA_CHECK(cudaEventRecord(t0)); lanzar(); CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    int reps = std::max(1, std::min(500, int(50 / std::max(ms, 1e-3f))));
    std::vector<double> t;
    for (int l = 0; l < 5; l++) {
        CUDA_CHECK(cudaEventRecord(t0));
        for (int k = 0; k < reps; k++) lanzar();
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        t.push_back(ms / reps);
    }
    double m = 0, s = 0;
    for (double x : t) m += x;
    m /= t.size();
    for (double x : t) s += (x - m) * (x - m);
    s = std::sqrt(s / (t.size() - 1));
    double tmin = *std::min_element(t.begin(), t.end());
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.2f,%.2f,%.2e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre.c_str(), m, s, tmin, bytes / m / 1e6,
               flops / m / 1e6, err);
    else if (err >= 0)
        printf("%-22s %9.4f ms %8.1f GB/s útiles %7.1f GFLOP/s   err %.1e %s\n", nombre.c_str(),
               m, bytes / m / 1e6, flops / m / 1e6, err, err < 1e-4 ? "ok" : "¡MAL!");
    else
        printf("%-22s %9.4f ms %8.1f GB/s\n", nombre.c_str(), m, bytes / m / 1e6);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

void correr(const char* nombre_matriz, const CSR& a, cusparseHandle_t h) {
    int n = a.n;
    long long nnz = a.nnz();
    double bytes = 8.0 * nnz + 4.0 * (n + 1) + 8.0 * n, flops = 2.0 * nnz;
    int fmax = 0;
    for (int i = 0; i < n; i++) fmax = std::max(fmax, a.fila[i + 1] - a.fila[i]);
    if (!g_csv)
        printf("\n%s: n = %d, nnz = %lld (%.1f por fila, la más larga %d), %.0f MB mínimos\n",
               nombre_matriz, n, nnz, double(nnz) / n, fmax, bytes / 1e6);

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1, 1);
    std::vector<float> hx(n), hy(n);
    for (float& v : hx) v = u(rng);
    std::vector<double> ref(n);
    double refmax = 0;
    for (int i = 0; i < n; i++) {
        double s = 0;
        for (int k = a.fila[i]; k < a.fila[i + 1]; k++) s += double(a.val[k]) * hx[a.col[k]];
        ref[i] = s;
        refmax = std::max(refmax, std::fabs(s));
    }

    int *fila, *col;
    float *val, *x, *y;
    CUDA_CHECK(cudaMalloc(&fila, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&col, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&val, nnz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&x, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(fila, a.fila.data(), (n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(col, a.col.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(val, a.val.data(), nnz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    auto error = [&] {
        CUDA_CHECK(cudaMemcpy(hy.data(), y, n * sizeof(float), cudaMemcpyDeviceToHost));
        double e = 0;
        for (int i = 0; i < n; i++) e = std::max(e, std::fabs(hy[i] - ref[i]));
        CUDA_CHECK(cudaMemset(y, 0, n * sizeof(float)));
        return e / refmax;
    };
    std::string m = nombre_matriz;

    auto escalar = [&] { spmv_escalar<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(n, fila, col, val, x, y); };
    escalar(); CUDA_CHECK(cudaDeviceSynchronize());
    medir(m + " escalar", escalar, bytes, flops, error());

    long long hilos = 32LL * n;
    auto vector = [&] { spmv_vector<<<(hilos + BLOCK - 1) / BLOCK, BLOCK>>>(n, fila, col, val, x, y); };
    vector(); CUDA_CHECK(cudaDeviceSynchronize());
    medir(m + " vector", vector, bytes, flops, error());

    // cuSPARSE, con la API genérica: descriptores de la matriz y los vectores, un buffer
    // de trabajo, y la llamada (y = alfa A x + beta y).
    cusparseSpMatDescr_t A;
    cusparseDnVecDescr_t vx, vy;
    CUSPARSE_CHECK(cusparseCreateCsr(&A, n, n, nnz, fila, col, val, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vx, n, x, CUDA_R_32F));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vy, n, y, CUDA_R_32F));
    float alfa = 1.0f, beta = 0.0f;
    size_t tam = 0;
    CUSPARSE_CHECK(cusparseSpMV_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alfa, A, vx,
                                           &beta, vy, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, &tam));
    void* buf;
    CUDA_CHECK(cudaMalloc(&buf, std::max<size_t>(tam, 1)));
    auto cusp = [&] {
        CUSPARSE_CHECK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alfa, A, vx, &beta,
                                    vy, CUDA_R_32F, CUSPARSE_SPMV_ALG_DEFAULT, buf));
    };
    cusp(); CUDA_CHECK(cudaDeviceSynchronize());
    medir(m + " cusparse", cusp, bytes, flops, error());

    // Referencia: copiar la misma cantidad de bytes (en un arreglo aparte).
    void *o, *d;
    CUDA_CHECK(cudaMalloc(&o, (size_t)bytes / 2));
    CUDA_CHECK(cudaMalloc(&d, (size_t)bytes / 2));
    medir(m + " ref copia D2D", [&] {
        CUDA_CHECK(cudaMemcpyAsync(d, o, (size_t)bytes / 2, cudaMemcpyDeviceToDevice));
    }, bytes, 0, -1);

    cusparseDestroySpMat(A);
    cusparseDestroyDnVec(vx);
    cusparseDestroyDnVec(vy);
    for (void* p : {(void*)fila, (void*)col, (void*)val, (void*)x, (void*)y, buf, o, d})
        CUDA_CHECK(cudaFree(p));
}

int main(int argc, char** argv) {
    std::vector<int> pos;
    for (int k = 1; k < argc; k++) {
        if (std::string(argv[k]) == "--csv") g_csv = true;
        else pos.push_back(atoi(argv[k]));
    }
    g_log2n = pos.empty() ? 22 : pos[0];
    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (!g_csv) printf("GPU: %s\n", g_prop.name);
    cusparseHandle_t h;
    CUSPARSE_CHECK(cusparseCreate(&h));
    correr("laplaciano", laplaciano(g_log2n), h);
    correr("irregular", irregular(g_log2n), h);
    cusparseDestroy(h);
    if (!g_csv)
        printf("\nUna SpMV lee unos 12 bytes por cada 2 FLOPs: ¿qué GFLOP/s permite el ancho de banda?\n");
    return 0;
}
