// mlp.cu — ICNPG, encuentro 13: una red neuronal desde cero, entrenada en la GPU
//
// Un perceptrón de dos capas ocultas de ancho H aprende f(x, y) = sin(πx) cos(πy) en el
// cuadrado [-1, 1]²:
//
//     A1 = tanh(W1 X + b1)      W1: H x 2      X: 2 x B   (B ejemplos, uno por columna)
//     A2 = tanh(W2 A1 + b2)     W2: H x H
//     Ŷ  = W3 A2 + b3           W3: 1 x H
//     pérdida = Σ (Ŷ - Y)² / 2B
//
// Retropropagación (la regla de la cadena, escrita como GEMMs):
//
//     D3 = (Ŷ - Y) / B                       gW3 = D3 A2ᵀ   gb3 = D3 · 1
//     D2 = (W3ᵀ D3) ∘ (1 - A2²)              gW2 = D2 A1ᵀ   gb2 = D2 · 1
//     D1 = (W2ᵀ D2) ∘ (1 - A1²)              gW1 = D1 Xᵀ    gb1 = D1 · 1
//
// (la suma sobre el lote de un gradiente del sesgo es un producto por un vector de unos).
// Un paso de entrenamiento: generar un lote nuevo en la GPU (Philox, encuentro 5),
// adelante, atrás, y Adam sobre todos los parámetros a la vez. Todo queda en la GPU.
//
// Tres versiones del mismo paso, que solo cambian quién hace los GEMMs:
//
//   gemm propio   tiles de 16 x 16 en memoria compartida (encuentro 2)
//   cublas fp32   cublasSgemm
//   cublas tf32   cublasSgemm con Tensor Cores en TF32 (solo Ampere o más nuevas)
//
// Verificación, en dos pasos:
//   1. la retropropagación en double contra diferencias finitas (H = 16, B = 64);
//   2. el gradiente de cada versión contra la retropropagación en double (err_rel).
//
// Compilar:  nvcc -O3 -arch=native mlp.cu -o mlp -lcublas
// Correr:    ./mlp [log2H] [--csv]                  medir un paso (por defecto H = 1024)
//            ./mlp --entrenar log2H pasos [cada]    entrenar: imprime "paso,perdida"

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
#include <curand_kernel.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)
#define CUBLAS_CHECK(call)                                                      \
    do {                                                                        \
        cublasStatus_t e_ = (call);                                             \
        if (e_ != CUBLAS_STATUS_SUCCESS) {                                      \
            fprintf(stderr, "cuBLAS error %d (%s:%d)\n", int(e_), __FILE__,     \
                    __LINE__);                                                  \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

constexpr int BLOCK = 256;
constexpr int TILE = 16;
constexpr unsigned SEMILLA = 2027;
constexpr unsigned LOTE_PRUEBA = 0xffffffffu;   // el lote fijo con el que se mide la pérdida

// --- Kernels --------------------------------------------------------------------------

// C (m x n) = op(A) op(B) + beta C, todo por columnas (como cuBLAS). op = transponer o no.
// Un bloque de 16 x 16 hilos calcula un tile de C recorriendo k de a 16 (encuentro 2).
template <typename T>
__global__ void gemm_tiles(bool ta, bool tb, int m, int n, int k, const T* A, int lda,
                           const T* B, int ldb, T beta, T* C, int ldc) {
    __shared__ T As[TILE][TILE + 1], Bs[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * TILE + tx;             // fila de C
    int j = blockIdx.y * TILE + ty;             // columna de C
    // As[r][c] = op(A)(fila r del tile, c), Bs[c][r] = op(B)(r, columna c del tile). Qué hilo
    // carga qué elemento depende de la transposición: hilos vecinos (tx) leen direcciones
    // vecinas en memoria, para que la lectura sea coalescida (encuentro 2).
    int ra = ta ? ty : tx, ca = ta ? tx : ty;
    int rb = tb ? ty : tx, cb = tb ? tx : ty;
    int fa = blockIdx.x * TILE + ra, cbj = blockIdx.y * TILE + cb;
    T s = 0;
    for (int p0 = 0; p0 < k; p0 += TILE) {
        int p = p0 + ca;
        As[ra][ca] = (fa < m && p < k) ? (ta ? A[p + (size_t)fa * lda] : A[fa + (size_t)p * lda]) : T(0);
        int q = p0 + rb;
        Bs[cb][rb] = (q < k && cbj < n) ? (tb ? B[cbj + (size_t)q * ldb] : B[q + (size_t)cbj * ldb]) : T(0);
        __syncthreads();
        for (int t = 0; t < TILE; t++) s += As[tx][t] * Bs[ty][t];
        __syncthreads();
    }
    if (i < m && j < n) {
        T& c = C[i + (size_t)j * ldc];
        c = s + (beta != T(0) ? beta * c : T(0));
    }
}

// Un lote de B puntos al azar en [-1, 1]² y sus valores f(x, y). Philox sin estado: el
// lote número "paso" es siempre el mismo, en float o en double, con cualquier grilla.
template <typename T>
__global__ void datos(T* X, T* Y, int B, unsigned paso) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= B) return;
    uint4 r = curand_Philox4x32_10(make_uint4(j, paso, 0, 0), make_uint2(SEMILLA, 0));
    float x = 2.0f * _curand_uniform(r.x) - 1.0f, y = 2.0f * _curand_uniform(r.y) - 1.0f;
    const T pi = T(3.14159265358979323846);
    X[2 * j] = x;
    X[2 * j + 1] = y;
    Y[j] = sin(pi * T(x)) * cos(pi * T(y));
}

// A = tanh(Z + b), con b sumado a cada columna. Z y A pueden ser el mismo arreglo.
template <typename T>
__global__ void sesgo_tanh(T* A, const T* b, int H, size_t n) {
    size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (k < n) A[k] = tanh(A[k] + b[k % H]);
}

// Salida lineal y primer delta: Ŷ = Z + b3,  D3 = (Ŷ - Y) / B.
template <typename T>
__global__ void salida(T* Yh, const T* b3, const T* Y, T* D3, int B) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= B) return;
    T y = Yh[j] + b3[0];
    Yh[j] = y;
    D3[j] = (y - Y[j]) / T(B);
}

// D = D ∘ (1 - A²): la derivada de tanh, escrita con su propia salida.
template <typename T>
__global__ void por_dtanh(T* D, const T* A, size_t n) {
    size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (k < n) D[k] *= T(1) - A[k] * A[k];
}

// Adam sobre todos los parámetros (están en un solo arreglo). c1, c2: corrección de sesgo.
template <typename T>
__global__ void adam(T* P, const T* G, T* M, T* V, size_t n, T lr, T c1, T c2) {
    size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (k >= n) return;
    const T b1 = T(0.9), b2 = T(0.999), eps = T(1e-8);
    T g = G[k];
    T m = M[k] = b1 * M[k] + (1 - b1) * g;
    T v = V[k] = b2 * V[k] + (1 - b2) * g * g;
    P[k] -= lr * (m * c1) / (sqrt(v * c2) + eps);
}

template <typename T>
__global__ void llenar(T* x, T v, size_t n) {
    size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (k < n) x[k] = v;
}

inline unsigned bloques(size_t n) { return unsigned((n + BLOCK - 1) / BLOCK); }

// --- La red ---------------------------------------------------------------------------

inline cublasStatus_t gemm_blas(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b,
                                int m, int n, int k, const float* uno, const float* A,
                                int lda, const float* B, int ldb, const float* beta,
                                float* C, int ldc) {
    return cublasSgemm(h, a, b, m, n, k, uno, A, lda, B, ldb, beta, C, ldc);
}
inline cublasStatus_t gemm_blas(cublasHandle_t h, cublasOperation_t a, cublasOperation_t b,
                                int m, int n, int k, const double* uno, const double* A,
                                int lda, const double* B, int ldb, const double* beta,
                                double* C, int ldc) {
    return cublasDgemm(h, a, b, m, n, k, uno, A, lda, B, ldb, beta, C, ldc);
}

template <typename T>
struct Red {
    int H, B;
    bool propio = false;                // GEMMs propios o de cuBLAS
    cublasHandle_t h;
    size_t np;                          // cantidad de parámetros
    T *P, *G, *M, *V;                   // parámetros, gradiente y momentos de Adam
    T *W1, *b1, *W2, *b2, *W3, *b3;     // vistas dentro de P
    T *gW1, *gb1, *gW2, *gb2, *gW3, *gb3;
    T *X, *Y, *A1, *A2, *Yh, *D1, *D2, *D3, *unos;
    int t = 0;                          // pasos de Adam dados
    double flops = 0;                   // FLOPs de los GEMMs, para medir

    Red(int H_, int B_) : H(H_), B(B_) {
        CUBLAS_CHECK(cublasCreate(&h));
        size_t n[6] = {size_t(H) * 2, size_t(H), size_t(H) * H, size_t(H), size_t(H), 1};
        np = 0;
        for (size_t x : n) np += x;
        for (T** p : {&P, &G, &M, &V}) CUDA_CHECK(cudaMalloc(p, np * sizeof(T)));
        T* v[6];
        T* g[6];
        size_t o = 0;
        for (int l = 0; l < 6; l++) { v[l] = P + o; g[l] = G + o; o += n[l]; }
        W1 = v[0]; b1 = v[1]; W2 = v[2]; b2 = v[3]; W3 = v[4]; b3 = v[5];
        gW1 = g[0]; gb1 = g[1]; gW2 = g[2]; gb2 = g[3]; gW3 = g[4]; gb3 = g[5];
        size_t hb = size_t(H) * B;
        for (T** p : {&A1, &A2, &D1, &D2}) CUDA_CHECK(cudaMalloc(p, hb * sizeof(T)));
        for (T** p : {&Y, &Yh, &D3, &unos}) CUDA_CHECK(cudaMalloc(p, B * sizeof(T)));
        CUDA_CHECK(cudaMalloc(&X, 2 * B * sizeof(T)));
        llenar<<<bloques(B), BLOCK>>>(unos, T(1), B);
        CUDA_CHECK(cudaMemset(M, 0, np * sizeof(T)));
        CUDA_CHECK(cudaMemset(V, 0, np * sizeof(T)));
    }
    ~Red() {
        for (T* p : {P, G, M, V, A1, A2, D1, D2, Y, Yh, D3, unos, X}) cudaFree(p);
        cublasDestroy(h);
    }

    // Pesos iniciales: uniformes en ±sqrt(6 / (entradas + salidas)) (Glorot), sesgos en 0.
    void inicializar(const std::vector<double>& p0) {
        std::vector<T> p(p0.begin(), p0.end());
        CUDA_CHECK(cudaMemcpy(P, p.data(), np * sizeof(T), cudaMemcpyHostToDevice));
    }

    // C = op(A) op(B) + beta C
    void gemm(bool ta, bool tb, int m, int n, int k, const T* A, int lda, const T* Bm,
              int ldb, T* C, int ldc, T beta = 0) {
        flops += 2.0 * m * n * k;
        if (propio) {
            dim3 g((m + TILE - 1) / TILE, (n + TILE - 1) / TILE), b(TILE, TILE);
            gemm_tiles<<<g, b>>>(ta, tb, m, n, k, A, lda, Bm, ldb, beta, C, ldc);
        } else {
            const T uno = 1;
            CUBLAS_CHECK(gemm_blas(h, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                                   m, n, k, &uno, A, lda, Bm, ldb, &beta, C, ldc));
        }
    }

    void adelante(unsigned lote) {
        size_t hb = size_t(H) * B;
        datos<<<bloques(B), BLOCK>>>(X, Y, B, lote);
        gemm(false, false, H, B, 2, W1, H, X, 2, A1, H);              // W1 X
        sesgo_tanh<<<bloques(hb), BLOCK>>>(A1, b1, H, hb);
        gemm(false, false, H, B, H, W2, H, A1, H, A2, H);             // W2 A1
        sesgo_tanh<<<bloques(hb), BLOCK>>>(A2, b2, H, hb);
        gemm(false, false, 1, B, H, W3, 1, A2, H, Yh, 1);             // W3 A2
        salida<<<bloques(B), BLOCK>>>(Yh, b3, Y, D3, B);
    }

    void atras() {
        size_t hb = size_t(H) * B;
        gemm(false, true, 1, H, B, D3, 1, A2, H, gW3, 1);             // gW3 = D3 A2ᵀ
        gemm(false, false, 1, 1, B, D3, 1, unos, B, gb3, 1);          // gb3 = D3 · 1
        gemm(true, false, H, B, 1, W3, 1, D3, 1, D2, H);              // D2 = W3ᵀ D3
        por_dtanh<<<bloques(hb), BLOCK>>>(D2, A2, hb);
        gemm(false, true, H, H, B, D2, H, A1, H, gW2, H);             // gW2 = D2 A1ᵀ
        gemm(false, false, H, 1, B, D2, H, unos, B, gb2, H);          // gb2 = D2 · 1
        gemm(true, false, H, B, H, W2, H, D2, H, D1, H);              // D1 = W2ᵀ D2
        por_dtanh<<<bloques(hb), BLOCK>>>(D1, A1, hb);
        gemm(false, true, H, 2, B, D1, H, X, 2, gW1, H);              // gW1 = D1 Xᵀ
        gemm(false, false, H, 1, B, D1, H, unos, B, gb1, H);          // gb1 = D1 · 1
    }

    void paso(T lr = T(1e-3)) {
        t++;
        adelante(unsigned(t));
        atras();
        T c1 = T(1) / (T(1) - std::pow(T(0.9), T(t))), c2 = T(1) / (T(1) - std::pow(T(0.999), T(t)));
        adam<<<bloques(np), BLOCK>>>(P, G, M, V, np, lr, c1, c2);
    }

    // La pérdida en un lote (adelante, y después la cuenta en la CPU: es un vector de B).
    double perdida(unsigned lote) {
        adelante(lote);
        std::vector<T> d(B);
        CUDA_CHECK(cudaMemcpy(d.data(), D3, B * sizeof(T), cudaMemcpyDeviceToHost));
        double s = 0;
        for (T x : d) s += double(x) * B * double(x) * B;
        return s / (2.0 * B);
    }

    std::vector<double> gradiente(unsigned lote) {
        adelante(lote);
        atras();
        std::vector<T> g(np);
        CUDA_CHECK(cudaMemcpy(g.data(), G, np * sizeof(T), cudaMemcpyDeviceToHost));
        return std::vector<double>(g.begin(), g.end());
    }
};

std::vector<double> pesos_iniciales(int H) {
    std::mt19937 rng(1);
    std::vector<double> p;
    auto glorot = [&](int filas, int cols, int entradas, int salidas) {
        std::uniform_real_distribution<double> u(-1, 1);
        double a = std::sqrt(6.0 / (entradas + salidas));
        for (long long k = 0; k < (long long)filas * cols; k++) p.push_back(a * u(rng));
    };
    auto ceros = [&](int n) { p.insert(p.end(), n, 0.0); };
    glorot(H, 2, 2, H); ceros(H);
    glorot(H, H, H, H); ceros(H);
    glorot(1, H, H, 1); ceros(1);
    return p;
}

double error_relativo(const std::vector<double>& a, const std::vector<double>& ref) {
    double e = 0, m = 0;
    for (size_t k = 0; k < a.size(); k++) {
        e = std::max(e, std::fabs(a[k] - ref[k]));
        m = std::max(m, std::fabs(ref[k]));
    }
    return e / m;
}

// --- Verificación y medición ------------------------------------------------------------

// La retropropagación contra diferencias finitas centradas, todo en double.
double verificar_retropropagacion() {
    const int H = 16, B = 64;
    Red<double> r(H, B);
    std::vector<double> p = pesos_iniciales(H);
    r.inicializar(p);
    std::vector<double> g = r.gradiente(7), fd(p.size());
    const double eps = 1e-6;
    for (size_t k = 0; k < p.size(); k++) {
        double v = p[k];
        p[k] = v + eps; r.inicializar(p); double mas = r.perdida(7);
        p[k] = v - eps; r.inicializar(p); double menos = r.perdida(7);
        p[k] = v;
        fd[k] = (mas - menos) / (2 * eps);
    }
    return error_relativo(g, fd);
}

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

template <typename F>
void medir(const std::string& nombre, F lanzar, double flops, double err, double tol) {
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
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.2f,%.2e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre.c_str(), m, s, tmin, flops / m / 1e6, err);
    else
        printf("%-14s %10.4f ms/paso %9.1f GFLOP/s   err %.1e %s\n", nombre.c_str(), m,
               flops / m / 1e6, err, err < tol ? "ok" : "¡MAL!");
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

int main(int argc, char** argv) {
    std::vector<std::string> pos;
    for (int k = 1; k < argc; k++) {
        if (std::string(argv[k]) == "--csv") g_csv = true;
        else pos.push_back(argv[k]);
    }
    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));

    // --- Entrenar: la curva de la pérdida ---
    if (!pos.empty() && pos[0] == "--entrenar") {
        int log2H = pos.size() > 1 ? atoi(pos[1].c_str()) : 6;
        int pasos = pos.size() > 2 ? atoi(pos[2].c_str()) : 5000;
        int cada = pos.size() > 3 ? atoi(pos[3].c_str()) : 100;
        const int B = 1024;
        Red<float> r(1 << log2H, B);
        r.inicializar(pesos_iniciales(1 << log2H));
        auto t0 = std::chrono::steady_clock::now();
        printf("# %s, H = %d, B = %d, %zu parámetros\npaso,perdida\n", g_prop.name, r.H, B, r.np);
        printf("0,%.6e\n", r.perdida(LOTE_PRUEBA));
        for (int p = 1; p <= pasos; p++) {
            r.paso();
            if (p % cada == 0) printf("%d,%.6e\n", p, r.perdida(LOTE_PRUEBA));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("# %.2f s en total, %.3f ms por paso (con las evaluaciones)\n", s, 1e3 * s / pasos);
        return 0;
    }

    // --- Medir un paso de entrenamiento ---
    g_log2n = pos.empty() ? 10 : atoi(pos[0].c_str());
    const int H = 1 << g_log2n, B = 4096;
    if (!g_csv) {
        printf("GPU: %s\n", g_prop.name);
        double e = verificar_retropropagacion();
        printf("Retropropagación vs diferencias finitas (double, H = 16): err %.1e %s\n", e,
               e < 1e-6 ? "ok" : "¡MAL!");
    }
    std::vector<double> p0 = pesos_iniciales(H);
    std::vector<double> gref;
    {
        Red<double> ref(H, B);
        ref.inicializar(p0);
        gref = ref.gradiente(1);
    }
    Red<float> r(H, B);
    if (!g_csv)
        printf("\nH = %d, B = %d: %zu parámetros, %.2f GFLOP por paso\n", H, B, r.np,
               [&] { r.flops = 0; r.inicializar(p0); r.adelante(1); r.atras(); return r.flops / 1e9; }());
    r.flops = 0;
    r.inicializar(p0);
    r.adelante(1);
    r.atras();
    double flops = r.flops;

    auto version = [&](const std::string& nombre, double tol) {
        r.inicializar(p0);
        double e = error_relativo(r.gradiente(1), gref);
        medir(nombre, [&] { r.paso(); }, flops, e, tol);
    };
    r.propio = true;
    version("gemm propio", 1e-4);
    r.propio = false;
    version("cublas fp32", 1e-4);
    if (g_prop.major >= 8) {
        CUBLAS_CHECK(cublasSetMathMode(r.h, CUBLAS_TF32_TENSOR_OP_MATH));
        version("cublas tf32", 1e-2);
    } else if (!g_csv) {
        printf("cublas tf32    (no: TF32 necesita Ampere o más nueva)\n");
    }
    if (!g_csv)
        printf("\nUn paso son ~6 B H² FLOPs (2 adelante, 4 atrás). ¿Con qué H deja de importar todo lo que no es GEMM?\n");
    return 0;
}
