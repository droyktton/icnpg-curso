// ising.cu — ICNPG, encuentro 5: el modelo de Ising 2D con Metropolis en la GPU
//
//     E = -J sum_<ij> s_i s_j,   s_i = ±1,   red cuadrada L x L periódica, J = 1, k_B = 1
//
// Metropolis: proponer s_i -> -s_i, con dE = 2 s_i (suma de los 4 vecinos); aceptar si
// dE <= 0 o con probabilidad exp(-dE / T). Dos vecinos no se pueden actualizar a la vez
// (cada uno cambia el dE del otro): se pinta la red como un tablero de ajedrez y se
// actualizan primero todos los "blancos" (en paralelo) y después todos los "negros".
// Un barrido = las dos mitades: L² propuestas.
//
//   ising CPU               un hilo, el mismo tablero; std::mt19937 (solo L <= 2^10)
//   ising XORWOW (estado)   cuRAND, un generador por hilo guardado en memoria global
//   ising Philox (sin est.) contador = (sitio, barrido, color): el número que usa cada sitio
//                           en cada barrido no depende de la grilla ni de cuántos hilos haya
//
// Verificación (T = 2 < Tc, arranque ordenado): después de los barridos medidos, se promedian
// |m| y la energía por spin (en al menos 20 barridos) y se comparan con la solución exacta
// de Onsager.
//
// Compilar:  nvcc -O3 -arch=native ising.cu -o ising
// Medir:     ./ising [log2L] [--csv]                          (por defecto L = 2^12)
// Simular:   ./ising --sim log2L T barridos [cada] [foto.bin]
//            arranque al azar (temperatura infinita), versión Philox; imprime un CSV con
//            barrido,m,e cada `cada` barridos y, si se pide, guarda la configuración final
//            (L² bytes, int8) en foto.bin

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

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

constexpr int BLOCK = 256;
constexpr unsigned long long SEMILLA = 12345ULL;
constexpr double T_MEDIR = 2.0;

// --- Física exacta (Onsager, 1944) ------------------------------------------------------

double m_onsager(double T) {
    double s = std::sinh(2.0 / T);
    return (s > 1.0) ? std::pow(1.0 - std::pow(s, -4.0), 0.125) : 0.0;
}

// Energía por spin: u = -coth(2β) [1 + (2/π)(2 tanh²(2β) - 1) K(k)], k = 2 sinh(2β)/cosh²(2β),
// con la integral elíptica completa K(k) = π / (2 AGM(1, sqrt(1 - k²))).
double e_onsager(double T) {
    double b = 1.0 / T, k = 2.0 * std::sinh(2 * b) / std::pow(std::cosh(2 * b), 2);
    double a = 1.0, g = std::sqrt(std::max(0.0, 1.0 - k * k));
    for (int i = 0; i < 40 && std::fabs(a - g) > 1e-15; i++) {
        double an = 0.5 * (a + g);
        g = std::sqrt(a * g);
        a = an;
    }
    double K = M_PI / (2.0 * a);
    double t = std::tanh(2 * b);
    return -1.0 / t * (1.0 + 2.0 / M_PI * (2.0 * t * t - 1.0) * K);
}

// --- Kernels ----------------------------------------------------------------------------

// Sitio k-ésimo (0 .. L²/2 - 1) del color c: en la fila y, las columnas de paridad (y + c).
__device__ __host__ inline void sitio(long long k, int L, int c, int& x, int& y) {
    y = int(k / (L / 2));
    x = 2 * int(k % (L / 2)) + ((y + c) & 1);
}

// h = s_i * (suma de los 4 vecinos): dE = 2h, con h en {-4, -2, 0, 2, 4}.
__device__ __host__ inline int campo(const int8_t* s, int x, int y, int L) {
    int m = L - 1;
    int v = s[y * L + ((x + 1) & m)] + s[y * L + ((x - 1) & m)] +
            s[((y + 1) & m) * L + x] + s[((y - 1) & m) * L + x];
    return s[y * L + x] * v;
}

// Acepta con probabilidad min(1, exp(-2h/T)): p2 = exp(-4/T), p4 = exp(-8/T), tabuladas.
__device__ __host__ inline bool acepta(int h, float u, float p2, float p4) {
    return h <= 0 || u < (h == 2 ? p2 : p4);
}

__device__ inline float a_uniforme(unsigned int r) {
    return (r >> 8) * (1.0f / 16777216.0f);              // 24 bits -> [0, 1)
}

// Philox sin estado: el sitio k del color c en el barrido b usa el contador (k, b, c).
__global__ void medio_barrido_philox(int8_t* s, int L, int c, unsigned int b, float p2, float p4) {
    const uint2 clave = make_uint2((unsigned int)SEMILLA, (unsigned int)(SEMILLA >> 32));
    long long mitad = (long long)L * L / 2, paso = (long long)blockDim.x * gridDim.x;
    for (long long k = blockIdx.x * (long long)blockDim.x + threadIdx.x; k < mitad; k += paso) {
        int x, y;
        sitio(k, L, c, x, y);
        int h = campo(s, x, y, L);
        uint4 r = curand_Philox4x32_10(make_uint4((unsigned)k, (unsigned)(k >> 32), b, c), clave);
        if (acepta(h, a_uniforme(r.x), p2, p4)) s[y * L + x] = -s[y * L + x];
    }
}

// XORWOW con estado: cada hilo lee su generador, lo usa en todos sus sitios y lo guarda.
__global__ void init_xorwow(curandState* st) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    curand_init(SEMILLA, id, 0, &st[id]);
}

__global__ void medio_barrido_xorwow(int8_t* s, int L, int c, curandState* estados, float p2, float p4) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    curandState st = estados[id];
    long long mitad = (long long)L * L / 2, paso = (long long)blockDim.x * gridDim.x;
    for (long long k = id; k < mitad; k += paso) {
        int x, y;
        sitio(k, L, c, x, y);
        int h = campo(s, x, y, L);
        if (acepta(h, curand_uniform(&st), p2, p4)) s[y * L + x] = -s[y * L + x];
    }
    estados[id] = st;
}

// Magnetización y energía (sumas enteras): warp shuffle + atomicAdd (encuentro 3).
__global__ void observables(const int8_t* s, int L, unsigned long long* suma) {
    long long n = (long long)L * L, paso = (long long)blockDim.x * gridDim.x;
    long long ms = 0, es = 0;
    int m = L - 1;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += paso) {
        int x = int(i % L), y = int(i / L);
        int si = s[i];
        ms += si;
        es -= si * (s[y * L + ((x + 1) & m)] + s[((y + 1) & m) * L + x]);   // cada enlace una vez
    }
    for (int d = 16; d > 0; d /= 2) {
        ms += __shfl_down_sync(0xffffffff, ms, d);
        es += __shfl_down_sync(0xffffffff, es, d);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&suma[0], (unsigned long long)ms);       // complemento a 2: suma bien
        atomicAdd(&suma[1], (unsigned long long)es);
    }
}

__global__ void init_azar(int8_t* s, long long n) {
    const uint2 clave = make_uint2((unsigned int)SEMILLA, (unsigned int)(SEMILLA >> 32));
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n;
         i += (long long)blockDim.x * gridDim.x) {
        uint4 r = curand_Philox4x32_10(make_uint4((unsigned)i, (unsigned)(i >> 32), 0xffffffffu, 7), clave);
        s[i] = (r.x & 1) ? 1 : -1;
    }
}

// --- La red en la GPU -------------------------------------------------------------------

struct Red {
    int L;
    long long n;
    int8_t* s;
    unsigned long long* suma;
    curandState* estados = nullptr;
    int bloques;
    float p2, p4;
    unsigned int barrido = 0;

    Red(int L_, double T, int bloques_) : L(L_), n((long long)L_ * L_), bloques(bloques_) {
        CUDA_CHECK(cudaMalloc(&s, n));
        CUDA_CHECK(cudaMalloc(&suma, 2 * sizeof(unsigned long long)));
        p2 = float(std::exp(-4.0 / T));
        p4 = float(std::exp(-8.0 / T));
    }
    ~Red() {
        cudaFree(s);
        cudaFree(suma);
        if (estados) cudaFree(estados);
    }
    void ordenada() { CUDA_CHECK(cudaMemset(s, 1, n)); }
    void azar() { init_azar<<<bloques, BLOCK>>>(s, n); }
    void con_xorwow() {
        CUDA_CHECK(cudaMalloc(&estados, (size_t)bloques * BLOCK * sizeof(curandState)));
        init_xorwow<<<bloques, BLOCK>>>(estados);
    }
    void barrer() {
        for (int c = 0; c < 2; c++) {
            if (estados) medio_barrido_xorwow<<<bloques, BLOCK>>>(s, L, c, estados, p2, p4);
            else         medio_barrido_philox<<<bloques, BLOCK>>>(s, L, c, barrido, p2, p4);
        }
        barrido++;
    }
    void medir(double& m, double& e) {                      // m con signo, e por spin
        CUDA_CHECK(cudaMemset(suma, 0, 2 * sizeof(unsigned long long)));
        observables<<<bloques, BLOCK>>>(s, L, suma);
        unsigned long long h[2];
        CUDA_CHECK(cudaMemcpy(h, suma, sizeof(h), cudaMemcpyDeviceToHost));
        m = double((long long)h[0]) / n;
        e = double((long long)h[1]) / n;
    }
};

// --- CPU: el mismo algoritmo, en serie ---------------------------------------------------

struct RedCPU {
    int L;
    std::vector<int8_t> s;
    std::mt19937 rng{(unsigned)SEMILLA};
    std::uniform_real_distribution<float> u{0.0f, 1.0f};
    float p2, p4;
    RedCPU(int L_, double T) : L(L_), s((size_t)L_ * L_, 1),
        p2(float(std::exp(-4.0 / T))), p4(float(std::exp(-8.0 / T))) {}
    void barrer() {
        for (int c = 0; c < 2; c++)
            for (long long k = 0; k < (long long)L * L / 2; k++) {
                int x, y;
                sitio(k, L, c, x, y);
                if (acepta(campo(s.data(), x, y, L), u(rng), p2, p4)) s[y * L + x] = -s[y * L + x];
            }
    }
    void medir(double& m, double& e) {
        long long ms = 0, es = 0;
        for (int y = 0; y < L; y++)
            for (int x = 0; x < L; x++) {
                int si = s[y * L + x];
                ms += si;
                es -= si * (s[y * L + ((x + 1) & (L - 1))] + s[((y + 1) & (L - 1)) * L + x]);
            }
        m = double(ms) / (double(L) * L);
        e = double(es) / (double(L) * L);
    }
};

// --- Medición ---------------------------------------------------------------------------

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2L = 0;

// R: Red o RedCPU. Termaliza, mide el tiempo por barrido y verifica contra Onsager.
template <typename R>
void medir(const char* nombre, R& red, bool gpu) {
    long long n = (long long)red.L * red.L;
    auto sync = [&] { if (gpu) CUDA_CHECK(cudaDeviceSynchronize()); };
    for (int i = 0; i < 200; i++) red.barrer();                       // termalizar
    if (gpu) CUDA_CHECK(cudaGetLastError());
    sync();

    auto reloj = [&](int reps) {                                   // ms por barrido
        if (!gpu) {                                                    // la CPU: reloj de pared
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; r++) red.barrer();
            std::chrono::duration<double, std::milli> d = std::chrono::steady_clock::now() - t0;
            return d.count() / reps;
        }
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
        CUDA_CHECK(cudaEventRecord(t0));
        for (int r = 0; r < reps; r++) red.barrer();
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        CUDA_CHECK(cudaEventDestroy(t0));
        CUDA_CHECK(cudaEventDestroy(t1));
        return double(ms) / reps;
    };
    int reps = std::max(1, std::min(200, int(100.0 / std::max(reloj(1), 1e-3))));
    std::vector<double> t;
    for (int l = 0; l < 5; l++) t.push_back(reloj(reps));
    double m = 0, sd = 0;
    for (double x : t) m += x;
    m /= t.size();
    for (double x : t) sd += (x - m) * (x - m);
    sd = std::sqrt(sd / (t.size() - 1));
    double tmin = *std::min_element(t.begin(), t.end());

    // Promedio en barridos suficientes para ~10^6 spins medidos: el error estadístico queda
    // por debajo del 0.5 % aun con L = 32.
    int nmed = std::max(20, int((1LL << 20) / n));
    double mag = 0, ene = 0;
    for (int i = 0; i < nmed; i++) {
        red.barrer();
        double a, b;
        red.medir(a, b);
        mag += std::fabs(a) / nmed;
        ene += b / nmed;
    }
    double m0 = m_onsager(T_MEDIR), e0 = e_onsager(T_MEDIR);
    double err = std::max(std::fabs(mag - m0) / m0, std::fabs(ene - e0) / std::fabs(e0));
    double tasa = n / (m * 1e6);                                    // actualizaciones por ns
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.4f,%.5f,%.5f,%.2e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2L, nombre, m, sd, tmin, tasa, mag, ene, err);
    else
        printf("%-24s %10.4f ms por barrido %8.3f spins/ns   |m| = %.4f  e = %.4f   %s\n",
               nombre, m, tasa, mag, ene, err < 0.02 ? "ok" : "¡MAL!");
}

int simular(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "uso: ./ising --sim log2L T barridos [cada] [foto.bin]\n"); return 1; }
    int L = 1 << atoi(argv[2]);
    double T = atof(argv[3]);
    int barridos = atoi(argv[4]), cada = argc > 5 ? atoi(argv[5]) : 10;
    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    Red red(L, T, g_prop.multiProcessorCount * 8);
    red.azar();
    printf("# Ising 2D, L = %d, T = %g, Philox; Onsager: |m| = %.5f, e = %.5f\n", L, T,
           m_onsager(T), e_onsager(T));
    printf("barrido,m,e\n");
    for (int b = 0; b <= barridos; b++) {
        if (b % cada == 0) {
            double m, e;
            red.medir(m, e);
            printf("%d,%.6f,%.6f\n", b, m, e);
        }
        if (b < barridos) red.barrer();
    }
    if (argc > 6) {
        std::vector<int8_t> h(red.n);
        CUDA_CHECK(cudaMemcpy(h.data(), red.s, red.n, cudaMemcpyDeviceToHost));
        FILE* f = fopen(argv[6], "wb");
        if (!f) { perror(argv[6]); return 1; }
        fwrite(h.data(), 1, h.size(), f);
        fclose(f);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--sim") return simular(argc, argv);
    std::vector<int> pos;
    for (int a = 1; a < argc; a++) {
        if (std::string(argv[a]) == "--csv") g_csv = true;
        else pos.push_back(atoi(argv[a]));
    }
    g_log2L = pos.empty() ? 12 : pos[0];
    if (g_log2L < 5) { fprintf(stderr, "L tiene que ser al menos 32\n"); return 1; }
    int L = 1 << g_log2L;
    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    int bloques = g_prop.multiProcessorCount * 8;
    if (!g_csv)
        printf("GPU: %s   red de %d x %d   T = %.1f: Onsager |m| = %.4f, e = %.4f\n\n",
               g_prop.name, L, L, T_MEDIR, m_onsager(T_MEDIR), e_onsager(T_MEDIR));

    if (g_log2L <= 10) {
        RedCPU cpu(L, T_MEDIR);
        medir("ising CPU", cpu, false);
    }
    {
        Red red(L, T_MEDIR, bloques);
        red.ordenada();
        red.con_xorwow();
        medir("ising XORWOW (estado)", red, true);
    }
    {
        Red red(L, T_MEDIR, bloques);
        red.ordenada();
        medir("ising Philox (sin estado)", red, true);
    }
    if (!g_csv)
        printf("\nok: |m| y e a menos del 2 %% de la solución exacta de Onsager.\n");
    return 0;
}
