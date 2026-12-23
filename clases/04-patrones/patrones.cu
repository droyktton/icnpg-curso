// patrones.cu — ICNPG, encuentro 4: histograma, scan y compactación
//
// Tres patrones paralelos que aparecen en todos lados, cada uno en versión propia y de
// biblioteca, medidos con el mismo criterio que la reducción:
//
//   Histograma   atómicos en memoria global / histograma privado en compartida / CUB,
//                con datos uniformes y con datos concentrados en una sola caja (contención)
//   Scan         suma prefija en tres pasadas (reducir, escanear las sumas, escanear) /
//                Thrust / CUB (una sola pasada)
//   Compactar    quedarse con los elementos que cumplen una condición: atomicAdd por hilo,
//                atomicAdd por warp (ballot), Thrust copy_if, CUB DeviceSelect
//
// Compilar:  nvcc -O3 -arch=native patrones.cu -o patrones
//            (en Colab con T4: -arch=sm_75; en las RTX 30xx del cluster: -arch=sm_86)
// Correr:    ./patrones [log2N] [--csv]    (por defecto N = 2^26; --csv para barrido.sh)
// Perfilar:  nsys profile --stats=true ./patrones 24

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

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
constexpr int NB = 256;                       // cajas del histograma
constexpr unsigned TODOS = 0xffffffffu;       // máscara: los 32 hilos del warp

// --- Histograma -------------------------------------------------------------------------

__device__ __forceinline__ int caja(float x) { return min(int(x * NB), NB - 1); }

// h1: un atomicAdd en memoria global por elemento. Si muchos hilos apuntan a la misma
//     caja, los atómicos sobre esa dirección se ejecutan de a uno.
__global__ void hist_global(const float* x, int* h, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&h[caja(x[i])], 1);
}

// h2: cada bloque arma su histograma en memoria compartida (atómicos baratos, y la
//     contención queda repartida entre bloques) y al final lo suma al global.
__global__ void hist_shared(const float* x, int* h, int n) {
    __shared__ int hs[NB];
    for (int b = threadIdx.x; b < NB; b += blockDim.x) hs[b] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        atomicAdd(&hs[caja(x[i])], 1);
    __syncthreads();
    for (int b = threadIdx.x; b < NB; b += blockDim.x)
        if (hs[b]) atomicAdd(&h[b], hs[b]);
}

// --- Scan -----------------------------------------------------------------------------

// Scan inclusivo dentro del warp: en el paso k cada hilo suma el valor de 2^k lugares atrás.
__device__ __forceinline__ int scan_warp(int v) {
    int lane = threadIdx.x & 31;
    for (int d = 1; d < 32; d <<= 1) {
        int t = __shfl_up_sync(TODOS, v, d);
        if (lane >= d) v += t;
    }
    return v;
}

// Scan inclusivo del bloque: scan en cada warp, scan de los totales de los warps, y cada
// warp suma lo de los anteriores. Devuelve también el total del bloque.
__device__ int scan_bloque(int v, int& total) {
    __shared__ int sw[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = scan_warp(v);
    if (lane == 31) sw[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < nw) ? sw[lane] : 0;
        sw[lane] = scan_warp(w);
    }
    __syncthreads();
    if (warp > 0) v += sw[warp - 1];
    total = sw[nw - 1];
    __syncthreads();                     // sw se reusa en la llamada siguiente
    return v;
}

__device__ int suma_bloque(int v) {
    int total;
    scan_bloque(v, total);
    return total;
}

// Pasada 1: cada bloque suma su tramo contiguo de x.
__global__ void scan_reducir(const int* x, int* sumas, int n, int tramo) {
    int ini = blockIdx.x * tramo, fin = min(ini + tramo, n);
    int acc = 0;
    for (int i = ini + threadIdx.x; i < fin; i += blockDim.x) acc += x[i];
    acc = suma_bloque(acc);
    if (threadIdx.x == 0) sumas[blockIdx.x] = acc;
}

// Pasada 2: un solo bloque convierte las sumas de los tramos en desplazamientos
// (scan exclusivo). Hay a lo sumo 1024 tramos.
__global__ void scan_sumas(int* sumas, int g) {
    int v = (threadIdx.x < g) ? sumas[threadIdx.x] : 0, total;
    int incl = scan_bloque(v, total);
    if (threadIdx.x < g) sumas[threadIdx.x] = incl - v;
}

// Pasada 3: cada bloque escanea su tramo de a BLOCK elementos, arrastrando la suma de lo
// anterior, y le suma el desplazamiento de su tramo.
__global__ void scan_final(const int* x, int* y, const int* despl, int n, int tramo) {
    int ini = blockIdx.x * tramo, fin = min(ini + tramo, n);
    int acarreo = despl[blockIdx.x];
    for (int base = ini; base < fin; base += blockDim.x) {
        int i = base + threadIdx.x, total;
        int v = (i < fin) ? x[i] : 0;
        int incl = scan_bloque(v, total);
        if (i < fin) y[i] = acarreo + incl;
        acarreo += total;
    }
}

// --- Compactación ---------------------------------------------------------------------

struct Cumple {
    int umbral;
    __host__ __device__ bool operator()(int v) const { return v >= umbral; }
};

// c1: cada hilo que cumple pide un lugar con atomicAdd. El orden de salida es arbitrario.
__global__ void compactar_atomic(const int* x, int* y, int* cuenta, int n, int umbral) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && x[i] >= umbral) y[atomicAdd(cuenta, 1)] = x[i];
}

// c2: el warp vota (ballot), un solo hilo pide lugar para todos los que cumplen, y cada
//     uno calcula su posición contando los votos de los hilos anteriores (popc).
__global__ void compactar_warp(const int* x, int* y, int* cuenta, int n, int umbral) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // todos los hilos llegan al ballot
    int lane = threadIdx.x & 31;
    int v = (i < n) ? x[i] : 0;
    bool cumple = (i < n) && v >= umbral;
    unsigned votos = __ballot_sync(TODOS, cumple);
    if (votos == 0) return;                          // igual para todo el warp
    int lider = __ffs(votos) - 1;
    int base = 0;
    if (lane == lider) base = atomicAdd(cuenta, __popc(votos));
    base = __shfl_sync(TODOS, base, lider);
    if (cumple) y[base + __popc(votos & ((1u << lane) - 1))] = v;
}

// --- Medición -------------------------------------------------------------------------

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

// Calienta, mide lotes de reps llamadas con eventos y verifica. verificar() devuelve la
// cantidad de resultados incorrectos (todo es entero: tiene que dar 0).
template <typename F, typename V>
void medir(const char* nombre, F lanzar, V verificar, double bytes, int reps = 20, int lotes = 5) {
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
    double m = 0, s = 0;
    for (double x : t) m += x;
    m /= t.size();
    for (double x : t) s += (x - m) * (x - m);
    s = std::sqrt(s / (t.size() - 1));
    double tmin = *std::min_element(t.begin(), t.end());
    long long malos = verificar();
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.2f,%lld\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre, m, s, tmin, bytes / m / 1e6, malos);
    else
        printf("%-34s %9.3f ms %8.1f GB/s   %s\n", nombre, m, bytes / m / 1e6,
               malos ? "¡MAL!" : "ok");
    if (malos && !g_csv) printf("%34s %lld resultados incorrectos\n", "", malos);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

int main(int argc, char** argv) {
    g_log2n = (argc > 1) ? atoi(argv[1]) : 26;
    g_csv = (argc > 2) && std::string(argv[2]) == "--csv";
    int n = 1 << g_log2n;
    double b4 = 4.0 * n;                       // bytes de un arreglo de N floats o ints

    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    int sms = g_prop.multiProcessorCount;
    if (!g_csv)
        printf("GPU: %s (%d SMs)   N = 2^%d = %d   (%.0f MB por arreglo)\n", g_prop.name, sms,
               g_log2n, n, b4 / 1e6);

    // Datos. Para el histograma: uniformes en [0,1), y "concentrados": el 90% cae en una
    // sola caja. Para scan y compactación: enteros entre 0 y 9 (las sumas son exactas).
    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::vector<float> xu(n), xc(n);
    std::vector<int> xi(n);
    for (int i = 0; i < n; i++) {
        xu[i] = U(gen);
        xc[i] = (U(gen) < 0.9f) ? 0.5f + 0.001f * U(gen) : U(gen);
        xi[i] = gen() % 10;
    }

    float *d_xu, *d_xc;
    int *d_xi, *d_y, *d_h, *d_cuenta;
    CUDA_CHECK(cudaMalloc(&d_xu, b4));
    CUDA_CHECK(cudaMalloc(&d_xc, b4));
    CUDA_CHECK(cudaMalloc(&d_xi, b4));
    CUDA_CHECK(cudaMalloc(&d_y, b4));
    CUDA_CHECK(cudaMalloc(&d_h, NB * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cuenta, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_xu, xu.data(), b4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xc, xc.data(), b4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xi, xi.data(), b4, cudaMemcpyHostToDevice));

    int bloques = (n + BLOCK - 1) / BLOCK;
    int bloques_gs = 8 * sms;
    void* d_tmp = nullptr;                     // memoria temporal de CUB (la más grande)
    size_t tmp_bytes = 0;

    // ---------------- Histograma ----------------
    if (!g_csv) printf("\nHistograma de %d cajas (GB/s: 4N bytes leídos / tiempo)\n", NB);
    {
        size_t tb = 0;
        CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, tb, d_xu, d_h, NB + 1, 0.0f,
                                                       1.0f, n));
        tmp_bytes = std::max(tmp_bytes, tb);
    }
    {
        size_t tb = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, tb, d_xi, d_y, n));
        tmp_bytes = std::max(tmp_bytes, tb);
        CUDA_CHECK(cub::DeviceSelect::If(nullptr, tb, d_xi, d_y, d_cuenta, n, Cumple{5}));
        tmp_bytes = std::max(tmp_bytes, tb);
    }
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));

    for (int dist = 0; dist < 2; dist++) {
        const std::vector<float>& x = dist ? xc : xu;
        float* d_x = dist ? d_xc : d_xu;
        std::string sufijo = dist ? " (concentrado)" : " (uniforme)";
        std::vector<int> ref(NB, 0);
        for (float v : x) ref[std::min(int(v * NB), NB - 1)]++;
        auto verificar = [&]() {
            std::vector<int> h(NB);
            CUDA_CHECK(cudaMemcpy(h.data(), d_h, NB * sizeof(int), cudaMemcpyDeviceToHost));
            long long malos = 0;
            for (int b = 0; b < NB; b++) malos += (h[b] != ref[b]);
            return malos;
        };
        medir(("hist atomic global" + sufijo).c_str(), [&] {
            CUDA_CHECK(cudaMemsetAsync(d_h, 0, NB * sizeof(int)));
            hist_global<<<bloques, BLOCK>>>(d_x, d_h, n);
        }, verificar, b4);
        medir(("hist privado en shared" + sufijo).c_str(), [&] {
            CUDA_CHECK(cudaMemsetAsync(d_h, 0, NB * sizeof(int)));
            hist_shared<<<bloques_gs, BLOCK>>>(d_x, d_h, n);
        }, verificar, b4);
        medir(("hist CUB" + sufijo).c_str(), [&] {
            size_t tb = tmp_bytes;
            CUDA_CHECK(cub::DeviceHistogram::HistogramEven(d_tmp, tb, d_x, d_h, NB + 1, 0.0f,
                                                           1.0f, n));
        }, verificar, b4);
    }

    // ---------------- Scan ----------------
    if (!g_csv) printf("\nScan inclusivo de enteros (GB/s: 8N bytes, leer y escribir / tiempo)\n");
    std::vector<int> ref_scan(n);
    {
        long long acc = 0;
        for (int i = 0; i < n; i++) ref_scan[i] = int(acc += xi[i]);
    }
    auto verificar_scan = [&]() {
        std::vector<int> y(n);
        CUDA_CHECK(cudaMemcpy(y.data(), d_y, b4, cudaMemcpyDeviceToHost));
        long long malos = 0;
        for (int i = 0; i < n; i++) malos += (y[i] != ref_scan[i]);
        CUDA_CHECK(cudaMemset(d_y, 0, b4));
        return malos;
    };
    int g = std::min(1024, 8 * sms);                          // tramos: a lo sumo 1024
    int tramo = ((n + g - 1) / g + BLOCK - 1) / BLOCK * BLOCK;
    g = (n + tramo - 1) / tramo;
    int* d_sumas;
    CUDA_CHECK(cudaMalloc(&d_sumas, 1024 * sizeof(int)));
    medir("scan propio (3 pasadas)", [&] {
        scan_reducir<<<g, BLOCK>>>(d_xi, d_sumas, n, tramo);
        scan_sumas<<<1, 1024>>>(d_sumas, g);
        scan_final<<<g, BLOCK>>>(d_xi, d_y, d_sumas, n, tramo);
    }, verificar_scan, 2 * b4);
    medir("scan Thrust", [&] {
        thrust::inclusive_scan(thrust::device, d_xi, d_xi + n, d_y);
    }, verificar_scan, 2 * b4);
    medir("scan CUB (1 pasada)", [&] {
        size_t tb = tmp_bytes;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(d_tmp, tb, d_xi, d_y, n));
    }, verificar_scan, 2 * b4);

    // ---------------- Compactación ----------------
    const int umbral = 5;                                     // se queda con ~la mitad
    std::vector<int> ref_comp;
    for (int v : xi)
        if (v >= umbral) ref_comp.push_back(v);
    int m = ref_comp.size();
    long long ref_suma = 0;
    for (int v : ref_comp) ref_suma += v;
    double bc = b4 + 4.0 * m;                                 // leer N, escribir M
    if (!g_csv)
        printf("\nCompactación: quedarse con x >= %d (%d de %d)  (GB/s: 4N + 4M bytes / tiempo)\n",
               umbral, m, n);
    // Con orden: tiene que coincidir elemento a elemento. Sin orden: misma cantidad y
    // misma suma (los valores son los mismos, en otro orden).
    auto verificar_comp = [&](bool ordenado) {
        int c = 0;
        CUDA_CHECK(cudaMemcpy(&c, d_cuenta, sizeof(int), cudaMemcpyDeviceToHost));
        long long malos = std::abs(c - m);
        if (malos == 0) {
            std::vector<int> y(m);
            CUDA_CHECK(cudaMemcpy(y.data(), d_y, size_t(m) * sizeof(int), cudaMemcpyDeviceToHost));
            if (ordenado) {
                for (int i = 0; i < m; i++) malos += (y[i] != ref_comp[i]);
            } else {
                long long s = 0;
                for (int v : y) s += v;
                malos += (s != ref_suma);
            }
        }
        CUDA_CHECK(cudaMemset(d_y, 0, b4));
        return malos;
    };
    medir("compactar atomic por hilo", [&] {
        CUDA_CHECK(cudaMemsetAsync(d_cuenta, 0, sizeof(int)));
        compactar_atomic<<<bloques, BLOCK>>>(d_xi, d_y, d_cuenta, n, umbral);
    }, [&] { return verificar_comp(false); }, bc);
    medir("compactar atomic por warp", [&] {
        CUDA_CHECK(cudaMemsetAsync(d_cuenta, 0, sizeof(int)));
        compactar_warp<<<bloques, BLOCK>>>(d_xi, d_y, d_cuenta, n, umbral);
    }, [&] { return verificar_comp(false); }, bc);
    medir("compactar Thrust copy_if", [&] {
        int* fin = thrust::copy_if(thrust::device, d_xi, d_xi + n, d_y, Cumple{umbral});
        int c = int(fin - d_y);
        CUDA_CHECK(cudaMemcpy(d_cuenta, &c, sizeof(int), cudaMemcpyHostToDevice));
    }, [&] { return verificar_comp(true); }, bc);
    medir("compactar CUB DeviceSelect", [&] {
        size_t tb = tmp_bytes;
        CUDA_CHECK(cub::DeviceSelect::If(d_tmp, tb, d_xi, d_y, d_cuenta, n, Cumple{umbral}));
    }, [&] { return verificar_comp(true); }, bc);

    // Referencia práctica: copiar N ints dentro de la GPU (lee y escribe: 8N bytes).
    if (!g_csv) printf("\n");
    medir("ref memcpy D2D", [&] {
        CUDA_CHECK(cudaMemcpyAsync(d_y, d_xi, b4, cudaMemcpyDeviceToDevice));
    }, [] { return 0LL; }, 2 * b4);

    if (!g_csv) printf("\nEl pico teórico de la memoria lo da ./propiedades (encuentro 1).\n");

    CUDA_CHECK(cudaFree(d_tmp));
    CUDA_CHECK(cudaFree(d_sumas));
    CUDA_CHECK(cudaFree(d_xu));
    CUDA_CHECK(cudaFree(d_xc));
    CUDA_CHECK(cudaFree(d_xi));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_h));
    CUDA_CHECK(cudaFree(d_cuenta));
    return 0;
}
