// aleatorios.cu — ICNPG, encuentro 5: números aleatorios en paralelo y Monte Carlo
//
// Estima pi tirando N puntos al azar en el cuadrado [0,1)^2 y contando cuántos caen
// dentro del cuarto de círculo. Compara siete formas de generar los números en la GPU y
// mide cuántos puntos por segundo procesa cada una.
//
// Compilar:  nvcc -O3 -arch=native aleatorios.cu -o aleatorios -lcurand
// Correr:    ./aleatorios [log2N] [--csv]     (por defecto N = 2^26 puntos)
// Perfilar:  nsys profile --stats=true ./aleatorios

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <cuda_runtime.h>
#include <curand.h>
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

#define CURAND_CHECK(call)                                                          \
    do {                                                                            \
        curandStatus_t s_ = (call);                                                 \
        if (s_ != CURAND_STATUS_SUCCESS) {                                          \
            fprintf(stderr, "cuRAND error %d (%s:%d)\n", int(s_), __FILE__, __LINE__); \
            exit(1);                                                                \
        }                                                                           \
    } while (0)

constexpr int BLOCK = 256;
constexpr unsigned long long SEMILLA = 12345ULL;

// ---------------------------------------------------------------------------
// Conteo: cada hilo acumula sus aciertos, el warp los suma con shuffle y un solo
// hilo por warp hace atomicAdd (lo visto en el encuentro 3).
// ---------------------------------------------------------------------------
__device__ void sumar_aciertos(unsigned int mios, unsigned long long* aciertos) {
    for (int d = 16; d > 0; d >>= 1) mios += __shfl_down_sync(0xffffffff, mios, d);
    if ((threadIdx.x & 31) == 0) atomicAdd(aciertos, (unsigned long long)mios);
}

__device__ __forceinline__ unsigned int adentro(float x, float y) {
    return (x * x + y * y < 1.0f) ? 1u : 0u;
}

// ---------------------------------------------------------------------------
// API de host: cuRAND llena un arreglo de 2N floats en memoria global y después un
// kernel lo lee de a pares (x, y). Los números pasan dos veces por la memoria.
// ---------------------------------------------------------------------------
__global__ void contar_arreglo(const float2* __restrict__ xy, long long n,
                               unsigned long long* aciertos) {
    unsigned int mios = 0;
    long long paso = (long long)blockDim.x * gridDim.x;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += paso) {
        float2 p = xy[i];
        mios += adentro(p.x, p.y);
    }
    sumar_aciertos(mios, aciertos);
}

// ---------------------------------------------------------------------------
// API de device: cada hilo tiene su propio generador y produce los números en
// registros, justo donde los usa. Nada pasa por la memoria global.
// ---------------------------------------------------------------------------

// Estado inicializado dentro del mismo kernel. curand_init con subsecuencia = id del
// hilo garantiza secuencias que no se solapan, pero para XORWOW eso implica "saltar"
// id * 2^67 posiciones: caro.
template <typename Estado>
__global__ void pi_device_init(long long n, unsigned long long* aciertos) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    Estado st;
    curand_init(SEMILLA, id, 0, &st);
    unsigned int mios = 0;
    long long paso = (long long)blockDim.x * gridDim.x;
    for (long long i = id; i < n; i += paso) {
        float x = curand_uniform(&st);
        float y = curand_uniform(&st);
        mios += adentro(x, y);
    }
    sumar_aciertos(mios, aciertos);
}

// Estado guardado en memoria global: se inicializa una vez (fuera de la medición) y
// cada lanzamiento lo lee al empezar y lo escribe al terminar. Es el patrón clásico
// cuando el generador se usa en muchos pasos de una simulación.
__global__ void init_estados(curandState* estados) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    curand_init(SEMILLA, id, 0, &estados[id]);
}

__global__ void pi_device_estado(curandState* estados, long long n,
                                 unsigned long long* aciertos) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    curandState st = estados[id];  // a registros
    unsigned int mios = 0;
    long long paso = (long long)blockDim.x * gridDim.x;
    for (long long i = id; i < n; i += paso) {
        float x = curand_uniform(&st);
        float y = curand_uniform(&st);
        mios += adentro(x, y);
    }
    estados[id] = st;  // de vuelta a memoria, para el próximo lanzamiento
    sumar_aciertos(mios, aciertos);
}

// ---------------------------------------------------------------------------
// Sin estado (counter-based): el número aleatorio es una función del par
// (clave, contador). Con clave = semilla y contador = índice del punto, el punto i
// es siempre el mismo, sin importar la grilla ni cuántos hilos haya.
// Cada llamada a Philox da 4 enteros de 32 bits: dos puntos.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float a_uniforme(unsigned int r) {
    return (r >> 8) * (1.0f / 16777216.0f);  // 24 bits -> [0, 1)
}

__global__ void pi_philox_sin_estado(long long n, unsigned long long* aciertos) {
    const uint2 clave = make_uint2((unsigned int)SEMILLA, (unsigned int)(SEMILLA >> 32));
    unsigned int mios = 0;
    long long pares = n / 2;
    long long paso = (long long)blockDim.x * gridDim.x;
    for (long long j = blockIdx.x * (long long)blockDim.x + threadIdx.x; j < pares; j += paso) {
        uint4 ctr = make_uint4((unsigned int)j, (unsigned int)(j >> 32), 0u, 0u);
        uint4 r = curand_Philox4x32_10(ctr, clave);
        mios += adentro(a_uniforme(r.x), a_uniforme(r.y));
        mios += adentro(a_uniforme(r.z), a_uniforme(r.w));
    }
    sumar_aciertos(mios, aciertos);
}

// ---------------------------------------------------------------------------
// Medición (igual que en el encuentro 3): calentamiento y 5 lotes de `reps` lanzamientos.
// ---------------------------------------------------------------------------
static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

template <typename F>
void medir(const char* nombre, F lanzar, const unsigned long long* d_aciertos, long long n,
           int reps = 10, int lotes = 5) {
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

    // Estimación de pi del último lanzamiento y su error en unidades del error
    // estadístico esperado: sigma = 4 sqrt(p (1 - p) / N), con p = pi / 4.
    unsigned long long a = 0;
    CUDA_CHECK(cudaMemcpy(&a, d_aciertos, sizeof(a), cudaMemcpyDeviceToHost));
    double pi_est = 4.0 * double(a) / double(n);
    double p = M_PI / 4.0;
    double sigma = 4.0 * std::sqrt(p * (1.0 - p) / double(n));
    double gps = double(n) / (ms * 1e6);  // giga-puntos por segundo

    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.4f,%.8f,%.2f\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre, ms, sd, mejor, gps, pi_est,
               std::fabs(pi_est - M_PI) / sigma);
    else
        printf("%-28s %9.3f ms %8.2f Gpuntos/s   pi = %.6f  (%+.1f sigma)\n", nombre, ms, gps,
               pi_est, (pi_est - M_PI) / sigma);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

int main(int argc, char** argv) {
    int log2n = 26;
    for (int a = 1; a < argc; a++) {
        if (std::string(argv[a]) == "--csv") g_csv = true;
        else log2n = atoi(argv[a]);
    }
    g_log2n = log2n;
    long long n = 1LL << log2n;  // número de puntos (2N números)

    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (!g_csv)
        printf("GPU: %s  (%d SMs)   N = 2^%d = %lld puntos\n\n", g_prop.name,
               g_prop.multiProcessorCount, log2n, n);

    unsigned long long* d_aciertos;
    CUDA_CHECK(cudaMalloc(&d_aciertos, sizeof(unsigned long long)));
    auto cero = [&] { cudaMemsetAsync(d_aciertos, 0, sizeof(unsigned long long)); };

    int bloques = g_prop.multiProcessorCount * 8;  // grid-stride: pocos bloques
    int hilos = bloques * BLOCK;

    // --- API de host: tres generadores de cuRAND ---------------------------------
    float* d_xy;
    CUDA_CHECK(cudaMalloc(&d_xy, 2 * n * sizeof(float)));
    struct { const char* nombre; curandRngType_t tipo; } host[] = {
        {"host XORWOW", CURAND_RNG_PSEUDO_XORWOW},
        {"host MRG32k3a", CURAND_RNG_PSEUDO_MRG32K3A},
        {"host Philox", CURAND_RNG_PSEUDO_PHILOX4_32_10},
    };
    for (auto& h : host) {
        curandGenerator_t gen;
        CURAND_CHECK(curandCreateGenerator(&gen, h.tipo));
        CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(gen, SEMILLA));
        medir(h.nombre, [&] {
            cero();
            curandGenerateUniform(gen, d_xy, 2 * n);
            contar_arreglo<<<bloques, BLOCK>>>(reinterpret_cast<const float2*>(d_xy), n,
                                               d_aciertos);
        }, d_aciertos, n);
        CURAND_CHECK(curandDestroyGenerator(gen));
    }
    CUDA_CHECK(cudaFree(d_xy));

    // --- API de device ------------------------------------------------------------
    medir("device XORWOW (init)", [&] {
        cero();
        pi_device_init<curandState><<<bloques, BLOCK>>>(n, d_aciertos);
    }, d_aciertos, n);

    curandState* d_estados;
    CUDA_CHECK(cudaMalloc(&d_estados, hilos * sizeof(curandState)));
    init_estados<<<bloques, BLOCK>>>(d_estados);
    CUDA_CHECK(cudaGetLastError());
    medir("device XORWOW (estado)", [&] {
        cero();
        pi_device_estado<<<bloques, BLOCK>>>(d_estados, n, d_aciertos);
    }, d_aciertos, n);
    CUDA_CHECK(cudaFree(d_estados));

    medir("device Philox (init)", [&] {
        cero();
        pi_device_init<curandStatePhilox4_32_10_t><<<bloques, BLOCK>>>(n, d_aciertos);
    }, d_aciertos, n);

    medir("Philox sin estado", [&] {
        cero();
        pi_philox_sin_estado<<<bloques, BLOCK>>>(n, d_aciertos);
    }, d_aciertos, n);

    if (!g_csv)
        printf("\nsigma = error estadístico esperado de un Monte Carlo con N puntos.\n");

    CUDA_CHECK(cudaFree(d_aciertos));
    return 0;
}
