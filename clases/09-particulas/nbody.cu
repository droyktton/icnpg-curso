// nbody.cu — ICNPG, encuentro 9: N cuerpos con todos los pares
//
// Aceleración gravitatoria de N cuerpos, cada uno contra todos (con suavizado eps):
//
//     a_i = sum_j  m_j (r_j - r_i) / (|r_j - r_i|² + eps²)^(3/2)
//
// Son N² interacciones de ~20 FLOPs: con N grande, la cuenta está limitada por el cómputo
// (cada posición leída se usa N veces). Versiones:
//
//   nbody CPU (1 hilo)      referencia serial, solo para N <= 2^14
//   nbody global            un hilo por cuerpo, recorre todos los j leyendo de la memoria
//                           global (la caché L1/L2 ayuda, pero cada bloque lee todo)
//   nbody shared            el bloque carga un "tile" de posiciones en memoria compartida
//                           y todos sus hilos lo usan (GPU Gems 3, cap. 31)
//   nbody shared unroll     lo mismo, desenrollando el lazo interno
//
// Se verifica contra la CPU en double, en los primeros 64 cuerpos.
//
// La progresión es la de mini-nbody de Mark Harris (github.com/harrism/mini-nbody), que
// además prueba estructura de arreglos (SoA) y -ftz=true.
//
// Compilar:  nvcc -O3 -arch=native nbody.cu -o nbody
// Correr:    ./nbody [log2N] [--csv]    (por defecto N = 2^15)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include <chrono>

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

constexpr int BLOCK = 256;
constexpr float EPS2 = 1e-4f;                 // suavizado al cuadrado
constexpr double FLOPS_POR_INTERACCION = 20;  // la convención usual

// La interacción de i con j: 3 restas, 6 para r² + eps², rsqrt, 2 para el cubo, 1 por la
// masa, 3 fma para acumular. (pos.w es la masa)
__device__ __forceinline__ float3 interaccion(float4 pi, float4 pj, float3 a) {
    float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
    float r2 = dx * dx + dy * dy + dz * dz + EPS2;
    float inv = rsqrtf(r2);
    float s = pj.w * inv * inv * inv;
    a.x += dx * s;
    a.y += dy * s;
    a.z += dz * s;
    return a;
}

// v1: cada hilo recorre todos los cuerpos en la memoria global.
__global__ void acel_global(const float4* pos, float3* acel, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 pi = pos[i];
    float3 a = make_float3(0, 0, 0);
    for (int j = 0; j < n; j++) a = interaccion(pi, pos[j], a);
    acel[i] = a;
}

// v2: de a tiles de blockDim cuerpos. Cada hilo carga uno a la memoria compartida y
// después todos los hilos del bloque usan los blockDim cuerpos del tile.
template <int UNROLL>
__global__ void acel_shared(const float4* pos, float3* acel, int n) {
    __shared__ float4 tile[BLOCK];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 pi = (i < n) ? pos[i] : make_float4(0, 0, 0, 0);
    float3 a = make_float3(0, 0, 0);
    for (int base = 0; base < n; base += BLOCK) {
        int j = base + threadIdx.x;
        tile[threadIdx.x] = (j < n) ? pos[j] : make_float4(0, 0, 0, 0);   // masa 0: no suma
        __syncthreads();
#pragma unroll UNROLL
        for (int k = 0; k < BLOCK; k++) a = interaccion(pi, tile[k], a);
        __syncthreads();
    }
    if (i < n) acel[i] = a;
}

void acel_cpu(const std::vector<float4>& p, std::vector<float3>& a, int n, int hasta) {
    for (int i = 0; i < hasta; i++) {
        float ax = 0, ay = 0, az = 0;
        for (int j = 0; j < n; j++) {
            float dx = p[j].x - p[i].x, dy = p[j].y - p[i].y, dz = p[j].z - p[i].z;
            float r2 = dx * dx + dy * dy + dz * dz + EPS2;
            float inv = 1.0f / std::sqrt(r2);
            float s = p[j].w * inv * inv * inv;
            ax += dx * s; ay += dy * s; az += dz * s;
        }
        a[i] = make_float3(ax, ay, az);
    }
}

// --- Medición -------------------------------------------------------------------------

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

void reportar(const char* nombre, const std::vector<double>& t, double inter, double err) {
    double m = 0, s = 0;
    for (double x : t) m += x;
    m /= t.size();
    for (double x : t) s += (x - m) * (x - m);
    s = std::sqrt(s / std::max<size_t>(1, t.size() - 1));
    double tmin = *std::min_element(t.begin(), t.end());
    double ginter = inter / m / 1e6;
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.3f,%.2e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre, m, s, tmin, ginter, err);
    else
        printf("%-22s %10.3f ms %8.1f Ginter/s %8.0f GFLOP/s   err %.1e %s\n", nombre, m, ginter,
               ginter * FLOPS_POR_INTERACCION, err, err < 1e-3 ? "ok" : "¡MAL!");
}

template <typename F>
std::vector<double> medir(F lanzar, int lotes = 5) {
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
    int reps = std::max(1, std::min(100, int(50 / std::max(ms, 1e-3f))));
    std::vector<double> t;
    for (int l = 0; l < lotes; l++) {
        CUDA_CHECK(cudaEventRecord(t0));
        for (int r = 0; r < reps; r++) lanzar();
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        t.push_back(ms / reps);
    }
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return t;
}

int main(int argc, char** argv) {
    std::vector<int> pos_args;
    for (int a = 1; a < argc; a++) {
        if (std::string(argv[a]) == "--csv") g_csv = true;
        else pos_args.push_back(atoi(argv[a]));
    }
    g_log2n = pos_args.empty() ? 15 : pos_args[0];
    int n = 1 << g_log2n;
    double inter = double(n) * n;
    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (!g_csv)
        printf("GPU: %s   N = 2^%d = %d cuerpos   (%.2e interacciones por paso)\n\n",
               g_prop.name, g_log2n, n, inter);

    // Cuerpos al azar en una esfera de radio 1, masa total 1.
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<float4> h(n);
    for (int i = 0; i < n; i++) {
        float x, y, z;
        do { x = U(gen); y = U(gen); z = U(gen); } while (x * x + y * y + z * z > 1);
        h[i] = make_float4(x, y, z, 1.0f / n);
    }

    // Referencia en double para los primeros 64.
    const int NREF = std::min(n, 64);
    std::vector<double> ref(3 * NREF);
    double amax = 0;
    for (int i = 0; i < NREF; i++) {
        double ax = 0, ay = 0, az = 0;
        for (int j = 0; j < n; j++) {
            double dx = (double)h[j].x - h[i].x, dy = (double)h[j].y - h[i].y, dz = (double)h[j].z - h[i].z;
            double r2 = dx * dx + dy * dy + dz * dz + EPS2;
            double s = h[j].w / (r2 * std::sqrt(r2));
            ax += dx * s; ay += dy * s; az += dz * s;
        }
        ref[3 * i] = ax; ref[3 * i + 1] = ay; ref[3 * i + 2] = az;
        amax = std::max({amax, std::fabs(ax), std::fabs(ay), std::fabs(az)});
    }
    auto error = [&](const std::vector<float3>& a) {
        double e = 0;
        for (int i = 0; i < NREF; i++)
            e = std::max({e, std::fabs(a[i].x - ref[3 * i]), std::fabs(a[i].y - ref[3 * i + 1]),
                          std::fabs(a[i].z - ref[3 * i + 2])});
        return e / amax;
    };

    std::vector<float3> ha(n);
    if (n <= (1 << 14)) {
        std::vector<double> t;
        for (int l = 0; l < 3; l++) {
            auto t0 = std::chrono::steady_clock::now();
            acel_cpu(h, ha, n, n);
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        reportar("nbody CPU (1 hilo)", t, inter, error(ha));
    }

    float4* dpos;
    float3* dacel;
    CUDA_CHECK(cudaMalloc(&dpos, n * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&dacel, n * sizeof(float3)));
    CUDA_CHECK(cudaMemcpy(dpos, h.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    int grid = (n + BLOCK - 1) / BLOCK;
    auto traer = [&] {
        CUDA_CHECK(cudaMemcpy(ha.data(), dacel, n * sizeof(float3), cudaMemcpyDeviceToHost));
        return error(ha);
    };

    auto t = medir([&] { acel_global<<<grid, BLOCK>>>(dpos, dacel, n); });
    reportar("nbody global", t, inter, traer());
    t = medir([&] { acel_shared<1><<<grid, BLOCK>>>(dpos, dacel, n); });
    reportar("nbody shared", t, inter, traer());
    t = medir([&] { acel_shared<8><<<grid, BLOCK>>>(dpos, dacel, n); });
    reportar("nbody shared unroll", t, inter, traer());

    if (!g_csv)
        printf("\nGFLOP/s con %g FLOPs por interacción; el pico FP32 lo da ./propiedades (clase 1).\n",
               FLOPS_POR_INTERACCION);
    CUDA_CHECK(cudaFree(dpos));
    CUDA_CHECK(cudaFree(dacel));
    return 0;
}
