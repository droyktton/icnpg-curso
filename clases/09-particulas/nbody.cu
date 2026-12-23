// nbody.cu — ICNPG, encuentro 9: N cuerpos con todos los pares
//
// Aceleración gravitatoria de N cuerpos, cada uno contra todos (con suavizado eps):
//
//     a_i = sum_j  m_j (r_j - r_i) / (|r_j - r_i|² + eps²)^(3/2)
//
// Son N² interacciones de ~20 FLOPs: con N grande, la cuenta está limitada por el cómputo
// (cada posición leída se usa N veces). Las versiones siguen los pasos de mini-nbody de
// Mark Harris (github.com/harrism/mini-nbody):
//
//   nbody CPU (1 hilo)        referencia serial, solo para N <= 2^14
//   nbody 1 AoS               el port directo: un arreglo de structs {x,y,z,vx,vy,vz,m};
//                             cada hilo recorre todos los j en la memoria global
//   nbody 2 float4            posiciones y masa en un float4, aparte de las velocidades:
//                             una carga de 16 bytes en lugar de cuatro de 4, y la caché no
//                             se llena de velocidades (el paso "SoA" de mini-nbody)
//   (paso 3: compilar con -ftz=true -DFTZ: los denormales se redondean a 0 y rsqrtf
//    necesita menos instrucciones; las versiones se llaman "... ftz")
//   nbody 4 shared            el bloque carga un "tile" de posiciones en memoria compartida
//                             y todos sus hilos lo usan (GPU Gems 3, cap. 31)
//   nbody 5 shared unroll     lo mismo, desenrollando el lazo interno
//
// Se verifica contra la CPU en double, en los primeros 64 cuerpos.
//
// Compilar:  nvcc -O3 -arch=native nbody.cu -o nbody
//            nvcc -O3 -arch=native -ftz=true -DFTZ nbody.cu -o nbody_ftz      (paso 3)
// Ver el código de máquina:  cuobjdump -sass nbody | grep -E "Function|LDG|MUFU"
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

// v1: el port directo, con un arreglo de structs (AoS) como en el código serial.
struct Cuerpo { float x, y, z, vx, vy, vz, m; };

__global__ void acel_aos(const Cuerpo* c, float3* acel, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 pi = make_float4(c[i].x, c[i].y, c[i].z, c[i].m);
    float3 a = make_float3(0, 0, 0);
    for (int j = 0; j < n; j++)                   // cuatro cargas de 4 bytes por cuerpo
        a = interaccion(pi, make_float4(c[j].x, c[j].y, c[j].z, c[j].m), a);
    acel[i] = a;
}

// v2: posición y masa en un float4 (una carga de 16 bytes); todo el resto igual.
__global__ void acel_global(const float4* pos, float3* acel, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 pi = pos[i];
    float3 a = make_float3(0, 0, 0);
    for (int j = 0; j < n; j++) a = interaccion(pi, pos[j], a);
    acel[i] = a;
}

// v4: de a tiles de blockDim cuerpos. Cada hilo carga uno a la memoria compartida y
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

#ifdef FTZ
    const std::string suf = " ftz";
#else
    const std::string suf = "";
#endif
    std::vector<Cuerpo> hc(n);
    for (int i = 0; i < n; i++) hc[i] = {h[i].x, h[i].y, h[i].z, 0, 0, 0, h[i].w};
    Cuerpo* dc;
    CUDA_CHECK(cudaMalloc(&dc, n * sizeof(Cuerpo)));
    CUDA_CHECK(cudaMemcpy(dc, hc.data(), n * sizeof(Cuerpo), cudaMemcpyHostToDevice));

    auto t = medir([&] { acel_aos<<<grid, BLOCK>>>(dc, dacel, n); });
    reportar(("nbody 1 AoS" + suf).c_str(), t, inter, traer());
    t = medir([&] { acel_global<<<grid, BLOCK>>>(dpos, dacel, n); });
    reportar(("nbody 2 float4" + suf).c_str(), t, inter, traer());
    t = medir([&] { acel_shared<1><<<grid, BLOCK>>>(dpos, dacel, n); });
    reportar(("nbody 4 shared" + suf).c_str(), t, inter, traer());
    t = medir([&] { acel_shared<8><<<grid, BLOCK>>>(dpos, dacel, n); });
    reportar(("nbody 5 shared unroll" + suf).c_str(), t, inter, traer());
    CUDA_CHECK(cudaFree(dc));

    if (!g_csv)
        printf("\nGFLOP/s con %g FLOPs por interacción; el pico FP32 lo da ./propiedades (encuentro 1).\n",
               FLOPS_POR_INTERACCION);
    CUDA_CHECK(cudaFree(dpos));
    CUDA_CHECK(cudaFree(dacel));
    return 0;
}
