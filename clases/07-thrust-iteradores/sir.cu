// sir.cu — ICNPG, encuentro 7: fancy iterators y un ensamble de ecuaciones diferenciales
//
// Modelo SIR de epidemias para N poblaciones independientes, cada una con su tasa de
// contagio beta_i (la misma tasa de recuperación gamma para todas):
//
//     dS/dt = -beta S I,    dI/dt = beta S I - gamma I,    dR/dt = gamma I
//
// Se integra con Euler explícito, T pasos de tiempo dt, desde S=0.999, I=0.001, R=0.
// Cinco versiones que hacen exactamente la misma cuenta:
//
//   1. estilo NumPy: 5 transform por paso, con un vector temporal
//   2. kernel CUDA:  1 lanzamiento por paso
//   3. for_each sobre zip_iterator: 1 lanzamiento por paso (lo mismo, sin escribir kernel)
//   4. for_each sobre zip_iterator con los T pasos adentro: 1 lanzamiento en total
//   5. la versión 4 en la CPU con el backend OpenMP de Thrust (solo hasta N = 2^22)
//
// Compilar:  nvcc -O3 -arch=native -Xcompiler -fopenmp sir.cu -o sir
// Correr:    ./sir [log2N] [--csv]     (por defecto N = 2^20 poblaciones)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>
#ifdef _OPENMP
#include <omp.h>
#include <thrust/system/omp/execution_policy.h>
#endif

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

using namespace thrust::placeholders;

constexpr float GAMMA = 0.1f;   // tasa de recuperación
constexpr float DT = 0.1f;      // paso de tiempo
constexpr int T = 100;          // pasos por integración (t final = T * DT = 10)
constexpr float S0 = 0.999f, I0 = 0.001f, R0 = 0.0f;

// beta_i repartidos en [0.05, 0.5]: R0 = beta/gamma va de 0.5 a 5.
struct beta_de_i {
    float paso;
    __host__ __device__ float operator()(long long i) const { return 0.05f + paso * float(i); }
};

// ---------------------------------------------------------------------------
// Un paso de Euler para una población. Recibe una tupla de referencias (S, I, R, beta)
// que arma el zip_iterator: escribir en get<0>(t) escribe en S[i].
// ---------------------------------------------------------------------------
struct paso_sir {
    template <typename Tupla>
    __host__ __device__ void operator()(Tupla t) const {
        float S = thrust::get<0>(t), I = thrust::get<1>(t), b = thrust::get<3>(t);
        float contagios = b * S * I;
        thrust::get<0>(t) = S - DT * contagios;
        thrust::get<1>(t) = I + DT * (contagios - GAMMA * I);
        thrust::get<2>(t) = thrust::get<2>(t) + DT * GAMMA * I;
    }
};

// Los T pasos de una población sin salir de los registros: se lee beta, se escribe el
// estado final. Fusión en el tiempo.
struct integrar_sir {
    template <typename Tupla>
    __host__ __device__ void operator()(Tupla t) const {
        float b = thrust::get<3>(t);
        float S = S0, I = I0, R = R0;
        for (int k = 0; k < T; k++) {
            float contagios = b * S * I;
            R += DT * GAMMA * I;
            I += DT * (contagios - GAMMA * I);
            S -= DT * contagios;
        }
        thrust::get<0>(t) = S;
        thrust::get<1>(t) = I;
        thrust::get<2>(t) = R;
    }
};

// El mismo paso como kernel de CUDA, sobre punteros crudos.
__global__ void paso_kernel(float* S, float* I, float* R, const float* beta, long long n) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < n) {
        float s = S[i], in = I[i];
        float contagios = beta[i] * s * in;
        S[i] = s - DT * contagios;
        I[i] = in + DT * (contagios - GAMMA * in);
        R[i] += DT * GAMMA * in;
    }
}

// ---------------------------------------------------------------------------
// Medición y verificación
// ---------------------------------------------------------------------------
static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

// Referencia en doble precisión para una población, con el mismo esquema de Euler.
static void referencia(double b, double& S, double& I, double& R) {
    S = S0; I = I0; R = R0;
    for (int k = 0; k < T; k++) {
        double c = b * S * I;
        R += DT * GAMMA * I;
        I += DT * (c - GAMMA * I);
        S -= DT * c;
    }
}

// Máxima diferencia absoluta con la referencia, en ~1000 poblaciones repartidas.
template <typename VecS>
double error_max(const VecS& S, const VecS& I, const VecS& R, const std::vector<float>& beta) {
    thrust::host_vector<float> hS = S, hI = I, hR = R;
    long long n = (long long)beta.size(), salto = std::max(1LL, n / 1000);
    double e = 0.0;
    for (long long i = 0; i < n; i += salto) {
        double s, in, r;
        referencia(beta[i], s, in, r);
        e = std::max({e, std::fabs(hS[i] - s), std::fabs(hI[i] - in), std::fabs(hR[i] - r)});
    }
    return e;
}

template <typename F, typename E>
void medir(const char* nombre, F integrar, E error, long long n, double bytes, int reps,
           int lotes = 5) {
    typedef std::chrono::steady_clock reloj;
    integrar();  // calentamiento
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double suma = 0.0, suma2 = 0.0, mejor = 1e30;
    for (int l = 0; l < lotes; l++) {
        auto t0 = reloj::now();
        for (int r = 0; r < reps; r++) integrar();
        CUDA_CHECK(cudaDeviceSynchronize());
        double t = std::chrono::duration<double, std::milli>(reloj::now() - t0).count() / reps;
        suma += t;
        suma2 += t * t;
        mejor = std::min(mejor, t);
    }
    double ms = suma / lotes;
    double sd = std::sqrt(std::max(0.0, suma2 / lotes - ms * ms));
    double gps = double(n) * T / (ms * 1e6);  // giga-pasos (población x paso) por segundo
    double gbs = bytes / (ms * 1e6);
    double err = error();
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.4f,%.2f,%.2e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre, ms, sd, mejor, gps, gbs, err);
    else
        printf("%-30s %9.3f ms  %8.2f Gpasos/s  %7.1f GB/s   err %.1e\n", nombre, ms, gps, gbs,
               err);
}

int main(int argc, char** argv) {
    int log2n = (argc > 1) ? atoi(argv[1]) : 20;
    g_csv = (argc > 2) && std::string(argv[2]) == "--csv";
    g_log2n = log2n;
    long long n = 1LL << log2n;

    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (!g_csv)
        printf("GPU: %s   N = 2^%d = %lld poblaciones, T = %d pasos\n\n", g_prop.name, log2n, n, T);

    // beta_i = 0.05 + paso * i, sin un vector de índices: counting_iterator "es" 0, 1, 2, ...
    thrust::device_vector<float> beta(n);
    beta_de_i f{0.45f / float(std::max(1LL, n - 1))};
    thrust::transform(thrust::make_counting_iterator(0LL), thrust::make_counting_iterator(n),
                      beta.begin(), f);
    std::vector<float> hbeta(n);
    thrust::copy(beta.begin(), beta.end(), hbeta.begin());

    thrust::device_vector<float> S(n), I(n), R(n), tmp(n);
    auto ini = thrust::make_zip_iterator(thrust::make_tuple(S.begin(), I.begin(), R.begin(), beta.begin()));
    auto fin = ini + n;
    auto condicion_inicial = [&] {
        thrust::fill(S.begin(), S.end(), S0);
        thrust::fill(I.begin(), I.end(), I0);
        thrust::fill(R.begin(), R.end(), R0);
    };
    auto err_gpu = [&] { return error_max(S, I, R, hbeta); };
    const double f4 = sizeof(float);
    const int reps = 5;

    // 1. Como en NumPy: cada operación es un recorrido completo de la memoria.
    medir("estilo NumPy (5 transform/paso)", [&] {
        condicion_inicial();
        for (int k = 0; k < T; k++) {
            thrust::transform(S.begin(), S.end(), I.begin(), tmp.begin(), _1 * _2);           // S I
            thrust::transform(beta.begin(), beta.end(), tmp.begin(), tmp.begin(), _1 * _2);   // b S I
            thrust::transform(R.begin(), R.end(), I.begin(), R.begin(), _1 + DT * GAMMA * _2);
            thrust::transform(I.begin(), I.end(), tmp.begin(), I.begin(), _1 + DT * (_2 - GAMMA * _1));
            thrust::transform(S.begin(), S.end(), tmp.begin(), S.begin(), _1 - DT * _2);
        }
    }, err_gpu, n, 15.0 * f4 * n * T, reps);

    // 2. Un kernel escrito a mano por paso.
    float* pS = thrust::raw_pointer_cast(S.data());
    float* pI = thrust::raw_pointer_cast(I.data());
    float* pR = thrust::raw_pointer_cast(R.data());
    const float* pb = thrust::raw_pointer_cast(beta.data());
    int bloques = int((n + 255) / 256);
    medir("kernel (1 paso/lanzamiento)", [&] {
        condicion_inicial();
        for (int k = 0; k < T; k++) paso_kernel<<<bloques, 256>>>(pS, pI, pR, pb, n);
    }, err_gpu, n, 7.0 * f4 * n * T, reps);

    // 3. El mismo paso con for_each sobre el zip: Thrust escribe el kernel.
    medir("for_each zip (1 paso/lanz.)", [&] {
        condicion_inicial();
        for (int k = 0; k < T; k++) thrust::for_each(ini, fin, paso_sir());
    }, err_gpu, n, 7.0 * f4 * n * T, reps);

    // 4. Los T pasos dentro de un solo for_each: se lee beta y se escribe S, I, R una vez.
    medir("for_each zip (T pasos/lanz.)", [&] {
        thrust::for_each(ini, fin, integrar_sir());
    }, err_gpu, n, 4.0 * f4 * n, reps);

    // 5. El mismo functor en la CPU.
#ifdef _OPENMP
    if (n <= (1LL << 22)) {
        thrust::host_vector<float> hS(n), hI(n), hR(n), hb(hbeta.begin(), hbeta.end());
        auto hini = thrust::make_zip_iterator(thrust::make_tuple(hS.data(), hI.data(), hR.data(), hb.data()));
        medir("CPU OpenMP (T pasos)", [&] {
            thrust::for_each(thrust::omp::par, hini, hini + n, integrar_sir());
        }, [&] { return error_max(hS, hI, hR, hbeta); }, n, 4.0 * f4 * n, 1, 3);
        if (!g_csv) printf("\n(OpenMP con %d hilos; cambiar con OMP_NUM_THREADS)\n", omp_get_max_threads());
    }
#else
    if (!g_csv) printf("\n(compilado sin -Xcompiler -fopenmp: no hay versión CPU)\n");
#endif
    return 0;
}
