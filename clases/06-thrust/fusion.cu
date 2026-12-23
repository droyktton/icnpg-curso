// fusion.cu — ICNPG, encuentro 6: Thrust y fusión de operaciones
//
// Dados dos vectores x, y de N floats calcula
//
//         S = sum(z) / sqrt(sum(z^2)),    z = x + y
//
// con cuatro programas Thrust que hacen la misma cuenta pero recorren la memoria
// distinta cantidad de veces, y con el mismo código en la CPU (backends cpp y omp).
// El mínimo indispensable es leer x e y una vez: 8 bytes por elemento. Contra eso se
// calcula el "ancho de banda útil" de cada versión.
//
// Compilar:  nvcc -O3 -arch=native -Xcompiler -fopenmp fusion.cu -o fusion
//            (sin -Xcompiler -fopenmp también compila, pero sin la versión OpenMP)
// Correr:    ./fusion [log2N] [--csv]     (por defecto N = 2^26)
// Perfilar:  nsys profile --stats=true ./fusion 24     (¿cuántos kernels lanza cada versión?)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/system/cpp/execution_policy.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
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

using namespace thrust::placeholders;  // _1, _2: funciones anónimas cortas

typedef thrust::tuple<float, float> par;  // (z, z^2)

// ---------------------------------------------------------------------------
// Las operaciones, como functores: structs con operator(). Valen en host y device.
// ---------------------------------------------------------------------------
struct cuadrado {
    __host__ __device__ float operator()(float z) const { return z * z; }
};

// Recibe un elemento del zip_iterator, la tupla (x_i, y_i), y devuelve z_i.
struct suma_xy {
    __host__ __device__ float operator()(const thrust::tuple<float, float>& t) const {
        return thrust::get<0>(t) + thrust::get<1>(t);
    }
};

struct suma_xy_al_cuadrado {
    __host__ __device__ float operator()(const thrust::tuple<float, float>& t) const {
        float z = thrust::get<0>(t) + thrust::get<1>(t);
        return z * z;
    }
};

// Una sola pasada: de (x_i, y_i) a (z_i, z_i^2) ...
struct z_y_z2 {
    __host__ __device__ par operator()(const thrust::tuple<float, float>& t) const {
        float z = thrust::get<0>(t) + thrust::get<1>(t);
        return par(z, z * z);
    }
};

// ... y se suman las tuplas componente a componente. Es asociativa: vale para reduce.
struct suma_pares {
    __host__ __device__ par operator()(const par& a, const par& b) const {
        return par(thrust::get<0>(a) + thrust::get<0>(b), thrust::get<1>(a) + thrust::get<1>(b));
    }
};

// ---------------------------------------------------------------------------
// Las versiones. Todas devuelven S. Los iteradores son genéricos: la misma función
// sirve para device_vector (GPU) y para punteros de host con otra política de ejecución.
// ---------------------------------------------------------------------------

// 4 pasadas y 2 vectores temporales, como se escribiría con NumPy:
//   z = x + y;  zz = z * z;  S = sum(z) / sqrt(sum(zz))
float cuatro_pasadas(const thrust::device_vector<float>& x, const thrust::device_vector<float>& y,
                     thrust::device_vector<float>& z, thrust::device_vector<float>& zz) {
    thrust::transform(x.begin(), x.end(), y.begin(), z.begin(), _1 + _2);  // lee 2, escribe 1
    thrust::transform(z.begin(), z.end(), zz.begin(), _1 * _1);             // lee 1, escribe 1
    float sz = thrust::reduce(z.begin(), z.end());                         // lee 1
    float szz = thrust::reduce(zz.begin(), zz.end());                      // lee 1
    return sz / std::sqrt(szz);                                            // total: 7 floats
}

// 3 pasadas: transform_reduce eleva al cuadrado "al vuelo", sin guardar zz.
float tres_pasadas(const thrust::device_vector<float>& x, const thrust::device_vector<float>& y,
                   thrust::device_vector<float>& z) {
    thrust::transform(x.begin(), x.end(), y.begin(), z.begin(), _1 + _2);  // lee 2, escribe 1
    float szz = thrust::transform_reduce(z.begin(), z.end(), cuadrado(), 0.0f,
                                         thrust::plus<float>());           // lee 1
    float sz = thrust::reduce(z.begin(), z.end());                         // lee 1
    return sz / std::sqrt(szz);                                            // total: 5 floats
}

// 2 pasadas, sin temporales: zip_iterator presenta (x_i, y_i) como un solo elemento.
template <typename Politica, typename It>
float dos_pasadas(const Politica& pol, It x, It y, long long n) {
    auto ini = thrust::make_zip_iterator(thrust::make_tuple(x, y));
    auto fin = ini + n;
    float sz = thrust::transform_reduce(pol, ini, fin, suma_xy(), 0.0f, thrust::plus<float>());
    float szz = thrust::transform_reduce(pol, ini, fin, suma_xy_al_cuadrado(), 0.0f,
                                         thrust::plus<float>());
    return sz / std::sqrt(szz);                                            // total: 4 floats
}

// 1 pasada: las dos sumas a la vez, reduciendo tuplas.
template <typename Politica, typename It>
float una_pasada(const Politica& pol, It x, It y, long long n) {
    auto ini = thrust::make_zip_iterator(thrust::make_tuple(x, y));
    par s = thrust::transform_reduce(pol, ini, ini + n, z_y_z2(), par(0.0f, 0.0f), suma_pares());
    return thrust::get<0>(s) / std::sqrt(thrust::get<1>(s));               // total: 2 floats
}

// ---------------------------------------------------------------------------
// Medición: calentamiento y `lotes` lotes de `reps` llamadas, con reloj de host.
// Todas las versiones devuelven un número al host, así que cada llamada termina
// cuando termina la GPU: no hace falta sincronizar aparte.
// ---------------------------------------------------------------------------
static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

template <typename F>
void medir(const char* nombre, F calcular, double exacto, double bytes, int reps, int lotes = 5) {
    typedef std::chrono::steady_clock reloj;
    float S = calcular();  // calentamiento
    double suma = 0.0, suma2 = 0.0, mejor = 1e30;
    for (int l = 0; l < lotes; l++) {
        auto t0 = reloj::now();
        for (int r = 0; r < reps; r++) S = calcular();
        CUDA_CHECK(cudaDeviceSynchronize());
        double t = std::chrono::duration<double, std::milli>(reloj::now() - t0).count() / reps;
        suma += t;
        suma2 += t * t;
        mejor = std::min(mejor, t);
    }
    double ms = suma / lotes;
    double sd = std::sqrt(std::max(0.0, suma2 / lotes - ms * ms));
    double gbs = bytes / (ms * 1e6);
    double err = std::fabs(S - exacto) / exacto;
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.2f,%.2e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre, ms, sd, mejor, gbs, err);
    else
        printf("%-30s %9.3f ms  %8.1f GB/s útiles   S = %.6e  (err rel %.1e)\n", nombre, ms, gbs,
               S, err);
}

int main(int argc, char** argv) {
    int log2n = (argc > 1) ? atoi(argv[1]) : 26;
    g_csv = (argc > 2) && std::string(argv[2]) == "--csv";
    g_log2n = log2n;
    long long n = 1LL << log2n;

    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (!g_csv) printf("GPU: %s   N = 2^%d = %lld\n\n", g_prop.name, log2n, n);

    // Datos en el host, y el resultado exacto en doble precisión para comparar.
    thrust::host_vector<float> hx(n), hy(n);
    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    double sz = 0.0, szz = 0.0;
    for (long long i = 0; i < n; i++) {
        hx[i] = u(gen);
        hy[i] = u(gen);
        double z = double(hx[i]) + double(hy[i]);
        sz += z;
        szz += z * z;
    }
    const double exacto = sz / std::sqrt(szz);

    // A la GPU: asignar un device_vector desde un host_vector copia los datos.
    thrust::device_vector<float> x = hx, y = hy;
    thrust::device_vector<float> z(n), zz(n);  // temporales de las versiones ingenuas

    const double util = 2.0 * n * sizeof(float);  // leer x e y una vez
    const int reps = 20;

    medir("4 pasadas (z y zz)", [&] { return cuatro_pasadas(x, y, z, zz); }, exacto, util, reps);
    medir("3 pasadas (z)", [&] { return tres_pasadas(x, y, z); }, exacto, util, reps);
    medir("2 pasadas (zip)", [&] { return dos_pasadas(thrust::device, x.begin(), y.begin(), n); },
          exacto, util, reps);
    medir("1 pasada (zip + tupla)",
          [&] { return una_pasada(thrust::device, x.begin(), y.begin(), n); }, exacto, util, reps);

    // Referencia: copiar x a z mueve los mismos 8 bytes por elemento (lee 4, escribe 4).
    medir("ref copia D2D", [&] {
        thrust::copy(x.begin(), x.end(), z.begin());
        return float(exacto);
    }, exacto, util, reps);

    // El mismo código de una pasada, en la CPU, sobre los datos de host.
    const float* px = thrust::raw_pointer_cast(hx.data());
    const float* py = thrust::raw_pointer_cast(hy.data());
    const int reps_cpu = (n >= (1LL << 24)) ? 1 : 5;
    medir("CPU serial (cpp)", [&] { return una_pasada(thrust::cpp::par, px, py, n); }, exacto,
          util, reps_cpu, 3);
#ifdef _OPENMP
    medir("CPU OpenMP (omp)", [&] { return una_pasada(thrust::omp::par, px, py, n); }, exacto,
          util, reps_cpu, 3);
    if (!g_csv) printf("\n(OpenMP con %d hilos; cambiar con OMP_NUM_THREADS)\n", omp_get_max_threads());
#else
    if (!g_csv) printf("\n(compilado sin -Xcompiler -fopenmp: no hay versión OpenMP)\n");
#endif
    return 0;
}
