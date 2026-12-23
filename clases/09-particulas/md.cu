// md.cu — ICNPG, encuentro 9: dinámica molecular de Lennard-Jones con listas de celdas
//
// N partículas en una caja periódica de lado L (densidad rho = 0.8, unidades de LJ), con
// el potencial U(r) = 4 (r^-12 - r^-6) cortado en rc = 2.5. Cada partícula interactúa
// solo con las que están a menos de rc: unas 4/3 pi rc³ rho ≈ 50 vecinas, no N.
//
//   md todos los pares      un hilo por partícula, recorre las N (con corte): O(N²).
//                           Solo para N <= 2^17.
//   md celdas: armar        la caja se divide en celdas de lado >= rc. Se calcula la celda
//                           de cada partícula, se ordenan las partículas por celda (CUB,
//                           encuentro 4) y se marca dónde empieza y termina cada celda
//   md celdas: fuerzas      cada hilo recorre solo las 27 celdas vecinas: O(N)
//   md celdas: total        armar + fuerzas: lo que cuesta un paso
//
// La tasa es en millones de partículas-paso por segundo (N / tiempo de un paso).
// Se verifica contra la fuerza exacta (todos los pares) en las primeras 256 partículas.
//
// Además, un modo de simulación con termostato de Langevin (integrador BAOAB):
//
//     ./md --sim [log2N] [pasos] [T] [gamma]       (gamma = 0: energía constante)
//
// imprime paso, energía potencial, cinética y total por partícula, y temperatura.
//
// Compilar:  nvcc -O3 -arch=native md.cu -o md
// Correr:    ./md [log2N] [--csv]     (por defecto N = 2^16)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cub/cub.cuh>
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

constexpr int BLOCK = 128;
constexpr float RC = 2.5f, RC2 = RC * RC;
constexpr float RHO = 0.8f;
constexpr int NMUESTRA = 256;

struct Caja {
    float L;     // lado
    int nc;      // celdas por lado
    float lc;    // lado de una celda (>= RC)
};

__device__ __forceinline__ float imagen(float d, float L) { return d - L * rintf(d / L); }

// Fuerza de j sobre i (d = r_i - r_j, imagen mínima) y media energía del par, con el
// potencial desplazado para que valga 0 en el corte.
__device__ __forceinline__ void par_lj(float dx, float dy, float dz, float4& f) {
    float r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < RC2) {
        const float irc6 = 1.0f / (RC2 * RC2 * RC2);
        float i2 = 1.0f / r2, i6 = i2 * i2 * i2;
        float s = 24.0f * i2 * i6 * (2.0f * i6 - 1.0f);
        f.x += s * dx; f.y += s * dy; f.z += s * dz;
        f.w += 2.0f * (i6 * (i6 - 1.0f) - irc6 * (irc6 - 1.0f));   // la mitad de 4(...)
    }
}

// --- Todos los pares ------------------------------------------------------------------

__global__ void fuerza_todos(const float4* p, float4* f, int n, int hasta, float L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hasta) return;
    float4 pi = p[i], fi = make_float4(0, 0, 0, 0);
    for (int j = 0; j < n; j++) {
        if (j == i) continue;
        float4 pj = p[j];
        par_lj(imagen(pi.x - pj.x, L), imagen(pi.y - pj.y, L), imagen(pi.z - pj.z, L), fi);
    }
    f[i] = fi;
}

// --- Listas de celdas -----------------------------------------------------------------

__device__ __forceinline__ int celda_de(float4 p, Caja c) {
    int cx = min(int(p.x / c.lc), c.nc - 1);
    int cy = min(int(p.y / c.lc), c.nc - 1);
    int cz = min(int(p.z / c.lc), c.nc - 1);
    return (cz * c.nc + cy) * c.nc + cx;
}

__global__ void calcular_celdas(const float4* p, int* celda, int* idx, int n, Caja c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { celda[i] = celda_de(p[i], c); idx[i] = i; }
}

// Copia en el orden de las celdas (las vecinas quedan cerca en la memoria). v puede ser nulo.
__global__ void reordenar(const float4* p, const float4* v, float4* ps, float4* vs,
                          const int* idx, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) {
        ps[k] = p[idx[k]];
        if (v) vs[k] = v[idx[k]];
    }
}

// Con las celdas ordenadas: dónde empieza y termina cada una (las vacías quedan en -1).
__global__ void limites(const int* celda, int* ini, int* fin, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    int c = celda[k];
    if (k == 0 || celda[k - 1] != c) ini[c] = k;
    if (k == n - 1 || celda[k + 1] != c) fin[c] = k + 1;
}

__global__ void fuerza_celdas(const float4* ps, const int* celda, const int* ini,
                              const int* fin, float4* f, int n, Caja c) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    float4 pk = ps[k], fk = make_float4(0, 0, 0, 0);
    int cc = celda[k];
    int cx = cc % c.nc, cy = (cc / c.nc) % c.nc, cz = cc / (c.nc * c.nc);
    for (int dz = -1; dz <= 1; dz++)
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                int v = (((cz + dz + c.nc) % c.nc) * c.nc + (cy + dy + c.nc) % c.nc) * c.nc +
                        (cx + dx + c.nc) % c.nc;
                int a = ini[v];
                if (a < 0) continue;                       // celda vacía
                for (int j = a; j < fin[v]; j++) {
                    if (j == k) continue;
                    float4 pj = ps[j];
                    par_lj(imagen(pk.x - pj.x, c.L), imagen(pk.y - pj.y, c.L),
                           imagen(pk.z - pj.z, c.L), fk);
                }
            }
    f[k] = fk;
}

// Todo lo necesario para armar las celdas, reservado una vez.
struct Celdas {
    Caja c;
    int n, ncel, bits;
    int *celda, *celda_ord, *idx, *idx_ord, *ini, *fin;
    void* tmp = nullptr;
    size_t tmp_bytes = 0;

    Celdas(int n_, Caja c_) : c(c_), n(n_) {
        ncel = c.nc * c.nc * c.nc;
        bits = 1;
        while ((1 << bits) < ncel) bits++;
        CUDA_CHECK(cudaMalloc(&celda, n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&celda_ord, n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&idx, n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&idx_ord, n * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&ini, ncel * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&fin, ncel * sizeof(int)));
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(tmp, tmp_bytes, celda, celda_ord, idx,
                                                   idx_ord, n, 0, bits));
        CUDA_CHECK(cudaMalloc(&tmp, tmp_bytes));
    }
    // Ordena p (y v, si no es nulo) por celda en ps (y vs).
    void armar(const float4* p, const float4* v, float4* ps, float4* vs) {
        int g = (n + BLOCK - 1) / BLOCK;
        calcular_celdas<<<g, BLOCK>>>(p, celda, idx, n, c);
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(tmp, tmp_bytes, celda, celda_ord, idx,
                                                   idx_ord, n, 0, bits));
        reordenar<<<g, BLOCK>>>(p, v, ps, vs, idx_ord, n);
        CUDA_CHECK(cudaMemsetAsync(ini, 0xff, ncel * sizeof(int)));   // -1
        limites<<<g, BLOCK>>>(celda_ord, ini, fin, n);
    }
    void fuerzas(const float4* ps, float4* f) {
        int g = (n + BLOCK - 1) / BLOCK;
        fuerza_celdas<<<g, BLOCK>>>(ps, celda_ord, ini, fin, f, n, c);
    }
    ~Celdas() {
        cudaFree(celda); cudaFree(celda_ord); cudaFree(idx); cudaFree(idx_ord);
        cudaFree(ini); cudaFree(fin); cudaFree(tmp);
    }
};

// --- Condición inicial ----------------------------------------------------------------

Caja crear_caja(int n) {
    Caja c;
    c.L = std::cbrt(n / RHO);
    c.nc = std::max(3, int(c.L / RC));
    c.lc = c.L / c.nc;
    if (c.lc < RC) { fprintf(stderr, "Caja demasiado chica para celdas de lado >= rc\n"); exit(1); }
    return c;
}

// Red cúbica simple con los primeros n sitios: ninguna partícula queda superpuesta.
std::vector<float4> red_cubica(int n, float L) {
    int m = (int)std::ceil(std::cbrt((double)n));
    float a = L / m;
    std::vector<float4> p(n);
    for (int i = 0; i < n; i++)
        p[i] = make_float4((i % m + 0.5f) * a, (i / m % m + 0.5f) * a, (i / (m * m) + 0.5f) * a, 0);
    return p;
}

// --- Medición -------------------------------------------------------------------------

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

template <typename F>
void medir(const char* nombre, F lanzar, int n, double err) {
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
    int reps = std::max(1, std::min(200, int(50 / std::max(ms, 1e-3f))));
    std::vector<double> t;
    for (int l = 0; l < 5; l++) {
        CUDA_CHECK(cudaEventRecord(t0));
        for (int r = 0; r < reps; r++) lanzar();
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
    double tasa = n / m / 1e3;                  // millones de partículas-paso por segundo
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.3f,%.2e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre, m, s, tmin, tasa, err);
    else if (err >= 0)
        printf("%-22s %9.3f ms %9.1f Mpart·paso/s   err %.1e %s\n", nombre, m, tasa, err,
               err < 1e-3 ? "ok" : "¡MAL!");
    else
        printf("%-22s %9.3f ms %9.1f Mpart·paso/s\n", nombre, m, tasa);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

// --- Simulación con termostato de Langevin (BAOAB) -------------------------------------

__global__ void patear(float4* v, const float4* f, int n, float h) {      // B: v += h f
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { v[i].x += h * f[i].x; v[i].y += h * f[i].y; v[i].z += h * f[i].z; }
}

__global__ void mover(float4* p, const float4* v, int n, float h, float L) {  // A: x += h v
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float4 q = p[i];
        q.x += h * v[i].x; q.y += h * v[i].y; q.z += h * v[i].z;
        q.x -= L * floorf(q.x / L); q.y -= L * floorf(q.y / L); q.z -= L * floorf(q.z / L);
        p[i] = q;
    }
}

// O: Ornstein-Uhlenbeck exacto, v = c1 v + c2 xi. Philox sin estado (encuentro 5): el
// número aleatorio depende de (semilla, hilo, paso), no hay estado que guardar.
__global__ void termostato(float4* v, int n, float c1, float c2, unsigned long long semilla,
                           int paso) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    curandStatePhilox4_32_10_t s;
    curand_init(semilla, i, 4ULL * paso, &s);
    float4 g = curand_normal4(&s);
    v[i].x = c1 * v[i].x + c2 * g.x;
    v[i].y = c1 * v[i].y + c2 * g.y;
    v[i].z = c1 * v[i].z + c2 * g.z;
}

void simular(int n, int pasos, float T, float gamma) {
    const float dt = 0.005f;
    Caja c = crear_caja(n);
    auto hp = red_cubica(n, c.L);
    std::vector<float4> hv(n);
    std::mt19937 gen(7);
    std::normal_distribution<float> G(0.0f, std::sqrt(T));
    double cm[3] = {0, 0, 0};
    for (auto& v : hv) { v = make_float4(G(gen), G(gen), G(gen), 0); cm[0] += v.x; cm[1] += v.y; cm[2] += v.z; }
    for (auto& v : hv) { v.x -= cm[0] / n; v.y -= cm[1] / n; v.z -= cm[2] / n; }

    float4 *p, *v, *ps, *vs, *f;
    for (float4** a : {&p, &v, &ps, &vs, &f}) CUDA_CHECK(cudaMalloc(a, n * sizeof(float4)));
    CUDA_CHECK(cudaMemcpy(p, hp.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(v, hv.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    Celdas cel(n, c);
    int g = (n + BLOCK - 1) / BLOCK;
    float c1 = std::exp(-gamma * dt), c2 = std::sqrt((1 - c1 * c1) * T);

    auto paso_fuerzas = [&] {          // ordenar por celda (p y v juntos) y calcular f
        cel.armar(p, v, ps, vs);
        std::swap(p, ps);
        std::swap(v, vs);
        cel.fuerzas(p, f);
    };
    auto informar = [&](int k) {
        CUDA_CHECK(cudaMemcpy(hp.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv.data(), v, n * sizeof(float4), cudaMemcpyDeviceToHost));
        double ep = 0, ec = 0;
        for (int i = 0; i < n; i++) {
            ep += hp[i].w;
            ec += 0.5 * (hv[i].x * hv[i].x + hv[i].y * hv[i].y + hv[i].z * hv[i].z);
        }
        printf("%d,%.6f,%.6f,%.6f,%.6f\n", k, ep / n, ec / n, (ep + ec) / n, 2 * ec / (3.0 * n));
    };

    printf("# N = %d, L = %.3f, %d^3 celdas, T = %g, gamma = %g, dt = %g\n", n, c.L, c.nc, T, gamma, dt);
    printf("paso,epot,ecin,etot,temp\n");
    paso_fuerzas();
    informar(0);
    for (int k = 1; k <= pasos; k++) {
        patear<<<g, BLOCK>>>(v, f, n, 0.5f * dt);
        mover<<<g, BLOCK>>>(p, v, n, 0.5f * dt, c.L);
        if (gamma > 0) termostato<<<g, BLOCK>>>(v, n, c1, c2, 1234ULL, k);
        mover<<<g, BLOCK>>>(p, v, n, 0.5f * dt, c.L);
        paso_fuerzas();
        patear<<<g, BLOCK>>>(v, f, n, 0.5f * dt);
        if (k % 100 == 0) informar(k);
    }
    CUDA_CHECK(cudaGetLastError());
    for (float4* a : {p, v, ps, vs, f}) CUDA_CHECK(cudaFree(a));
}

int main(int argc, char** argv) {
    bool sim = false;
    std::vector<double> pos_args;
    for (int a = 1; a < argc; a++) {
        std::string s = argv[a];
        if (s == "--csv") g_csv = true;
        else if (s == "--sim") sim = true;
        else pos_args.push_back(atof(argv[a]));
    }
    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (sim) {
        int k = pos_args.size() > 0 ? int(pos_args[0]) : 15;
        int pasos = pos_args.size() > 1 ? int(pos_args[1]) : 2000;
        float T = pos_args.size() > 2 ? pos_args[2] : 1.0f;
        float gamma = pos_args.size() > 3 ? pos_args[3] : 1.0f;
        simular(1 << k, pasos, T, gamma);
        return 0;
    }

    g_log2n = pos_args.empty() ? 16 : int(pos_args[0]);
    int n = 1 << g_log2n;
    Caja c = crear_caja(n);
    if (!g_csv)
        printf("GPU: %s   N = 2^%d = %d   L = %.2f   %d^3 celdas de lado %.2f\n\n", g_prop.name,
               g_log2n, n, c.L, c.nc, c.lc);

    // Una configuración líquida: la red cúbica, desordenada un poco.
    auto h = red_cubica(n, c.L);
    std::mt19937 gen(3);
    std::uniform_real_distribution<float> U(-0.1f, 0.1f);
    for (auto& q : h) { q.x += U(gen); q.y += U(gen); q.z += U(gen); }

    float4 *p, *ps, *f, *fs, *fref;
    for (float4** a : {&p, &ps, &f, &fs, &fref}) CUDA_CHECK(cudaMalloc(a, n * sizeof(float4)));
    CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(float4), cudaMemcpyHostToDevice));
    int g = (n + BLOCK - 1) / BLOCK;
    int m = std::min(n, NMUESTRA);

    // Referencia: todos los pares para la muestra.
    fuerza_todos<<<(m + BLOCK - 1) / BLOCK, BLOCK>>>(p, fref, n, m, c.L);
    std::vector<float4> ref(m), hf(n);
    CUDA_CHECK(cudaMemcpy(ref.data(), fref, m * sizeof(float4), cudaMemcpyDeviceToHost));
    double fmax = 0;
    for (auto& r : ref) fmax = std::max({fmax, (double)std::fabs(r.x), (double)std::fabs(r.y), (double)std::fabs(r.z)});
    auto error = [&](const std::vector<float4>& a) {     // a en el orden original
        double e = 0;
        for (int i = 0; i < m; i++)
            e = std::max({e, (double)std::fabs(a[i].x - ref[i].x), (double)std::fabs(a[i].y - ref[i].y),
                          (double)std::fabs(a[i].z - ref[i].z)});
        return e / fmax;
    };

    if (n <= (1 << 17)) {
        fuerza_todos<<<g, BLOCK>>>(p, f, n, n, c.L);
        CUDA_CHECK(cudaMemcpy(hf.data(), f, n * sizeof(float4), cudaMemcpyDeviceToHost));
        medir("md todos los pares", [&] { fuerza_todos<<<g, BLOCK>>>(p, f, n, n, c.L); }, n, error(hf));
    }

    Celdas cel(n, c);
    cel.armar(p, nullptr, ps, nullptr);
    cel.fuerzas(ps, fs);
    // Volver al orden original para comparar: f[idx[k]] = fs[k].
    std::vector<int> hidx(n);
    std::vector<float4> hfs(n);
    CUDA_CHECK(cudaMemcpy(hidx.data(), cel.idx_ord, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hfs.data(), fs, n * sizeof(float4), cudaMemcpyDeviceToHost));
    for (int k = 0; k < n; k++) hf[hidx[k]] = hfs[k];
    double err = error(hf);

    medir("md celdas: armar", [&] { cel.armar(p, nullptr, ps, nullptr); }, n, -1);
    medir("md celdas: fuerzas", [&] { cel.fuerzas(ps, fs); }, n, err);
    medir("md celdas: total", [&] { cel.armar(p, nullptr, ps, nullptr); cel.fuerzas(ps, fs); }, n, err);

    for (float4* a : {p, ps, f, fs, fref}) CUDA_CHECK(cudaFree(a));
    return 0;
}
