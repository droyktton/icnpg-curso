// calor.cu — ICNPG, encuentro 10: la ecuación del calor en 2D, con esténcil y con FFT
//
//     du/dt = D ∇²u     en una grilla periódica de L x L (L potencia de 2), h = 1, D = 1
//
//   calor global        diferencias finitas explícitas (FTCS), esténcil de 5 puntos:
//                       u' = u + r (u_E + u_O + u_N + u_S - 4u),  r = D dt / h² <= 1/4
//                       un hilo por punto, los 5 valores leídos de la memoria global
//   calor shared        lo mismo, con un tile de (32+2) x (8+2) en memoria compartida:
//                       cada valor se lee una vez de la memoria global (y el halo, dos)
//   calor espectral     un paso exacto en el espacio de Fourier (cuFFT): R2C, multiplicar
//                       cada modo por exp(-D k² dt), C2R. Estable para cualquier dt.
//   ref copia D2D       copiar L² floats: el techo de un kernel limitado por memoria
//
// GB/s útiles: 8 L² bytes (leer u, escribir u') por paso / tiempo de un paso.
// Verificación: la condición inicial es un modo de Fourier, u0 = 1 + cos(2π(a x + b y)/L).
// FTCS lo multiplica en cada paso por exactamente
//     λ = 1 - 4r [sin²(π a/L) + sin²(π b/L)]
// y el método espectral por exp(-dt k²). Se compara con eso después de 50 pasos.
//
// Compilar:  nvcc -O3 -arch=native calor.cu -o calor -lcufft
// Correr:    ./calor [log2L] [--csv]      (por defecto L = 2^12)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cufft.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)
#define CUFFT_CHECK(call)                                                       \
    do {                                                                        \
        cufftResult e_ = (call);                                                \
        if (e_ != CUFFT_SUCCESS) {                                              \
            fprintf(stderr, "cuFFT error %d (%s:%d)\n", (int)e_, __FILE__, __LINE__); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

constexpr int TX = 32, TY = 8;          // bloque de hilos y tile
constexpr float R = 0.2f;               // D dt / h², estable si <= 1/4
constexpr int MODO_A = 3, MODO_B = 5;
constexpr int PASOS_VERIF = 50;

// --- Esténcil -------------------------------------------------------------------------

// Fila mayor: u[y * L + x], x es el índice rápido. L es potencia de 2: (x ± 1) & (L - 1)
// da la vecina con bordes periódicos.
__global__ void calor_global(const float* u, float* v, int L, float r) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= L || y >= L) return;
    int m = L - 1;
    float c = u[y * L + x];
    float lap = u[y * L + ((x + 1) & m)] + u[y * L + ((x - 1) & m)] +
                u[((y + 1) & m) * L + x] + u[((y - 1) & m) * L + x] - 4.0f * c;
    v[y * L + x] = c + r * lap;
}

// Cada bloque carga su tile más un borde (halo) de un punto en memoria compartida.
__global__ void calor_shared(const float* u, float* v, int L, float r) {
    __shared__ float t[TY + 2][TX + 2];
    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x * TX + tx, y = blockIdx.y * TY + ty;
    int m = L - 1;
    t[ty + 1][tx + 1] = u[y * L + x];
    if (tx == 0)      t[ty + 1][0]      = u[y * L + ((x - 1) & m)];
    if (tx == TX - 1) t[ty + 1][TX + 1] = u[y * L + ((x + 1) & m)];
    if (ty == 0)      t[0][tx + 1]      = u[((y - 1) & m) * L + x];
    if (ty == TY - 1) t[TY + 1][tx + 1] = u[((y + 1) & m) * L + x];
    __syncthreads();
    float c = t[ty + 1][tx + 1];
    float lap = t[ty + 1][tx + 2] + t[ty + 1][tx] + t[ty + 2][tx + 1] + t[ty][tx + 1] - 4.0f * c;
    v[y * L + x] = c + r * lap;
}

// --- Espectral ------------------------------------------------------------------------

// Multiplica cada modo (kx, ky) de la transformada R2C (L x (L/2+1)) por exp(-k² dt) / L²
// (cuFFT no normaliza: ida y vuelta multiplica por L²).
__global__ void factor_espectral(cufftComplex* U, int L, float dt) {
    int kx = blockIdx.x * blockDim.x + threadIdx.x;      // 0 .. L/2
    int fy = blockIdx.y * blockDim.y + threadIdx.y;      // 0 .. L-1
    int nx = L / 2 + 1;
    if (kx >= nx || fy >= L) return;
    int ky = fy <= L / 2 ? fy : fy - L;                  // frecuencias negativas
    float q = 2.0f * 3.14159265358979f / L;
    float k2 = q * q * (float(kx) * kx + float(ky) * ky);
    float f = expf(-k2 * dt) / (float(L) * L);
    U[fy * nx + kx].x *= f;
    U[fy * nx + kx].y *= f;
}

// --- Medición -------------------------------------------------------------------------

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

template <typename F>
void medir(const char* nombre, F lanzar, double bytes, double err) {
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
               g_prop.minor, g_log2n, nombre, m, s, tmin, bytes / m / 1e6, err);
    else if (err >= 0)
        printf("%-18s %9.4f ms por paso %8.1f GB/s útiles   err %.1e %s\n", nombre, m,
               bytes / m / 1e6, err, err < 1e-4 ? "ok" : "¡MAL!");
    else
        printf("%-18s %9.4f ms por paso %8.1f GB/s\n", nombre, m, bytes / m / 1e6);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

int main(int argc, char** argv) {
    std::vector<int> pos;
    for (int a = 1; a < argc; a++) {
        if (std::string(argv[a]) == "--csv") g_csv = true;
        else pos.push_back(atoi(argv[a]));
    }
    g_log2n = pos.empty() ? 12 : pos[0];
    if (g_log2n < 5) { fprintf(stderr, "L tiene que ser al menos 32\n"); return 1; }
    int L = 1 << g_log2n;
    size_t n = (size_t)L * L;
    double bytes = 8.0 * n;
    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (!g_csv)
        printf("GPU: %s   grilla de %d x %d (%.0f MB por arreglo)   r = %.2f\n\n", g_prop.name,
               L, L, 4.0 * n / 1e6, R);

    // Condición inicial: un modo de Fourier sobre un fondo constante.
    std::vector<float> h0(n), h(n);
    const double PI = 3.14159265358979323846;
    for (int y = 0; y < L; y++)
        for (int x = 0; x < L; x++)
            h0[(size_t)y * L + x] = 1.0f + (float)std::cos(2 * PI * (MODO_A * x + MODO_B * y) / L);
    double sa = std::sin(PI * MODO_A / L), sb = std::sin(PI * MODO_B / L);
    double lam = 1.0 - 4.0 * R * (sa * sa + sb * sb);                       // FTCS, exacto
    double k2 = std::pow(2 * PI / L, 2) * (MODO_A * MODO_A + MODO_B * MODO_B);
    double esp = std::exp(-k2 * R);                                          // espectral
    auto error = [&](const float* d, double factor) {
        CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
        double amp = std::pow(factor, PASOS_VERIF), e = 0;
        for (size_t i = 0; i < n; i++) e = std::max(e, std::fabs(h[i] - (1.0 + amp * (h0[i] - 1.0))));
        return e / (1.0 + amp);
    };

    float *u, *v;
    CUDA_CHECK(cudaMalloc(&u, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v, n * sizeof(float)));
    auto reiniciar = [&] { CUDA_CHECK(cudaMemcpy(u, h0.data(), n * sizeof(float), cudaMemcpyHostToDevice)); };
    dim3 b(TX, TY), g(L / TX, L / TY);

    // Cada versión: primero 50 pasos para verificar, después medir pasos sueltos.
    auto correr = [&](const char* nombre, auto paso) {
        reiniciar();
        for (int k = 0; k < PASOS_VERIF; k++) { paso(); std::swap(u, v); }
        double e = error(u, lam);
        medir(nombre, [&] { paso(); std::swap(u, v); }, bytes, e);
    };
    correr("calor global", [&] { calor_global<<<g, b>>>(u, v, L, R); });
    correr("calor shared", [&] { calor_shared<<<g, b>>>(u, v, L, R); });

    // Espectral: R2C, multiplicar, C2R, en el lugar sobre u.
    cufftHandle ida, vuelta;
    CUFFT_CHECK(cufftPlan2d(&ida, L, L, CUFFT_R2C));
    CUFFT_CHECK(cufftPlan2d(&vuelta, L, L, CUFFT_C2R));
    cufftComplex* U;
    CUDA_CHECK(cudaMalloc(&U, sizeof(cufftComplex) * L * (L / 2 + 1)));
    dim3 gf((L / 2 + 1 + TX - 1) / TX, L / TY);
    auto espectral = [&] {
        CUFFT_CHECK(cufftExecR2C(ida, u, U));
        factor_espectral<<<gf, b>>>(U, L, R);
        CUFFT_CHECK(cufftExecC2R(vuelta, U, u));
    };
    reiniciar();
    for (int k = 0; k < PASOS_VERIF; k++) espectral();
    medir("calor espectral", espectral, bytes, error(u, esp));

    medir("ref copia D2D", [&] {
        CUDA_CHECK(cudaMemcpyAsync(v, u, n * sizeof(float), cudaMemcpyDeviceToDevice));
    }, bytes, -1);

    if (!g_csv)
        printf("\nEl pico de la memoria lo da ./propiedades (encuentro 1). Un paso espectral hace\n"
               "dos FFT de L² puntos: ¿cuántas veces lee y escribe la grilla?\n");
    cufftDestroy(ida);
    cufftDestroy(vuelta);
    CUDA_CHECK(cudaFree(U));
    CUDA_CHECK(cudaFree(u));
    CUDA_CHECK(cudaFree(v));
    return 0;
}
