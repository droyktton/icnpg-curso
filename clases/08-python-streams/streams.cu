// streams.cu — ICNPG, encuentro 8: superponer copias y cómputo con streams
//
// El problema: N valores están en la CPU, hay que pasarlos por un kernel y traer el
// resultado. Tres etapas: copia CPU→GPU (H2D), kernel, copia GPU→CPU (D2H).
//
//   secuencial pageable   cudaMemcpy desde memoria de malloc: el driver copia a un buffer
//                         fijado (pinned) intermedio, y todo es en serie
//   secuencial pinned     memoria fijada con cudaMallocHost: la DMA lee directo
//   streams S             el arreglo en S pedazos; cada pedazo copia, calcula y vuelve en
//                         su propio stream, así la copia de uno se superpone con el kernel
//                         del otro (y H2D con D2H, si la GPU tiene dos motores de copia)
//   solo H2D / kernel / D2H   cada etapa por separado: el mejor caso con streams es la más
//                         lenta de las tres; sin streams, la suma
//
// Todas las versiones corren el mismo kernel: el resultado tiene que ser idéntico bit a bit
// al de la secuencial (y esa se compara con la CPU con una tolerancia).
//
// Compilar:  nvcc -O3 -arch=native streams.cu -o streams
// Correr:    ./streams [log2N] [iter] [--csv]   (por defecto N = 2^24, iter = 32)
//            iter = cuántas vueltas da el kernel por elemento: sube el costo del cómputo
// Perfilar:  nsys profile -o streams ./streams 24   (y abrir el .nsys-rep: se ven las
//            copias y los kernels superpuestos en la línea de tiempo)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

// Un cómputo con costo ajustable: iter vueltas de un mapa que converge a un punto fijo.
__global__ void procesar(const float* x, float* y, int n, int iter) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        for (int k = 0; k < iter; k++) v = 0.5f * v + 0.5f * sinf(v) + 0.1f;
        y[i] = v;
    }
}

// --- Medición -------------------------------------------------------------------------

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

// Igual que en las clases anteriores: calienta, mide lotes con eventos, verifica.
// Acá cada llamada ya sincroniza por dentro (hay que tener el resultado en la CPU).
template <typename F, typename V>
void medir(const char* nombre, F lanzar, V verificar, double bytes, int reps = 5, int lotes = 5) {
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
        printf("%-24s %9.3f ms %8.2f GB/s   %s\n", nombre, m, bytes / m / 1e6,
               malos ? "¡MAL!" : "ok");
    if (malos && !g_csv) printf("%24s %lld resultados distintos\n", "", malos);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

int main(int argc, char** argv) {
    // Argumentos: log2N e iter, en ese orden; --csv en cualquier lugar.
    std::vector<int> pos;
    for (int a = 1; a < argc; a++) {
        if (std::string(argv[a]) == "--csv") g_csv = true;
        else pos.push_back(atoi(argv[a]));
    }
    g_log2n = pos.size() > 0 ? pos[0] : 24;
    int iter = pos.size() > 1 ? pos[1] : 32;
    int n = 1 << g_log2n;
    size_t b = sizeof(float) * (size_t)n;
    double bpcie = 2.0 * b;                  // bytes que cruzan el PCIe: ida y vuelta

    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    int motores = 0, concurrentes = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&motores, cudaDevAttrAsyncEngineCount, 0));
    CUDA_CHECK(cudaDeviceGetAttribute(&concurrentes, cudaDevAttrConcurrentKernels, 0));
    if (!g_csv) {
        printf("GPU: %s   N = 2^%d = %d (%.0f MB por arreglo)   iter = %d\n", g_prop.name,
               g_log2n, n, b / 1e6, iter);
        printf("Motores de copia: %d   kernels concurrentes: %s\n", motores,
               concurrentes ? "sí" : "no");
        printf("(GB/s: 2 x 4N bytes por el PCIe / tiempo total)\n\n");
    }

    // Memoria de la CPU: común (pageable) y fijada (pinned).
    float* xp = (float*)malloc(b);
    float* yp = (float*)malloc(b);
    float *xf, *yf;
    CUDA_CHECK(cudaMallocHost(&xf, b));
    CUDA_CHECK(cudaMallocHost(&yf, b));
    for (int i = 0; i < n; i++) xp[i] = xf[i] = 4.0f * (i % 1000) / 1000.0f - 2.0f;

    float *dx, *dy;
    CUDA_CHECK(cudaMalloc(&dx, b));
    CUDA_CHECK(cudaMalloc(&dy, b));
    int grid = (n + BLOCK - 1) / BLOCK;

    // Referencia: la versión secuencial, comparada una vez con la CPU (los 1000 valores
    // distintos de x alcanzan).
    std::vector<float> ref(n);
    CUDA_CHECK(cudaMemcpy(dx, xp, b, cudaMemcpyHostToDevice));
    procesar<<<grid, BLOCK>>>(dx, dy, n, iter);
    CUDA_CHECK(cudaMemcpy(ref.data(), dy, b, cudaMemcpyDeviceToHost));
    int lejos = 0;
    for (int i = 0; i < std::min(n, 1000); i++) {
        double v = xp[i];
        for (int k = 0; k < iter; k++) v = 0.5 * v + 0.5 * std::sin(v) + 0.1;
        if (std::fabs(v - ref[i]) > 1e-4 * (1 + std::fabs(v))) lejos++;
    }
    if (lejos) fprintf(stderr, "¡Atención! %d valores lejos de la CPU\n", lejos);

    auto distintos = [&](const float* y) {
        long long m = 0;
        for (int i = 0; i < n; i++) m += (std::memcmp(&y[i], &ref[i], sizeof(float)) != 0);
        return m + lejos;
    };
    auto nada = [] { return 0LL; };

    medir("secuencial pageable", [&] {
        CUDA_CHECK(cudaMemcpy(dx, xp, b, cudaMemcpyHostToDevice));
        procesar<<<grid, BLOCK>>>(dx, dy, n, iter);
        CUDA_CHECK(cudaMemcpy(yp, dy, b, cudaMemcpyDeviceToHost));
    }, [&] { return distintos(yp); }, bpcie);

    medir("secuencial pinned", [&] {
        CUDA_CHECK(cudaMemcpy(dx, xf, b, cudaMemcpyHostToDevice));
        procesar<<<grid, BLOCK>>>(dx, dy, n, iter);
        CUDA_CHECK(cudaMemcpy(yf, dy, b, cudaMemcpyDeviceToHost));
    }, [&] { return distintos(yf); }, bpcie);

    // Con S streams: el pedazo s copia, calcula y vuelve en el stream s. Las tres
    // operaciones de un pedazo quedan en orden; las de pedazos distintos, no.
    const int MAXS = 16;
    cudaStream_t st[MAXS];
    for (int s = 0; s < MAXS; s++) CUDA_CHECK(cudaStreamCreateWithFlags(&st[s], cudaStreamNonBlocking));
    for (int S : {2, 4, 8, 16}) {
        if (n % S) continue;
        int m = n / S;
        size_t bm = sizeof(float) * (size_t)m;
        int gm = (m + BLOCK - 1) / BLOCK;
        std::fill(yf, yf + n, 0.0f);
        std::string nombre = "streams " + std::to_string(S);
        medir(nombre.c_str(), [&] {
            for (int s = 0; s < S; s++) {
                size_t o = (size_t)s * m;
                CUDA_CHECK(cudaMemcpyAsync(dx + o, xf + o, bm, cudaMemcpyHostToDevice, st[s]));
                procesar<<<gm, BLOCK, 0, st[s]>>>(dx + o, dy + o, m, iter);
                CUDA_CHECK(cudaMemcpyAsync(yf + o, dy + o, bm, cudaMemcpyDeviceToHost, st[s]));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        }, [&] { return distintos(yf); }, bpcie);
    }

    // Las tres etapas por separado (memoria fijada). El GB/s es el del total, para que
    // las tres columnas se puedan comparar con las de arriba.
    medir("solo H2D", [&] {
        CUDA_CHECK(cudaMemcpy(dx, xf, b, cudaMemcpyHostToDevice));
    }, nada, bpcie);
    medir("solo kernel", [&] {
        procesar<<<grid, BLOCK>>>(dx, dy, n, iter);
        CUDA_CHECK(cudaDeviceSynchronize());
    }, nada, bpcie);
    medir("solo D2H", [&] {
        CUDA_CHECK(cudaMemcpy(yf, dy, b, cudaMemcpyDeviceToHost));
    }, nada, bpcie);

    if (!g_csv)
        printf("\nCon streams, lo mejor posible es la etapa más lenta; sin streams, la suma.\n");

    for (int s = 0; s < MAXS; s++) CUDA_CHECK(cudaStreamDestroy(st[s]));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
    CUDA_CHECK(cudaFreeHost(xf));
    CUDA_CHECK(cudaFreeHost(yf));
    free(xp);
    free(yp);
    return 0;
}
