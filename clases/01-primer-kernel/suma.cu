// suma.cu — ICNPG, encuentro 1: el primer kernel, c = a + b
//
// Suma dos vectores de N floats repartiendo el trabajo de distintas maneras entre hilos
// y bloques, y mide cada una. También mide qué pasa cuando se cuentan las copias entre
// la CPU y la GPU.
//
// Compilar:  nvcc -O3 -arch=native suma.cu -o suma
//            (en Colab con T4: -arch=sm_75; en las RTX 30xx del cluster: -arch=sm_86)
// Correr:    ./suma [log2N] [--csv]     (por defecto N = 2^26; --csv para barrido.sh)
// Perfilar:  nsys profile --stats=true ./suma 24

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

// Toda llamada a CUDA devuelve un código de error: hay que mirarlo.
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// --- Los kernels ----------------------------------------------------------------------

// Un solo hilo hace todo: la GPU como una CPU lenta.
__global__ void suma_un_hilo(const float* a, const float* b, float* c, int n) {
    for (int i = 0; i < n; i++) c[i] = a[i] + b[i];
}

// Un solo bloque: sus hilos se reparten los elementos de a blockDim.x.
__global__ void suma_un_bloque(const float* a, const float* b, float* c, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) c[i] = a[i] + b[i];
}

// Un hilo por elemento: el índice global sale del bloque y del hilo.
__global__ void suma(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)                 // la grilla puede tener más hilos que elementos
        c[i] = a[i] + b[i];
}

// --- Medición -------------------------------------------------------------------------

static bool g_csv = false;
static cudaDeviceProp g_prop;
static int g_log2n = 0;

double ahora_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Corre lanzar() una vez para calentar y después lotes de reps llamadas. Mide con eventos
// de CUDA, que marcan el tiempo en la GPU. Devuelve el tiempo medio por llamada.
template <typename F, typename V>
void medir(const char* nombre, F lanzar, V verificar, double bytes, int reps, int lotes = 5) {
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    lanzar();
    CUDA_CHECK(cudaGetLastError());          // ¿se pudo lanzar el kernel?
    CUDA_CHECK(cudaDeviceSynchronize());     // ¿terminó bien?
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
    float err = verificar();
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.2f,%.1e\n", g_prop.name, g_prop.major,
               g_prop.minor, g_log2n, nombre, m, s, tmin, bytes / m / 1e6, err);
    else
        printf("%-30s %10.3f ms %9.1f GB/s   error %.1e\n", nombre, m, bytes / m / 1e6, err);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
}

int main(int argc, char** argv) {
    g_log2n = (argc > 1) ? atoi(argv[1]) : 26;
    g_csv = (argc > 2) && std::string(argv[2]) == "--csv";
    int n = 1 << g_log2n;
    size_t bytes = size_t(n) * sizeof(float);
    double util = 3.0 * bytes;     // bytes útiles: leer a y b, escribir c

    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (!g_csv)
        printf("GPU: %s (%d SMs)   N = 2^%d = %d floats (%.3g MB por vector)\n\n", g_prop.name,
               g_prop.multiProcessorCount, g_log2n, n, bytes / 1e6);

    // Memoria del host (la RAM de la CPU) y datos.
    std::vector<float> a(n), b(n), c(n), c_cpu(n);
    for (int i = 0; i < n; i++) {
        a[i] = 0.001f * (i % 1000);
        b[i] = 1.0f - 0.002f * (i % 500);
    }

    // Referencia: la misma suma en la CPU, un elemento por vez.
    {
        int reps = (n >= (1 << 24)) ? 2 : 10;
        std::vector<double> t;
        for (int l = 0; l < 4; l++) {             // el primer lote es de calentamiento
            double t0 = ahora_ms();
            for (int r = 0; r < reps; r++)
                for (int i = 0; i < n; i++) c_cpu[i] = a[i] + b[i];
            t.push_back((ahora_ms() - t0) / reps);
        }
        t.erase(t.begin());
        double m = (t[0] + t[1] + t[2]) / 3, tmin = *std::min_element(t.begin(), t.end());
        double s = std::sqrt(((t[0] - m) * (t[0] - m) + (t[1] - m) * (t[1] - m) +
                              (t[2] - m) * (t[2] - m)) / 2);
        if (g_csv)
            printf("%s,%d.%d,%d,%s,%.6f,%.6f,%.6f,%.2f,%.1e\n", g_prop.name, g_prop.major,
                   g_prop.minor, g_log2n, "CPU (1 núcleo)", m, s, tmin, util / m / 1e6, 0.0);
        else
            printf("%-30s %10.3f ms %9.1f GB/s\n", "CPU (1 núcleo)", m, util / m / 1e6);
    }

    // Memoria de la GPU.
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    // Trae c de la GPU y la compara con la de la CPU. Antes de cada versión se borra d_c,
    // para que un kernel que no hace nada no herede el resultado de otro.
    auto verificar = [&]() {
        CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
        float e = 0;
        for (int i = 0; i < n; i++) e = std::max(e, std::fabs(c[i] - c_cpu[i]));
        CUDA_CHECK(cudaMemset(d_c, 0, bytes));
        return e;
    };
    CUDA_CHECK(cudaMemset(d_c, 0, bytes));
    int reps = 20;

    // 1. Un hilo. Solo con N chico: con 2^26 tardaría segundos.
    if (g_log2n <= 20)
        medir("1 hilo (1 x 1)", [&] { suma_un_hilo<<<1, 1>>>(d_a, d_b, d_c, n); },
              verificar, util, 1, 3);
    else if (!g_csv)
        printf("%-30s %10s    (solo con N <= 2^20)\n", "1 hilo (1 x 1)", "-");

    // 2. Un bloque de 1024 hilos: usa uno solo de los SMs.
    medir("1 bloque (1 x 1024)", [&] { suma_un_bloque<<<1, 1024>>>(d_a, d_b, d_c, n); },
          verificar, util, 2, 3);

    // 3. N bloques de un hilo: cada warp de 32 lugares lleva un solo hilo.
    medir("N bloques de 1 hilo (N x 1)", [&] { suma<<<n, 1>>>(d_a, d_b, d_c, n); }, verificar,
          util, 2, 3);

    // 4 y 5. Bloques de 32 y de 256 hilos, tantos como hagan falta para cubrir N.
    medir("bloques de 32 (N/32 x 32)",
          [&] { suma<<<(n + 31) / 32, 32>>>(d_a, d_b, d_c, n); }, verificar, util, reps);
    medir("bloques de 256 (N/256 x 256)",
          [&] { suma<<<(n + 255) / 256, 256>>>(d_a, d_b, d_c, n); }, verificar, util, reps);

    // 6. Lo mismo, pero contando las copias: a y b de la CPU a la GPU, c de vuelta.
    medir("con copias (memoria paginable)", [&] {
        CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));
        suma<<<(n + 255) / 256, 256>>>(d_a, d_b, d_c, n);
        CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    }, verificar, util, 1, 3);

    // 7. Con memoria "pinned" del host: la GPU la copia directo, sin pasar por un buffer.
    float *p_a, *p_b, *p_c;
    CUDA_CHECK(cudaMallocHost(&p_a, bytes));
    CUDA_CHECK(cudaMallocHost(&p_b, bytes));
    CUDA_CHECK(cudaMallocHost(&p_c, bytes));
    std::copy(a.begin(), a.end(), p_a);
    std::copy(b.begin(), b.end(), p_b);
    medir("con copias (memoria pinned)", [&] {
        CUDA_CHECK(cudaMemcpy(d_a, p_a, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, p_b, bytes, cudaMemcpyHostToDevice));
        suma<<<(n + 255) / 256, 256>>>(d_a, d_b, d_c, n);
        CUDA_CHECK(cudaMemcpy(p_c, d_c, bytes, cudaMemcpyDeviceToHost));
    }, verificar, util, 1, 3);

    // Referencia: copiar un vector dentro de la GPU (lee y escribe N floats).
    medir("ref memcpy D2D", [&] {
        CUDA_CHECK(cudaMemcpy(d_c, d_a, bytes, cudaMemcpyDeviceToDevice));
    }, [&] { CUDA_CHECK(cudaMemset(d_c, 0, bytes)); return 0.0f; }, 2.0 * bytes, reps);

    if (!g_csv)
        printf("\nGB/s = 3 x 4N bytes útiles / tiempo (la copia de referencia: 2 x 4N bytes).\n"
               "El pico teórico de la memoria lo da ./propiedades.\n");

    CUDA_CHECK(cudaFreeHost(p_a));
    CUDA_CHECK(cudaFreeHost(p_b));
    CUDA_CHECK(cudaFreeHost(p_c));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return 0;
}
