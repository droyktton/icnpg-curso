// gs_gpu_ingenuo.cu — ICNPG, encuentro 14, versión 2: la traducción directa a la GPU
//
// Lo primero que uno intenta: el lazo doble sobre las celdas pasa a ser un kernel (un hilo
// por celda) y todo lo demás queda igual que en gs_cpu.cpp. Los campos viven en la CPU, y
// en cada paso se copian a la GPU, se actualizan, y se copian de vuelta.
//
// La cuenta es correcta y el kernel es rápido. ¿Por qué el programa casi no gana? Mirar
// cuántos bytes cruzan el PCIe por paso y compararlo con lo que el kernel lee de la memoria
// de la GPU (encuentros 1 y 8).
//
// Compilar:  nvcc -O3 -arch=native gs_gpu_ingenuo.cu -o gs_gpu_ingenuo
// Correr:    ./gs_gpu_ingenuo [log2N] [pasos] [--csv]

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

const double Du = 0.16, Dv = 0.08, F = 0.060, k = 0.062;
const int cada_obs = 10, cada_foto = 500;

double ruido(int i, int j) {
    unsigned h = i * 73856093u ^ j * 19349663u;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    return (h & 0xffffff) / double(0x1000000);
}

double reloj() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Un hilo por celda (i, j): la misma cuenta que en la CPU.
__global__ void paso_gs(const double* u, const double* v, double* un, double* vn, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    int ia = i == 0 ? N - 1 : i - 1, ib = i == N - 1 ? 0 : i + 1;
    int jm = j == 0 ? N - 1 : j - 1, jp = j == N - 1 ? 0 : j + 1;
    size_t c = size_t(i) * N + j;
    double uc = u[c], vc = v[c];
    double lu = u[size_t(ia) * N + j] + u[size_t(ib) * N + j] + u[size_t(i) * N + jp] + u[size_t(i) * N + jm] - 4 * uc;
    double lv = v[size_t(ia) * N + j] + v[size_t(ib) * N + j] + v[size_t(i) * N + jp] + v[size_t(i) * N + jm] - 4 * vc;
    double uvv = uc * vc * vc;
    un[c] = uc + Du * lu - uvv + F * (1 - uc);
    vn[c] = vc + Dv * lv + uvv - (F + k) * vc;
}

int main(int argc, char** argv) {
    std::vector<std::string> pos;
    bool csv = false;
    for (int a = 1; a < argc; a++) {
        if (std::string(argv[a]) == "--csv") csv = true;
        else pos.push_back(argv[a]);
    }
    int log2N = pos.size() > 0 ? atoi(pos[0].c_str()) : 9;
    int pasos = pos.size() > 1 ? atoi(pos[1].c_str()) : 2000;
    int N = 1 << log2N;
    size_t n = size_t(N) * N, bytes = n * sizeof(double);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::vector<double> u(n), v(n);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            bool centro = abs(i - N / 2) < N / 10 && abs(j - N / 2) < N / 10;
            u[i * size_t(N) + j] = (centro ? 0.5 : 1.0) + 0.02 * (ruido(i, j) - 0.5);
            v[i * size_t(N) + j] = (centro ? 0.25 : 0.0) + 0.02 * (ruido(j, i) - 0.5);
        }
    double *du, *dv, *dun, *dvn;
    for (double** p : {&du, &dv, &dun, &dvn}) CUDA_CHECK(cudaMalloc(p, bytes));
    dim3 bloque(32, 8), grilla((N + 31) / 32, (N + 7) / 8);

    double t_act = 0, t_obs = 0, t_foto = 0, vfin = 0;
    CUDA_CHECK(cudaDeviceSynchronize());
    double t0 = reloj();
    for (int it = 1; it <= pasos; it++) {
        double t = reloj();
        CUDA_CHECK(cudaMemcpy(du, u.data(), bytes, cudaMemcpyHostToDevice));     // ida
        CUDA_CHECK(cudaMemcpy(dv, v.data(), bytes, cudaMemcpyHostToDevice));
        paso_gs<<<grilla, bloque>>>(du, dv, dun, dvn, N);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(u.data(), dun, bytes, cudaMemcpyDeviceToHost));    // y vuelta
        CUDA_CHECK(cudaMemcpy(v.data(), dvn, bytes, cudaMemcpyDeviceToHost));
        t_act += reloj() - t;

        if (it % cada_obs == 0) {                                // en la CPU, como antes
            t = reloj();
            double s = 0;
            for (size_t c = 0; c < n; c++) s += v[c];
            vfin = s / double(n);
            t_obs += reloj() - t;
        }
        if (it % cada_foto == 0) {
            t = reloj();
            FILE* f = fopen("foto_gpu.bin", "wb");
            fwrite(u.data(), sizeof(double), n, f);
            fclose(f);
            t_foto += reloj() - t;
        }
    }
    double t_total = reloj() - t0;

    double err = -1;
    if (FILE* f = fopen("final_serial.bin", "rb")) {
        std::vector<double> ref(n);
        if (fread(ref.data(), sizeof(double), n, f) == n) {
            err = 0;
            for (size_t c = 0; c < n; c++) err = std::fmax(err, std::fabs(u[c] - ref[c]));
        }
        fclose(f);
    }
    double mceldas = double(n) * pasos / t_act / 1e6;
    if (csv)
        printf("%s,%d.%d,%d,2 gpu ingenuo,%d,%.4f,%.4f,%.4f,%.4f,%.1f,%.2e,%.6f\n", prop.name,
               prop.major, prop.minor, log2N, pasos, t_total, t_act, t_obs, t_foto, mceldas, err, vfin);
    else {
        printf("Gray-Scott GPU ingenuo (%s), N = %d, %d pasos\n", prop.name, N, pasos);
        printf("  actualizar %8.3f s  (%5.1f %%)   %7.1f Mceldas/s   (con 4 copias de %.1f MB por paso)\n",
               t_act, 100 * t_act / t_total, mceldas, bytes / 1e6);
        printf("  observar   %8.3f s  (%5.1f %%)\n", t_obs, 100 * t_obs / t_total);
        printf("  guardar    %8.3f s  (%5.1f %%)\n", t_foto, 100 * t_foto / t_total);
        printf("  total      %8.3f s\n", t_total);
        if (err >= 0) printf("  max |u - u_serial| = %.1e %s\n", err, err < 1e-10 ? "ok" : "¡distinto!");
        else printf("  (sin final_serial.bin para comparar: correr antes ./gs_serial con el mismo N)\n");
    }
    for (double* p : {du, dv, dun, dvn}) CUDA_CHECK(cudaFree(p));
    return 0;
}
