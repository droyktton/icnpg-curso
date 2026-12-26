// gs_gpu.cu — ICNPG, encuentro 14, versiones 3 a 5: Gray-Scott bien llevado a la GPU
//
// Respecto de gs_gpu_ingenuo.cu cambia la ESTRATEGIA, no el kernel:
//
//   3. gpu residente   los campos se copian a la GPU una vez y se quedan ahí. Por paso no
//                      cruza nada por el PCIe. El observable se calcula en la GPU con una
//                      reducción (thrust::reduce), y la foto copia u solo cuando hace falta.
//   4. gpu float       lo mismo en float: la mitad de bytes por celda. Es una decisión de
//                      implementación que cambia el resultado: hay que ver cuánto.
//   5. muchos sistemas un barrido de parámetros (F, k): en vez de correr cada sistema por
//                      separado, todos a la vez en un solo lanzamiento (blockIdx.z = sistema).
//                      Con sistemas chicos, uno solo no llena la GPU.
//
// Compilar:  nvcc -O3 -arch=native gs_gpu.cu -o gs_gpu
// Correr:    ./gs_gpu [log2N] [pasos] [--csv]           versiones 3 y 4 (compara con el serial)
//            ./gs_gpu --barrido [log2N] [pasos] [--csv] versión 5: 8 x 8 valores de (F, k),
//                                                       uno por uno y todos juntos; deja la u
//                                                       final de los 64 sistemas en mapa.bin
//                                                       y sus (F, k) en mapa_fk.txt

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), \
                    __FILE__, __LINE__);                                        \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

const double Du = 0.16, Dv = 0.08, F0 = 0.060, k0 = 0.062;
const int cada_obs = 10, cada_foto = 500;
static cudaDeviceProp g_prop;
static bool g_csv = false;

double ruido(int i, int j) {
    unsigned h = i * 73856093u ^ j * 19349663u;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    return (h & 0xffffff) / double(0x1000000);
}

double reloj() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Un hilo por celda, y blockIdx.z elige el sistema: cada uno tiene su (F, k) y sus campos,
// uno detrás del otro en memoria. Con un solo sistema, blockIdx.z = 0.
template <typename T>
__global__ void paso_gs(const T* u, const T* v, T* un, T* vn, int N, const T* Fs, const T* ks) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    size_t o = size_t(blockIdx.z) * N * N;
    u += o; v += o; un += o; vn += o;
    T F = Fs[blockIdx.z], k = ks[blockIdx.z];
    int ia = i == 0 ? N - 1 : i - 1, ib = i == N - 1 ? 0 : i + 1;
    int jm = j == 0 ? N - 1 : j - 1, jp = j == N - 1 ? 0 : j + 1;
    size_t c = size_t(i) * N + j;
    T uc = u[c], vc = v[c];
    T lu = u[size_t(ia) * N + j] + u[size_t(ib) * N + j] + u[size_t(i) * N + jp] + u[size_t(i) * N + jm] - 4 * uc;
    T lv = v[size_t(ia) * N + j] + v[size_t(ib) * N + j] + v[size_t(i) * N + jp] + v[size_t(i) * N + jm] - 4 * vc;
    T uvv = uc * vc * vc;
    un[c] = uc + T(Du) * lu - uvv + F * (1 - uc);
    vn[c] = vc + T(Dv) * lv + uvv - (F + k) * vc;
}

// M sistemas de N x N en la GPU, con la misma condición inicial.
template <typename T>
struct Sistemas {
    int N, M;
    size_t n;                       // celdas por sistema
    T *u, *v, *un, *vn, *F, *k;

    Sistemas(int N_, const std::vector<double>& Fh, const std::vector<double>& kh)
        : N(N_), M(int(Fh.size())), n(size_t(N_) * N_) {
        for (T** p : {&u, &v, &un, &vn}) CUDA_CHECK(cudaMalloc(p, M * n * sizeof(T)));
        CUDA_CHECK(cudaMalloc(&F, M * sizeof(T)));
        CUDA_CHECK(cudaMalloc(&k, M * sizeof(T)));
        std::vector<T> uh(M * n), vh(M * n), f(Fh.begin(), Fh.end()), kk(kh.begin(), kh.end());
        for (int s = 0; s < M; s++)
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++) {
                    bool centro = abs(i - N / 2) < N / 10 && abs(j - N / 2) < N / 10;
                    size_t c = s * n + size_t(i) * N + j;
                    uh[c] = T((centro ? 0.5 : 1.0) + 0.02 * (ruido(i, j) - 0.5));
                    vh[c] = T((centro ? 0.25 : 0.0) + 0.02 * (ruido(j, i) - 0.5));
                }
        // La única copia de ida: después todo queda en la GPU.
        CUDA_CHECK(cudaMemcpy(u, uh.data(), M * n * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(v, vh.data(), M * n * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(F, f.data(), M * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(k, kk.data(), M * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Sistemas() { for (T* p : {u, v, un, vn, F, k}) cudaFree(p); }

    // Actualizar los sistemas s0 .. s0 + m - 1 en un solo lanzamiento (escribe en un, vn).
    void lanzar(int s0, int m) {
        dim3 bloque(32, 8), grilla((N + 31) / 32, (N + 7) / 8, m);
        size_t o = size_t(s0) * n;
        paso_gs<T><<<grilla, bloque>>>(u + o, v + o, un + o, vn + o, N, F + s0, k + s0);
    }
    void intercambiar() { std::swap(u, un); std::swap(v, vn); }
    void paso() { lanzar(0, M); intercambiar(); }
    double promedio_v() {                       // reducción en la GPU: viaja un número
        thrust::device_ptr<T> p(v);
        return double(thrust::reduce(p, p + n, T(0))) / double(n);
    }
    std::vector<double> bajar_u() {             // copia de vuelta, solo cuando hace falta
        std::vector<T> h(M * n);
        CUDA_CHECK(cudaMemcpy(h.data(), u, M * n * sizeof(T), cudaMemcpyDeviceToHost));
        return std::vector<double>(h.begin(), h.end());
    }
};

// Versiones 3 y 4: un sistema, con observable y fotos como las versiones anteriores.
template <typename T>
void un_sistema(const char* version, int log2N, int pasos) {
    int N = 1 << log2N;
    Sistemas<T> s(N, {F0}, {k0});
    double t_act, t_obs = 0, t_foto = 0, vfin = 0;
    CUDA_CHECK(cudaDeviceSynchronize());
    double t0 = reloj();
    for (int it = 1; it <= pasos; it++) {
        s.paso();
        if (it % cada_obs == 0) {
            CUDA_CHECK(cudaDeviceSynchronize());
            double t = reloj();
            vfin = s.promedio_v();
            t_obs += reloj() - t;
        }
        if (it % cada_foto == 0) {
            CUDA_CHECK(cudaDeviceSynchronize());
            double t = reloj();
            std::vector<double> u = s.bajar_u();
            FILE* f = fopen(sizeof(T) == 8 ? "foto_double.bin" : "foto_float.bin", "wb");
            fwrite(u.data(), sizeof(double), u.size(), f);      // en double, siempre
            fclose(f);
            t_foto += reloj() - t;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double t_total = reloj() - t0;
    t_act = t_total - t_obs - t_foto;           // los kernels corren mientras la CPU sigue

    std::vector<double> u = s.bajar_u();
    double err = -1;
    if (FILE* f = fopen("final_serial.bin", "rb")) {
        std::vector<double> ref(s.n);
        if (fread(ref.data(), sizeof(double), s.n, f) == s.n) {
            err = 0;
            for (size_t c = 0; c < s.n; c++) err = std::fmax(err, std::fabs(u[c] - ref[c]));
        }
        fclose(f);
    }
    double mceldas = double(s.n) * pasos / t_act / 1e6;
    if (g_csv)
        printf("%s,%d.%d,%d,%s,%d,%.4f,%.4f,%.4f,%.4f,%.1f,%.2e,%.6f\n", g_prop.name, g_prop.major,
               g_prop.minor, log2N, version, pasos, t_total, t_act, t_obs, t_foto, mceldas, err, vfin);
    else {
        printf("Gray-Scott %s (%s), N = %d, %d pasos\n", version, g_prop.name, N, pasos);
        printf("  actualizar %8.3f s  (%5.1f %%)   %7.1f Mceldas/s\n", t_act, 100 * t_act / t_total, mceldas);
        printf("  observar   %8.3f s  (%5.1f %%)\n", t_obs, 100 * t_obs / t_total);
        printf("  guardar    %8.3f s  (%5.1f %%)\n", t_foto, 100 * t_foto / t_total);
        printf("  total      %8.3f s\n", t_total);
        if (err >= 0) printf("  max |u - u_serial| = %.1e\n", err);
        else printf("  (sin final_serial.bin para comparar: correr antes ./gs_serial con el mismo N)\n");
    }
}

// Versión 5: 8 x 8 sistemas con distintos (F, k), uno por uno o todos juntos.
void barrido(int log2N, int pasos) {
    std::vector<double> Fh, kh;
    // F crece hacia abajo; en cada fila, k recorre la franja donde hay patrones (afuera de
    // ella, el sistema queda uniforme: todo u o todo v). La franja se curva: kc es su centro.
    const double kc[8] = {0.0505, 0.054, 0.057, 0.0595, 0.061, 0.0625, 0.063, 0.062};
    for (int a = 0; a < 8; a++)
        for (int b = 0; b < 8; b++) {
            Fh.push_back(0.014 + 0.007 * a);
            kh.push_back(kc[a] + 0.0009 * (b - 3.5));
        }
    int N = 1 << log2N, M = int(Fh.size());
    double ms[2];
    for (int modo = 0; modo < 2; modo++) {
        Sistemas<float> r(N, Fh, kh);
        CUDA_CHECK(cudaDeviceSynchronize());
        double t0 = reloj();
        for (int it = 0; it < pasos; it++) {
            if (modo == 0)
                for (int m = 0; m < M; m++) r.lanzar(m, 1);    // uno por uno: M lanzamientos
            else
                r.lanzar(0, M);                              // todos juntos: un lanzamiento
            r.intercambiar();
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        ms[modo] = 1e3 * (reloj() - t0);
        if (modo == 1) {                                     // el mapa de patrones
            std::vector<double> u = r.bajar_u();
            std::vector<float> f(u.begin(), u.end());
            FILE* fo = fopen("mapa.bin", "wb");
            fwrite(f.data(), sizeof(float), f.size(), fo);
            fclose(fo);
            fo = fopen("mapa_fk.txt", "w");                  // los parámetros de cada sistema
            for (int m = 0; m < M; m++) fprintf(fo, "%.4f %.4f\n", Fh[m], kh[m]);
            fclose(fo);
        }
    }
    double celdas = double(M) * N * N * pasos;
    const char* nombre[2] = {"5 uno por uno", "5 todos juntos"};
    for (int modo = 0; modo < 2; modo++) {
        if (g_csv)
            printf("%s,%d.%d,%d,%s,%d,%.4f,%.4f,0,0,%.1f,-1,0\n", g_prop.name, g_prop.major,
                   g_prop.minor, log2N, nombre[modo], pasos, ms[modo] / 1e3, ms[modo] / 1e3,
                   celdas / (ms[modo] / 1e3) / 1e6);
        else
            printf("%-16s %d sistemas de %d x %d, %d pasos: %8.1f ms   %8.1f Mceldas/s\n",
                   nombre[modo], M, N, N, pasos, ms[modo], celdas / (ms[modo] / 1e3) / 1e6);
    }
    if (!g_csv) printf("La u final de los %d sistemas quedó en mapa.bin (float32, %d x %d x %d)\n", M, M, N, N);
}

int main(int argc, char** argv) {
    std::vector<std::string> pos;
    bool modo_barrido = false;
    for (int a = 1; a < argc; a++) {
        std::string s = argv[a];
        if (s == "--csv") g_csv = true;
        else if (s == "--barrido") modo_barrido = true;
        else pos.push_back(s);
    }
    CUDA_CHECK(cudaGetDeviceProperties(&g_prop, 0));
    if (modo_barrido) {
        barrido(pos.size() > 0 ? atoi(pos[0].c_str()) : 7, pos.size() > 1 ? atoi(pos[1].c_str()) : 10000);
        return 0;
    }
    int log2N = pos.size() > 0 ? atoi(pos[0].c_str()) : 9;
    int pasos = pos.size() > 1 ? atoi(pos[1].c_str()) : 2000;
    un_sistema<double>("3 gpu residente", log2N, pasos);
    un_sistema<float>("4 gpu float", log2N, pasos);
    return 0;
}
