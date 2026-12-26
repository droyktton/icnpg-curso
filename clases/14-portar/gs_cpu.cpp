// gs_cpu.cpp — ICNPG, encuentro 14, versión 1: el mismo código, bien escrito para la CPU
//
// Antes de comparar con la GPU hay que tener una versión de CPU razonable: si no, la
// "aceleración" mide lo mal que estaba escrito el serial. Cambios respecto de gs_serial.cpp:
//
//   1. un solo arreglo plano por campo (u[i*N + j]): las filas quedan seguidas en memoria
//   2. los bordes periódicos fuera del lazo interno: sin %, y el compilador puede vectorizar
//   3. la foto en binario (fwrite), no en texto
//   4. OpenMP: las filas se reparten entre los núcleos (los mismos de la GPU: cada celda
//      nueva depende solo de las viejas, así que todas se pueden calcular a la vez)
//
// Compilar:  g++ -O3 -march=native -fopenmp gs_cpu.cpp -o gs_cpu
// Correr:    ./gs_cpu [log2N] [pasos] [--csv]        (OMP_NUM_THREADS fija los hilos)
// Compara la u final con final_serial.bin, si existe y es del mismo tamaño.

#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

const double Du = 0.16, Dv = 0.08, F = 0.060, k = 0.062;
const int cada_obs = 10, cada_foto = 500;

double ruido(int i, int j) {
    unsigned h = i * 73856093u ^ j * 19349663u;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    return (h & 0xffffff) / double(0x1000000);
}

double reloj() { return omp_get_wtime(); }

// Una celda: la misma cuenta que en el serial. arriba/abajo son las filas vecinas;
// jm/jp, las columnas vecinas.
static inline void celda(const double* u, const double* v, double* un, double* vn,
                         const double* ua, const double* ub, const double* va, const double* vb,
                         int j, int jm, int jp) {
    double lu = ua[j] + ub[j] + u[jp] + u[jm] - 4 * u[j];
    double lv = va[j] + vb[j] + v[jp] + v[jm] - 4 * v[j];
    double uvv = u[j] * v[j] * v[j];
    un[j] = u[j] + Du * lu - uvv + F * (1 - u[j]);
    vn[j] = v[j] + Dv * lv + uvv - (F + k) * v[j];
}

void paso(const double* u, const double* v, double* un, double* vn, int N) {
#pragma omp parallel for
    for (int i = 0; i < N; i++) {
        size_t f = size_t(i) * N, fa = size_t(i == 0 ? N - 1 : i - 1) * N,
               fb = size_t(i == N - 1 ? 0 : i + 1) * N;
        const double *ui = u + f, *vi = v + f;
        double *uni = un + f, *vni = vn + f;
        celda(ui, vi, uni, vni, u + fa, u + fb, v + fa, v + fb, 0, N - 1, 1);
        for (int j = 1; j < N - 1; j++)                 // el interior: sin ramas, vectorizable
            celda(ui, vi, uni, vni, u + fa, u + fb, v + fa, v + fb, j, j - 1, j + 1);
        celda(ui, vi, uni, vni, u + fa, u + fb, v + fa, v + fb, N - 1, N - 2, 0);
    }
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
    size_t n = size_t(N) * N;

    std::vector<double> u(n), v(n), un(n), vn(n);
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            bool centro = abs(i - N / 2) < N / 10 && abs(j - N / 2) < N / 10;
            u[i * size_t(N) + j] = (centro ? 0.5 : 1.0) + 0.02 * (ruido(i, j) - 0.5);
            v[i * size_t(N) + j] = (centro ? 0.25 : 0.0) + 0.02 * (ruido(j, i) - 0.5);
        }

    double t_act = 0, t_obs = 0, t_foto = 0, t0 = reloj(), vfin = 0;
    for (int it = 1; it <= pasos; it++) {
        double t = reloj();
        paso(u.data(), v.data(), un.data(), vn.data(), N);
        u.swap(un);
        v.swap(vn);
        t_act += reloj() - t;

        if (it % cada_obs == 0) {
            t = reloj();
            double s = 0;
#pragma omp parallel for reduction(+ : s)
            for (size_t c = 0; c < n; c++) s += v[c];
            vfin = s / double(n);
            t_obs += reloj() - t;
        }
        if (it % cada_foto == 0) {
            t = reloj();
            FILE* f = fopen("foto_cpu.bin", "wb");
            fwrite(u.data(), sizeof(double), n, f);
            fclose(f);
            t_foto += reloj() - t;
        }
    }
    double t_total = reloj() - t0;

    // Verificación contra el serial: la misma cuenta, el mismo orden de las sumas en cada
    // celda, así que debería coincidir casi bit a bit (salvo FMA y vectorización).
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
    int hilos = omp_get_max_threads();
    if (csv)
        printf("CPU %d hilos,0,%d,1 cpu,%d,%.4f,%.4f,%.4f,%.4f,%.1f,%.2e,%.6f\n", hilos, log2N,
               pasos, t_total, t_act, t_obs, t_foto, mceldas, err, vfin);
    else {
        printf("Gray-Scott CPU (arreglos planos, %d hilos de OpenMP), N = %d, %d pasos\n", hilos, N, pasos);
        printf("  actualizar %8.3f s  (%5.1f %%)   %7.1f Mceldas/s\n", t_act, 100 * t_act / t_total, mceldas);
        printf("  observar   %8.3f s  (%5.1f %%)\n", t_obs, 100 * t_obs / t_total);
        printf("  guardar    %8.3f s  (%5.1f %%)\n", t_foto, 100 * t_foto / t_total);
        printf("  total      %8.3f s\n", t_total);
        if (err >= 0) printf("  max |u - u_serial| = %.1e %s\n", err, err < 1e-10 ? "ok" : "¡distinto!");
        else printf("  (sin final_serial.bin para comparar: correr antes ./gs_serial con el mismo N)\n");
    }
    return 0;
}
