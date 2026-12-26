// gs_serial.cpp — ICNPG, encuentro 14, versión 0: el código serial "como lo escribiría cualquiera"
//
// Reacción-difusión de Gray-Scott en una grilla de N x N con bordes periódicos:
//
//     du/dt = Du ∇²u - u v² + F (1 - u)
//     dv/dt = Dv ∇²v + u v² - (F + k) v
//
// Euler explícito con dt = 1, dx = 1, laplaciano de 5 puntos. Cada "cada_obs" pasos se mide
// un observable (el promedio de v) y cada "cada_foto" pasos se guarda una foto de u.
//
// Este código funciona y es correcto. Tiene los hábitos de un código serial típico, que no
// son errores, pero que hay que revisar antes de llevarlo a la GPU:
//   - la grilla es un double** (un arreglo de filas, cada una por su lado en memoria)
//   - los bordes periódicos se resuelven con % dentro del lazo
//   - la foto se guarda en texto
//
// Mide cuánto tiempo va a cada parte (actualizar, observar, guardar): antes de paralelizar
// hay que saber dónde se va el tiempo (Amdahl).
//
// Compilar:  g++ -O3 gs_serial.cpp -o gs_serial
// Correr:    ./gs_serial [log2N] [pasos] [--csv]      (por defecto N = 512, 2000 pasos)
// Deja la u final en final_serial.bin: es la referencia de las otras versiones.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

const double Du = 0.16, Dv = 0.08, F = 0.060, k = 0.062;
const int cada_obs = 10, cada_foto = 500;

// Condición inicial: u = 1, v = 0, y un cuadrado en el centro con u = 1/2, v = 1/4, más un
// poco de ruido. El ruido sale de una función de (i, j), así todas las versiones del
// programa arrancan exactamente igual.
double ruido(int i, int j) {
    unsigned h = i * 73856093u ^ j * 19349663u;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    return (h & 0xffffff) / double(0x1000000);
}

double reloj() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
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

    double **u = new double*[N], **v = new double*[N];
    double **un = new double*[N], **vn = new double*[N];
    for (int i = 0; i < N; i++) {
        u[i] = new double[N]; v[i] = new double[N];
        un[i] = new double[N]; vn[i] = new double[N];
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            bool centro = abs(i - N / 2) < N / 10 && abs(j - N / 2) < N / 10;
            u[i][j] = centro ? 0.5 : 1.0;
            v[i][j] = centro ? 0.25 : 0.0;
            u[i][j] += 0.02 * (ruido(i, j) - 0.5);
            v[i][j] += 0.02 * (ruido(j, i) - 0.5);
        }

    double t_act = 0, t_obs = 0, t_foto = 0, t0 = reloj();
    std::vector<double> promedio_v;
    for (int n = 1; n <= pasos; n++) {
        double t = reloj();
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                double lu = u[(i + 1) % N][j] + u[(i - 1 + N) % N][j] + u[i][(j + 1) % N] +
                            u[i][(j - 1 + N) % N] - 4 * u[i][j];
                double lv = v[(i + 1) % N][j] + v[(i - 1 + N) % N][j] + v[i][(j + 1) % N] +
                            v[i][(j - 1 + N) % N] - 4 * v[i][j];
                double uvv = u[i][j] * v[i][j] * v[i][j];
                un[i][j] = u[i][j] + Du * lu - uvv + F * (1 - u[i][j]);
                vn[i][j] = v[i][j] + Dv * lv + uvv - (F + k) * v[i][j];
            }
        std::swap(u, un);
        std::swap(v, vn);
        t_act += reloj() - t;

        if (n % cada_obs == 0) {
            t = reloj();
            double s = 0;
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++) s += v[i][j];
            promedio_v.push_back(s / (double(N) * N));
            t_obs += reloj() - t;
        }
        if (n % cada_foto == 0) {
            t = reloj();
            FILE* f = fopen("foto_serial.txt", "w");
            for (int i = 0; i < N; i++) {
                for (int j = 0; j < N; j++) fprintf(f, "%g ", u[i][j]);
                fprintf(f, "\n");
            }
            fclose(f);
            t_foto += reloj() - t;
        }
    }
    double t_total = reloj() - t0;

    FILE* f = fopen("final_serial.bin", "wb");
    for (int i = 0; i < N; i++) fwrite(u[i], sizeof(double), N, f);
    fclose(f);

    double mceldas = double(N) * N * pasos / t_act / 1e6;
    double vfin = promedio_v.empty() ? 0 : promedio_v.back();
    if (csv)
        printf("CPU,0,%d,0 serial,%d,%.4f,%.4f,%.4f,%.4f,%.1f,0,%.6f\n", log2N, pasos, t_total,
               t_act, t_obs, t_foto, mceldas, vfin);
    else {
        printf("Gray-Scott serial, N = %d, %d pasos\n", N, pasos);
        printf("  actualizar %8.3f s  (%5.1f %%)   %7.1f Mceldas/s\n", t_act, 100 * t_act / t_total, mceldas);
        printf("  observar   %8.3f s  (%5.1f %%)\n", t_obs, 100 * t_obs / t_total);
        printf("  guardar    %8.3f s  (%5.1f %%)\n", t_foto, 100 * t_foto / t_total);
        printf("  total      %8.3f s\n", t_total);
        printf("  <v> final = %.6f   (referencia guardada en final_serial.bin)\n", vfin);
    }
    return 0;
}
