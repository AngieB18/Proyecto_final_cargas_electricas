"""
=============================================================
  SIMULACIÓN DE CARGAS ELÉCTRICAS
  Minimización de energía electrostática
  Proyecto de Electricidad y Magnetismo - 2026
=============================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import TwoSlopeNorm
import os
import imageio.v2 as imageio
from tqdm import tqdm

# ─────────────────────────────────────────────
#  PARÁMETROS GLOBALES
# ─────────────────────────────────────────────
N   = 50          # Número de cargas
L   = 5.0         # Dominio [-L, L] × [-L, L]
k   = 1.0         # Constante de Coulomb (unidades arbitrarias)
DELTA = 0.2       # Paso máximo de desplazamiento
MAX_ITER = 30000  # Iteraciones máximas
SEED = 42         # Semilla para reproducibilidad

# Carpetas de salida
os.makedirs("frames_positivas",   exist_ok=True)
os.makedirs("frames_mixtas",      exist_ok=True)
os.makedirs("resultados",         exist_ok=True)

# ─────────────────────────────────────────────
#  FUNCIONES FÍSICAS
# ─────────────────────────────────────────────

def energia_total(pos, cargas):
    """Energía electrostática total U = k Σ_{i<j} qi*qj / |ri - rj|"""
    U = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            r  = np.sqrt(dx**2 + dy**2)
            if r > 1e-10:
                U += k * cargas[i] * cargas[j] / r
    return U


def energia_total_rapida(pos, cargas):
    """Versión vectorizada (más rápida con numpy)."""
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]   # (N,N,2)
    r    = np.sqrt((diff**2).sum(axis=2))                   # (N,N)
    np.fill_diagonal(r, np.inf)
    qq   = cargas[:, np.newaxis] * cargas[np.newaxis, :]    # (N,N)
    U    = 0.5 * k * np.sum(qq / r)                         # factor 1/2 porque suma doble
    return U


def delta_energia(pos, cargas, idx, nueva_pos):
    """Cambio de energía al mover solo la carga idx a nueva_pos."""
    diff_old = pos[idx] - pos          # (N,2)
    diff_new = nueva_pos - pos         # (N,2)
    r_old = np.sqrt((diff_old**2).sum(axis=1))
    r_new = np.sqrt((diff_new**2).sum(axis=1))
    r_old[idx] = np.inf
    r_new[idx] = np.inf
    dU = k * cargas[idx] * np.sum(cargas * (1/r_new - 1/r_old))
    return dU


def potencial_electrico(x, y, pos, cargas):
    """V(x,y) = k Σ qi / |r - ri|  sobre una malla."""
    V = np.zeros_like(x)
    for i in range(len(cargas)):
        dx = x - pos[i, 0]
        dy = y - pos[i, 1]
        r  = np.sqrt(dx**2 + dy**2)
        r  = np.maximum(r, 1e-2)      # evita singularidades
        V += k * cargas[i] / r
    return V


def campo_electrico(x, y, pos, cargas):
    """E(x,y) = k Σ qi (r - ri) / |r - ri|^3"""
    Ex = np.zeros_like(x)
    Ey = np.zeros_like(y)
    for i in range(len(cargas)):
        dx = x - pos[i, 0]
        dy = y - pos[i, 1]
        r3 = (dx**2 + dy**2)**1.5
        r3 = np.maximum(r3, 1e-3)
        Ex += k * cargas[i] * dx / r3
        Ey += k * cargas[i] * dy / r3
    return Ex, Ey


def distancia_promedio(pos):
    """Distancia promedio entre todos los pares de cargas."""
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    r    = np.sqrt((diff**2).sum(axis=2))
    idx  = np.triu_indices(N, k=1)
    return r[idx].mean()

# ─────────────────────────────────────────────
#  VISUALIZACIÓN: SCATTER PLOT
# ─────────────────────────────────────────────

def scatter_config(pos, cargas, titulo, nombre_archivo, energia=None):
    fig, ax = plt.subplots(figsize=(6, 6))
    colores = ['red' if q > 0 else 'blue' for q in cargas]
    ax.scatter(pos[:, 0], pos[:, 1], c=colores, s=60, edgecolors='k', linewidths=0.5, zorder=3)
    ax.set_xlim(-L - 0.3, L + 0.3)
    ax.set_ylim(-L - 0.3, L + 0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(titulo, fontsize=11)
    ax.set_aspect('equal')
    ax.axhline(0, color='gray', lw=0.5, alpha=0.4)
    ax.axvline(0, color='gray', lw=0.5, alpha=0.4)
    ax.add_patch(plt.Rectangle((-L, -L), 2*L, 2*L,
                               fill=False, edgecolor='black', lw=1.5, linestyle='--'))
    from matplotlib.lines import Line2D
    leyenda = [Line2D([0],[0], marker='o', color='w', markerfacecolor='red',
                       markersize=9, label='Carga +1'),
               Line2D([0],[0], marker='o', color='w', markerfacecolor='blue',
                       markersize=9, label='Carga -1')]
    ax.legend(handles=leyenda, loc='upper right', fontsize=8)
    if energia is not None:
        ax.text(0.02, 0.02, f"U = {energia:.3f}", transform=ax.transAxes,
                fontsize=9, color='darkgreen',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    plt.tight_layout()
    plt.savefig(nombre_archivo, dpi=90)
    plt.close()

# ─────────────────────────────────────────────
#  SIMULACIÓN PRINCIPAL (Monte Carlo greedy)
# ─────────────────────────────────────────────

def simular(cargas, semilla, carpeta_frames, label=""):
    rng = np.random.default_rng(semilla)
    pos = rng.uniform(-L, L, (N, 2))

    U_actual  = energia_total_rapida(pos, cargas)
    hist_iter = []
    hist_U    = []
    hist_dist = []
    frame_paths = []

    # Frame inicial
    path0 = f"{carpeta_frames}/frame_000000.png"
    scatter_config(pos, cargas, f"{label} — Iteración 0", path0, U_actual)
    frame_paths.append(path0)

    aceptados = 0
    print(f"\n{'='*50}")
    print(f"  Simulando: {label}")
    print(f"{'='*50}")

    for it in tqdm(range(MAX_ITER), desc=label):
        idx = rng.integers(0, N)
        desplazamiento = rng.uniform(-DELTA, DELTA, 2)
        nueva_pos_i    = pos[idx] + desplazamiento

        # Verificar dominio
        if np.any(np.abs(nueva_pos_i) > L):
            continue

        dU = delta_energia(pos, cargas, idx, nueva_pos_i)

        if dU < 0:
            pos[idx]  = nueva_pos_i
            U_actual += dU
            aceptados += 1

            hist_iter.append(aceptados)
            hist_U.append(U_actual)
            hist_dist.append(distancia_promedio(pos))

            # Guardar frame cada 50 aceptados
            if aceptados % 50 == 0:
                path = f"{carpeta_frames}/frame_{aceptados:06d}.png"
                scatter_config(pos, cargas,
                               f"{label} — Paso {aceptados}",
                               path, U_actual)
                frame_paths.append(path)

    # Frame final siempre
    path_fin = f"{carpeta_frames}/frame_{aceptados:06d}_final.png"
    scatter_config(pos, cargas, f"{label} — FINAL (paso {aceptados})", path_fin, U_actual)
    frame_paths.append(path_fin)

    print(f"  Pasos aceptados: {aceptados}")
    print(f"  Energía final:   {U_actual:.4f}")

    return pos, cargas, hist_iter, hist_U, hist_dist, frame_paths

# ─────────────────────────────────────────────
#  HACER VIDEO
# ─────────────────────────────────────────────

def hacer_video(frame_paths, nombre_video, fps=12):
    writer = imageio.get_writer(nombre_video, fps=fps)
    for path in frame_paths:
        if os.path.exists(path):
            writer.append_data(imageio.imread(path))
    writer.close()
    print(f"  Video guardado: {nombre_video}")

# ─────────────────────────────────────────────
#  ANÁLISIS: U(t), histograma, dist vs U
# ─────────────────────────────────────────────

def graficar_energia_vs_tiempo(hist_iter, hist_U, label, archivo):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hist_iter, hist_U, color='steelblue', lw=1.2, alpha=0.85)
    ax.set_xlabel("Iteración aceptada t", fontsize=12)
    ax.set_ylabel("Energía total U(t)", fontsize=12)
    ax.set_title(f"Evolución de la energía — {label}", fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")


def graficar_histograma_energia(hist_U, label, archivo, color='steelblue'):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hist_U, bins=60, color=color, edgecolor='white', linewidth=0.4, alpha=0.85)
    ax.set_xlabel("Energía total U", fontsize=12)
    ax.set_ylabel("Frecuencia", fontsize=12)
    ax.set_title(f"Histograma de energías — {label}", fontsize=13)
    ax.axvline(np.mean(hist_U), color='red', lw=1.5, linestyle='--', label=f"Media = {np.mean(hist_U):.2f}")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")


def graficar_energia_vs_distancia(hist_dist, hist_U, label, archivo):
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(hist_dist, hist_U, c=range(len(hist_U)),
                    cmap='plasma', s=4, alpha=0.6)
    plt.colorbar(sc, ax=ax, label='Iteración')
    ax.set_xlabel("Distancia promedio entre cargas", fontsize=12)
    ax.set_ylabel("Energía total U", fontsize=12)
    ax.set_title(f"Energía vs Distancia promedio — {label}", fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")


def comparar_histogramas(hist_U_1, hist_U_2, label1, label2, archivo):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    for ax, hist_U, label, color in zip(axes,
                                        [hist_U_1, hist_U_2],
                                        [label1, label2],
                                        ['steelblue', 'coral']):
        ax.hist(hist_U, bins=60, color=color, edgecolor='white', lw=0.4, alpha=0.85)
        ax.axvline(np.mean(hist_U), color='black', lw=1.5, linestyle='--',
                   label=f"Media = {np.mean(hist_U):.2f}")
        ax.set_xlabel("Energía total U", fontsize=11)
        ax.set_ylabel("Frecuencia", fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Comparación de histogramas — distintas condiciones iniciales", fontsize=13)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")

# ─────────────────────────────────────────────
#  MAPA DE CALOR: energía fijando N-1 cargas
# ─────────────────────────────────────────────

def mapa_calor_energia_una_carga(pos_final, cargas, archivo):
    """Fija todas las cargas menos la primera, barre posiciones y calcula U."""
    resolucion = 80
    xs = np.linspace(-L, L, resolucion)
    ys = np.linspace(-L, L, resolucion)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = np.zeros_like(XX)

    pos_copia = pos_final.copy()
    for i, (x, y) in enumerate(zip(XX.ravel(), YY.ravel())):
        pos_copia[0] = [x, y]
        ZZ.ravel()[i] = energia_total_rapida(pos_copia, cargas)

    fig, ax = plt.subplots(figsize=(7, 6))
    norm = TwoSlopeNorm(vmin=ZZ.min(), vcenter=np.percentile(ZZ, 50), vmax=ZZ.max())
    cf = ax.contourf(XX, YY, ZZ, levels=60, cmap='RdYlBu_r', norm=norm)
    plt.colorbar(cf, ax=ax, label="Energía total U")
    # Cargas fijas (todas menos la primera)
    for i in range(1, N):
        c = 'red' if cargas[i] > 0 else 'blue'
        ax.plot(pos_final[i, 0], pos_final[i, 1], 'o', color=c,
                markersize=5, markeredgecolor='k', lw=0.5)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("Mapa de calor: energía al mover una carga\n(resto fijas)", fontsize=12)
    ax.set_xlim(-L, L); ax.set_ylim(-L, L)
    plt.tight_layout()
    plt.savefig(archivo, dpi=130)
    plt.close()
    print(f"  Guardado: {archivo}")

# ─────────────────────────────────────────────
#  MAPA DE CALOR: potencial eléctrico V(x,y)
# ─────────────────────────────────────────────

def mapa_calor_potencial(pos_final, cargas, label, archivo):
    resolucion = 200
    xs = np.linspace(-L, L, resolucion)
    ys = np.linspace(-L, L, resolucion)
    XX, YY = np.meshgrid(xs, ys)
    VV = potencial_electrico(XX, YY, pos_final, cargas)

    fig, ax = plt.subplots(figsize=(7, 6))
    # Escala simétrica centrada en 0 para mezcla, libre para positivas
    if np.any(cargas < 0):
        vmax = np.percentile(np.abs(VV), 98)
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        cmap = 'RdBu_r'
    else:
        norm = None
        cmap = 'hot_r'

    cf = ax.contourf(XX, YY, VV, levels=80, cmap=cmap, norm=norm)
    plt.colorbar(cf, ax=ax, label="Potencial V(x,y)")
    for i in range(N):
        c = 'red' if cargas[i] > 0 else 'blue'
        ax.plot(pos_final[i, 0], pos_final[i, 1], 'o', color=c,
                markersize=4, markeredgecolor='k', lw=0.4, zorder=5)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Mapa de calor del potencial eléctrico V(x,y)\n{label}", fontsize=12)
    ax.set_xlim(-L, L); ax.set_ylim(-L, L)
    plt.tight_layout()
    plt.savefig(archivo, dpi=130)
    plt.close()
    print(f"  Guardado: {archivo}")

# ─────────────────────────────────────────────
#  CAMPO ELÉCTRICO: vectores y mapa de magnitud
# ─────────────────────────────────────────────

def graficar_campo_electrico(pos_final, cargas, label, archivo):
    resolucion_mapa = 200
    resolucion_vec  = 25

    xs_m = np.linspace(-L, L, resolucion_mapa)
    ys_m = np.linspace(-L, L, resolucion_mapa)
    XX_m, YY_m = np.meshgrid(xs_m, ys_m)
    Ex_m, Ey_m = campo_electrico(XX_m, YY_m, pos_final, cargas)
    mag_m = np.sqrt(Ex_m**2 + Ey_m**2)

    xs_v = np.linspace(-L, L, resolucion_vec)
    ys_v = np.linspace(-L, L, resolucion_vec)
    XX_v, YY_v = np.meshgrid(xs_v, ys_v)
    Ex_v, Ey_v = campo_electrico(XX_v, YY_v, pos_final, cargas)
    mag_v = np.sqrt(Ex_v**2 + Ey_v**2)
    # Normalizar vectores para que todos tengan igual longitud
    Ex_n = Ex_v / (mag_v + 1e-10)
    Ey_n = Ey_v / (mag_v + 1e-10)

    fig, ax = plt.subplots(figsize=(8, 7))
    # Mapa de magnitud en escala log para apreciar variación
    log_mag = np.log1p(mag_m)
    cf = ax.contourf(XX_m, YY_m, log_mag, levels=80, cmap='inferno')
    cbar = plt.colorbar(cf, ax=ax)
    cbar.set_label("log(1 + |E|)", fontsize=10)

    # Vectores normalizados (dirección)
    ax.quiver(XX_v, YY_v, Ex_n, Ey_n,
              color='white', alpha=0.6, scale=30, width=0.003)

    # Posiciones de cargas
    for i in range(N):
        c = 'red' if cargas[i] > 0 else 'cyan'
        ax.plot(pos_final[i, 0], pos_final[i, 1], 'o', color=c,
                markersize=5, markeredgecolor='k', lw=0.5, zorder=5)

    from matplotlib.lines import Line2D
    leyenda = [Line2D([0],[0], marker='o', color='w', markerfacecolor='red',
                       markersize=8, label='Carga +1'),
               Line2D([0],[0], marker='o', color='w', markerfacecolor='cyan',
                       markersize=8, label='Carga -1')]
    ax.legend(handles=leyenda, loc='upper right', fontsize=9)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Campo eléctrico (magnitud + dirección)\n{label}", fontsize=12)
    ax.set_xlim(-L, L); ax.set_ylim(-L, L)
    plt.tight_layout()
    plt.savefig(archivo, dpi=130)
    plt.close()
    print(f"  Guardado: {archivo}")

# ─────────────────────────────────────────────
#  COMPARACIÓN CONFIGURACIÓN INICIAL vs FINAL
# ─────────────────────────────────────────────

def comparar_inicial_final(pos_ini, pos_fin, cargas, U_ini, U_fin, label, archivo):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, pos, titulo, U in zip(axes,
                                   [pos_ini, pos_fin],
                                   [f"Configuración INICIAL\nU = {U_ini:.3f}",
                                    f"Configuración FINAL\nU = {U_fin:.3f}"],
                                   [U_ini, U_fin]):
        colores = ['red' if q > 0 else 'blue' for q in cargas]
        ax.scatter(pos[:, 0], pos[:, 1], c=colores, s=70,
                   edgecolors='k', linewidths=0.5)
        ax.set_xlim(-L-0.3, L+0.3); ax.set_ylim(-L-0.3, L+0.3)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title(titulo, fontsize=12)
        ax.set_aspect('equal')
        ax.add_patch(plt.Rectangle((-L, -L), 2*L, 2*L,
                                   fill=False, edgecolor='black',
                                   lw=1.5, linestyle='--'))
        ax.grid(True, alpha=0.2)
    fig.suptitle(f"Comparación inicial vs final — {label}", fontsize=13)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")

# ═════════════════════════════════════════════
#  PROGRAMA PRINCIPAL
# ═════════════════════════════════════════════

if __name__ == "__main__":

    print("\n" + "═"*55)
    print("  PROYECTO: Simulación de cargas eléctricas")
    print("  Minimización de energía electrostática")
    print("═"*55)

    # ── CASO 1: Cargas iguales (+1) ──────────────────────────
    print("\n>>> CASO 1: Todas las cargas positivas (+1)")
    cargas_pos = np.ones(N)

    # Posición inicial para comparación
    rng_ini = np.random.default_rng(SEED)
    pos_ini_pos = rng_ini.uniform(-L, L, (N, 2))
    U_ini_pos   = energia_total_rapida(pos_ini_pos, cargas_pos)

    pos_fin_pos, _, hist_iter_pos, hist_U_pos, hist_dist_pos, frames_pos = \
        simular(cargas_pos, SEED, "frames_positivas", "Cargas +1")

    U_fin_pos = hist_U_pos[-1]

    # ── CASO 2: Cargas mixtas (+1 y -1) ──────────────────────
    print("\n>>> CASO 2: Cargas mixtas (+1 y -1)")
    cargas_mix = np.array([+1.0 if i < N//2 else -1.0 for i in range(N)])

    rng_ini2 = np.random.default_rng(SEED)
    pos_ini_mix = rng_ini2.uniform(-L, L, (N, 2))
    U_ini_mix   = energia_total_rapida(pos_ini_mix, cargas_mix)

    pos_fin_mix, _, hist_iter_mix, hist_U_mix, hist_dist_mix, frames_mix = \
        simular(cargas_mix, SEED, "frames_mixtas", "Cargas mixtas")

    U_fin_mix = hist_U_mix[-1]

    # ── CASO 3: Diferente semilla (para comparar histogramas) ─
    print("\n>>> CASO 3: Cargas +1, semilla diferente (comparación)")
    _, _, hist_iter_pos2, hist_U_pos2, hist_dist_pos2, _ = \
        simular(cargas_pos, SEED + 99, "frames_positivas", "Cargas +1 (semilla 2)")

    # ─────────────────────────────────────────────
    print("\n>>> Generando videos...")
    hacer_video(frames_pos, "resultados/video_positivas.mp4", fps=10)
    hacer_video(frames_mix, "resultados/video_mixtas.mp4",    fps=10)

    # ─────────────────────────────────────────────
    print("\n>>> Generando análisis y gráficas...")

    # Comparación inicial vs final
    comparar_inicial_final(pos_ini_pos, pos_fin_pos, cargas_pos,
                           U_ini_pos, U_fin_pos,
                           "Cargas +1",
                           "resultados/comparacion_inicial_final_pos.png")

    comparar_inicial_final(pos_ini_mix, pos_fin_mix, cargas_mix,
                           U_ini_mix, U_fin_mix,
                           "Cargas mixtas",
                           "resultados/comparacion_inicial_final_mix.png")

    # U(t) vs iteración
    graficar_energia_vs_tiempo(hist_iter_pos, hist_U_pos,
                               "Cargas +1",
                               "resultados/energia_vs_tiempo_pos.png")
    graficar_energia_vs_tiempo(hist_iter_mix, hist_U_mix,
                               "Cargas mixtas",
                               "resultados/energia_vs_tiempo_mix.png")

    # Histogramas individuales
    graficar_histograma_energia(hist_U_pos, "Cargas +1",
                                "resultados/histograma_energia_pos.png", 'steelblue')
    graficar_histograma_energia(hist_U_mix, "Cargas mixtas",
                                "resultados/histograma_energia_mix.png", 'coral')

    # Comparación de histogramas (distintas condiciones iniciales)
    comparar_histogramas(hist_U_pos, hist_U_pos2,
                         "Cargas +1 (semilla 1)", "Cargas +1 (semilla 2)",
                         "resultados/comparacion_histogramas.png")

    # Energía vs distancia promedio
    graficar_energia_vs_distancia(hist_dist_pos, hist_U_pos,
                                  "Cargas +1",
                                  "resultados/energia_vs_distancia_pos.png")
    graficar_energia_vs_distancia(hist_dist_mix, hist_U_mix,
                                  "Cargas mixtas",
                                  "resultados/energia_vs_distancia_mix.png")

    # Mapa de calor: energía moviendo una carga
    print("\n>>> Mapa de calor de energía (una carga móvil)...")
    mapa_calor_energia_una_carga(pos_fin_pos, cargas_pos,
                                 "resultados/mapa_calor_energia_pos.png")
    mapa_calor_energia_una_carga(pos_fin_mix, cargas_mix,
                                 "resultados/mapa_calor_energia_mix.png")

    # Mapa de calor del potencial V(x,y)
    print("\n>>> Mapa de calor del potencial eléctrico...")
    mapa_calor_potencial(pos_fin_pos, cargas_pos,
                         "Cargas +1 (configuración final)",
                         "resultados/mapa_potencial_pos.png")
    mapa_calor_potencial(pos_fin_mix, cargas_mix,
                         "Cargas mixtas (configuración final)",
                         "resultados/mapa_potencial_mix.png")

    # Campo eléctrico
    print("\n>>> Campo eléctrico (configuración final)...")
    graficar_campo_electrico(pos_fin_pos, cargas_pos,
                             "Cargas +1 (final)",
                             "resultados/campo_electrico_pos.png")
    graficar_campo_electrico(pos_fin_mix, cargas_mix,
                             "Cargas mixtas (final)",
                             "resultados/campo_electrico_mix.png")

    # ─────────────────────────────────────────────
    print("\n" + "═"*55)
    print("  ✓ SIMULACIÓN COMPLETADA")
    print(f"  Caso +1  → U_ini = {U_ini_pos:.3f}  →  U_fin = {U_fin_pos:.3f}")
    print(f"  Caso mix → U_ini = {U_ini_mix:.3f}  →  U_fin = {U_fin_mix:.3f}")
    print("\n  Archivos generados en: resultados/")
    print("  Videos en: resultados/video_*.mp4")
    print("═"*55)
