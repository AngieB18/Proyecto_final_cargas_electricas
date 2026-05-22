"""
=============================================================
  SIMULACIÓN DE CARGAS ELÉCTRICAS
  Minimización de energía electrostática sobre malla discreta
  Proyecto de Electricidad y Magnetismo - 2026
=============================================================

SISTEMA DE REFERENCIA
---------------------
  - Origen  : centro del dominio (0, 0)
  - Eje x   : horizontal, rango [-L, L]
  - Eje y   : vertical,   rango [-L, L]
  - L = 5.0 (unidades arbitrarias de longitud)
  - Las cargas solo pueden ocupar nodos de una malla
    uniforme de (GRID_N × GRID_N) puntos sobre el dominio.
  - Constante de Coulomb k = 1 (unidades arbitrarias)
=============================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
import os
import imageio.v2 as imageio
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
#  PARÁMETROS GLOBALES
# ─────────────────────────────────────────────────────────────
N        = 50       # Número de cargas
L        = 5.0      # Semilado del dominio cuadrado [-L, L]×[-L, L]
k        = 1.0      # Constante de Coulomb (unidades arbitrarias)
GRID_N   = 40       # Nodos por eje → malla de GRID_N × GRID_N puntos
MAX_ITER = 60000    # Iteraciones máximas del algoritmo
SEED     = 42       # Semilla principal para reproducibilidad
FPS_VID  = 6        # Fotogramas por segundo del video
FRAME_CADA = 10     # Guardar frame cada N pasos aceptados

# Carpetas de salida
for d in ("frames_positivas", "frames_mixtas", "resultados"):
    os.makedirs(d, exist_ok=True)

# ─────────────────────────────────────────────────────────────
#  CONSTRUCCIÓN DE LA MALLA (sistema de referencia)
# ─────────────────────────────────────────────────────────────
# Se genera una malla uniforme de GRID_N × GRID_N nodos sobre
# el dominio [-L, L] × [-L, L], centrada en el origen (0, 0).
# Cada carga solo puede ocupar uno de estos nodos en todo momento.

_xs = np.linspace(-L, L, GRID_N)   # coordenadas x de los nodos
_ys = np.linspace(-L, L, GRID_N)   # coordenadas y de los nodos
_GX, _GY = np.meshgrid(_xs, _ys)
GRID = np.column_stack([_GX.ravel(), _GY.ravel()])  # (GRID_N², 2)
N_GRID = len(GRID)                                   # total de nodos

# ─────────────────────────────────────────────────────────────
#  FUNCIONES FÍSICAS
# ─────────────────────────────────────────────────────────────

def energia_total(pos, cargas):
    """
    Energía electrostática total:
        U = k  Σ_{i<j}  qi * qj / |ri - rj|
    Versión vectorizada con numpy.
    """
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]  # (N, N, 2)
    r    = np.sqrt((diff**2).sum(axis=2))                  # (N, N)
    np.fill_diagonal(r, np.inf)
    qq   = cargas[:, np.newaxis] * cargas[np.newaxis, :]   # (N, N)
    # Factor 0.5 porque la suma doble cuenta cada par dos veces
    U = 0.5 * k * np.sum(qq / r)
    return U


def delta_energia(pos, cargas, idx, nueva_pos):
    """
    Variación de energía ΔU al mover ÚNICAMENTE la carga `idx`
    desde pos[idx] hasta `nueva_pos`, dejando el resto fijas.
    Calcula solo las interacciones que cambian → O(N) en vez de O(N²).
    """
    diff_old = pos[idx] - pos           # vectores desde las demás a la pos actual
    diff_new = nueva_pos - pos          # vectores desde las demás a la nueva pos
    r_old = np.sqrt((diff_old**2).sum(axis=1))
    r_new = np.sqrt((diff_new**2).sum(axis=1))
    r_old[idx] = np.inf                 # excluir auto-interacción
    r_new[idx] = np.inf
    dU = k * cargas[idx] * np.sum(cargas * (1.0 / r_new - 1.0 / r_old))
    return dU


def potencial_electrico(XX, YY, pos, cargas):
    """
    Potencial eléctrico sobre una malla densa:
        V(r) = k  Σ_i  qi / |r - ri|
    Se evitan singularidades con un radio mínimo de 1e-2.
    """
    V = np.zeros_like(XX, dtype=float)
    for i in range(len(cargas)):
        dx = XX - pos[i, 0]
        dy = YY - pos[i, 1]
        r  = np.sqrt(dx**2 + dy**2)
        r  = np.maximum(r, 1e-2)
        V += k * cargas[i] / r
    return V


def campo_electrico(XX, YY, pos, cargas):
    """
    Campo eléctrico sobre una malla densa:
        E(r) = k  Σ_i  qi (r - ri) / |r - ri|³
    """
    Ex = np.zeros_like(XX, dtype=float)
    Ey = np.zeros_like(YY, dtype=float)
    for i in range(len(cargas)):
        dx = XX - pos[i, 0]
        dy = YY - pos[i, 1]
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

# ─────────────────────────────────────────────────────────────
#  VISUALIZACIÓN: SCATTER PLOT
# ─────────────────────────────────────────────────────────────

def scatter_config(pos, cargas, titulo, archivo, energia=None):
    """Scatter plot de la configuración de cargas."""
    fig, ax = plt.subplots(figsize=(6, 6))
    colores = ['red' if q > 0 else 'blue' for q in cargas]
    ax.scatter(pos[:, 0], pos[:, 1], c=colores, s=70,
               edgecolors='k', linewidths=0.5, zorder=3)
    ax.set_xlim(-L - 0.3, L + 0.3)
    ax.set_ylim(-L - 0.3, L + 0.3)
    ax.set_xlabel("x  [u.a.]", fontsize=11)
    ax.set_ylabel("y  [u.a.]", fontsize=11)
    ax.set_title(titulo, fontsize=11)
    ax.set_aspect('equal')
    # Ejes del sistema de referencia
    ax.axhline(0, color='gray', lw=0.7, alpha=0.5, linestyle='-')
    ax.axvline(0, color='gray', lw=0.7, alpha=0.5, linestyle='-')
    # Borde del dominio
    ax.add_patch(plt.Rectangle((-L, -L), 2*L, 2*L,
                                fill=False, edgecolor='black',
                                lw=1.5, linestyle='--'))
    leyenda = [Line2D([0],[0], marker='o', color='w', markerfacecolor='red',
                       markersize=9, label='Carga +1'),
               Line2D([0],[0], marker='o', color='w', markerfacecolor='blue',
                       markersize=9, label='Carga -1')]
    ax.legend(handles=leyenda, loc='upper right', fontsize=8)
    if energia is not None:
        ax.text(0.02, 0.02, f"U = {energia:.3f}",
                transform=ax.transAxes, fontsize=9, color='darkgreen',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    plt.tight_layout()
    plt.savefig(archivo, dpi=90)
    plt.close()

# ─────────────────────────────────────────────────────────────
#  SIMULACIÓN PRINCIPAL
#  Algoritmo: Monte Carlo greedy sobre malla discreta
# ─────────────────────────────────────────────────────────────

def simular(cargas, semilla, carpeta_frames, label=""):
    """
    Minimización greedy de energía electrostática.

    Reglas del algoritmo:
      1. Se selecciona una carga aleatoria i.
      2. Se elige un nodo aleatorio de la malla como destino.
      3. El movimiento se acepta si y solo si:
         a) El nodo destino NO está ocupado por otra carga.
         b) El movimiento REDUCE la energía total (ΔU < 0).
      4. Si se acepta, se registran iteración, energía y posiciones.

    Parámetros
    ----------
    cargas         : array (N,) con valores ±1
    semilla        : entero para reproducibilidad
    carpeta_frames : ruta donde guardar las imágenes del video
    label          : etiqueta descriptiva para títulos

    Retorna
    -------
    pos_ini   : posiciones iniciales (copia)
    pos       : posiciones finales
    hist_iter : lista de pasos aceptados en cada registro
    hist_U    : lista de energías en cada registro
    hist_dist : lista de distancias promedio en cada registro
    frames    : lista de rutas de imágenes guardadas
    """
    rng = np.random.default_rng(semilla)

    # ── Posiciones iniciales sobre nodos de la malla ──────────
    # Se eligen N nodos distintos al azar de la malla GRID
    idx_ini = rng.choice(N_GRID, size=N, replace=False)
    pos     = GRID[idx_ini].copy()      # (N, 2)  — posiciones en nodos
    pos_ini = pos.copy()                # guardar copia inicial

    # Conjunto de nodos ocupados (índices en GRID) para búsqueda O(1)
    ocupados = set(idx_ini.tolist())

    U_actual  = energia_total(pos, cargas)
    hist_iter = []
    hist_U    = []
    hist_dist = []
    frame_paths = []

    # Frame inicial
    path0 = f"{carpeta_frames}/frame_000000.png"
    scatter_config(pos, cargas, f"{label} — Iteración 0 (inicial)", path0, U_actual)
    frame_paths.append(path0)

    aceptados = 0
    print(f"\n{'='*55}")
    print(f"  Simulando: {label}")
    print(f"  Malla: {GRID_N}×{GRID_N} = {N_GRID} nodos")
    print(f"  Energía inicial: {U_actual:.4f}")
    print(f"{'='*55}")

    for _ in tqdm(range(MAX_ITER), desc=label):
        # 1. Seleccionar carga aleatoria
        i_carga = rng.integers(0, N)

        # 2. Seleccionar nodo destino aleatorio de la malla
        i_nodo_destino = int(rng.integers(0, N_GRID))
        nueva_pos = GRID[i_nodo_destino]

        # 3a. Verificar que el nodo destino NO esté ocupado
        if i_nodo_destino in ocupados:
            continue

        # 3b. Calcular ΔU y aceptar solo si reduce energía
        dU = delta_energia(pos, cargas, i_carga, nueva_pos)
        if dU < 0:
            # Liberar nodo anterior, ocupar nodo nuevo
            # Encontrar índice del nodo actual de la carga i_carga
            i_nodo_actual = int(np.where(
                np.all(GRID == pos[i_carga], axis=1)
            )[0][0])
            ocupados.discard(i_nodo_actual)
            ocupados.add(i_nodo_destino)

            pos[i_carga] = nueva_pos
            U_actual    += dU
            aceptados   += 1

            # Registrar datos
            hist_iter.append(aceptados)
            hist_U.append(U_actual)
            hist_dist.append(distancia_promedio(pos))

            # Guardar frame cada FRAME_CADA pasos aceptados
            if aceptados % FRAME_CADA == 0:
                path = f"{carpeta_frames}/frame_{aceptados:06d}.png"
                scatter_config(pos, cargas,
                               f"{label} — Paso {aceptados}",
                               path, U_actual)
                frame_paths.append(path)

    # Frame final siempre
    path_fin = f"{carpeta_frames}/frame_{aceptados:06d}_final.png"
    scatter_config(pos, cargas,
                   f"{label} — FINAL (paso {aceptados})",
                   path_fin, U_actual)
    frame_paths.append(path_fin)

    print(f"  Pasos aceptados : {aceptados}")
    print(f"  Energía final   : {U_actual:.4f}")

    return pos_ini, pos, hist_iter, hist_U, hist_dist, frame_paths

# ─────────────────────────────────────────────────────────────
#  VIDEO
# ─────────────────────────────────────────────────────────────

def hacer_video(frame_paths, nombre_video, fps=FPS_VID):
    """Une los frames en un video mp4."""
    writer = imageio.get_writer(nombre_video, fps=fps)
    for path in frame_paths:
        if os.path.exists(path):
            writer.append_data(imageio.imread(path))
    writer.close()
    print(f"  Video guardado : {nombre_video}")

# ─────────────────────────────────────────────────────────────
#  ANÁLISIS: U(t), histogramas, U vs distancia
# ─────────────────────────────────────────────────────────────

def graficar_energia_vs_tiempo(hist_iter, hist_U, label, archivo):
    """U(t) en función de la iteración aceptada."""
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hist_iter, hist_U, color='steelblue', lw=1.2, alpha=0.85)
    ax.set_xlabel("Iteración aceptada  t", fontsize=12)
    ax.set_ylabel("Energía total  U(t)", fontsize=12)
    ax.set_title(f"Evolución de la energía — {label}", fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")


def graficar_histograma_energia(hist_U, label, archivo, color='steelblue'):
    """Histograma de energías registradas durante la simulación."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hist_U, bins=60, color=color,
            edgecolor='white', linewidth=0.4, alpha=0.85)
    media = np.mean(hist_U)
    ax.axvline(media, color='red', lw=1.5, linestyle='--',
               label=f"Media = {media:.2f}")
    ax.set_xlabel("Energía total  U", fontsize=12)
    ax.set_ylabel("Frecuencia", fontsize=12)
    ax.set_title(f"Histograma de energías — {label}", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")


def comparar_histogramas(hist_U_1, hist_U_2, label1, label2, archivo):
    """Comparación de histogramas para distintas condiciones iniciales."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=False)
    for ax, hist_U, label, color in zip(
            axes,
            [hist_U_1, hist_U_2],
            [label1, label2],
            ['steelblue', 'coral']):
        ax.hist(hist_U, bins=60, color=color,
                edgecolor='white', lw=0.4, alpha=0.85)
        media = np.mean(hist_U)
        ax.axvline(media, color='black', lw=1.5, linestyle='--',
                   label=f"Media = {media:.2f}")
        ax.set_xlabel("Energía total  U", fontsize=11)
        ax.set_ylabel("Frecuencia", fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Comparación de histogramas — distintas condiciones iniciales",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")


def graficar_energia_vs_distancia(hist_dist, hist_U, label, archivo):
    """Energía total vs distancia promedio entre cargas."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(hist_dist, hist_U,
                    c=range(len(hist_U)), cmap='plasma', s=4, alpha=0.6)
    plt.colorbar(sc, ax=ax, label='Iteración aceptada')
    ax.set_xlabel("Distancia promedio entre cargas", fontsize=12)
    ax.set_ylabel("Energía total  U", fontsize=12)
    ax.set_title(f"Energía vs Distancia promedio — {label}", fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")


def comparar_inicial_final(pos_ini, pos_fin, cargas,
                           U_ini, U_fin, label, archivo):
    """Scatter plot lado a lado: configuración inicial vs final."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, pos, titulo, U in zip(
            axes,
            [pos_ini, pos_fin],
            [f"Configuración INICIAL\nU = {U_ini:.3f}",
             f"Configuración FINAL\nU = {U_fin:.3f}"],
            [U_ini, U_fin]):
        colores = ['red' if q > 0 else 'blue' for q in cargas]
        ax.scatter(pos[:, 0], pos[:, 1], c=colores, s=70,
                   edgecolors='k', linewidths=0.5)
        ax.set_xlim(-L - 0.3, L + 0.3)
        ax.set_ylim(-L - 0.3, L + 0.3)
        ax.set_xlabel("x  [u.a.]", fontsize=11)
        ax.set_ylabel("y  [u.a.]", fontsize=11)
        ax.set_title(titulo, fontsize=12)
        ax.set_aspect('equal')
        ax.axhline(0, color='gray', lw=0.5, alpha=0.4)
        ax.axvline(0, color='gray', lw=0.5, alpha=0.4)
        ax.add_patch(plt.Rectangle((-L, -L), 2*L, 2*L,
                                   fill=False, edgecolor='black',
                                   lw=1.5, linestyle='--'))
        ax.grid(True, alpha=0.2)
    fig.suptitle(f"Configuración inicial vs final — {label}", fontsize=13)
    plt.tight_layout()
    plt.savefig(archivo, dpi=120)
    plt.close()
    print(f"  Guardado: {archivo}")

# ─────────────────────────────────────────────────────────────
#  MAPA DE CALOR: energía al mover una carga (resto fijas)
# ─────────────────────────────────────────────────────────────

def mapa_calor_energia_una_carga(pos_final, cargas, label, archivo):
    """
    Fija todas las cargas excepto la primera.
    Desplaza esa carga por cada nodo de la malla y calcula U total.
    Genera el mapa de calor sobre el dominio.
    """
    print(f"    Calculando mapa de calor de energía ({label})...")
    ZZ = np.zeros(N_GRID)
    pos_copia = pos_final.copy()

    for k_idx in range(N_GRID):
        pos_copia[0] = GRID[k_idx]
        ZZ[k_idx] = energia_total(pos_copia, cargas)

    ZZ_2d = ZZ.reshape(GRID_N, GRID_N)

    fig, ax = plt.subplots(figsize=(7, 6))
    norm = TwoSlopeNorm(vmin=ZZ.min(),
                        vcenter=np.percentile(ZZ, 50),
                        vmax=ZZ.max())
    cf = ax.contourf(_xs, _ys, ZZ_2d, levels=60,
                     cmap='RdYlBu_r', norm=norm)
    plt.colorbar(cf, ax=ax, label="Energía total  U")
    # Dibujar cargas fijas (índices 1 … N-1)
    for i in range(1, N):
        c = 'red' if cargas[i] > 0 else 'blue'
        ax.plot(pos_final[i, 0], pos_final[i, 1], 'o', color=c,
                markersize=5, markeredgecolor='k', lw=0.5)
    ax.set_xlabel("x  [u.a.]", fontsize=11)
    ax.set_ylabel("y  [u.a.]", fontsize=11)
    ax.set_title(f"Mapa de calor: U al mover una carga\n"
                 f"(resto fijas) — {label}", fontsize=12)
    ax.set_xlim(-L, L); ax.set_ylim(-L, L)
    plt.tight_layout()
    plt.savefig(archivo, dpi=130)
    plt.close()
    print(f"  Guardado: {archivo}")

# ─────────────────────────────────────────────────────────────
#  MAPA DE CALOR: potencial eléctrico V(x, y)
# ─────────────────────────────────────────────────────────────

def mapa_calor_potencial(pos_final, cargas, label, archivo):
    """
    Construye una malla densa de puntos (mucho más densa que la
    malla de movimiento) y evalúa V(x,y) en cada punto.
    """
    res = 250
    xs_m = np.linspace(-L, L, res)
    ys_m = np.linspace(-L, L, res)
    XX, YY = np.meshgrid(xs_m, ys_m)
    VV = potencial_electrico(XX, YY, pos_final, cargas)

    fig, ax = plt.subplots(figsize=(7, 6))
    if np.any(cargas < 0):
        vmax = np.percentile(np.abs(VV), 98)
        norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
        cmap = 'RdBu_r'
    else:
        norm = None
        cmap = 'hot_r'

    cf = ax.contourf(XX, YY, VV, levels=80, cmap=cmap, norm=norm)
    plt.colorbar(cf, ax=ax, label="Potencial  V(x,y)  [u.a.]")
    for i in range(N):
        c = 'red' if cargas[i] > 0 else 'blue'
        ax.plot(pos_final[i, 0], pos_final[i, 1], 'o', color=c,
                markersize=4, markeredgecolor='k', lw=0.4, zorder=5)
    ax.set_xlabel("x  [u.a.]", fontsize=11)
    ax.set_ylabel("y  [u.a.]", fontsize=11)
    ax.set_title(f"Mapa de calor del potencial V(x,y)\n{label}", fontsize=12)
    ax.set_xlim(-L, L); ax.set_ylim(-L, L)
    plt.tight_layout()
    plt.savefig(archivo, dpi=130)
    plt.close()
    print(f"  Guardado: {archivo}")

# ─────────────────────────────────────────────────────────────
#  CAMPO ELÉCTRICO: magnitud (mapa de calor) + vectores
# ─────────────────────────────────────────────────────────────

def graficar_campo_electrico(pos_final, cargas, label, archivo):
    """
    Superpone:
      - Mapa de calor de log(1 + |E(x,y)|)  (magnitud)
      - Vectores normalizados (dirección del campo)
      - Posiciones de las cargas
    """
    res_mapa = 220
    res_vec  = 22

    xs_m = np.linspace(-L, L, res_mapa)
    ys_m = np.linspace(-L, L, res_mapa)
    XX_m, YY_m = np.meshgrid(xs_m, ys_m)
    Ex_m, Ey_m = campo_electrico(XX_m, YY_m, pos_final, cargas)
    log_mag = np.log1p(np.sqrt(Ex_m**2 + Ey_m**2))

    xs_v = np.linspace(-L, L, res_vec)
    ys_v = np.linspace(-L, L, res_vec)
    XX_v, YY_v = np.meshgrid(xs_v, ys_v)
    Ex_v, Ey_v = campo_electrico(XX_v, YY_v, pos_final, cargas)
    mag_v = np.sqrt(Ex_v**2 + Ey_v**2)
    Ex_n  = Ex_v / (mag_v + 1e-10)   # vectores unitarios
    Ey_n  = Ey_v / (mag_v + 1e-10)

    fig, ax = plt.subplots(figsize=(8, 7))
    cf = ax.contourf(XX_m, YY_m, log_mag, levels=80, cmap='inferno')
    cbar = plt.colorbar(cf, ax=ax)
    cbar.set_label("log(1 + |E⃗|)", fontsize=10)

    ax.quiver(XX_v, YY_v, Ex_n, Ey_n,
              color='white', alpha=0.55, scale=28, width=0.003)

    for i in range(N):
        c = 'red' if cargas[i] > 0 else 'cyan'
        ax.plot(pos_final[i, 0], pos_final[i, 1], 'o', color=c,
                markersize=5, markeredgecolor='k', lw=0.5, zorder=5)

    leyenda = [Line2D([0],[0], marker='o', color='w', markerfacecolor='red',
                       markersize=8, label='Carga +1'),
               Line2D([0],[0], marker='o', color='w', markerfacecolor='cyan',
                       markersize=8, label='Carga -1')]
    ax.legend(handles=leyenda, loc='upper right', fontsize=9)
    ax.set_xlabel("x  [u.a.]", fontsize=11)
    ax.set_ylabel("y  [u.a.]", fontsize=11)
    ax.set_title(f"Campo eléctrico: magnitud y dirección\n{label}", fontsize=12)
    ax.set_xlim(-L, L); ax.set_ylim(-L, L)
    plt.tight_layout()
    plt.savefig(archivo, dpi=130)
    plt.close()
    print(f"  Guardado: {archivo}")

# ═════════════════════════════════════════════════════════════
#  PROGRAMA PRINCIPAL
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("\n" + "═"*55)
    print("  PROYECTO: Simulación de cargas eléctricas")
    print("  Minimización de energía electrostática")
    print(f"  Malla: {GRID_N}×{GRID_N} nodos | N={N} cargas | L={L}")
    print("═"*55)

    # ── CASO 1: Todas las cargas positivas (+1) ───────────────
    print("\n>>> CASO 1: Todas las cargas positivas (+1)")
    cargas_pos = np.ones(N)

    pos_ini_pos, pos_fin_pos, hist_iter_pos, hist_U_pos, hist_dist_pos, frames_pos = \
        simular(cargas_pos, SEED, "frames_positivas", "Cargas +1")

    U_ini_pos = energia_total(pos_ini_pos, cargas_pos)
    U_fin_pos = hist_U_pos[-1]

    # ── CASO 2: Cargas mixtas (+1 y -1) ──────────────────────
    print("\n>>> CASO 2: Cargas mixtas (+1 y -1)")
    # Primeras N//2 positivas, resto negativas
    cargas_mix = np.array([+1.0 if i < N//2 else -1.0 for i in range(N)])

    pos_ini_mix, pos_fin_mix, hist_iter_mix, hist_U_mix, hist_dist_mix, frames_mix = \
        simular(cargas_mix, SEED, "frames_mixtas", "Cargas mixtas")

    U_ini_mix = energia_total(pos_ini_mix, cargas_mix)
    U_fin_mix = hist_U_mix[-1]

    # ── CASO 3: Cargas +1, semilla diferente (comparación) ───
    print("\n>>> CASO 3: Cargas +1, semilla diferente (para comparar histogramas)")
    _, _, hist_iter_pos2, hist_U_pos2, hist_dist_pos2, _ = \
        simular(cargas_pos, SEED + 99, "frames_positivas", "Cargas +1 (semilla 2)")

    # ── VIDEOS ───────────────────────────────────────────────
    print("\n>>> Generando videos...")
    hacer_video(frames_pos, "resultados/video_positivas.mp4",  fps=FPS_VID)
    hacer_video(frames_mix, "resultados/video_mixtas.mp4",     fps=FPS_VID)

    # ── ANÁLISIS Y GRÁFICAS ───────────────────────────────────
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
                                "resultados/histograma_energia_pos.png",
                                color='steelblue')
    graficar_histograma_energia(hist_U_mix, "Cargas mixtas",
                                "resultados/histograma_energia_mix.png",
                                color='coral')

    # Comparación histogramas (distintas semillas = distintas condiciones iniciales)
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

    # Mapa de calor: U al mover una carga (resto fijas)
    print("\n>>> Mapa de calor de energía (una carga móvil, resto fijas)...")
    mapa_calor_energia_una_carga(pos_fin_pos, cargas_pos,
                                 "Cargas +1",
                                 "resultados/mapa_calor_energia_pos.png")
    mapa_calor_energia_una_carga(pos_fin_mix, cargas_mix,
                                 "Cargas mixtas",
                                 "resultados/mapa_calor_energia_mix.png")

    # Mapa de calor: potencial eléctrico V(x,y)
    print("\n>>> Mapa de calor del potencial eléctrico V(x,y)...")
    mapa_calor_potencial(pos_fin_pos, cargas_pos,
                         "Cargas +1 (configuración final)",
                         "resultados/mapa_potencial_pos.png")
    mapa_calor_potencial(pos_fin_mix, cargas_mix,
                         "Cargas mixtas (configuración final)",
                         "resultados/mapa_potencial_mix.png")

    # Campo eléctrico (solo configuración final)
    print("\n>>> Campo eléctrico (configuración final)...")
    graficar_campo_electrico(pos_fin_pos, cargas_pos,
                             "Cargas +1 (final)",
                             "resultados/campo_electrico_pos.png")
    graficar_campo_electrico(pos_fin_mix, cargas_mix,
                             "Cargas mixtas (final)",
                             "resultados/campo_electrico_mix.png")

    # ── RESUMEN FINAL ─────────────────────────────────────────
    print("\n" + "═"*55)
    print("  ✓ SIMULACIÓN COMPLETADA")
    print(f"  Caso +1   → U_ini = {U_ini_pos:10.4f}  →  U_fin = {U_fin_pos:10.4f}")
    print(f"  Caso mix  → U_ini = {U_ini_mix:10.4f}  →  U_fin = {U_fin_mix:10.4f}")
    print("\n  Archivos generados en: resultados/")
    print("  Videos: resultados/video_positivas.mp4")
    print("          resultados/video_mixtas.mp4")
    print("═"*55)