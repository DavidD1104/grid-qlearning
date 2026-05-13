"""
grid_qlearning.py — Navegación en cuadrícula con Q-Learning
Asignatura: Inteligencia Artificial

Un agente debe encontrar el camino óptimo desde una celda origen hasta una
celda destino en una cuadrícula GRID_N x GRID_N con celdas bloqueadas
(obstáculos) generadas aleatoriamente.

Algoritmo: Q-Learning tabular (espacio de estados y acciones discreto,
           apropiado según el tema para este tipo de problema).

Acciones posibles: arriba, abajo, izquierda, derecha (4 movimientos).
Recompensas:
    R_META   (+10) — llegar a la celda destino.
    R_OBST   (-5)  — intentar entrar en una celda bloqueada o salir del grid.
    R_PASO   (-1)  — cada paso, para incentivar caminos cortos.

NOTA SOBRE EL ESPACIO DE ESTADOS:
    Con un grid 10x10 hay 100 estados posibles → tabla Q de 100 x 4 celdas,
    perfectamente manejable con Q-Learning tabular.
    Un grid mayor (p. ej. 50x50) haría conveniente pasar a DQN, exactamente
    como ocurre con Hanoi cuando el espacio de estados crece (ver RL_tema.docx).
"""

import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from io import BytesIO
try:
    from PIL import Image
    PIL_DISPONIBLE = True
except ImportError:
    PIL_DISPONIBLE = False

# ─────────────────────────────────────────────
# PARÁMETROS
# ─────────────────────────────────────────────
GRID_N       = 10          # tamaño del grid N x N
P_BLOQUEO    = 0.25        # probabilidad de que una celda sea obstáculo
SEMILLA      = 42          # reproducibilidad del mapa

ALPHA        = 0.1         # tasa de aprendizaje (Bellman)
GAMMA        = 0.95        # factor de descuento (premia recompensas futuras)
EPSILON_INI  = 1.0         # exploración inicial
EPSILON_MIN  = 0.05
EPSILON_DECAY= 0.999
EPISODIOS    = 8_000
MAX_PASOS_EP = 300

R_META  =  10
R_OBST  =  -5
R_PASO  =  -1

# Acciones: 0=arriba, 1=abajo, 2=izquierda, 3=derecha
ACCIONES    = 4
DELTA       = [(-1, 0), (1, 0), (0, -1), (0, 1)]
NOMBRE_ACC  = ['↑', '↓', '←', '→']

ORIGEN  = (0, 0)
DESTINO = (GRID_N - 1, GRID_N - 1)


# ─────────────────────────────────────────────
# 1. GENERAR EL MAPA
# ─────────────────────────────────────────────

def generar_mapa(n, p_bloqueo, semilla):
    """
    Crea una matriz booleana: True = celda libre, False = obstáculo.
    Origen y destino siempre libres.
    """
    rng = np.random.default_rng(semilla)
    mapa = rng.random((n, n)) > p_bloqueo
    mapa[ORIGEN]  = True
    mapa[DESTINO] = True
    return mapa


def es_valida(pos, mapa):
    r, c = pos
    return 0 <= r < GRID_N and 0 <= c < GRID_N and mapa[r, c]


# ─────────────────────────────────────────────
# 2. ENTRENAMIENTO Q-LEARNING
# ─────────────────────────────────────────────

def entrenar(mapa, episodios_snapshot=None):
    """
    Tabla Q: diccionario estado → array de 4 valores Q (uno por acción).
    Se usa ε-greedy con decaimiento exponencial.
    """
    Q = {}
    epsilon = EPSILON_INI
    pasos_por_episodio = []
    recompensa_por_episodio = []
    snap_set = set(episodios_snapshot or [])
    snapshots = []

    for ep in range(EPISODIOS):
        estado = ORIGEN
        pasos  = 0
        r_total = 0.0

        while estado != DESTINO and pasos < MAX_PASOS_EP:
            if estado not in Q:
                Q[estado] = np.zeros(ACCIONES)

            # ε-greedy
            if random.random() < epsilon:
                accion = random.randrange(ACCIONES)
            else:
                accion = int(np.argmax(Q[estado]))

            dr, dc = DELTA[accion]
            siguiente = (estado[0] + dr, estado[1] + dc)

            if not es_valida(siguiente, mapa):
                # Movimiento ilegal: penalizar, el agente no se mueve
                recompensa = R_OBST
                siguiente  = estado
            elif siguiente == DESTINO:
                recompensa = R_META
            else:
                recompensa = R_PASO

            if siguiente not in Q:
                Q[siguiente] = np.zeros(ACCIONES)

            # Actualización Bellman
            Q[estado][accion] += ALPHA * (
                recompensa + GAMMA * np.max(Q[siguiente]) - Q[estado][accion]
            )

            estado   = siguiente
            pasos   += 1
            r_total += recompensa

        pasos_por_episodio.append(pasos)
        recompensa_por_episodio.append(r_total)

        if epsilon > EPSILON_MIN:
            epsilon *= EPSILON_DECAY

        if ep in snap_set:
            snapshots.append((ep, {k: v.copy() for k, v in Q.items()}))

    return Q, pasos_por_episodio, recompensa_por_episodio, snapshots


# ─────────────────────────────────────────────
# 3. EVALUACIÓN — SEGUIR LA POLÍTICA GREEDY
# ─────────────────────────────────────────────

def evaluar(Q, mapa, verbose=True):
    estado   = ORIGEN
    camino   = [estado]
    visitados = {estado}
    pasos    = 0

    while estado != DESTINO and pasos < GRID_N * GRID_N * 2:
        if estado not in Q:
            if verbose:
                print("  [AVISO] Estado no visitado durante entrenamiento.")
            break
        accion    = int(np.argmax(Q[estado]))
        dr, dc    = DELTA[accion]
        siguiente = (estado[0] + dr, estado[1] + dc)

        # Detectar bucle (política no convergió perfectamente)
        if siguiente in visitados or not es_valida(siguiente, mapa):
            if verbose:
                print("  [AVISO] Posible bucle o movimiento inválido en evaluación.")
            break

        visitados.add(siguiente)
        camino.append(siguiente)
        estado  = siguiente
        pasos  += 1

    exito = (estado == DESTINO)
    if verbose:
        print(f"\n[Q-Learning Grid] Evaluación:")
        print(f"  Origen:  {ORIGEN}  →  Destino: {DESTINO}")
        print(f"  Pasos:   {pasos}")
        print(f"  Éxito:   {'✓ SÍ' if exito else '✗ NO'}")
        if exito:
            print(f"  Camino:  {camino}")

    return camino, exito


# ─────────────────────────────────────────────
# 4. GRÁFICAS
# ─────────────────────────────────────────────

def graficar_mapa_solucion(mapa, camino, nombre='grid_solucion.png'):
    """
    Visualiza el grid con obstáculos, origen, destino y camino encontrado.
    """
    imagen = np.zeros((GRID_N, GRID_N, 3))

    for r in range(GRID_N):
        for c in range(GRID_N):
            if not mapa[r, c]:
                imagen[r, c] = [0.2, 0.2, 0.2]   # obstáculo: gris oscuro
            else:
                imagen[r, c] = [0.95, 0.95, 0.95] # libre: gris claro

    # Camino en azul
    for r, c in camino:
        imagen[r, c] = [0.25, 0.55, 0.85]

    # Origen: verde, Destino: rojo
    imagen[ORIGEN[0],  ORIGEN[1]]  = [0.2, 0.75, 0.2]
    imagen[DESTINO[0], DESTINO[1]] = [0.85, 0.2, 0.2]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(imagen, interpolation='nearest')

    # Numeración de filas y columnas
    ax.set_xticks(range(GRID_N)); ax.set_xticklabels(range(GRID_N), fontsize=8)
    ax.set_yticks(range(GRID_N)); ax.set_yticklabels(range(GRID_N), fontsize=8)

    # Anotar la acción elegida en cada celda del camino (excepto destino)
    for idx, (r, c) in enumerate(camino[:-1]):
        siguiente = camino[idx + 1]
        dr, dc = siguiente[0] - r, siguiente[1] - c
        flecha = NOMBRE_ACC[DELTA.index((dr, dc))]
        ax.text(c, r, flecha, ha='center', va='center',
                fontsize=10, fontweight='bold', color='white')

    ax.text(ORIGEN[1],  ORIGEN[0],  'S', ha='center', va='center',
            fontsize=11, fontweight='bold', color='white')
    ax.text(DESTINO[1], DESTINO[0], 'G', ha='center', va='center',
            fontsize=11, fontweight='bold', color='white')

    leyenda = [
        mpatches.Patch(color=[0.95, 0.95, 0.95], label='Libre'),
        mpatches.Patch(color=[0.2, 0.2, 0.2],    label='Obstáculo'),
        mpatches.Patch(color=[0.25, 0.55, 0.85], label='Camino óptimo'),
        mpatches.Patch(color=[0.2, 0.75, 0.2],   label='Origen (S)'),
        mpatches.Patch(color=[0.85, 0.2, 0.2],   label='Destino (G)'),
    ]
    ax.legend(handles=leyenda, loc='upper right', fontsize=9,
              framealpha=0.9, bbox_to_anchor=(1.32, 1.0))

    ax.set_title(f'Q-Learning — Camino encontrado en grid {GRID_N}×{GRID_N}\n'
                 f'Obstáculos: {int((~mapa).sum())} celdas  |  '
                 f'Pasos: {len(camino) - 1}',
                 fontsize=13, fontweight='bold', pad=12)
    ax.grid(color='white', lw=0.5)
    plt.tight_layout()
    plt.savefig(nombre, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Guardada: {nombre}")


def graficar_convergencia(pasos_ep, r_ep, nombre='grid_convergencia.png'):
    ventana   = 200
    mm_pasos  = np.convolve(pasos_ep, np.ones(ventana)/ventana, mode='valid')
    mm_reward = np.convolve(r_ep,     np.ones(ventana)/ventana, mode='valid')
    x = range(ventana - 1, EPISODIOS)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    ax1.plot(pasos_ep, color='steelblue', alpha=0.15, lw=0.5)
    ax1.plot(x, mm_pasos, color='steelblue', lw=2.5,
             label=f'Media móvil ({ventana} ep.)')
    ax1.set_ylabel('Pasos por episodio', fontsize=11)
    ax1.legend(fontsize=10); ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.set_title('Q-Learning Grid — Convergencia', fontsize=13,
                  fontweight='bold', pad=10)

    ax2.plot(r_ep, color='darkorange', alpha=0.15, lw=0.5)
    ax2.plot(x, mm_reward, color='darkorange', lw=2.5,
             label=f'Media móvil ({ventana} ep.)')
    ax2.axhline(0, color='gray', lw=1, linestyle=':')
    ax2.set_xlabel('Episodio', fontsize=11)
    ax2.set_ylabel('Recompensa acumulada', fontsize=11)
    ax2.legend(fontsize=10); ax2.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    plt.savefig(nombre, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Guardada: {nombre}")


def graficar_politica(Q, mapa, nombre='grid_politica.png'):
    """
    Muestra en cada celda libre la acción greedy aprendida (flecha).
    La intensidad del fondo refleja el valor máximo de Q en ese estado.
    """
    q_max = np.full((GRID_N, GRID_N), np.nan)
    politica = np.full((GRID_N, GRID_N), -1, dtype=int)

    for (r, c), q_vals in Q.items():
        if mapa[r, c]:
            q_max[r, c]   = np.max(q_vals)
            politica[r, c] = int(np.argmax(q_vals))

    # Normalizar q_max para el colormap
    q_min_v = np.nanmin(q_max)
    q_max_v = np.nanmax(q_max)
    q_norm  = (q_max - q_min_v) / (q_max_v - q_min_v + 1e-9)

    fig, ax = plt.subplots(figsize=(8, 8))
    cmap = plt.cm.YlGn

    for r in range(GRID_N):
        for c in range(GRID_N):
            if not mapa[r, c]:
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                           color=[0.2, 0.2, 0.2]))
            elif not np.isnan(q_norm[r, c]):
                color = cmap(q_norm[r, c])
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color=color))
                if (r, c) not in [ORIGEN, DESTINO]:
                    ax.text(c, r, NOMBRE_ACC[politica[r, c]],
                            ha='center', va='center', fontsize=11,
                            fontweight='bold', color='black')

    ax.text(ORIGEN[1],  ORIGEN[0],  'S', ha='center', va='center',
            fontsize=12, fontweight='bold', color='navy')
    ax.text(DESTINO[1], DESTINO[0], 'G', ha='center', va='center',
            fontsize=12, fontweight='bold', color='darkred')

    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=mcolors.Normalize(vmin=q_min_v, vmax=q_max_v))
    plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, label='Valor Q máximo')

    ax.set_xlim(-0.5, GRID_N - 0.5); ax.set_ylim(GRID_N - 0.5, -0.5)
    ax.set_xticks(range(GRID_N)); ax.set_yticks(range(GRID_N))
    ax.set_xticklabels(range(GRID_N), fontsize=8)
    ax.set_yticklabels(range(GRID_N), fontsize=8)
    ax.grid(color='white', lw=0.8)
    ax.set_title('Política greedy aprendida (flechas) y valor Q máximo (color)',
                 fontsize=12, fontweight='bold', pad=10)
    plt.tight_layout()
    plt.savefig(nombre, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Guardada: {nombre}")


def generar_gif_aprendizaje(snapshots, mapa, nombre='grid_aprendizaje.gif'):
    """Genera un GIF animado mostrando cómo mejora la política durante el entrenamiento."""
    frames = []

    for ep, Q_snap in snapshots:
        camino, exito = evaluar(Q_snap, mapa, verbose=False)

        imagen = np.zeros((GRID_N, GRID_N, 3))
        for r in range(GRID_N):
            for c in range(GRID_N):
                if not mapa[r, c]:
                    imagen[r, c] = [0.2, 0.2, 0.2]
                else:
                    imagen[r, c] = [0.95, 0.95, 0.95]

        for r, c in camino:
            imagen[r, c] = [0.25, 0.55, 0.85]

        imagen[ORIGEN[0], ORIGEN[1]] = [0.2, 0.75, 0.2]
        imagen[DESTINO[0], DESTINO[1]] = [0.85, 0.2, 0.2]

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(imagen, interpolation='nearest')
        ax.set_xticks(range(GRID_N))
        ax.set_yticks(range(GRID_N))
        ax.set_xticklabels(range(GRID_N), fontsize=8)
        ax.set_yticklabels(range(GRID_N), fontsize=8)

        for idx, (r, c) in enumerate(camino[:-1]):
            siguiente = camino[idx + 1]
            dr, dc = siguiente[0] - r, siguiente[1] - c
            flecha = NOMBRE_ACC[DELTA.index((dr, dc))]
            ax.text(c, r, flecha, ha='center', va='center',
                    fontsize=10, fontweight='bold', color='white')

        ax.text(ORIGEN[1], ORIGEN[0], 'S', ha='center', va='center',
                fontsize=11, fontweight='bold', color='white')
        ax.text(DESTINO[1], DESTINO[0], 'G', ha='center', va='center',
                fontsize=11, fontweight='bold', color='white')

        estado_txt = 'Meta alcanzada' if exito else 'Explorando...'
        ax.set_title(f'Episodio {ep + 1:,} / {EPISODIOS:,}  |  {estado_txt}',
                     fontsize=13, fontweight='bold', pad=12)
        ax.grid(color='white', lw=0.5)

        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='PNG', dpi=90, bbox_inches='tight',
                    facecolor='white')
        plt.close()
        buf.seek(0)
        frames.append(Image.open(buf).convert('RGB').copy())
        buf.close()

    duraciones = [600] * (len(frames) - 1) + [2500]
    frames[0].save(nombre, save_all=True, append_images=frames[1:],
                   duration=duraciones, loop=0, optimize=True)
    print(f"  Guardada: {nombre}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("  NAVEGACIÓN EN CUADRÍCULA — Q-Learning")
    print("=" * 60)

    # 1. Mapa
    mapa = generar_mapa(GRID_N, P_BLOQUEO, SEMILLA)
    libres    = int(mapa.sum())
    obstaculos = GRID_N * GRID_N - libres
    print(f"\n[1] Grid {GRID_N}×{GRID_N}:")
    print(f"    Celdas libres:      {libres}")
    print(f"    Obstáculos:         {obstaculos}  ({obstaculos/(GRID_N**2)*100:.1f}%)")
    print(f"    Origen → Destino:   {ORIGEN} → {DESTINO}")

    # 2. Entrenamiento
    print(f"\n[2] Entrenando {EPISODIOS} episodios...")
    eps_snap = [0, 4, 9, 24, 49, 99, 249, 499, 999, 1999,
                2999, 3999, 4999, 5999, 6999, EPISODIOS - 1]
    Q, pasos_ep, r_ep, snapshots = entrenar(mapa, episodios_snapshot=eps_snap)
    print(f"    Estados visitados: {len(Q)}")
    media_final = np.mean(pasos_ep[-500:])
    print(f"    Media pasos (últimos 500 ep.): {media_final:.1f}")

    # 3. Evaluación
    camino, exito = evaluar(Q, mapa)

    # 4. Gráficas
    print("\n[4] Generando gráficas...")
    graficar_convergencia(pasos_ep, r_ep)
    graficar_mapa_solucion(mapa, camino)
    graficar_politica(Q, mapa)
    if PIL_DISPONIBLE:
        generar_gif_aprendizaje(snapshots, mapa)
    else:
        print("  [AVISO] Pillow no instalado, se omite el GIF animado.")

    print("\n" + "=" * 60)
    print("  Proceso completado.")
    print("=" * 60)
