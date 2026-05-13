# Navegacion en Cuadricula con Q-Learning

Un agente de aprendizaje por refuerzo aprende a navegar una cuadricula 10x10 con obstaculos aleatorios, encontrando el camino optimo desde el origen **(0, 0)** hasta el destino **(9, 9)** usando **Q-Learning tabular**.

<p align="center">
  <img src="grid_aprendizaje.gif" alt="Progreso del aprendizaje" width="500">
</p>

> El GIF muestra la evolucion del agente: al principio se mueve sin rumbo (pocos episodios de experiencia) y progresivamente descubre el camino optimo esquivando todos los obstaculos.

---

## Que es Q-Learning

Q-Learning es un algoritmo de **aprendizaje por refuerzo** (*Reinforcement Learning*) que permite a un agente aprender una politica optima sin conocer el modelo del entorno. El agente mantiene una **tabla Q(s, a)** que estima la recompensa futura esperada de tomar la accion *a* en el estado *s*.

En cada paso el agente:

1. Observa su estado actual *s*
2. Elige una accion *a* equilibrando exploracion y explotacion (estrategia **epsilon-greedy**)
3. Recibe una recompensa *r* y transita al nuevo estado *s'*
4. Actualiza la tabla Q con la **ecuacion de Bellman**:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \cdot \max_{a'} Q(s', a') - Q(s, a) \right]$$

Donde **alpha** es la tasa de aprendizaje, **gamma** el factor de descuento (pondera recompensas futuras) y **epsilon** controla cuanto explora el agente frente a cuanto explota lo aprendido.

### Por que Q-Learning tabular aqui

Con un grid 10x10 hay **100 estados** y **4 acciones** posibles, lo que produce una tabla Q de solo 400 valores. Este tamano es perfectamente manejable con Q-Learning tabular. Para grids mucho mayores (por ejemplo 50x50 = 2 500 estados) seria conveniente migrar a **Deep Q-Network (DQN)**, aproximando la funcion Q con una red neuronal en lugar de una tabla.

---

## Resultados

### Camino optimo encontrado

El agente aprende a navegar desde **S** (origen) hasta **G** (destino) evitando los 26 obstaculos del mapa:

<p align="center">
  <img src="grid_solucion.png" alt="Solucion encontrada" width="550">
</p>

### Politica aprendida

Cada celda libre muestra la accion greedy que el agente elige (flechas). El color de fondo refleja el **valor Q maximo** en ese estado: las celdas mas verdes tienen mayor recompensa futura esperada.

<p align="center">
  <img src="grid_politica.png" alt="Politica aprendida" width="550">
</p>

### Convergencia del entrenamiento

La evolucion de pasos por episodio y recompensa acumulada a lo largo de los 8 000 episodios de entrenamiento. La media movil (ventana de 200 episodios) muestra como el agente converge hacia una politica estable:

<p align="center">
  <img src="grid_convergencia.png" alt="Curvas de convergencia" width="650">
</p>

---

## Estructura del codigo

El proyecto es un script autocontenido (`grid_qlearning.py`) que se ejecuta en cuatro fases secuenciales:

| Fase | Funcion | Que hace |
|------|---------|----------|
| 1. Mapa | `generar_mapa()` | Genera la cuadricula con obstaculos aleatorios (semilla fija para reproducibilidad) |
| 2. Entrenamiento | `entrenar()` | Ejecuta Q-Learning tabular durante 8 000 episodios con epsilon-greedy decreciente |
| 3. Evaluacion | `evaluar()` | Sigue la politica greedy aprendida y verifica si alcanza el destino |
| 4. Visualizacion | `graficar_*()` | Genera las graficas de solucion, convergencia, politica y GIF animado |

### Espacio de estados y acciones

- **Estados**: cada celda *(fila, columna)* del grid — 100 estados posibles
- **Acciones**: 4 movimientos cardinales (arriba, abajo, izquierda, derecha)
- **Tabla Q**: diccionario `{(fila, col): np.array(4)}` — hasta 400 valores Q

### Sistema de recompensas

| Evento | Recompensa |
|--------|-----------|
| Llegar al destino | **+10** |
| Chocar con obstaculo o borde | **-5** |
| Cada paso normal | **-1** |

La penalizacion por paso incentiva caminos cortos. La penalizacion por colision ensena a evitar obstaculos sin mover al agente de su posicion actual.

### Exploracion vs explotacion

El agente usa **epsilon-greedy** con decaimiento exponencial:

- Comienza con epsilon = 1.0 (exploracion pura: acciones completamente aleatorias)
- Cada episodio multiplica epsilon por 0.999
- Minimo: epsilon = 0.05 (siempre mantiene algo de exploracion)

Esto permite al agente explorar ampliamente al principio y explotar lo aprendido conforme avanza el entrenamiento.

---

## Parametros

Todos los parametros se configuran como constantes al inicio de `grid_qlearning.py`:

| Parametro | Valor | Descripcion |
|-----------|-------|-------------|
| `GRID_N` | 10 | Tamano del grid (N x N) |
| `P_BLOQUEO` | 0.25 | Probabilidad de obstaculo por celda |
| `SEMILLA` | 42 | Semilla aleatoria (reproducibilidad) |
| `ALPHA` | 0.1 | Tasa de aprendizaje |
| `GAMMA` | 0.95 | Factor de descuento |
| `EPSILON_INI` | 1.0 | Exploracion inicial (100%) |
| `EPSILON_MIN` | 0.05 | Exploracion minima |
| `EPSILON_DECAY` | 0.999 | Decaimiento exponencial de epsilon |
| `EPISODIOS` | 8 000 | Episodios de entrenamiento |
| `MAX_PASOS_EP` | 300 | Limite de pasos por episodio |

---

## Ejecucion

```bash
python grid_qlearning.py
```

Genera cuatro archivos en el directorio actual:

| Archivo | Descripcion |
|---------|-------------|
| `grid_solucion.png` | Mapa con el camino optimo encontrado |
| `grid_politica.png` | Politica greedy y mapa de calor de valores Q |
| `grid_convergencia.png` | Curvas de convergencia del entrenamiento |
| `grid_aprendizaje.gif` | Animacion del progreso del agente (requiere Pillow) |

### Dependencias

```bash
pip install numpy matplotlib pillow
```
