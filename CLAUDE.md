# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

University AI course exercise: a tabular Q-Learning agent that learns to navigate a 10×10 grid from origin (0,0) to goal (9,9), avoiding randomly generated obstacles. Written in Spanish (comments, output, variable names).

## Run

```bash
python grid_qlearning.py
```

No arguments — all parameters are module-level constants at the top of `grid_qlearning.py`. Outputs three PNG plots to the working directory: `grid_solucion.png`, `grid_convergencia.png`, `grid_politica.png`.

## Dependencies

numpy, matplotlib (Agg backend, no GUI needed).

## Architecture

Single-file script (`grid_qlearning.py`) with four sequential stages:

1. **Map generation** — `generar_mapa()` builds a boolean grid; `True` = free, `False` = obstacle. Seeded RNG for reproducibility.
2. **Training** — `entrenar()` runs ε-greedy Q-Learning for `EPISODIOS` episodes. Q-table is a `dict[(row,col)] → np.array(4)`. Bellman update uses `ALPHA`, `GAMMA`. Invalid moves (wall/obstacle) penalize but don't move the agent.
3. **Evaluation** — `evaluar()` follows the greedy policy from origin to goal, detecting loops.
4. **Plotting** — three functions produce solution path, convergence curves (moving average over 200 episodes), and policy heatmap.

## Key Parameters

All tunable constants are at the top of the file (lines 36–58): grid size, obstacle probability, learning rate, discount factor, epsilon schedule, reward values, and fixed origin/destination.

## Language

Code, comments, and console output are in Spanish. Maintain this convention.
