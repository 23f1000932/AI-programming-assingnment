# TSP Solver

A high-quality Python 3 Traveling Salesman Problem (TSP) solver that combines
**Nearest Neighbor**, **Randomized Greedy**, **2-opt local search**, and
**Simulated Annealing** to produce progressively better solutions within a
300-second time budget.

---

## How to Run

```bash
# Pipe input from a file:
python3 tsp_solver.py < input.txt

# Or use the run script (Linux):
bash run < input.txt
```

The solver prints valid tours to **stdout** as it improves.
The **last line printed** is always the best tour found.

---

## Input Format

```
EUCLIDEAN          ← or NON-EUCLIDEAN
5                  ← N (number of cities)
0.0 0.0            ← city 0 coordinates
1.0 0.0            ← city 1 coordinates
...                ← (N lines total)
0 10 20 30 40      ← row 0 of distance matrix
10  0 15 25 35     ← row 1 of distance matrix
...                ← (N×N matrix, N lines total)
```

> **Note:** Coordinates are stored but **not used** for cost computation.
> All distances come from the matrix.

---

## Output Format

Each line contains N space-separated 0-based city indices representing a valid tour.
Only improving tours are printed; the last line is the final answer.

```
0 2 4 3 1
0 2 3 4 1
```

---

## Algorithm Overview

### Phase 1 — Nearest Neighbor (multi-start)
- Start from up to 10 different cities.
- Greedily extend the tour to the nearest unvisited city.
- Keep the best result; apply 2-opt to polish it.
- **Time complexity:** O(N²) per start.

### Phase 2 — Randomized Greedy Construction
- At each step, instead of the single nearest city, randomly pick one of
  the 5 nearest candidates.
- This diversity often finds better initial solutions than pure greedy.
- Apply 2-opt to each construction.

### Phase 3 — 2-opt Local Search
- Scan all O(N²) edge pairs; reverse the segment between two crossing edges
  if it reduces tour cost (delta evaluation — O(1) per candidate swap).
- Repeat until no improvement is found (local optimum).

### Phase 4 — Simulated Annealing (SA)
- Start from the best 2-opt solution.
- Propose random 2-opt swaps; accept improvements always, accept worsenings
  with probability `exp(-Δ / T)`.
- Temperature T decreases exponentially (cooling rate = 0.9995).
- When SA cools, restart from global best (or inject a fresh random tour for
  diversity every 3rd restart).
- Runs until the 295-second wall-clock limit.

---

## Optimization Techniques

| Technique | Purpose |
|---|---|
| Multi-start NN | Better initial solution, reduces dependence on starting city |
| Randomized greedy | Construction diversity |
| Delta evaluation in 2-opt | O(1) swap cost check vs O(N) full recompute |
| Simulated Annealing | Escape local optima |
| Adaptive restarts | Avoid stagnation; re-inject diversity |
| Time-budgeted loops | Guaranteed output within 300s |
| Graceful KeyboardInterrupt | Always prints a valid final tour |

---

## Time Complexity Summary

| Step | Complexity |
|---|---|
| Input parsing | O(N²) |
| Nearest Neighbor (one start) | O(N²) |
| 2-opt (one pass) | O(N²) |
| 2-opt until convergence | O(N³) worst case, O(N²·k) typical |
| SA (one iteration) | O(1) (delta eval) |
| Total SA iterations in 295s | ~millions for small N |

---

## File Structure

```
tsp_solver.py   ← main solver
run             ← Linux shell script to execute solver
README.md       ← this file
report.md       ← technical report
```
