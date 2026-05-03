# Technical Report: TSP Solver

**Course:** Artificial Intelligence Programming Assignment  
**Language:** Python 3  
**Problem:** Traveling Salesman Problem (TSP)

---

## 1. Problem Understanding

The Traveling Salesman Problem asks: given N cities and a complete distance matrix,
find the shortest Hamiltonian cycle — a route that visits every city exactly once
and returns to the start.

TSP is NP-hard, meaning no known polynomial-time exact algorithm exists for large N.
For a practical solver under a 300-second constraint, we must combine:
- Fast heuristic construction (to get a valid tour quickly)
- Local search improvement (to climb to a local optimum)
- Metaheuristic search (to escape local optima and find better solutions)

The distance matrix is used for **all** cost calculations. Coordinates are parsed
but only used conceptually (e.g., in Euclidean problems they match the matrix, but
for NON-EUCLIDEAN inputs they may not).

---

## 2. Chosen Algorithms

### 2.1 Nearest Neighbor Heuristic (Construction)
Start at a city and greedily extend the tour to the nearest unvisited city.
This is the simplest and most widely known TSP construction heuristic.

**Multi-start variant:** Run from up to 10 different starting cities and keep the
best. Different starts produce meaningfully different tours; the best among them
gives a stronger baseline.

### 2.2 Randomized Greedy Construction
At each extension step, instead of always taking the absolute nearest city,
randomly choose from the top-5 nearest candidates. This introduces controlled
randomness that allows multiple independent trials to explore different areas of
the solution space.

### 2.3 2-opt Local Search (Improvement)
A classic local search for TSP. Given a tour, scan all pairs of edges (i, k).
If reversing the segment between them reduces cost, apply the swap.

Key implementation detail: **delta evaluation**. Rather than recomputing the full
tour cost after every swap (O(N)), we compute only the 4 affected edges (O(1)).
This makes each candidate evaluation very fast.

The loop runs until no improving swap exists — the tour is then 2-opt optimal.

### 2.4 Simulated Annealing (Metaheuristic)
SA mimics the physical annealing process:
- At high temperature: accept nearly all moves (explore broadly).
- At low temperature: accept only improvements (exploit current basin).
- Gradually cool: `T ← T × 0.9995` each iteration.

The acceptance probability for a worsening move of size Δ at temperature T is:
`P = exp(−Δ / T)`

This probabilistic acceptance allows escaping local optima that 2-opt cannot
leave, at the cost of occasionally moving to worse solutions.

---

## 3. Why These Heuristics Were Selected

| Algorithm | Reason |
|---|---|
| Nearest Neighbor | Fast O(N²) construction, well understood, good baseline |
| Randomized Greedy | Cheap diversity; tries different initial shapes |
| 2-opt | Simple, fast, reliable local improvement; standard in TSP literature |
| Simulated Annealing | Best single metaheuristic for TSP under time constraints; easily tunable |

The combination of **deterministic construction → local search → stochastic metaheuristic**
is a well-established pattern in combinatorial optimization. It balances exploration
(SA) with exploitation (2-opt).

---

## 4. Optimization Techniques

### Delta Cost Evaluation
For 2-opt: instead of O(N) full tour recomputation, we only compute 4 edge costs.
For SA: same O(1) delta evaluation for each proposed swap.

### Multi-start
Running from several starting cities (NN) and several random starts (greedy)
ensures we don't commit to a single, possibly poor, initial tour.

### Adaptive Restarts in SA
When SA temperature drops to near-zero, we restart from the global best.
Every 3rd restart injects a completely new randomized greedy tour + 2-opt to
escape the current basin of attraction entirely.

### Time-Budgeted Main Loop
The solver checks `time.time()` against a 295-second deadline throughout.
All inner loops check the time budget and exit cleanly. This guarantees a
valid tour is always printed before the judge terminates the process.

### Output Strategy
- Only valid complete tours are printed to stdout.
- Debug/progress information goes to stderr.
- Every improved tour is flushed immediately with `flush=True`.
- The last line printed is always the best tour found.

---

## 5. Experimental Improvements

During development and testing, the following refinements improved performance:

- **Epsilon tolerance in 2-opt:** Using `delta < -1e-10` instead of `< 0` avoids
  infinite loops caused by floating-point noise at zero-delta edges.

- **Temperature initialization:** Setting `T₀ = 0.1 × avg_edge × N` ensures
  the initial temperature is proportional to problem scale, so small and large
  instances both get appropriate exploration.

- **Cooling rate tuning:** 0.9995 was chosen to allow millions of SA iterations
  within 295 seconds for small/medium N while still converging.

- **Skipping wrap-around 2-opt pair:** The pair (i=0, k=N-1) reverses the
  entire tour except city 0, which is always covered by another pair. Skipping
  it avoids redundant work.

---

## 6. Challenges Faced

### Floating-Point Precision
The delta in 2-opt can be extremely small (near-zero). Without an epsilon guard,
the solver can loop forever on tours that are "equal" but with microscopic numerical
differences.

### Balancing Exploration vs. Exploitation
Cooling too fast → SA behaves like 2-opt (pure exploitation, misses good solutions).
Cooling too slow → SA barely improves (too much exploration, wastes time).
The chosen cooling rate of 0.9995 was a deliberate middle ground.

### Guaranteeing Valid Output
The most critical requirement is that at least one valid tour is printed.
The `finally` block in `main()` ensures that even on unexpected termination,
either the best found tour or a trivial fallback tour (0, 1, 2, ..., N-1) is
printed and flushed.

### Non-Euclidean Distances
For non-Euclidean instances, triangle inequality may not hold. This means:
- Some edge pruning techniques (used in advanced solvers) may not apply.
- The heuristics remain valid since they only use the distance matrix.
- No special-casing is needed — the solver handles both problem types uniformly.

---

## 7. Possible Future Improvements

| Improvement | Expected Benefit |
|---|---|
| 3-opt moves | Escape more local optima than 2-opt |
| Or-opt (move segments of 1, 2, 3 cities) | Faster than 3-opt, often better than 2-opt |
| Candidate edge lists (K-nearest) | Prune the 2-opt search space from O(N²) to O(NK) |
| Lin-Kernighan style moves | State-of-the-art for TSP local search |
| Population-based SA (parallel restarts) | More exploration with same time budget |
| Adaptive cooling (reheat on stagnation) | More responsive to problem structure |
| Numpy distance matrix | Faster cost lookups for large N |

---

## 8. Conclusion

The implemented solver follows a robust pipeline:
**construction → local search → metaheuristic → time-bounded restarts**.

It handles both Euclidean and non-Euclidean instances, always produces a valid
tour, and continuously improves over the 300-second budget. The code is modular,
well-commented, and uses meaningful names throughout — designed to be readable,
correct, and competitive.
