"""
tsp_solver.py
=============
A high-quality Traveling Salesman Problem (TSP) solver.

Pipeline:
  1. Parse input (problem type, coordinates, distance matrix)
  2. Generate initial tours using two heuristics:
       a) Nearest Neighbor
       b) Randomized Greedy Construction
  3. Improve each tour with 2-opt local search
  4. Run Simulated Annealing + 2-opt hybrid until time limit
  5. Continuously print every improved tour to stdout

Author   : Student submission
Language : Python 3
"""

import sys
import math
import time
import random

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

# Total wall-clock budget in seconds. We stop a little early so the last
# printed tour is definitely flushed before the judge kills the process.
TIME_LIMIT_SECONDS = 295

# For randomized greedy: how many nearest neighbours to consider at each step.
GREEDY_CANDIDATE_POOL_SIZE = 5

# Simulated annealing cooling schedule parameters.
SA_INITIAL_TEMP_FACTOR = 0.1    # Initial temperature = factor * average_edge_cost
SA_COOLING_RATE        = 0.9995 # Multiply temperature by this each iteration
SA_MIN_TEMPERATURE     = 1e-6   # Stop annealing below this temperature

# After SA cools down, restart from the global best with a fresh temperature.
SA_RESTARTS_INTERVAL_SECONDS = 30  # seconds before checking whether to restart


# ---------------------------------------------------------------------------
# STEP 1 — INPUT PARSING
# ---------------------------------------------------------------------------

def read_input():
    """
    Read the problem from stdin and return a structured dictionary.

    Expected format:
        Line 1  : "EUCLIDEAN" or "NON-EUCLIDEAN"
        Line 2  : integer N (number of cities)
        Lines 3..N+2 : x y  coordinates (one city per line)
        Lines N+3..2N+2 : N-column rows of the distance matrix

    Returns:
        dict with keys:
            'problem_type' : str
            'n'            : int
            'coords'       : list of (x, y) tuples
            'dist'         : 2D list (list of lists) of floats/ints
    """
    data = sys.stdin.read().split()
    idx = 0  # current read position in the token list

    problem_type = data[idx]; idx += 1

    n = int(data[idx]); idx += 1

    # Parse city coordinates (used only for visualization / debugging).
    coords = []
    for _ in range(n):
        x = float(data[idx]); idx += 1
        y = float(data[idx]); idx += 1
        coords.append((x, y))

    # Parse the NxN distance matrix. This is what we use for ALL cost computations.
    dist = []
    for row_i in range(n):
        row = []
        for col_j in range(n):
            row.append(float(data[idx])); idx += 1
        dist.append(row)

    return {
        'problem_type': problem_type,
        'n'           : n,
        'coords'      : coords,
        'dist'        : dist
    }


# ---------------------------------------------------------------------------
# STEP 2A — COST CALCULATION
# ---------------------------------------------------------------------------

def calculate_tour_cost(tour, dist):
    """
    Calculate the total cost of a tour using the distance matrix.

    A tour is a list of city indices, e.g. [0, 3, 1, 4, 2].
    We compute the sum of consecutive edges, including the return edge
    from the last city back to the first city.

    Parameters:
        tour : list of int  — city indices in visit order
        dist : 2D list      — distance matrix

    Returns:
        float — total tour length
    """
    n = len(tour)
    total = 0.0
    for i in range(n):
        from_city = tour[i]
        to_city   = tour[(i + 1) % n]   # wraps around to close the loop
        total += dist[from_city][to_city]
    return total


def print_tour(tour):
    """
    Print the tour to stdout immediately (flush).

    The tour is printed as space-separated 0-based city indices on one line.
    No debug output is mixed in — only valid tour lines reach stdout.

    Parameters:
        tour : list of int
    """
    print(" ".join(map(str, tour)), flush=True)


# ---------------------------------------------------------------------------
# STEP 2B — INITIAL TOUR: NEAREST NEIGHBOR
# ---------------------------------------------------------------------------

def nearest_neighbor_tour(n, dist, start_city=0):
    """
    Build an initial tour using the Nearest Neighbor heuristic.

    Algorithm:
        1. Start at `start_city`.
        2. Repeatedly visit the closest unvisited city.
        3. Return to the starting city to close the tour.

    This greedy construction typically gives tours ~20-25% above optimal
    but is very fast — O(N^2) time.

    Parameters:
        n          : int   — number of cities
        dist       : 2D list
        start_city : int   — index of the starting city

    Returns:
        list of int — constructed tour
    """
    visited = [False] * n
    tour    = [start_city]
    visited[start_city] = True

    for _ in range(n - 1):
        current_city = tour[-1]
        best_next    = -1
        best_dist    = math.inf

        for city in range(n):
            if not visited[city] and dist[current_city][city] < best_dist:
                best_dist = dist[current_city][city]
                best_next = city

        tour.append(best_next)
        visited[best_next] = True

    return tour


def build_best_nearest_neighbor_tour(n, dist, num_starts=None):
    """
    Run Nearest Neighbor from multiple starting cities and return the best tour.

    Trying different starting points often yields meaningfully different tours,
    giving us a better baseline before applying local search.

    Parameters:
        n          : int
        dist       : 2D list
        num_starts : int — how many starting cities to try (default: min(n, 10))

    Returns:
        (tour, cost) — best tour and its total cost
    """
    if num_starts is None:
        num_starts = min(n, 10)

    best_tour = None
    best_cost = math.inf

    # Sample starting cities evenly across the range of city indices.
    step = max(1, n // num_starts)
    starts = list(range(0, n, step))[:num_starts]

    for start in starts:
        tour = nearest_neighbor_tour(n, dist, start_city=start)
        cost = calculate_tour_cost(tour, dist)
        if cost < best_cost:
            best_cost = cost
            best_tour = tour[:]

    return best_tour, best_cost


# ---------------------------------------------------------------------------
# STEP 2C — INITIAL TOUR: RANDOMIZED GREEDY CONSTRUCTION
# ---------------------------------------------------------------------------

def randomized_greedy_tour(n, dist, candidate_pool=GREEDY_CANDIDATE_POOL_SIZE):
    """
    Build an initial tour using a Randomized Greedy (savings-based) heuristic.

    Instead of always choosing the absolute nearest city (pure greedy), we
    pick one of the `candidate_pool` nearest unvisited cities at random.
    This introduces diversity while still being guided by distance.

    Why this helps:
        - Multiple calls produce different tours.
        - Some may escape local optima that the pure NN tour gets stuck in.
        - Cheap to compute, so we can run it many times.

    Time complexity: O(N^2) per call (dominated by unvisited-city scan).

    Parameters:
        n              : int
        dist           : 2D list
        candidate_pool : int — how many nearest candidates to consider

    Returns:
        list of int — tour
    """
    start_city = random.randint(0, n - 1)
    visited    = [False] * n
    tour       = [start_city]
    visited[start_city] = True

    for _ in range(n - 1):
        current_city = tour[-1]

        # Collect distances to all unvisited cities.
        candidates = []
        for city in range(n):
            if not visited[city]:
                candidates.append((dist[current_city][city], city))

        # Sort by distance, then pick randomly from the top `candidate_pool`.
        candidates.sort()
        pool_size  = min(candidate_pool, len(candidates))
        chosen_idx = random.randint(0, pool_size - 1)
        next_city  = candidates[chosen_idx][1]

        tour.append(next_city)
        visited[next_city] = True

    return tour


# ---------------------------------------------------------------------------
# STEP 3 — LOCAL SEARCH: 2-OPT
# ---------------------------------------------------------------------------

def compute_two_opt_delta(tour, i, k, dist):
    """
    Compute the cost CHANGE (delta) if we reverse the segment tour[i+1 .. k].

    Instead of recalculating the entire tour cost, we only look at the
    four edges that change:
        Removed: (tour[i], tour[i+1])  and  (tour[k], tour[k+1])
        Added  : (tour[i], tour[k])    and  (tour[i+1], tour[k+1])

    A negative delta means the swap improves the tour.

    Parameters:
        tour : list of int
        i    : int — index of the first edge endpoint
        k    : int — index of the second edge endpoint
        dist : 2D list

    Returns:
        float — improvement (negative = better)
    """
    n  = len(tour)
    a  = tour[i]
    b  = tour[(i + 1) % n]
    c  = tour[k]
    d  = tour[(k + 1) % n]

    old_cost = dist[a][b] + dist[c][d]
    new_cost = dist[a][c] + dist[b][d]

    return new_cost - old_cost


def apply_two_opt_swap(tour, i, k):
    """
    Apply a 2-opt swap by reversing the segment between positions i+1 and k.

    This creates a new tour where the two crossing edges are uncrossed.

    Parameters:
        tour : list of int
        i    : int
        k    : int

    Returns:
        list of int — new tour after the swap
    """
    new_tour = tour[:i+1] + tour[i+1:k+1][::-1] + tour[k+1:]
    return new_tour


def two_opt(tour, dist, time_limit=None, start_time=None):
    """
    Improve a tour using 2-opt local search.

    Repeatedly scans all pairs of edges and applies the swap whenever
    it reduces tour cost. Continues until no improving swap is found
    (local optimum) OR time runs out.

    Time complexity per full pass: O(N^2).
    Number of passes until convergence: typically O(N) in practice.

    Parameters:
        tour       : list of int — initial tour
        dist       : 2D list
        time_limit : float or None — wall-clock deadline (time.time() value)
        start_time : float or None — used together with time_limit

    Returns:
        (improved_tour, improved_cost)
    """
    n            = len(tour)
    current_tour = tour[:]
    improved     = True

    while improved:
        improved = False

        for i in range(n - 1):
            for k in range(i + 2, n):
                # Skip the wrap-around pair (i=0, k=n-1) because reversing
                # the segment [1..n-1] is equivalent to reversing [0..n-2]
                # which will be covered by another (i, k) pair.
                if i == 0 and k == n - 1:
                    continue

                delta = compute_two_opt_delta(current_tour, i, k, dist)

                if delta < -1e-10:  # use small epsilon to avoid float noise
                    current_tour = apply_two_opt_swap(current_tour, i, k)
                    improved = True

            # Check time budget after each outer-loop iteration.
            if time_limit is not None and time.time() > time_limit:
                return current_tour, calculate_tour_cost(current_tour, dist)

    cost = calculate_tour_cost(current_tour, dist)
    return current_tour, cost


# ---------------------------------------------------------------------------
# STEP 4 — ADVANCED OPTIMIZATION: SIMULATED ANNEALING
# ---------------------------------------------------------------------------

def estimate_average_edge_cost(n, dist, sample_size=200):
    """
    Estimate the average edge cost by sampling random pairs of cities.

    Used to set an appropriate initial temperature for simulated annealing.
    The initial temperature should be high enough to accept most moves early on.

    Parameters:
        n           : int
        dist        : 2D list
        sample_size : int

    Returns:
        float — estimated average edge cost
    """
    total = 0.0
    count = 0
    for _ in range(sample_size):
        i = random.randint(0, n - 1)
        j = random.randint(0, n - 1)
        if i != j:
            total += dist[i][j]
            count += 1
    return total / count if count > 0 else 1.0


def simulated_annealing(tour, dist, time_limit, best_cost_global):
    """
    Improve a tour using Simulated Annealing (SA) with 2-opt neighbourhood moves.

    SA works by:
        1. Proposing a random 2-opt swap at each step.
        2. Accepting improvements unconditionally.
        3. Accepting worsening moves with probability exp(-delta / temperature).
        4. Gradually cooling temperature, reducing acceptance of bad moves.

    This allows the algorithm to escape local optima early in the search
    and converge to better solutions over time.

    The function yields (improved_tour, cost) whenever a new GLOBAL best is found,
    so the caller can print improvements in real-time.

    Parameters:
        tour              : list of int — starting tour
        dist              : 2D list
        time_limit        : float — deadline (time.time() value)
        best_cost_global  : float — current global best (to detect improvements)

    Yields:
        (tour, cost) — whenever the global best improves
    """
    n             = len(tour)
    current_tour  = tour[:]
    current_cost  = calculate_tour_cost(current_tour, dist)

    best_tour     = current_tour[:]
    best_cost     = current_cost

    # Set initial temperature based on average edge cost.
    avg_edge = estimate_average_edge_cost(n, dist)
    temperature  = SA_INITIAL_TEMP_FACTOR * avg_edge * n
    min_temp     = SA_MIN_TEMPERATURE
    cooling_rate = SA_COOLING_RATE

    iteration    = 0

    while time.time() < time_limit and temperature > min_temp:
        iteration += 1

        # --- Propose a random 2-opt swap ---
        # Pick two distinct positions i < k.
        i = random.randint(0, n - 2)
        k = random.randint(i + 1, n - 1)

        # Skip the trivial wrap-around case.
        if i == 0 and k == n - 1:
            temperature *= cooling_rate
            continue

        # Compute cost change without applying the swap yet.
        delta = compute_two_opt_delta(current_tour, i, k, dist)

        # --- Acceptance criterion ---
        if delta < 0:
            # Improving move — always accept.
            current_tour = apply_two_opt_swap(current_tour, i, k)
            current_cost += delta

        else:
            # Worsening move — accept with probability e^(-delta / T).
            acceptance_probability = math.exp(-delta / temperature)
            if random.random() < acceptance_probability:
                current_tour = apply_two_opt_swap(current_tour, i, k)
                current_cost += delta

        # --- Track global best ---
        if current_cost < best_cost - 1e-10:
            best_cost  = current_cost
            best_tour  = current_tour[:]

            # If we beat the global best, yield to the caller immediately.
            if best_cost < best_cost_global - 1e-10:
                best_cost_global = best_cost
                yield best_tour[:], best_cost

        # Cool the temperature.
        temperature *= cooling_rate

    # Yield the best found in this SA run (even if not globally new).
    yield best_tour[:], best_cost


# ---------------------------------------------------------------------------
# STEP 5 — MULTI-START DRIVER
# ---------------------------------------------------------------------------

def run_multi_start_sa(n, dist, time_limit):
    """
    Main optimization driver: multi-start Simulated Annealing + 2-opt.

    Strategy:
        1. Generate initial tours using both heuristics.
        2. Apply 2-opt to get a solid starting point.
        3. Run SA from the best tour found so far.
        4. When SA cools, restart from global best with a fresh temperature.
        5. Periodically inject diversity by trying a new randomized greedy start.
        6. Print every new global best immediately.

    Parameters:
        n          : int
        dist       : 2D list
        time_limit : float — deadline (time.time() value)

    Yields:
        (tour, cost) — whenever global best improves
    """
    best_tour = None
    best_cost = math.inf

    # ---- Phase 1: Nearest Neighbor (multi-start) ----
    print("# Generating initial NN tours...", file=sys.stderr)
    nn_tour, nn_cost = build_best_nearest_neighbor_tour(n, dist, num_starts=min(n, 10))

    # Quick 2-opt polish on the NN tour.
    nn_tour, nn_cost = two_opt(nn_tour, dist, time_limit=time_limit)

    if nn_cost < best_cost:
        best_cost = nn_cost
        best_tour = nn_tour[:]
        yield best_tour[:], best_cost

    if time.time() >= time_limit:
        return

    # ---- Phase 2: Randomized Greedy (several independent starts) ----
    print("# Generating randomized greedy tours...", file=sys.stderr)
    num_greedy_starts = min(5, max(1, int((time_limit - time.time()) / 2)))

    for _ in range(num_greedy_starts):
        if time.time() >= time_limit:
            break

        rg_tour = randomized_greedy_tour(n, dist)
        rg_cost = calculate_tour_cost(rg_tour, dist)

        rg_tour, rg_cost = two_opt(rg_tour, dist, time_limit=time_limit)

        if rg_cost < best_cost:
            best_cost = rg_cost
            best_tour = rg_tour[:]
            yield best_tour[:], best_cost

    if time.time() >= time_limit:
        return

    # ---- Phase 3: Simulated Annealing with restarts ----
    print("# Starting Simulated Annealing...", file=sys.stderr)

    last_restart_time = time.time()
    sa_start_tour     = best_tour[:]
    diversity_counter = 0

    while time.time() < time_limit:
        # Run one SA session from the current starting tour.
        for sa_tour, sa_cost in simulated_annealing(sa_start_tour, dist, time_limit, best_cost):
            if sa_cost < best_cost - 1e-10:
                best_cost = sa_cost
                best_tour = sa_tour[:]
                yield best_tour[:], best_cost

        # SA has cooled. Decide what to do next.
        elapsed_since_restart = time.time() - last_restart_time
        diversity_counter += 1

        if diversity_counter % 3 == 0 and time.time() < time_limit:
            # Every 3rd restart: inject a fresh randomized greedy tour + 2-opt.
            # This helps escape the current basin of attraction entirely.
            print("# Injecting diversity (randomized greedy)...", file=sys.stderr)
            rg_tour = randomized_greedy_tour(n, dist)
            rg_tour, rg_cost = two_opt(rg_tour, dist, time_limit=time_limit)

            if rg_cost < best_cost:
                best_cost = rg_cost
                best_tour = rg_tour[:]
                yield best_tour[:], best_cost

            # Start next SA from the best-known tour regardless.
            sa_start_tour = best_tour[:]
        else:
            # Normal restart: resume SA from the global best.
            sa_start_tour = best_tour[:]

        last_restart_time = time.time()


# ---------------------------------------------------------------------------
# STEP 6 — MAIN ENTRY POINT
# ---------------------------------------------------------------------------

def main():
    """
    Main function: orchestrate the entire TSP solving pipeline.

    1. Parse input.
    2. Run multi-start SA optimization loop.
    3. Print every new best tour to stdout immediately.
    4. Handle KeyboardInterrupt gracefully (ensure last best is flushed).
    """
    # --- Read and parse input ---
    problem_data = read_input()

    n    = problem_data['n']
    dist = problem_data['dist']

    print(f"# Problem type : {problem_data['problem_type']}", file=sys.stderr)
    print(f"# Cities       : {n}", file=sys.stderr)

    # --- Set global time deadline ---
    start_time = time.time()
    time_limit = start_time + TIME_LIMIT_SECONDS

    best_tour = None
    best_cost = math.inf

    try:
        for tour, cost in run_multi_start_sa(n, dist, time_limit):
            best_tour = tour
            best_cost = cost
            print_tour(tour)
            print(f"# New best cost: {cost:.4f}  (elapsed: {time.time()-start_time:.1f}s)",
                  file=sys.stderr)

    except KeyboardInterrupt:
        # Graceful shutdown: ensure last valid tour is printed.
        print("# KeyboardInterrupt received — printing best tour.", file=sys.stderr)

    finally:
        # Guarantee at least one valid tour is printed.
        if best_tour is not None:
            print_tour(best_tour)
            print(f"# Final tour cost: {best_cost:.4f}", file=sys.stderr)
        else:
            # Absolute fallback: trivial tour 0,1,2,...,N-1
            fallback = list(range(n))
            print_tour(fallback)
            print("# Warning: printed trivial fallback tour.", file=sys.stderr)


if __name__ == "__main__":
    main()
