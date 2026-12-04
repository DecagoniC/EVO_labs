"""Shared evolutionary-algorithm primitives.

All operators are implemented from scratch with NumPy; no third-party
optimisation or evolutionary library is used anywhere in this project.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------
def tournament_selection(fitness: np.ndarray, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Return n indices selected by k-way tournament (minimisation)."""
    fitness = np.asarray(fitness, dtype=float)
    pop = len(fitness)
    contestants = rng.integers(0, pop, size=(n, k))
    winners = np.argmin(fitness[contestants], axis=1)
    return contestants[np.arange(n), winners]


def rank_selection(fitness: np.ndarray, n: int, rng: np.random.Generator,
                   pressure: float = 1.0) -> np.ndarray:
    """Linear-rank selection for minimisation.

    Rank 0 is the best individual.  Weight of rank r is
    ``1 + pressure * (pop - 1 - r) / (pop - 1)`` so that ``pressure=0`` is
    uniform and larger values increase selection pressure.
    """
    fitness = np.asarray(fitness, dtype=float)
    pop = len(fitness)
    order = np.argsort(fitness)
    ranks = np.empty(pop, dtype=float)
    ranks[order] = np.arange(pop, dtype=float)
    if pop == 1:
        return np.zeros(n, dtype=int)
    weights = 1.0 + pressure * (pop - 1.0 - ranks) / (pop - 1.0)
    weights /= weights.sum()
    return rng.choice(pop, size=n, p=weights)


def roulette_selection(fitness: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Fitness-proportional selection with min-max scaling (minimisation)."""
    fitness = np.asarray(fitness, dtype=float)
    shifted = fitness - fitness.min()
    scale = shifted.max()
    if scale <= 0:
        weights = np.full(len(fitness), 1.0 / len(fitness))
    else:
        # larger fitness -> smaller weight; add a floor to avoid zero pressure
        weights = 1.0 - 0.9 * shifted / scale
        weights /= weights.sum()
    return rng.choice(len(fitness), size=n, p=weights)


# ---------------------------------------------------------------------------
# Real-valued crossover
# ---------------------------------------------------------------------------
def sbx_crossover(p1: np.ndarray, p2: np.ndarray, eta: float, pc: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulated binary crossover (Deb & Agrawal, 1995), vectorised."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    n, d = p1.shape
    u = rng.random((n, d))
    beta = np.where(u <= 0.5,
                    (2.0 * u) ** (1.0 / (eta + 1.0)),
                    (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0)))
    mask = (rng.random(n) < pc)[:, None]
    c1 = np.where(mask, 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2), p1)
    c2 = np.where(mask, 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2), p2)
    return c1, c2


def arithmetic_crossover(p1: np.ndarray, p2: np.ndarray, pc: float,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Whole-arithmetic crossover with per-gene mixing weights."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    n, d = p1.shape
    alpha = rng.random((n, d))
    mask = (rng.random(n) < pc)[:, None]
    c1 = np.where(mask, alpha * p1 + (1.0 - alpha) * p2, p1)
    c2 = np.where(mask, (1.0 - alpha) * p1 + alpha * p2, p2)
    return c1, c2


def blx_alpha_crossover(p1: np.ndarray, p2: np.ndarray, alpha: float, pc: float,
                        rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """BLX-alpha crossover (Eshelman & Schaffer, 1993), vectorised."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    n, d = p1.shape
    lo = np.minimum(p1, p2)
    hi = np.maximum(p1, p2)
    span = hi - lo
    low = lo - alpha * span
    high = hi + alpha * span
    c1 = low + rng.random((n, d)) * (high - low)
    c2 = low + rng.random((n, d)) * (high - low)
    mask = (rng.random(n) < pc)[:, None]
    return np.where(mask, c1, p1), np.where(mask, c2, p2)


# ---------------------------------------------------------------------------
# Mutation
# ---------------------------------------------------------------------------
def gaussian_mutation(x: np.ndarray, sigma, pm: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Per-gene Gaussian mutation.

    ``sigma`` may be a scalar or a per-individual vector.
    """
    x = np.asarray(x, dtype=float)
    n, d = x.shape
    sigma_arr = np.asarray(sigma, dtype=float)
    if sigma_arr.ndim == 0:
        sigma_arr = np.full(n, float(sigma_arr))
    mask = rng.random((n, d)) < pm
    noise = rng.normal(size=(n, d)) * sigma_arr[:, None]
    return x + mask * noise


def polynomial_mutation(x: np.ndarray, eta: float, pm: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Polynomial mutation for variables in [0, 1] (Deb & Goyal, 1996)."""
    x = np.asarray(x, dtype=float)
    n, d = x.shape
    mask = rng.random((n, d)) < pm
    u = rng.random((n, d))
    delta = np.where(u < 0.5,
                     (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0,
                     1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0)))
    return x + mask * delta


# ---------------------------------------------------------------------------
# Bound handling
# ---------------------------------------------------------------------------
def clip_bounds(x: np.ndarray, lower: float, upper: float) -> np.ndarray:
    return np.clip(x, lower, upper)


def reflect_bounds(x: np.ndarray, lower: float, upper: float) -> np.ndarray:
    """Reflect values into [lower, upper] repeatedly via a triangular wave."""
    x = np.asarray(x, dtype=float)
    width = upper - lower
    if width <= 0:
        raise ValueError("upper bound must exceed lower bound")
    y = np.mod(x - lower, 2.0 * width)
    y = np.where(y > width, 2.0 * width - y, y)
    return lower + y


# ---------------------------------------------------------------------------
# Multi-objective primitives
# ---------------------------------------------------------------------------
def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """Pareto dominance for minimisation."""
    return bool(np.all(a <= b) and np.any(a < b))


def fast_non_dominated_sort(objectives: np.ndarray) -> list[list[int]]:
    """Deb's fast non-dominated sorting. Returns a list of fronts (indices)."""
    f = np.asarray(objectives, dtype=float)
    n = len(f)
    dominates_list: list[list[int]] = [[] for _ in range(n)]
    domination_count = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if np.all(f[p] <= f[q]) and np.any(f[p] < f[q]):
                dominates_list[p].append(q)
            elif np.all(f[q] <= f[p]) and np.any(f[q] < f[p]):
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in dominates_list[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objectives: np.ndarray, front: list[int] | np.ndarray) -> np.ndarray:
    """Crowding distance for one front (larger is better)."""
    f = np.asarray(objectives, dtype=float)
    front = list(front)
    size = len(front)
    dist = np.zeros(size, dtype=float)
    if size <= 2:
        dist[:] = np.inf
        return dist
    for m in range(f.shape[1]):
        order = np.argsort(f[front, m])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = f[front, m].max() - f[front, m].min()
        if span <= 1e-15:
            continue
        for k in range(1, size - 1):
            dist[order[k]] += (f[front[order[k + 1]], m] -
                               f[front[order[k - 1]], m]) / span
    return dist


def non_dominated_indices(objectives: np.ndarray) -> np.ndarray:
    """Indices of non-dominated rows (minimisation)."""
    f = np.asarray(objectives, dtype=float)
    n = len(f)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if np.all(f[j] <= f[i]) and np.any(f[j] < f[i]):
                keep[i] = False
                break
    return np.where(keep)[0]


def deduplicate_objectives(objectives: np.ndarray, decimals: int = 9) -> np.ndarray:
    """Return indices of unique objective rows (stable order)."""
    f = np.asarray(objectives, dtype=float)
    seen = {}
    keep = []
    for i in range(len(f)):
        key = tuple(np.round(f[i], decimals))
        if key not in seen:
            seen[key] = i
            keep.append(i)
    return np.array(keep, dtype=int)


# ---------------------------------------------------------------------------
# Hypervolume (exact, for 2-D and 3-D minimisation)
# ---------------------------------------------------------------------------
def hypervolume_2d(points: np.ndarray, ref2: float, ref3: float) -> float:
    """Exact dominated hypervolume for 2-D minimisation points (f2, f3)."""
    pts = np.asarray(points, dtype=float)
    if len(pts) == 0:
        return 0.0
    pts = pts[(pts[:, 0] < ref2) & (pts[:, 1] < ref3)]
    if len(pts) == 0:
        return 0.0
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    front = []
    best_third = np.inf
    for p in pts:
        if p[1] < best_third - 1e-15:
            front.append(p)
            best_third = p[1]
    area = 0.0
    for i, p in enumerate(front):
        nxt = front[i + 1][0] if i + 1 < len(front) else ref2
        area += (nxt - p[0]) * (ref3 - p[1])
    return float(area)


def hypervolume_3d(objectives: np.ndarray,
                   ref: tuple[float, float, float] = (1.05, 1.05, 1.05)) -> float:
    """Exact 3-D dominated hypervolume by slicing along the first objective.

    ``objectives`` must already be normalised to [0, 1] (worse = larger).
    """
    f = np.asarray(objectives, dtype=float)
    if len(f) == 0:
        return 0.0
    f = f[np.all(f < np.asarray(ref[:3])[None, :], axis=1)]
    if len(f) == 0:
        return 0.0
    f = f[np.lexsort((f[:, 2], f[:, 1], f[:, 0]))]
    levels = np.unique(f[:, 0])
    volume = 0.0
    for i, level in enumerate(levels):
        active = f[f[:, 0] <= level + 1e-15][:, 1:3]
        nxt = levels[i + 1] if i + 1 < len(levels) else ref[0]
        volume += (nxt - level) * hypervolume_2d(active, ref[1], ref[2])
    return float(volume)
