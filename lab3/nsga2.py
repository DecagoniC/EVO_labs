"""NSGA-II с нуля: недоминируемая сортировка, crowding distance, SBX,
полиномиальная мутация, бинарный турнир и элитизм.

Реализация не использует готовых многокритериальных библиотек.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.evolib import hypervolume_3d

REF_POINT = (1.05, 1.05, 1.05)


# ---------------------------------------------------------------------------
# Pareto tools
# ---------------------------------------------------------------------------
def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def fast_non_dominated_sort(objectives: np.ndarray) -> list[list[int]]:
    """Deb's fast non-dominated sorting (minimisation)."""
    f = np.asarray(objectives, dtype=float)
    n = len(f)
    dominated: list[list[int]] = [[] for _ in range(n)]
    count = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if np.all(f[p] <= f[q]) and np.any(f[p] < f[q]):
                dominated[p].append(q)
            elif np.all(f[q] <= f[p]) and np.any(f[q] < f[p]):
                count[p] += 1
        if count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in dominated[p]:
                count[q] -= 1
                if count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objectives: np.ndarray, front: list[int] | np.ndarray) -> np.ndarray:
    f = np.asarray(objectives, dtype=float)
    front = list(front)
    size = len(front)
    dist = np.zeros(size, dtype=float)
    if size == 0:
        return dist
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
            dist[order[k]] += (f[front[order[k + 1]], m] - f[front[order[k - 1]], m]) / span
    return dist


def rank_and_crowding(objectives: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    fronts = fast_non_dominated_sort(objectives)
    rank = np.zeros(len(objectives), dtype=int)
    crowding = np.zeros(len(objectives), dtype=float)
    for r, front in enumerate(fronts):
        rank[front] = r
        crowding[front] = crowding_distance(objectives, front)
    return rank, crowding, fronts


# ---------------------------------------------------------------------------
# Variation
# ---------------------------------------------------------------------------
def sbx_crossover(p1: np.ndarray, p2: np.ndarray, eta: float, pc: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    n, d = p1.shape
    u = rng.random((n, d))
    beta = np.where(u <= 0.5,
                    (2.0 * u) ** (1.0 / (eta + 1.0)),
                    (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0)))
    mask = (rng.random(n) < pc)[:, None]
    c1 = np.where(mask, 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2), p1)
    c2 = np.where(mask, 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2), p2)
    return np.clip(c1, 0.0, 1.0), np.clip(c2, 0.0, 1.0)


def polynomial_mutation(x: np.ndarray, eta: float, pm: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Bounded polynomial mutation for variables in [0, 1]."""
    x = np.asarray(x, dtype=float)
    n, d = x.shape
    mask = rng.random((n, d)) < pm
    u = rng.random((n, d))
    xl, xu = 0.0, 1.0
    delta1 = (x - xl) / (xu - xl)
    delta2 = (xu - x) / (xu - xl)
    lower = (2.0 * u + (1.0 - 2.0 * u) * (1.0 - delta1) ** (eta + 1.0)) ** (1.0 / (eta + 1.0)) - 1.0
    upper = 1.0 - (2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (1.0 - delta2) ** (eta + 1.0)) ** (1.0 / (eta + 1.0))
    delta = np.where(u < 0.5, lower, upper)
    return np.clip(x + mask * delta, 0.0, 1.0)


def tournament_by_rank(rank: np.ndarray, crowding: np.ndarray, n: int,
                       rng: np.random.Generator) -> np.ndarray:
    """Binary tournament: lower rank wins; ties broken by larger crowding."""
    size = len(rank)
    i = rng.integers(0, size, size=n)
    j = rng.integers(0, size, size=n)
    better = (rank[i] < rank[j])
    tie = rank[i] == rank[j]
    better = better | (tie & (crowding[i] > crowding[j]))
    coin = rng.random(n) < 0.5
    better = better | (tie & (crowding[i] == crowding[j]) & coin)
    return np.where(better, i, j)


# ---------------------------------------------------------------------------
# Objective normalisation and NSGA-II
# ---------------------------------------------------------------------------
def normalise(objectives: np.ndarray) -> np.ndarray:
    """Map raw objectives (-win, time, -diversity) to [0,1] (worse is larger)."""
    f = np.asarray(objectives, dtype=float)
    out = np.empty_like(f)
    out[:, 0] = 1.0 + f[:, 0]          # 1 - win
    out[:, 1] = (f[:, 1] - 1.0) / 15.0  # time in [1,16]
    out[:, 2] = 1.0 + f[:, 2]          # 1 - diversity
    return np.clip(out, 0.0, 1.0)


def _select_next(objectives: np.ndarray, pop_size: int) -> np.ndarray:
    fronts = fast_non_dominated_sort(objectives)
    selected: list[int] = []
    for front in fronts:
        if len(selected) + len(front) <= pop_size:
            selected.extend(front)
        else:
            cd = crowding_distance(objectives, front)
            order = np.asarray(front)[np.argsort(-cd)]
            selected.extend(order[: pop_size - len(selected)].tolist())
            break
    return np.asarray(selected, dtype=int)


def run_nsga2(evaluate_fn, seed: int, pop_size: int = 40, generations: int = 30,
              eta_c: float = 15.0, eta_m: float = 20.0, pc: float = 0.9,
              pm: float | None = None) -> dict:
    """Run NSGA-II. ``evaluate_fn(x)`` returns a dict with 'objectives'."""
    rng = np.random.default_rng(seed)
    d = 8
    if pm is None:
        pm = 1.0 / d
    cache: dict[tuple, dict] = {}

    def eval_one(x: np.ndarray) -> dict:
        key = tuple(np.round(x, 10))
        if key not in cache:
            cache[key] = evaluate_fn(np.asarray(x, dtype=float))
        return cache[key]

    X = rng.random((pop_size, d))
    results = [eval_one(x) for x in X]
    F = np.array([r["objectives"] for r in results], dtype=float)
    fevals = pop_size

    hv_history = []
    front_size_history = []
    for _ in range(generations + 1):
        rank, crowding, fronts = rank_and_crowding(F)
        hv_history.append(float(hypervolume_3d(normalise(F[fronts[0]]))))
        front_size_history.append(len(fronts[0]))
        if _ == generations:
            break
        parents_i = tournament_by_rank(rank, crowding, pop_size, rng)
        parents_j = tournament_by_rank(rank, crowding, pop_size, rng)
        c1, c2 = sbx_crossover(X[parents_i], X[parents_j], eta_c, pc, rng)
        children = polynomial_mutation(np.vstack([c1, c2])[:pop_size], eta_m, pm, rng)
        child_results = [eval_one(x) for x in children]
        FC = np.array([r["objectives"] for r in child_results], dtype=float)
        fevals += pop_size

        all_X = np.vstack([X, children])
        all_F = np.vstack([F, FC])
        keep = _select_next(all_F, pop_size)
        X = all_X[keep]
        F = all_F[keep]

    rank, crowding, fronts = rank_and_crowding(F)
    final_front = fronts[0]
    return {
        "X": X,
        "F": F,
        "rank": rank,
        "crowding": crowding,
        "fronts": fronts,
        "final_front": final_front,
        "hv_history": np.asarray(hv_history),
        "front_size_history": np.asarray(front_size_history),
        "fevals": fevals,
        "cache": cache,
        "seed": seed,
    }


def run_weighted_sum(evaluate_fn, weights: tuple[float, float, float], seed: int,
                     pop_size: int = 40, generations: int = 30,
                     eta_c: float = 15.0, eta_m: float = 20.0, pc: float = 0.9,
                     pm: float | None = None) -> dict:
    """Real-coded GA for the scalarised problem  w·normalise(f)."""
    from common.evolib import tournament_selection

    rng = np.random.default_rng(seed)
    d = 8
    if pm is None:
        pm = 1.0 / d
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    cache: dict[tuple, dict] = {}

    def eval_one(x: np.ndarray) -> dict:
        key = tuple(np.round(x, 10))
        if key not in cache:
            cache[key] = evaluate_fn(np.asarray(x, dtype=float))
        return cache[key]

    def scalar_of(res: dict) -> float:
        return float(w @ normalise(np.asarray([res["objectives"]], dtype=float))[0])

    X = rng.random((pop_size, d))
    results = [eval_one(x) for x in X]
    fit = np.array([scalar_of(r) for r in results])
    fevals = pop_size
    best_idx = int(np.argmin(fit))
    best_x = X[best_idx].copy()
    best_fit = float(fit[best_idx])

    for _ in range(generations):
        pi = tournament_selection(fit, pop_size, 3, rng)
        pj = rng.permutation(pop_size)
        c1, c2 = sbx_crossover(X[pi], X[pj], eta_c, pc, rng)
        children = polynomial_mutation(np.vstack([c1, c2])[:pop_size], eta_m, pm, rng)
        child_results = [eval_one(x) for x in children]
        child_fit = np.array([scalar_of(r) for r in child_results])
        fevals += pop_size
        old_order = np.argsort(fit)[:2]
        new_order = np.argsort(child_fit)[: pop_size - 2]
        X = np.vstack([X[old_order], children[new_order]])
        fit = np.concatenate([fit[old_order], child_fit[new_order]])
        if fit.min() < best_fit:
            best_fit = float(fit.min())
            best_x = X[int(np.argmin(fit))].copy()

    best_res = eval_one(best_x)
    return {
        "x": best_x,
        "result": best_res,
        "scalar": best_fit,
        "weights": w,
        "fevals": fevals,
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def self_test() -> None:
    # Non-dominated sorting
    F = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ])
    fronts = fast_non_dominated_sort(F)
    assert fronts[0] == [0], fronts
    assert sorted(fronts[1]) == [2, 3, 4], fronts
    assert fronts[2] == [1], fronts
    # Crowding distance on a 2-D front
    G = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    dist = crowding_distance(G, [0, 1, 2])
    assert np.isinf(dist[0]) and np.isinf(dist[2])
    assert abs(dist[1] - 2.0) < 1e-12, dist
    # Hypervolume: one point is a box
    hv = hypervolume_3d(np.array([[0.2, 0.3, 0.4]]), ref=(1.0, 1.0, 1.0))
    assert abs(hv - 0.8 * 0.7 * 0.6) < 1e-12, hv
    # Bounds after operators
    rng = np.random.default_rng(0)
    a = rng.random((10, 8))
    b = rng.random((10, 8))
    c1, c2 = sbx_crossover(a, b, 15.0, 0.9, rng)
    assert c1.min() >= 0 and c1.max() <= 1
    m = polynomial_mutation(a, 20.0, 0.5, rng)
    assert m.min() >= 0 and m.max() <= 1
    print("nsga2 self-test: OK")


if __name__ == "__main__":
    self_test()
