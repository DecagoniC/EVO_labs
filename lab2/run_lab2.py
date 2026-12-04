"""Лабораторная работа № 2: меню на неделю (целочисленная задача с ограничениями).

Запуск:
    python lab2/run_lab2.py
    python lab2/run_lab2.py --runs 3 --budget 1000   # быстрый прогон
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import plotting  # noqa: E402
from common.stats import fmt, markdown_table, summarize, write_csv  # noqa: E402
from lab2.menu_problem import Constraints, MenuProblem  # noqa: E402

LAB_DIR = Path(__file__).resolve().parent
RESULTS = LAB_DIR / "results"


def merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    out.update(override)
    return out


def tournament(fitness: np.ndarray, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, len(fitness), size=(n, k))
    return idx[np.arange(n), np.argmin(fitness[idx], axis=1)]


def permutation_test(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                     n_perm: int = 20000) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    observed = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    n_a = len(a)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if abs(pooled[:n_a].mean() - pooled[n_a:].mean()) >= observed - 1e-15:
            count += 1
    return (count + 1) / (n_perm + 1)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)[:, None]
    b = np.asarray(b, dtype=float)[None, :]
    return float(np.mean(a < b) - np.mean(a > b))


def pairwise_tests(run_rows: list[dict], baseline: str, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    base = np.array([r["best_feasible_cost"] for r in run_rows
                     if r["config"] == baseline and np.isfinite(r["best_feasible_cost"])])
    rows = []
    for name in ["repair_uniform", "random_valid", "greedy"]:
        vals = np.array([r["best_feasible_cost"] for r in run_rows
                         if r["config"] == name and np.isfinite(r["best_feasible_cost"])])
        if len(vals) == 0:
            continue
        rows.append({
            "config": name, "baseline": baseline,
            "mean_diff": float(vals.mean() - base.mean()),
            "median_diff": float(np.median(vals) - np.median(base)),
            "cliffs_delta": cliffs_delta(vals, base),
            "perm_p_value": permutation_test(vals, base, rng),
        })
    return rows


def evaluate_population(problem: MenuProblem, pop: list[np.ndarray],
                        penalty_weight: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fit = np.empty(len(pop))
    viol = np.empty(len(pop))
    cost = np.empty(len(pop))
    soft = np.empty(len(pop))
    for i, S in enumerate(pop):
        fit[i], viol[i], cost[i], soft[i] = problem.evaluate(S, penalty_weight)
    return fit, viol, cost, soft


def run_ga(problem: MenuProblem, cfg: dict, seed: int, budget: int,
           n_checkpoints: int = 100) -> dict:
    rng = np.random.default_rng(seed)
    pop_size = int(cfg["pop"])
    if budget % pop_size != 0:
        raise ValueError("budget must be divisible by population size")
    generations = budget // pop_size - 1
    repair_mode = bool(cfg["repair"])
    penalty = float(cfg["penalty_weight"])
    t0 = time.perf_counter()

    X = [problem.random_solution(rng) for _ in range(pop_size)]
    if repair_mode:
        X = [problem.repair(S, rng) for S in X]
    F, V, C, SD = evaluate_population(problem, X, penalty)
    fevals = pop_size

    best_fit = float(F.min())
    best_idx = int(np.argmin(F))
    best_S = X[best_idx].copy()
    best_v = float(V[best_idx])
    best_cost = float(C[best_idx])

    feas_mask = V < 1e-9
    if np.any(feas_mask):
        idx = int(np.where(feas_mask)[0][np.argmin(C[feas_mask])])
        best_feas_cost = float(C[idx])
        best_feas_S = X[idx].copy()
    else:
        best_feas_cost = float("inf")
        best_feas_S = None

    hist_fev = [fevals]
    hist_best_fit = [best_fit]
    hist_best_feas = [best_feas_cost]

    for _ in range(generations):
        pi = tournament(F, pop_size, int(cfg["tour_k"]), rng)
        pj = rng.permutation(pop_size)
        children: list[np.ndarray] = []
        for i in range(pop_size):
            if cfg["crossover"] == "uniform":
                child = problem.crossover_uniform(X[pi[i]], X[pj[i]], rng)
            else:
                child = problem.crossover_day(X[pi[i]], X[pj[i]], rng)
            child = problem.mutate(child, rng, float(cfg["pm_cell"]), float(cfg["pm_move"]))
            if repair_mode:
                child = problem.repair(child, rng)
            children.append(child)
        FC, VC, CC, _ = evaluate_population(problem, children, penalty)
        fevals += pop_size

        # elitism: keep best parents, fill with best children
        elite = int(cfg["elite"])
        old_order = np.argsort(F)[:elite]
        new_order = np.argsort(FC)[: pop_size - elite]
        X = [X[i] for i in old_order] + [children[i] for i in new_order]
        F = np.concatenate([F[old_order], FC[new_order]])
        V = np.concatenate([V[old_order], VC[new_order]])
        C = np.concatenate([C[old_order], CC[new_order]])

        cur_best = float(F.min())
        if cur_best < best_fit:
            best_fit = cur_best
            idx = int(np.argmin(F))
            best_S = X[idx].copy()
            best_v = float(V[idx])
            best_cost = float(C[idx])
        feas_mask = V < 1e-9
        if np.any(feas_mask):
            idx = int(np.where(feas_mask)[0][np.argmin(C[feas_mask])])
            if float(C[idx]) < best_feas_cost:
                best_feas_cost = float(C[idx])
                best_feas_S = X[idx].copy()
        hist_fev.append(fevals)
        hist_best_fit.append(best_fit)
        hist_best_feas.append(best_feas_cost)

    runtime = time.perf_counter() - t0
    checkpoints = np.linspace(pop_size, budget, n_checkpoints, dtype=int)
    hist_fev_arr = np.asarray(hist_fev)
    pos = np.searchsorted(hist_fev_arr, checkpoints, side="right") - 1
    pos = np.clip(pos, 0, len(hist_best_fit) - 1)
    curve_fit = np.asarray(hist_best_fit)[pos]
    curve_feas = np.asarray(hist_best_feas)[pos]

    return {
        "best_fitness": best_fit,
        "best_fitness_S": best_S,
        "best_fitness_violation": best_v,
        "best_fitness_cost": best_cost,
        "best_feasible_cost": best_feas_cost,
        "best_feasible_S": best_feas_S,
        "final_mean_fitness": float(F.mean()),
        "final_worst_fitness": float(F.max()),
        "runtime": runtime,
        "fevals": fevals,
        "generations": generations,
        "checkpoints": checkpoints,
        "curve_fit": curve_fit,
        "curve_feas": curve_feas,
    }


def random_valid_search(problem: MenuProblem, seed: int, budget: int,
                        n_checkpoints: int = 100) -> dict:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_fit = np.inf
    best_feas_cost = np.inf
    best_feas_S = None
    best_S = None
    best_v = np.inf
    hist_fev = [0]
    hist_best_fit = [np.inf]
    hist_best_feas = [np.inf]
    for i in range(1, budget + 1):
        S = problem.repair(problem.random_solution(rng), rng)
        fit, v, cost, _ = problem.evaluate(S)
        if fit < best_fit:
            best_fit = fit
            best_S = S.copy()
            best_v = v
        if v < 1e-9 and cost < best_feas_cost:
            best_feas_cost = cost
            best_feas_S = S.copy()
        hist_fev.append(i)
        hist_best_fit.append(best_fit)
        hist_best_feas.append(best_feas_cost)
    runtime = time.perf_counter() - t0
    checkpoints = np.linspace(1, budget, n_checkpoints, dtype=int)
    pos = np.searchsorted(np.asarray(hist_fev), checkpoints, side="right") - 1
    pos = np.clip(pos, 0, len(hist_best_fit) - 1)
    return {
        "best_fitness": best_fit,
        "best_fitness_S": best_S,
        "best_fitness_violation": best_v,
        "best_fitness_cost": problem.total_violation(best_S)[1] if best_S is not None else np.nan,
        "best_feasible_cost": best_feas_cost,
        "best_feasible_S": best_feas_S,
        "final_mean_fitness": np.nan,
        "final_worst_fitness": np.nan,
        "runtime": runtime,
        "fevals": budget,
        "generations": 0,
        "checkpoints": checkpoints,
        "curve_fit": np.asarray(hist_best_fit)[pos],
        "curve_feas": np.asarray(hist_best_feas)[pos],
    }


def greedy_search(problem: MenuProblem, seed: int, restarts: int,
                  n_checkpoints: int = 100) -> dict:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best_fit = np.inf
    best_feas_cost = np.inf
    best_feas_S = None
    best_S = None
    best_v = np.inf
    hist_fev = [0]
    hist_best_fit = [np.inf]
    hist_best_feas = [np.inf]
    for i in range(1, restarts + 1):
        S = problem.repair(problem.greedy_menu(rng), rng)
        fit, v, cost, _ = problem.evaluate(S)
        if fit < best_fit:
            best_fit = fit
            best_S = S.copy()
            best_v = v
        if v < 1e-9 and cost < best_feas_cost:
            best_feas_cost = cost
            best_feas_S = S.copy()
        hist_fev.append(i)
        hist_best_fit.append(best_fit)
        hist_best_feas.append(best_feas_cost)
    runtime = time.perf_counter() - t0
    checkpoints = np.linspace(1, restarts, n_checkpoints, dtype=int)
    pos = np.searchsorted(np.asarray(hist_fev), checkpoints, side="right") - 1
    pos = np.clip(pos, 0, len(hist_best_fit) - 1)
    return {
        "best_fitness": best_fit,
        "best_fitness_S": best_S,
        "best_fitness_violation": best_v,
        "best_fitness_cost": problem.total_violation(best_S)[1] if best_S is not None else np.nan,
        "best_feasible_cost": best_feas_cost,
        "best_feasible_S": best_feas_S,
        "final_mean_fitness": np.nan,
        "final_worst_fitness": np.nan,
        "runtime": runtime,
        "fevals": restarts,
        "generations": 0,
        "checkpoints": checkpoints,
        "curve_fit": np.asarray(hist_best_fit)[pos],
        "curve_feas": np.asarray(hist_best_feas)[pos],
    }


def menu_tables(problem: MenuProblem, S: np.ndarray):
    """Return long-format and daily tables for a menu."""
    long_rows = []
    daily_rows = []
    day_macro = S @ problem.macro
    for d in range(7):
        dishes = np.where(S[d] > 0)[0]
        dish_names = []
        day_cost = 0.0
        for j in dishes:
            portions = int(S[d, j])
            row = {
                "day": d + 1,
                "dish": problem.df.iloc[j]["name"],
                "category": problem.category[j],
                "portions": portions,
                "kcal": round(problem.kcal[j] * portions, 1),
                "protein": round(problem.protein[j] * portions, 1),
                "fat": round(problem.fat[j] * portions, 1),
                "carbs": round(problem.carbs[j] * portions, 1),
                "cost": round(problem.cost[j] * portions, 1),
            }
            long_rows.append(row)
            day_cost += row["cost"]
            dish_names.append(f"{row['dish']} x{portions}" if portions > 1 else row["dish"])
        daily_rows.append({
            "day": d + 1,
            "dishes": "; ".join(dish_names),
            "n_dishes": len(dishes),
            "kcal": round(float(day_macro[d, 0]), 1),
            "protein": round(float(day_macro[d, 1]), 1),
            "fat": round(float(day_macro[d, 2]), 1),
            "carbs": round(float(day_macro[d, 3]), 1),
            "cost": round(day_cost, 1),
        })
    return long_rows, daily_rows


def make_invalid_examples(problem: MenuProblem, valid_S: np.ndarray):
    """Construct two deliberately infeasible menus and report their violations."""
    # 1) expensive over-budget menu: take expensive dishes with 2 portions each day
    order = np.argsort(-problem.cost)
    expensive = order[:7]
    S_budget = np.zeros((7, problem.n), dtype=int)
    for d in range(7):
        S_budget[d, expensive] = 1
        S_budget[d, expensive[d % 7]] = 2
    # 2) too few dishes / too little energy: only two dishes per day
    S_low = np.zeros((7, problem.n), dtype=int)
    cheap = np.argsort(problem.cost)[:4]
    for d in range(7):
        S_low[d, cheap[:2]] = 1
    return {"invalid_budget": S_budget, "invalid_low_cal": S_low}


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 2: weekly menu GA")
    parser.add_argument("--config", default=str(LAB_DIR / "config.json"))
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--seed-base", type=int, default=None)
    parser.add_argument("--greedy-restarts", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    exp = cfg["experiment"]
    runs = args.runs if args.runs is not None else int(exp["runs"])
    budget = args.budget if args.budget is not None else int(exp["budget"])
    seed_base = args.seed_base if args.seed_base is not None else int(exp["seed_base"])
    greedy_restarts = (args.greedy_restarts if args.greedy_restarts is not None
                       else int(exp["greedy_restarts"]))
    n_checkpoints = int(exp["checkpoints"])

    data_path = LAB_DIR / cfg["data"]["path"]
    if not data_path.exists():
        raise FileNotFoundError(f"dataset not found: {data_path}; run lab2/generate_dishes.py")
    constraints = Constraints(**cfg["constraints"])
    problem = MenuProblem(data_path, constraints)

    RESULTS.mkdir(parents=True, exist_ok=True)
    plotting.setup()

    base = cfg["base"]
    configs = [merge(base, c) for c in cfg["configs"]]

    run_rows: list[dict] = []
    conv_rows: list[dict] = []
    best_overall = None
    best_overall_cost = np.inf
    best_greedy_S = None
    best_greedy_cost = np.inf

    for cfg_item in configs:
        name = cfg_item["name"]
        print(f"\n[{name}] {cfg_item.get('description', '')}")
        for run_idx in range(runs):
            seed = seed_base + run_idx
            res = run_ga(problem, cfg_item, seed, budget, n_checkpoints)
            feasible = bool(np.isfinite(res["best_feasible_cost"]))
            run_rows.append({
                "config": name, "seed": seed, "run": run_idx,
                "best_fitness": res["best_fitness"],
                "best_fitness_cost": res["best_fitness_cost"],
                "best_fitness_violation": res["best_fitness_violation"],
                "best_feasible_cost": res["best_feasible_cost"] if feasible else np.nan,
                "feasible_found": int(feasible),
                "final_mean_fitness": res["final_mean_fitness"],
                "final_worst_fitness": res["final_worst_fitness"],
                "runtime_sec": res["runtime"], "fevals": res["fevals"],
                "generations": res["generations"], "pop": cfg_item["pop"],
                "pc": cfg_item["pc"], "pm_cell": cfg_item["pm_cell"],
                "pm_move": cfg_item["pm_move"], "selection": "tournament",
                "tour_k": cfg_item["tour_k"], "crossover": cfg_item["crossover"],
                "repair": int(cfg_item["repair"]),
                "penalty_weight": cfg_item["penalty_weight"],
                "elite": cfg_item["elite"],
            })
            for fev, vfit, vfeas in zip(res["checkpoints"], res["curve_fit"], res["curve_feas"]):
                conv_rows.append({
                    "config": name, "seed": seed, "fev": int(fev),
                    "best_fitness": float(vfit),
                    "best_feasible_cost": float(vfeas) if np.isfinite(vfeas) else np.nan,
                })
            if feasible and res["best_feasible_cost"] < best_overall_cost:
                best_overall_cost = res["best_feasible_cost"]
                best_overall = res["best_feasible_S"].copy()
            print(f"  seed {seed}: fit={res['best_fitness']:.1f} "
                  f"best_cost={res['best_feasible_cost']:.1f} "
                  f"viol={res['best_fitness_violation']:.3f} "
                  f"t={res['runtime']:.1f}s")

    # --- baselines ---------------------------------------------------------
    print("\n[random_valid_search]")
    for run_idx in range(runs):
        seed = seed_base + 1000 + run_idx
        res = random_valid_search(problem, seed, budget, n_checkpoints)
        run_rows.append({
            "config": "random_valid", "seed": seed, "run": run_idx,
            "best_fitness": res["best_fitness"],
            "best_fitness_cost": res["best_fitness_cost"],
            "best_fitness_violation": res["best_fitness_violation"],
            "best_feasible_cost": res["best_feasible_cost"],
            "feasible_found": int(np.isfinite(res["best_feasible_cost"])),
            "final_mean_fitness": np.nan, "final_worst_fitness": np.nan,
            "runtime_sec": res["runtime"], "fevals": res["fevals"],
            "generations": 0, "pop": 0, "pc": 0, "pm_cell": 0, "pm_move": 0,
            "selection": "random", "tour_k": 0, "crossover": "none",
            "repair": 1, "penalty_weight": 0, "elite": 0,
        })
        for fev, vfit, vfeas in zip(res["checkpoints"], res["curve_fit"], res["curve_feas"]):
            conv_rows.append({"config": "random_valid", "seed": seed, "fev": int(fev),
                              "best_fitness": float(vfit),
                              "best_feasible_cost": float(vfeas) if np.isfinite(vfeas) else np.nan})
        print(f"  seed {seed}: best_cost={res['best_feasible_cost']:.1f} t={res['runtime']:.1f}s")

    print("\n[greedy]")
    for run_idx in range(runs):
        seed = seed_base + 2000 + run_idx
        res = greedy_search(problem, seed, greedy_restarts, n_checkpoints)
        run_rows.append({
            "config": "greedy", "seed": seed, "run": run_idx,
            "best_fitness": res["best_fitness"],
            "best_fitness_cost": res["best_fitness_cost"],
            "best_fitness_violation": res["best_fitness_violation"],
            "best_feasible_cost": res["best_feasible_cost"],
            "feasible_found": int(np.isfinite(res["best_feasible_cost"])),
            "final_mean_fitness": np.nan, "final_worst_fitness": np.nan,
            "runtime_sec": res["runtime"], "fevals": res["fevals"],
            "generations": 0, "pop": 0, "pc": 0, "pm_cell": 0, "pm_move": 0,
            "selection": "greedy", "tour_k": 0, "crossover": "constructive",
            "repair": 1, "penalty_weight": 0, "elite": 0,
        })
        if res["best_feasible_cost"] < best_greedy_cost:
            best_greedy_cost = res["best_feasible_cost"]
            best_greedy_S = res["best_feasible_S"].copy()
        for fev, vfit, vfeas in zip(res["checkpoints"], res["curve_fit"], res["curve_feas"]):
            conv_rows.append({"config": "greedy", "seed": seed, "fev": int(fev),
                              "best_fitness": float(vfit),
                              "best_feasible_cost": float(vfeas) if np.isfinite(vfeas) else np.nan})
        print(f"  seed {seed}: best_cost={res['best_feasible_cost']:.1f} t={res['runtime']:.1f}s")

    # --- save runs / convergence ------------------------------------------
    write_csv(RESULTS / "runs.csv", run_rows)
    write_csv(RESULTS / "convergence.csv", conv_rows)

    # --- summary -----------------------------------------------------------
    summary_rows = []
    for name in sorted({r["config"] for r in run_rows}):
        rows = [r for r in run_rows if r["config"] == name]
        feasible_costs = [r["best_feasible_cost"] for r in rows if np.isfinite(r["best_feasible_cost"])]
        stats = summarize(feasible_costs)
        summary_rows.append({
            "config": name,
            "n_runs": len(rows),
            "n_feasible": len(feasible_costs),
            "feasibility_rate": len(feasible_costs) / len(rows),
            "best_feasible_cost": stats["best"],
            "mean_feasible_cost": stats["mean"],
            "median_feasible_cost": stats["median"],
            "std_feasible_cost": stats["std"],
            "worst_feasible_cost": stats["worst"],
            "mean_best_fitness": float(np.mean([r["best_fitness"] for r in rows])),
            "mean_best_violation": float(np.mean([r["best_fitness_violation"] for r in rows])),
            "mean_runtime_sec": float(np.mean([r["runtime_sec"] for r in rows])),
            "fevals": int(rows[0]["fevals"]),
        })
    write_csv(RESULTS / "summary.csv", summary_rows)
    test_rows = pairwise_tests(run_rows, "repair_day", seed_base + 777)
    write_csv(RESULTS / "stats_tests.csv", test_rows)

    # --- best menu ---------------------------------------------------------
    if best_overall is None:
        raise RuntimeError("no feasible menu found")
    long_rows, daily_rows = menu_tables(problem, best_overall)
    write_csv(RESULTS / "best_menu_long.csv", long_rows)
    write_csv(RESULTS / "best_menu_daily.csv", daily_rows)
    np.savetxt(RESULTS / "best_menu_matrix.csv", best_overall, fmt="%d", delimiter=",")

    # --- examples: 2 valid, 2 invalid -------------------------------------
    examples = []
    for label, S in (("valid_ga", best_overall), ("valid_greedy", best_greedy_S)):
        if S is None:
            continue
        comps = problem.components(S)
        examples.append({"label": label, "feasible": comps["violation"] < 1e-9,
                         "components": comps, "matrix": S.tolist()})
    invalids = make_invalid_examples(problem, best_overall)
    for label, S in invalids.items():
        comps = problem.components(S)
        examples.append({"label": label, "feasible": comps["violation"] < 1e-9,
                         "components": comps, "matrix": S.tolist()})
    with open(RESULTS / "examples.json", "w", encoding="utf-8") as fh:
        json.dump(examples, fh, ensure_ascii=False, indent=2)
    write_csv(RESULTS / "examples.csv", [{
        "example": e["label"], "feasible": e["feasible"],
        **{k: e["components"][k] for k in e["components"]},
    } for e in examples])

    # --- plots -------------------------------------------------------------
    make_plots(problem, run_rows, conv_rows, summary_rows, best_overall)

    # --- markdown summary --------------------------------------------------
    write_summary_md(problem, summary_rows, daily_rows, examples, best_overall)

    print(f"\nBest weekly cost: {best_overall_cost:.1f} RUB")
    print(f"Artifacts written to {RESULTS}")


def make_plots(problem, run_rows, conv_rows, summary_rows, best_S):
    import matplotlib.pyplot as plt

    # Convergence of penalised fitness: repair/baselines and penalty methods separately.
    all_names = ["repair_day", "repair_uniform", "penalty_1000", "penalty_10000",
                 "random_valid", "greedy"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
    panels = [
        (axes[0], ["repair_day", "repair_uniform", "random_valid", "greedy"],
         "Ремонт и baselines", False),
        (axes[1], ["penalty_1000", "penalty_10000"], "Штрафные методы", True),
    ]
    for ax, names, title, logy in panels:
        for name in names:
            i = all_names.index(name)
            rows = [r for r in conv_rows if r["config"] == name]
            if not rows:
                continue
            by_fev = {}
            for r in rows:
                by_fev.setdefault(int(r["fev"]), []).append(float(r["best_fitness"]))
            xs = np.array(sorted(by_fev))
            vals = np.array([by_fev[x] for x in xs], dtype=object)
            med = np.array([np.median(v) for v in vals])
            q25 = np.array([np.quantile(v, 0.25) for v in vals])
            q75 = np.array([np.quantile(v, 0.75) for v in vals])
            color = plotting.PALETTE[i % len(plotting.PALETTE)]
            ax.plot(xs, med, label=name, linewidth=1.6, color=color)
            ax.fill_between(xs, q25, q75, color=color, alpha=0.15, linewidth=0)
        ax.set_xlabel("Число вычислений")
        ax.set_ylabel("Лучший фитнес (медиана и IQR)")
        ax.set_title(title)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=8)
    fig.suptitle("Сходимость: фитнес = стоимость + мягкий штраф + штраф за нарушения", fontsize=12)
    fig.tight_layout()
    plotting.save(fig, RESULTS / "convergence_fitness.png")

    # convergence of best feasible cost
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    for i, name in enumerate(["repair_day", "repair_uniform", "random_valid", "greedy",
                              "penalty_1000", "penalty_10000"]):
        rows = [r for r in conv_rows if r["config"] == name]
        if not rows:
            continue
        by_fev = {}
        for r in rows:
            val = r["best_feasible_cost"]
            if np.isfinite(val):
                by_fev.setdefault(int(r["fev"]), []).append(float(val))
        xs = np.array(sorted(by_fev))
        if len(xs) == 0:
            continue
        vals = np.array([by_fev[x] for x in xs], dtype=object)
        med = np.array([np.median(v) for v in vals])
        q25 = np.array([np.quantile(v, 0.25) for v in vals])
        q75 = np.array([np.quantile(v, 0.75) for v in vals])
        color = plotting.PALETTE[i % len(plotting.PALETTE)]
        ax.plot(xs, med, label=name, linewidth=1.6, color=color)
        ax.fill_between(xs, q25, q75, color=color, alpha=0.12, linewidth=0)
    ax.set_xlabel("Число вычислений")
    ax.set_ylabel("Лучшая допустимая стоимость, руб. (медиана)")
    ax.set_title("Сходимость по стоимости лучшего допустимого меню")
    ax.legend(fontsize=8)
    plotting.save(fig, RESULTS / "convergence_feasible_cost.png")

    # boxplot of best feasible cost
    names = ["repair_day", "repair_uniform", "penalty_1000", "penalty_10000",
             "random_valid", "greedy"]
    data = []
    labels = []
    for name in names:
        vals = [r["best_feasible_cost"] for r in run_rows
                if r["config"] == name and np.isfinite(r["best_feasible_cost"])]
        if vals:
            data.append(vals)
            labels.append(f"{name}\n(n={len(vals)})")
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(plotting.PALETTE[i % len(plotting.PALETTE)])
        patch.set_alpha(0.55)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Лучшая допустимая стоимость, руб.")
    ax.set_title("Распределение стоимости лучшего допустимого меню по запускам")
    plotting.save(fig, RESULTS / "boxplot_best_cost.png")

    # feasibility rate and mean violation
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    names = [s["config"] for s in summary_rows]
    axes[0].bar(range(len(names)), [s["feasibility_rate"] for s in summary_rows],
                color=[plotting.PALETTE[i % len(plotting.PALETTE)] for i in range(len(names))])
    axes[0].set_xticks(range(len(names)))
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Доля запусков с допустимым решением")
    axes[0].set_title("Доля успешных запусков")
    axes[1].bar(range(len(names)), [s["mean_best_violation"] for s in summary_rows],
                color=[plotting.PALETTE[i % len(plotting.PALETTE)] for i in range(len(names))])
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("Среднее нарушение лучшего решения")
    axes[1].set_title("Остаточное нарушение ограничений")
    fig.tight_layout()
    plotting.save(fig, RESULTS / "feasibility.png")

    # cost vs violation scatter (each run's best solution)
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for i, name in enumerate(names):
        rows = [r for r in run_rows if r["config"] == name]
        ax.scatter([r["best_fitness_violation"] for r in rows],
                   [r["best_fitness_cost"] for r in rows],
                   label=name, s=28, alpha=0.75,
                   color=plotting.PALETTE[i % len(plotting.PALETTE)])
    ax.set_xlabel("Нарушение ограничений (нормированное)")
    ax.set_ylabel("Стоимость лучшего решения, руб.")
    ax.set_title("Штраф vs ремонт: стоимость и допустимость финальных решений")
    ax.legend(fontsize=7)
    plotting.save(fig, RESULTS / "penalty_vs_repair.png")

    # best menu nutrition and cost
    day_macro = best_S @ problem.macro
    days = np.arange(1, 8)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.0))
    specs = [("kcal", "Калорийность, ккал", problem.constraints.kcal_min, problem.constraints.kcal_max),
             ("protein", "Белки, г", problem.constraints.protein_min, None),
             ("fat", "Жиры, г", problem.constraints.fat_min, problem.constraints.fat_max),
             ("carbs", "Углеводы, г", problem.constraints.carbs_min, problem.constraints.carbs_max)]
    for ax, (key, title, lo, hi) in zip(axes.ravel(), specs):
        idx = ["kcal", "protein", "fat", "carbs"].index(key)
        ax.bar(days, day_macro[:, idx], color="#4c72b0", alpha=0.8)
        ax.axhline(lo, color="#c44e52", linestyle="--", linewidth=1.0, label="нижняя граница")
        if hi is not None:
            ax.axhline(hi, color="#c44e52", linestyle="--", linewidth=1.0, label="верхняя граница")
        ax.set_title(title)
        ax.set_xticks(days)
        ax.set_xlabel("День")
        if key == "kcal":
            ax.legend(fontsize=7)
    fig.suptitle("Пищевая ценность лучшего меню по дням (пунктир — жёсткие границы)")
    fig.tight_layout()
    plotting.save(fig, RESULTS / "best_menu_nutrition.png")

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    daily_cost = day_macro_cost(problem, best_S)
    ax.bar(days, daily_cost, color="#55a868", alpha=0.85)
    ax.axhline(problem.constraints.weekly_budget / 7.0, color="#c44e52",
               linestyle="--", label="средний дневной лимит (3500/7)")
    ax.set_xticks(days)
    ax.set_xlabel("День")
    ax.set_ylabel("Стоимость, руб.")
    ax.set_title(f"Стоимость лучшего меню по дням; всего {daily_cost.sum():.0f} руб.")
    ax.legend(fontsize=8)
    plotting.save(fig, RESULTS / "best_menu_cost.png")


def day_macro_cost(problem, S):
    return np.array([sum(problem.cost[j] * S[d, j] for j in range(problem.n)) for d in range(7)])


def write_summary_md(problem, summary_rows, daily_rows, examples, best_S):
    lines = ["# Сводные таблицы ЛР2 (сгенерировано автоматически)\n"]
    lines.append(markdown_table(
        ["Конфигурация", "запусков", "допустимых", "доля", "best cost", "mean cost",
         "median", "std", "worst", "ср. нарушение", "t, с"],
        [[s["config"], s["n_runs"], s["n_feasible"], fmt(s["feasibility_rate"], 2),
          fmt(s["best_feasible_cost"], 1), fmt(s["mean_feasible_cost"], 1),
          fmt(s["median_feasible_cost"], 1), fmt(s["std_feasible_cost"], 1),
          fmt(s["worst_feasible_cost"], 1), fmt(s["mean_best_violation"], 3),
          fmt(s["mean_runtime_sec"], 2)] for s in summary_rows]))
    lines.append("\n## Лучшее меню по дням\n")
    lines.append(markdown_table(
        ["День", "Блюда", "ккал", "Белки", "Жиры", "Углеводы", "Стоимость"],
        [[d["day"], d["dishes"], d["kcal"], d["protein"], d["fat"], d["carbs"], d["cost"]]
         for d in daily_rows]))
    total = sum(d["cost"] for d in daily_rows)
    lines.append(f"\nИтого за неделю: **{total:.1f} руб.**\n")
    lines.append("\n## Примеры решений\n")
    lines.append(markdown_table(
        ["Пример", "Допустимо", "Нарушение", "Стоимость"],
        [[e["label"], e["feasible"], fmt(e["components"]["violation"], 3),
          fmt(e["components"]["cost"], 1)] for e in examples]))
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
