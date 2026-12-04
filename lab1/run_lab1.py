"""Лабораторная работа № 1: генетический алгоритм для функции HGBat (d=7).

Запуск:
    python lab1/run_lab1.py
    python lab1/run_lab1.py --runs 5 --budget 30000   # быстрый прогон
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

from common import evolib, plotting  # noqa: E402
from common.stats import fmt, markdown_table, summarize, write_csv  # noqa: E402

LAB_DIR = Path(__file__).resolve().parent
RESULTS = LAB_DIR / "results"


# ---------------------------------------------------------------------------
# Problem
# ---------------------------------------------------------------------------
def hgbat(x: np.ndarray, d: int | None = None) -> np.ndarray:
    """HGBat benchmark function (CEC hard-function family).

    f(x) = sqrt(|(sum x_i^2)^2 - (sum x_i)^2|)
           + (0.5 * sum x_i^2 + sum x_i) / d + 0.5
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if d is None:
        d = x.shape[1]
    s1 = np.sum(x * x, axis=1)
    s2 = np.sum(x, axis=1)
    return np.sqrt(np.abs(s1 * s1 - s2 * s2)) + (0.5 * s1 + s2) / d + 0.5


# ---------------------------------------------------------------------------
# GA
# ---------------------------------------------------------------------------
def merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for key, value in override.items():
        if key in ("name", "description"):
            out[key] = value
        else:
            out[key] = value
    return out


def run_ga(cfg: dict, seed: int, budget: int, d: int, lower: float, upper: float,
           n_checkpoints: int = 100) -> dict:
    rng = np.random.default_rng(seed)
    pop = int(cfg["pop"])
    pm = float(cfg["pm"])
    pc = float(cfg["pc"])
    elite = int(cfg["elite"])
    adaptive = bool(cfg["adaptive"])
    sigma = float(cfg["sigma"])
    t0 = time.perf_counter()

    def apply_bounds(a):
        if cfg["bounds_mode"] == "reflect":
            return evolib.reflect_bounds(a, lower, upper)
        return evolib.clip_bounds(a, lower, upper)

    X = rng.uniform(lower, upper, size=(pop, d))
    f = hgbat(X, d)
    fevals = pop
    best_idx = int(np.argmin(f))
    best = float(f[best_idx])
    best_x = X[best_idx].copy()

    hist_fev = [fevals]
    hist_best = [best]
    sigma_hist: list[float] = [sigma]
    sigma_by_gen: list[float] = [sigma]

    generations = 0
    while fevals + pop <= budget:
        if cfg["selection"] == "tournament":
            pi = evolib.tournament_selection(f, pop, int(cfg["tour_k"]), rng)
        elif cfg["selection"] == "rank":
            pi = evolib.rank_selection(f, pop, rng, pressure=float(cfg["rank_pressure"]))
        elif cfg["selection"] == "roulette":
            pi = evolib.roulette_selection(f, pop, rng)
        else:
            raise ValueError(f"unknown selection: {cfg['selection']}")
        pj = rng.permutation(pop)
        P1, P2 = X[pi], X[pj]

        if cfg["crossover"] == "sbx":
            C1, C2 = evolib.sbx_crossover(P1, P2, float(cfg["eta_c"]), pc, rng)
        elif cfg["crossover"] == "arithmetic":
            C1, C2 = evolib.arithmetic_crossover(P1, P2, pc, rng)
        elif cfg["crossover"] == "blx":
            C1, C2 = evolib.blx_alpha_crossover(P1, P2, 0.5, pc, rng)
        else:
            raise ValueError(f"unknown crossover: {cfg['crossover']}")
        offspring = np.vstack([C1, C2])[:pop]

        offspring = evolib.gaussian_mutation(offspring, sigma, pm, rng)
        offspring = apply_bounds(offspring)
        f_off = hgbat(offspring, d)
        fevals += pop
        generations += 1

        if adaptive:
            parent_f = f[pi]
            success = float(np.mean(f_off < parent_f))
            sigma *= float(np.exp(float(cfg["adapt_gamma"]) * (success - float(cfg["adapt_target"]))))
            sigma = float(np.clip(sigma, float(cfg["adapt_sigma_min"]), float(cfg["adapt_sigma_max"])))
            sigma_by_gen.append(sigma)
            sigma_hist.append(sigma)

        # Elitist generational replacement: keep the best `elite` parents.
        order_old = np.argsort(f)[:elite]
        order_new = np.argsort(f_off)[: pop - elite]
        X = np.vstack([X[order_old], offspring[order_new]])
        f = np.concatenate([f[order_old], f_off[order_new]])

        gen_best = float(f.min())
        if gen_best < best:
            best = gen_best
            best_x = X[int(np.argmin(f))].copy()
        hist_fev.append(fevals)
        hist_best.append(best)

    runtime = time.perf_counter() - t0

    checkpoints = np.linspace(pop, budget, n_checkpoints, dtype=int)
    hist_fev_arr = np.asarray(hist_fev)
    hist_best_arr = np.asarray(hist_best)
    pos = np.searchsorted(hist_fev_arr, checkpoints, side="right") - 1
    pos = np.clip(pos, 0, len(hist_best_arr) - 1)
    curve = hist_best_arr[pos]

    return {
        "best": best,
        "mean_final": float(np.mean(f)),
        "worst_final": float(np.max(f)),
        "best_x": best_x,
        "runtime": runtime,
        "fevals": fevals,
        "generations": generations,
        "sigma_final": sigma,
        "checkpoints": checkpoints,
        "curve": curve,
        "sigma_by_gen": sigma_by_gen,
    }


def run_random_search(seed: int, budget: int, d: int, lower: float, upper: float,
                      batch: int = 1000, n_checkpoints: int = 100) -> dict:
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    best = np.inf
    total = 0.0
    worst = -np.inf
    hist_fev = [0]
    hist_best = [np.inf]
    fevals = 0
    while fevals < budget:
        n = min(batch, budget - fevals)
        X = rng.uniform(lower, upper, size=(n, d))
        f = hgbat(X, d)
        total += float(f.sum())
        worst = max(worst, float(f.max()))
        fevals += n
        if f.min() < best:
            best = float(f.min())
        hist_fev.append(fevals)
        hist_best.append(best)
    runtime = time.perf_counter() - t0
    checkpoints = np.linspace(batch, budget, n_checkpoints, dtype=int)
    pos = np.searchsorted(np.asarray(hist_fev), checkpoints, side="right") - 1
    pos = np.clip(pos, 0, len(hist_best) - 1)
    curve = np.asarray(hist_best)[pos]
    return {
        "best": best,
        "mean_final": total / fevals,
        "worst_final": worst,
        "best_x": None,
        "runtime": runtime,
        "fevals": fevals,
        "generations": fevals // batch,
        "sigma_final": float("nan"),
        "checkpoints": checkpoints,
        "curve": curve,
        "sigma_by_gen": [],
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 1: HGBat GA")
    parser.add_argument("--config", default=str(LAB_DIR / "config.json"))
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--seed-base", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    problem = cfg["problem"]
    exp = cfg["experiment"]
    runs = args.runs if args.runs is not None else int(exp["runs"])
    budget = args.budget if args.budget is not None else int(exp["budget"])
    seed_base = args.seed_base if args.seed_base is not None else int(exp["seed_base"])
    d = int(problem["dimension"])
    lower, upper = float(problem["lower"]), float(problem["upper"])
    n_checkpoints = int(exp["checkpoints"])

    RESULTS.mkdir(parents=True, exist_ok=True)
    plotting.setup()

    # --- numerical verification of the known global minimum -----------------
    x_star = np.full(d, float(problem["known_argmin"]))
    f_star = float(hgbat(x_star[None, :], d)[0])
    rng = np.random.default_rng(7)
    near = -1.0 + rng.normal(scale=1e-3, size=(200, d))
    near_vals = hgbat(near, d)
    random_probe = rng.uniform(lower, upper, size=(20000, d))
    random_vals = hgbat(random_probe, d)
    check = {
        "dimension": d,
        "known_argmin": x_star.tolist(),
        "f_at_known_argmin": f_star,
        "f_near_min_min": float(near_vals.min()),
        "f_near_min_max": float(near_vals.max()),
        "f_at_origin": float(hgbat(np.zeros((1, d)), d)[0]),
        "f_at_upper_corner": float(hgbat(np.full((1, d), upper), d)[0]),
        "random_probe_min": float(random_vals.min()),
        "random_probe_all_nonnegative": bool(np.all(random_vals >= 0)),
        "note": "HGBat: global minimum 0 at x_i=-1 (CEC hard benchmark family)",
    }
    with open(RESULTS / "minimum_check.json", "w", encoding="utf-8") as fh:
        json.dump(check, fh, ensure_ascii=False, indent=2)
    print(f"Check: f(-1,...,-1) = {f_star:.3e}; random probe min = {random_vals.min():.3e}")

    base = cfg["base"]
    configs = [merge(base, c) for c in cfg["configs"]]

    run_rows: list[dict] = []
    conv_rows: list[dict] = []
    best_rows: list[dict] = []
    curves_by_config: dict[str, np.ndarray] = {}
    checkpoints_by_config: dict[str, np.ndarray] = {}
    sigma_runs: list[dict] = []

    for cfg_item in configs:
        name = cfg_item["name"]
        print(f"\n[{name}] {cfg_item.get('description', '')}")
        curves = []
        values = []
        for run_idx in range(runs):
            seed = seed_base + run_idx
            res = run_ga(cfg_item, seed, budget, d, lower, upper, n_checkpoints)
            values.append(res["best"])
            curves.append(res["curve"])
            run_rows.append({
                "config": name,
                "seed": seed,
                "run": run_idx,
                "best": res["best"],
                "mean_final": res["mean_final"],
                "worst_final": res["worst_final"],
                "runtime_sec": res["runtime"],
                "fevals": res["fevals"],
                "generations": res["generations"],
                "pop": cfg_item["pop"],
                "pm": cfg_item["pm"],
                "pc": cfg_item["pc"],
                "selection": cfg_item["selection"],
                "crossover": cfg_item["crossover"],
                "bounds_mode": cfg_item["bounds_mode"],
                "sigma": cfg_item["sigma"],
                "sigma_final": res["sigma_final"],
                "adaptive": cfg_item["adaptive"],
                "elite": cfg_item["elite"],
            })
            for fev, val in zip(res["checkpoints"], res["curve"]):
                conv_rows.append({"config": name, "seed": seed, "fev": int(fev), "best_so_far": float(val)})
            best_rows.append({
                "config": name, "seed": seed, "best": res["best"],
                **{f"x{i+1}": float(v) for i, v in enumerate(res["best_x"])},
            })
            if cfg_item["adaptive"]:
                sigma_runs.append({"seed": seed, "sigma": res["sigma_by_gen"]})
        curves_by_config[name] = np.asarray(curves)
        checkpoints_by_config[name] = res["checkpoints"]
        stats = summarize(values)
        print(f"  best={stats['best']:.6g} mean={stats['mean']:.6g} "
              f"median={stats['median']:.6g} std={stats['std']:.3g} worst={stats['worst']:.6g}")

    # --- random search baseline --------------------------------------------
    print("\n[random_search]")
    rs_values = []
    rs_curves = []
    for run_idx in range(runs):
        seed = seed_base + run_idx
        res = run_random_search(seed, budget, d, lower, upper, n_checkpoints=n_checkpoints)
        rs_values.append(res["best"])
        rs_curves.append(res["curve"])
        run_rows.append({
            "config": "random_search", "seed": seed, "run": run_idx,
            "best": res["best"], "mean_final": res["mean_final"],
            "worst_final": res["worst_final"], "runtime_sec": res["runtime"],
            "fevals": res["fevals"], "generations": res["generations"],
            "pop": 0, "pm": 0, "pc": 0, "selection": "random",
            "crossover": "none", "bounds_mode": "none", "sigma": 0,
            "sigma_final": float("nan"), "adaptive": False, "elite": 0,
        })
        for fev, val in zip(res["checkpoints"], res["curve"]):
            conv_rows.append({"config": "random_search", "seed": seed, "fev": int(fev), "best_so_far": float(val)})
    curves_by_config["random_search"] = np.asarray(rs_curves)
    checkpoints_by_config["random_search"] = res["checkpoints"]
    rs_stats = summarize(rs_values)
    print(f"  best={rs_stats['best']:.6g} mean={rs_stats['mean']:.6g} median={rs_stats['median']:.6g}")

    # --- save machine-readable results -------------------------------------
    write_csv(RESULTS / "runs.csv", run_rows)
    write_csv(RESULTS / "convergence.csv", conv_rows)
    write_csv(RESULTS / "best_solutions.csv", best_rows)

    summary_rows = []
    for name, curves in curves_by_config.items():
        vals = [row["best"] for row in run_rows if row["config"] == name]
        stats = summarize(vals)
        times = [row["runtime_sec"] for row in run_rows if row["config"] == name]
        summary_rows.append({
            "config": name, **stats,
            "mean_runtime_sec": float(np.mean(times)),
            "total_runtime_sec": float(np.sum(times)),
            "fevals_per_run": int(np.mean([row["fevals"] for row in run_rows if row["config"] == name])),
        })
    write_csv(RESULTS / "summary.csv", summary_rows,
              fieldnames=["config", "n", "best", "mean", "median", "std", "worst",
                          "mean_runtime_sec", "total_runtime_sec", "fevals_per_run"])

    # --- pairwise statistical comparison against the baseline --------------
    test_rows = pairwise_tests(run_rows, "baseline_pop100", seed_base)
    write_csv(RESULTS / "stats_tests.csv", test_rows)

    # --- plots --------------------------------------------------------------
    make_plots(curves_by_config, checkpoints_by_config, run_rows, sigma_runs, summary_rows, d)

    # --- markdown summary for the report -----------------------------------
    write_summary_md(summary_rows, best_rows, test_rows, check, cfg, runs, budget)

    print(f"\nArtifacts written to {RESULTS}")


def permutation_test(a: np.ndarray, b: np.ndarray, rng: np.random.Generator,
                     n_perm: int = 20000) -> float:
    """Two-sided permutation test for a difference in means."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    observed = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    n_a = len(a)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        diff = abs(pooled[:n_a].mean() - pooled[n_a:].mean())
        if diff >= observed - 1e-15:
            count += 1
    return (count + 1) / (n_perm + 1)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a < b) - P(a > b); positive means a is better (smaller)."""
    a = np.asarray(a, dtype=float)[:, None]
    b = np.asarray(b, dtype=float)[None, :]
    return float(np.mean(a < b) - np.mean(a > b))


def pairwise_tests(run_rows, baseline_name: str, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed + 999)
    baseline = np.array([r["best"] for r in run_rows if r["config"] == baseline_name])
    rows = []
    for name in sorted({r["config"] for r in run_rows}):
        if name == baseline_name:
            continue
        vals = np.array([r["best"] for r in run_rows if r["config"] == name])
        rows.append({
            "config": name,
            "baseline": baseline_name,
            "mean_diff": float(vals.mean() - baseline.mean()),
            "median_diff": float(np.median(vals) - np.median(baseline)),
            "cliffs_delta": cliffs_delta(vals, baseline),
            "perm_p_value": permutation_test(vals, baseline, rng),
        })
    return rows


def make_plots(curves_by_config, checkpoints_by_config, run_rows, sigma_runs, summary_rows, d):
    import matplotlib.pyplot as plt

    # Convergence band: baseline + random search
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for name, color in (("baseline_pop100", "#1f77b4"), ("random_search", "#d62728")):
        curves = curves_by_config[name]
        xx = checkpoints_by_config[name]
        plotting.plot_band(ax, xx, curves, name, color)
    ax.set_yscale("log")
    ax.set_xlabel("Число вычислений функции")
    ax.set_ylabel("Лучшее значение f (log)")
    ax.set_title("HGBat, d=7: сходимость ГА и случайного поиска (20 запусков)")
    ax.legend()
    plotting.save(fig, RESULTS / "convergence_band.png")

    # Convergence comparison: two panels
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    left = ["baseline_pop100", "pop50", "pop150", "pm0.05", "pm0.30"]
    right = ["baseline_pop100", "rank_selection", "arithmetic_crossover", "reflect_bounds",
             "adaptive_sigma", "random_search"]
    for ax, names, title in ((axes[0], left, "Популяция и вероятность мутации"),
                             (axes[1], right, "Селекция, кроссинговер, границы, адаптация")):
        for i, name in enumerate(names):
            curves = curves_by_config[name]
            xx = checkpoints_by_config[name]
            ax.plot(xx, np.median(curves, axis=0), label=name, linewidth=1.6,
                    color=plotting.PALETTE[i % len(plotting.PALETTE)])
        ax.set_yscale("log")
        ax.set_xlabel("Число вычислений функции")
        ax.set_ylabel("Медиана лучшего f")
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.suptitle("Сравнение конфигураций при бюджете 99 900 вычислений", fontsize=12)
    fig.tight_layout()
    plotting.save(fig, RESULTS / "convergence_configs.png")

    # Boxplot of final values
    names = [row["config"] for row in summary_rows]
    data = [[row["best"] for row in run_rows if row["config"] == name] for name in names]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    colors = plotting.PALETTE
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(colors[i % len(colors)])
        patch.set_alpha(0.55)
    ax.set_yscale("log")
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Лучшее значение f (log)")
    ax.set_title("Распределение лучших значений по 20 независимым запускам")
    plotting.save(fig, RESULTS / "boxplot_final.png")

    # Adaptive sigma trajectories
    if sigma_runs:
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        max_len = max(len(r["sigma"]) for r in sigma_runs)
        mat = np.full((len(sigma_runs), max_len), np.nan)
        for i, r in enumerate(sigma_runs):
            mat[i, :len(r["sigma"])] = r["sigma"]
        for i in range(min(5, len(sigma_runs))):
            ax.plot(np.arange(1, max_len + 1), mat[i], linewidth=1.0, alpha=0.7,
                    label=f"seed {sigma_runs[i]['seed']}")
        ax.plot(np.arange(1, max_len + 1), np.nanmedian(mat, axis=0), color="black",
                linewidth=2.0, label="медиана")
        ax.set_yscale("log")
        ax.set_xlabel("Поколение")
        ax.set_ylabel("Масштаб мутации sigma (log)")
        ax.set_title("Адаптация масштаба гауссовской мутации (правило 1/5)")
        ax.legend(fontsize=7)
        plotting.save(fig, RESULTS / "sigma_adaptation.png")


def write_summary_md(summary_rows, best_rows, test_rows, check, cfg, runs, budget):
    lines = []
    lines.append("# Сводные таблицы ЛР1 (сгенерировано автоматически)\n")
    lines.append(f"Число запусков: {runs}; бюджет: {budget} вычислений; d={cfg['problem']['dimension']}.\n")
    d = cfg["problem"]["dimension"]
    headers = ["Конфигурация", "best", "mean", "median", "std", "worst", "t, с"]
    rows = []
    for s in summary_rows:
        rows.append([s["config"], fmt(s["best"], 6), fmt(s["mean"], 6), fmt(s["median"], 6),
                     fmt(s["std"], 4), fmt(s["worst"], 6), fmt(s["mean_runtime_sec"], 3)])
    lines.append("## Статистика финальных значений\n")
    lines.append(markdown_table(headers, rows))
    lines.append("\n## Сравнение с базовой конфигурацией (permutation test, Cliff's delta)\n")
    lines.append(markdown_table(
        ["Конфигурация", "Δmean", "Δmedian", "Cliff's δ", "p-value"],
        [[r["config"], fmt(r["mean_diff"], 5), fmt(r["median_diff"], 5),
          fmt(r["cliffs_delta"], 3), fmt(r["perm_p_value"], 5)] for r in test_rows]))
    lines.append("\n## Проверка глобального минимума\n")
    lines.append(markdown_table(["Величина", "Значение"], [
        ["f(-1,...,-1)", fmt(check["f_at_known_argmin"], 6)],
        ["min f в 200 точках около -1", fmt(check["f_near_min_min"], 6)],
        ["min f на 20 000 случайных точках", fmt(check["random_probe_min"], 6)],
        ["f(0,...,0)", fmt(check["f_at_origin"], 6)],
        ["f(100,...,100)", fmt(check["f_at_upper_corner"], 6)],
        ["все случайные значения >= 0", str(check["random_probe_all_nonnegative"])],
    ]))
    # best x per config
    lines.append("\n## Лучшее решение по конфигурациям\n")
    best_by_cfg = {}
    for row in best_rows:
        if row["config"] not in best_by_cfg or row["best"] < best_by_cfg[row["config"]]["best"]:
            best_by_cfg[row["config"]] = row
    headers = ["Конфигурация", "seed", "f"] + [f"x{i+1}" for i in range(d)]
    rows = []
    for name, row in best_by_cfg.items():
        rows.append([name, row["seed"], fmt(row["best"], 6)] + [fmt(row[f"x{i+1}"], 3) for i in range(d)])
    lines.append(markdown_table(headers, rows))
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
