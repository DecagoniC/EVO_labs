"""Лабораторная работа № 3 (трек A): NSGA-II для настройки игрового ИИ.

Запуск:
    python lab3/run_lab3.py
    python lab3/run_lab3.py --runs 3 --generations 10   # быстрый прогон
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import plotting  # noqa: E402
from common.evolib import deduplicate_objectives, hypervolume_3d  # noqa: E402
from common.stats import fmt, markdown_table, summarize, write_csv  # noqa: E402
from lab3 import game  # noqa: E402
from lab3.nsga2 import (  # noqa: E402
    REF_POINT,
    normalise,
    run_nsga2,
    run_weighted_sum,
)

LAB_DIR = Path(__file__).resolve().parent
RESULTS = LAB_DIR / "results"


def make_evaluator(eval_seed: int, matches_per_opponent: int):
    def evaluate(x: np.ndarray) -> dict:
        return game.evaluate_policy(x, eval_seed=eval_seed,
                                    matches_per_opponent=matches_per_opponent)
    return evaluate


def front_rows(res: dict, run_idx: int, seed: int, eval_seed: int) -> list[dict]:
    front = res["final_front"]
    F_front = res["F"][front]
    keep = deduplicate_objectives(F_front)
    rows = []
    cache = res["cache"]
    for k in keep:
        idx = front[int(k)]
        x = res["X"][idx]
        r = cache[tuple(np.round(x, 10))]
        rows.append({
            "run": run_idx, "seed": seed, "eval_seed": eval_seed,
            "win": r["win_rate"], "time": r["mean_time"], "diversity": r["diversity"],
            "f1": -r["win_rate"], "f2": r["mean_time"], "f3": -r["diversity"],
            "win_vs_aggressive": r["per_opponent"]["aggressive"],
            "win_vs_defensive": r["per_opponent"]["defensive"],
            "win_vs_adaptive": r["per_opponent"]["adaptive"],
            **{f"p{i+1}_{name}": float(x[i]) for i, name in enumerate(game.PARAM_NAMES)},
        })
    return rows


def non_dominated_rows(rows: list[dict]) -> list[dict]:
    F = np.array([[r["f1"], r["f2"], r["f3"]] for r in rows])
    n = len(F)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
                keep[i] = False
                break
    idx = np.where(keep)[0]
    # deduplicate objective vectors
    seen = set()
    out = []
    for i in idx:
        key = tuple(np.round(F[i], 9))
        if key in seen:
            continue
        seen.add(key)
        out.append(rows[int(i)])
    return out


def characteristic_solutions(rows: list[dict]) -> list[dict]:
    win = np.array([r["win"] for r in rows])
    tim = np.array([r["time"] for r in rows])
    div = np.array([r["diversity"] for r in rows])
    F = np.array([[1 - r["win"], (r["time"] - 1) / 15.0, 1 - r["diversity"]] for r in rows])

    picks = []
    picks.append(("max_win", int(np.lexsort((-div, tim, -win))[0]),
                  "Максимум побед"))
    picks.append(("min_time", int(np.lexsort((-div, -win, tim))[0]),
                  "Минимум времени решения"))
    picks.append(("max_div", int(np.lexsort((tim, -win, -div))[0]),
                  "Максимум разнообразия"))
    balanced_idx = int(np.argmin(np.linalg.norm(F, axis=1)))
    picks.append(("balanced", balanced_idx, "Компромисс (минимум расстояния до идеала)"))

    out = []
    used = set()
    for code, idx, label in picks:
        if idx in used:
            continue
        used.add(idx)
        row = dict(rows[idx])
        row["code"] = code
        row["label"] = label
        row["description"] = game.describe_policy(np.array([row[f"p{i+1}_{name}"]
                                                             for i, name in enumerate(game.PARAM_NAMES)]))
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 3: NSGA-II game AI tuning")
    parser.add_argument("--config", default=str(LAB_DIR / "config.json"))
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--seed-base", type=int, default=None)
    parser.add_argument("--matches", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = json.load(fh)
    exp = cfg["experiment"]
    runs = args.runs if args.runs is not None else int(exp["runs"])
    generations = args.generations if args.generations is not None else int(exp["generations"])
    seed_base = args.seed_base if args.seed_base is not None else int(exp["seed_base"])
    eval_seed_base = int(exp["eval_seed_base"])
    matches = args.matches if args.matches is not None else int(exp["matches_per_opponent"])
    pop_size = int(exp["pop"])
    nsga_cfg = cfg["nsga2"]

    RESULTS.mkdir(parents=True, exist_ok=True)
    plotting.setup()

    run_rows: list[dict] = []
    conv_rows: list[dict] = []
    all_front_rows: list[dict] = []
    hv_final: list[float] = []

    for run_idx in range(runs):
        seed = seed_base + run_idx
        eval_seed = eval_seed_base + seed
        evaluator = make_evaluator(eval_seed, matches)
        t0 = time.perf_counter()
        res = run_nsga2(evaluator, seed, pop_size=pop_size, generations=generations,
                        eta_c=float(nsga_cfg["eta_c"]), eta_m=float(nsga_cfg["eta_m"]),
                        pc=float(nsga_cfg["pc"]), pm=float(nsga_cfg["pm"]))
        runtime = time.perf_counter() - t0
        rows = front_rows(res, run_idx, seed, eval_seed)
        all_front_rows.extend(rows)
        for gen, (hv, fs) in enumerate(zip(res["hv_history"], res["front_size_history"])):
            conv_rows.append({"run": run_idx, "seed": seed, "generation": gen,
                              "hv": float(hv), "front_size": int(fs)})
        final_hv = float(res["hv_history"][-1])
        hv_final.append(final_hv)
        win = np.array([r["win"] for r in rows])
        tim = np.array([r["time"] for r in rows])
        div = np.array([r["diversity"] for r in rows])
        run_rows.append({
            "run": run_idx, "seed": seed, "eval_seed": eval_seed,
            "hv_final": final_hv, "hv_initial": float(res["hv_history"][0]),
            "front_size": len(rows),
            "best_win": float(win.max()), "min_time": float(tim.min()),
            "max_diversity": float(div.max()),
            "runtime_sec": runtime, "fevals": res["fevals"],
            "pop": pop_size, "generations": generations,
            "pc": float(nsga_cfg["pc"]), "pm": float(nsga_cfg["pm"]),
            "eta_c": float(nsga_cfg["eta_c"]), "eta_m": float(nsga_cfg["eta_m"]),
            "matches_per_opponent": matches,
        })
        print(f"  run {run_idx:2d} seed={seed}: HV={final_hv:.4f} "
              f"front={len(rows):2d} win={win.max():.3f} time={tim.min():.0f} "
              f"div={div.max():.3f} t={runtime:.1f}s")

    write_csv(RESULTS / "runs.csv", run_rows)
    write_csv(RESULTS / "fronts.csv", all_front_rows)
    write_csv(RESULTS / "convergence.csv", conv_rows)

    merged = non_dominated_rows(all_front_rows)
    merged.sort(key=lambda r: (r["time"], -r["win"], -r["diversity"]))
    write_csv(RESULTS / "merged_front.csv", merged)
    chars = characteristic_solutions(merged)
    write_csv(RESULTS / "characteristic_solutions.csv", chars)
    with open(RESULTS / "characteristic_solutions.json", "w", encoding="utf-8") as fh:
        json.dump(chars, fh, ensure_ascii=False, indent=2)

    # --- weighted-sum comparison ------------------------------------------
    weighted_runs: list[dict] = []
    weighted_points: list[dict] = []
    merged_F = np.array([[r["f1"], r["f2"], r["f3"]] for r in merged])
    merged_norm = normalise(merged_F)
    for weight_cfg in cfg["weights"]:
        name = weight_cfg["name"]
        weights = tuple(float(w) for w in weight_cfg["weights"])
        print(f"\n[weighted sum: {name}] weights={weights}")
        for run_idx in range(runs):
            seed = seed_base + run_idx
            eval_seed = eval_seed_base + seed
            evaluator = make_evaluator(eval_seed, matches)
            t0 = time.perf_counter()
            res = run_weighted_sum(evaluator, weights, seed, pop_size=pop_size,
                                   generations=generations,
                                   eta_c=float(nsga_cfg["eta_c"]),
                                   eta_m=float(nsga_cfg["eta_m"]),
                                   pc=float(nsga_cfg["pc"]), pm=float(nsga_cfg["pm"]))
            runtime = time.perf_counter() - t0
            r = res["result"]
            f = np.array(r["objectives"], dtype=float)
            nf = normalise(f[None, :])[0]
            dominated = any(np.all(m <= f) and np.any(m < f) for m in merged_F)
            distance = float(np.min(np.linalg.norm(merged_norm - nf[None, :], axis=1)))
            row = {
                "weight_set": name, "run": run_idx, "seed": seed, "eval_seed": eval_seed,
                "w1": weights[0], "w2": weights[1], "w3": weights[2],
                "scalar": res["scalar"],
                "win": r["win_rate"], "time": r["mean_time"], "diversity": r["diversity"],
                "f1": -r["win_rate"], "f2": r["mean_time"], "f3": -r["diversity"],
                "dominated_by_nsga": int(dominated),
                "distance_to_nsga_front": distance,
                "runtime_sec": runtime, "fevals": res["fevals"],
                **{f"p{i+1}_{pname}": float(res["x"][i])
                   for i, pname in enumerate(game.PARAM_NAMES)},
            }
            weighted_runs.append(row)
            weighted_points.append(row)
            print(f"  run {run_idx:2d}: scalar={res['scalar']:.4f} win={r['win_rate']:.3f} "
                  f"time={r['mean_time']:.1f} div={r['diversity']:.3f} "
                  f"dominated={dominated} dist={distance:.4f}")

    write_csv(RESULTS / "weighted_sum_runs.csv", weighted_runs)

    weighted_summary = []
    for weight_cfg in cfg["weights"]:
        name = weight_cfg["name"]
        rows = [r for r in weighted_runs if r["weight_set"] == name]
        vals = [r["scalar"] for r in rows]
        stats = summarize(vals)
        weighted_summary.append({
            "weight_set": name,
            "weights": "(" + ", ".join(f"{w:.2f}" for w in weight_cfg["weights"]) + ")",
            "best_scalar": stats["best"], "mean_scalar": stats["mean"],
            "median_scalar": stats["median"], "std_scalar": stats["std"],
            "mean_win": float(np.mean([r["win"] for r in rows])),
            "mean_time": float(np.mean([r["time"] for r in rows])),
            "mean_diversity": float(np.mean([r["diversity"] for r in rows])),
            "dominated_fraction": float(np.mean([r["dominated_by_nsga"] for r in rows])),
            "mean_distance_to_front": float(np.mean([r["distance_to_nsga_front"] for r in rows])),
            "mean_runtime_sec": float(np.mean([r["runtime_sec"] for r in rows])),
        })
    write_csv(RESULTS / "weighted_sum_summary.csv", weighted_summary)

    wF = np.array([[r["f1"], r["f2"], r["f3"]] for r in weighted_points])
    hv_weighted_union = float(hypervolume_3d(normalise(wF), REF_POINT))
    hv_per_set = {}
    for weight_cfg in cfg["weights"]:
        name = weight_cfg["name"]
        rows = [r for r in weighted_points if r["weight_set"] == name]
        F = np.array([[r["f1"], r["f2"], r["f3"]] for r in rows])
        hv_per_set[name] = float(hypervolume_3d(normalise(F), REF_POINT))

    hv_merged = float(hypervolume_3d(normalise(merged_F), REF_POINT))
    # Hypervolume is maximised, so "best" is the maximum and "worst" the minimum.
    hv_arr = np.asarray(hv_final, dtype=float)
    hv_stats = {
        "n": int(hv_arr.size),
        "best": float(hv_arr.max()),
        "mean": float(hv_arr.mean()),
        "median": float(np.median(hv_arr)),
        "std": float(hv_arr.std(ddof=1)) if hv_arr.size > 1 else 0.0,
        "worst": float(hv_arr.min()),
    }
    comparison = {
        "nsga2_hv_best": hv_stats["best"],
        "nsga2_hv_mean": hv_stats["mean"],
        "nsga2_hv_median": hv_stats["median"],
        "nsga2_hv_std": hv_stats["std"],
        "nsga2_hv_worst": hv_stats["worst"],
        "nsga2_merged_hv": hv_merged,
        "weighted_union_hv": hv_weighted_union,
        "weighted_hv_per_set": hv_per_set,
        "n_weighted_solutions": len(weighted_points),
        "weighted_dominated_fraction": float(np.mean([r["dominated_by_nsga"] for r in weighted_points])),
    }
    with open(RESULTS / "hv_comparison.json", "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, ensure_ascii=False, indent=2)

    # --- summary statistics ------------------------------------------------
    summary_rows = [{
        "metric": "HV финального фронта (20 запусков)",
        "best": hv_stats["best"], "mean": hv_stats["mean"], "median": hv_stats["median"],
        "std": hv_stats["std"], "worst": hv_stats["worst"],
    }]
    write_csv(RESULTS / "summary.csv", summary_rows,
              fieldnames=["metric", "best", "mean", "median", "std", "worst"])

    make_plots(run_rows, conv_rows, merged, chars, weighted_runs, hv_per_set, comparison)

    write_summary_md(run_rows, merged, chars, weighted_summary, comparison, hv_stats)

    print(f"\nMerged front: {len(merged)} points; HV={hv_merged:.4f}; "
          f"weighted union HV={hv_weighted_union:.4f}")
    print(f"Artifacts written to {RESULTS}")


def make_plots(run_rows, conv_rows, merged, chars, weighted_runs, hv_per_set, comparison):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    # HV convergence (median + IQR)
    by_gen = {}
    for r in conv_rows:
        by_gen.setdefault(int(r["generation"]), []).append(float(r["hv"]))
    gens = sorted(by_gen)
    med = np.array([np.median(by_gen[g]) for g in gens])
    q25 = np.array([np.quantile(by_gen[g], 0.25) for g in gens])
    q75 = np.array([np.quantile(by_gen[g], 0.75) for g in gens])
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot(gens, med, color="#1f77b4", linewidth=2.0, label="медиана")
    ax.fill_between(gens, q25, q75, color="#1f77b4", alpha=0.2, label="межквартильный диапазон")
    ax.set_xlabel("Поколение")
    ax.set_ylabel("Гиперобъём фронта (нормированный)")
    ax.set_title("Сходимость NSGA-II: гиперобъём по 20 независимым запускам")
    ax.legend()
    plotting.save(fig, RESULTS / "hv_convergence.png")

    # HV final boxplot
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.boxplot([r["hv_final"] for r in run_rows], patch_artist=True,
               boxprops=dict(facecolor="#1f77b4", alpha=0.5))
    ax.set_ylabel("Итоговый гиперобъём")
    ax.set_title("Разброс гиперобъёма по 20 запускам")
    plotting.save(fig, RESULTS / "hv_boxplot.png")

    # 3-D Pareto front
    win = np.array([r["win"] for r in merged])
    tim = np.array([r["time"] for r in merged])
    div = np.array([r["diversity"] for r in merged])
    fig = plt.figure(figsize=(8.0, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(win, tim, div, c=tim, cmap="viridis", s=45, depthshade=True)
    ax.set_xlabel("Доля побед")
    ax.set_ylabel("Время решения (прокси)")
    ax.set_zlabel("Разнообразие (энтропия)")
    ax.set_title("Объединённый фронт Парето NSGA-II (20 запусков)")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="Время решения")
    plotting.save(fig, RESULTS / "pareto_3d.png")

    # Projections
    all_win = np.array([r["win"] for r in weighted_runs])
    all_tim = np.array([r["time"] for r in weighted_runs])
    all_div = np.array([r["diversity"] for r in weighted_runs])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    panels = [("win", "time", "Доля побед", "Время решения"),
              ("win", "diversity", "Доля побед", "Разнообразие"),
              ("time", "diversity", "Время решения", "Разнообразие")]
    merged_arr = {k: np.array([r[k] for r in merged]) for k in ("win", "time", "diversity")}
    weighted_arr = {"win": all_win, "time": all_tim, "diversity": all_div}
    for ax, (kx, ky, lx, ly) in zip(axes, panels):
        ax.scatter(merged_arr[kx], merged_arr[ky], s=28, color="#1f77b4", alpha=0.8,
                   label="фронт NSGA-II")
        ax.scatter(weighted_arr[kx], weighted_arr[ky], s=18, color="#d62728",
                   marker="x", alpha=0.45, label="взвешенная сумма")
        for ch in chars:
            ax.scatter([ch[kx]], [ch[ky]], s=140, marker="*",
                       color="#2ca02c", edgecolor="black", linewidth=0.5, zorder=5)
        ax.set_xlabel(lx)
        ax.set_ylabel(ly)
        ax.legend(fontsize=7)
    fig.suptitle("Проекции фронта Парето, решения взвешенной суммы и характерные точки")
    fig.tight_layout()
    plotting.save(fig, RESULTS / "pareto_projections.png")

    # Parallel coordinates of characteristic solutions
    names = [f"p{i+1}" for i in range(8)]
    labels = [game.PARAM_LABELS[n] for n in game.PARAM_NAMES]
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    xs = np.arange(8)
    for i, ch in enumerate(chars):
        vals = [ch[f"p{k+1}_{name}"] for k, name in enumerate(game.PARAM_NAMES)]
        ax.plot(xs, vals, marker="o", linewidth=1.8,
                color=plotting.PALETTE[i % len(plotting.PALETTE)],
                label=f"{ch['label']}: win={ch['win']:.2f}, t={ch['time']:.0f}, div={ch['diversity']:.2f}")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Значение параметра")
    ax.set_title("Параметры характерных решений из фронта Парето")
    ax.legend(fontsize=7)
    plotting.save(fig, RESULTS / "parallel_coordinates.png")

    # HV comparison bar chart
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    labels_bar = ["NSGA-II\n(median)", "NSGA-II\n(merged)"] + [f"WS\n{k}" for k in hv_per_set]
    values = [comparison["nsga2_hv_median"], comparison["nsga2_merged_hv"]] + list(hv_per_set.values())
    values.append(comparison["weighted_union_hv"])
    labels_bar.append("WS\nunion")
    colors = ["#1f77b4", "#1f77b4"] + ["#d62728"] * (len(labels_bar) - 2)
    ax.bar(range(len(values)), values, color=colors, alpha=0.8)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels_bar, fontsize=8)
    ax.set_ylabel("Гиперобъём")
    ax.set_title("Гиперобъём: NSGA-II и решения взвешенной суммы")
    plotting.save(fig, RESULTS / "hv_comparison.png")


def write_summary_md(run_rows, merged, chars, weighted_summary, comparison, hv_stats):
    lines = ["# Сводные таблицы ЛР3 (сгенерировано автоматически)\n"]
    lines.append("## Гиперобъём финальных фронтов NSGA-II\n")
    lines.append(markdown_table(
        ["best", "mean", "median", "std", "worst"],
        [[fmt(hv_stats["best"], 4), fmt(hv_stats["mean"], 4), fmt(hv_stats["median"], 4),
          fmt(hv_stats["std"], 4), fmt(hv_stats["worst"], 4)]]))
    lines.append(f"\nОбъединённый фронт: {len(merged)} точек, HV = {comparison['nsga2_merged_hv']:.4f}. "
                 f"HV объединения решений взвешенной суммы: {comparison['weighted_union_hv']:.4f}.\n")
    lines.append("\n## Характерные решения\n")
    headers = ["Код", "win", "time", "div", "против aggressive", "против defensive",
               "против adaptive", "описание"]
    rows = []
    for ch in chars:
        rows.append([ch["code"], fmt(ch["win"], 3), fmt(ch["time"], 0), fmt(ch["diversity"], 3),
                     fmt(ch["win_vs_aggressive"], 2), fmt(ch["win_vs_defensive"], 2),
                     fmt(ch["win_vs_adaptive"], 2), ch["description"]])
    lines.append(markdown_table(headers, rows))
    lines.append("\n### Параметры характерных решений\n")
    headers = ["Код"] + [game.PARAM_LABELS[n] for n in game.PARAM_NAMES]
    rows = []
    for ch in chars:
        rows.append([ch["code"]] + [fmt(ch[f"p{i+1}_{name}"], 3)
                                     for i, name in enumerate(game.PARAM_NAMES)])
    lines.append(markdown_table(headers, rows))
    lines.append("\n## Сравнение с взвешенной суммой\n")
    lines.append(markdown_table(
        ["Набор весов", "веса", "best scalar", "mean scalar", "mean win", "mean time",
         "mean div", "доля доминируемых", "ср. расстояние до фронта"],
        [[w["weight_set"], w["weights"], fmt(w["best_scalar"], 4), fmt(w["mean_scalar"], 4),
          fmt(w["mean_win"], 3), fmt(w["mean_time"], 1), fmt(w["mean_diversity"], 3),
          fmt(w["dominated_fraction"], 2), fmt(w["mean_distance_to_front"], 4)]
         for w in weighted_summary]))
    lines.append("\n## Запуски NSGA-II\n")
    lines.append(markdown_table(
        ["run", "seed", "HV", "точек", "max win", "min time", "max div", "t, с"],
        [[r["run"], r["seed"], fmt(r["hv_final"], 4), r["front_size"],
          fmt(r["best_win"], 3), fmt(r["min_time"], 0), fmt(r["max_diversity"], 3),
          fmt(r["runtime_sec"], 1)] for r in run_rows]))
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
