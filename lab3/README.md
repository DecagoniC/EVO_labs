# ЛР3 — NSGA-II для настройки параметров игрового ИИ

Вариант V = 20, трек A. Три критерия: максимум доли побед, минимум времени
решения (детерминированный прокси), максимум разнообразия стратегий.
20 независимых запусков NSGA-II + 3 набора весов × 20 запусков взвешенной
суммы.

## Установка

Из корня курса `labs_evprog`:

```bash
python -m pip install -r requirements.txt
```

## Запуск

Из корня `labs_evprog`:

```bash
python lab3/run_lab3.py
```

Самопроверка операторов NSGA-II:

```bash
python lab3/nsga2.py
```

Быстрая проверка: `python lab3/run_lab3.py --runs 2 --generations 5 --matches 3`.

## Результаты

- отчёт: [`report.md`](report.md);
- прогоны NSGA-II: `results/runs.csv` (20 запусков);
- фронты: `results/fronts.csv`, `results/merged_front.csv` (28 точек);
- характерные решения: `results/characteristic_solutions.csv`;
- взвешенная сумма: `results/weighted_sum_runs.csv`,
  `results/weighted_sum_summary.csv`;
- гиперобъём: `results/hv_comparison.json`;
- сходимость и фронт: `results/hv_convergence.png`,
  `results/hv_boxplot.png`, `results/pareto_3d.png`,
  `results/pareto_projections.png`, `results/parallel_coordinates.png`,
  `results/hv_comparison.png`;
- параметры: `config.json`.

Реализация NSGA-II — `lab3/nsga2.py`; симулятор — `lab3/game.py`; готовые
многокритериальные библиотеки не используются.
