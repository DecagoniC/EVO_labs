# ЛР2 — Меню на неделю (дискретная задача с ограничениями)

Вариант V = 20. Целочисленная матрица 7×42 порций, 7 дней, ограничения
калорийности, БЖУ, бюджета и разнообразия. 20 запусков на конфигурацию,
бюджет 4000 вычислений.

## Установка

Из корня курса `labs_evprog`:

```bash
python -m pip install -r requirements.txt
```

## Запуск

Из корня `labs_evprog`:

```bash
python lab2/run_lab2.py
```

Данные `data/dishes.csv` уже включены (42 блюда, seed 10227). При
необходимости пересоздать их:

```bash
python lab2/generate_dishes.py --seed 10227
```

Быстрая проверка: `python lab2/run_lab2.py --runs 2 --budget 500 --greedy-restarts 100`.

## Результаты

- отчёт: [`report.md`](report.md);
- прогоны: `results/runs.csv` (6 конфигураций × 20 запусков);
- сводка: `results/summary.csv`, `results/summary.md`,
  `results/stats_tests.csv`;
- сходимость: `results/convergence.csv`, `results/convergence_fitness.png`,
  `results/convergence_feasible_cost.png`;
- лучшее меню: `results/best_menu_daily.csv`, `results/best_menu_long.csv`,
  `results/best_menu_matrix.csv`;
- примеры решений: `results/examples.json`, `results/examples.csv`;
- графики: `results/boxplot_best_cost.png`, `results/feasibility.png`,
  `results/penalty_vs_repair.png`, `results/best_menu_nutrition.png`,
  `results/best_menu_cost.png`;
- параметры: `config.json`.
