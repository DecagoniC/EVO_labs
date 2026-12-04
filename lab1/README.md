# ЛР1 — Многомерная оптимизация HGBat

Вариант V = 20: d = 5 + (20 mod 6) = 7, область [−100, 100]^7,
функция HGBat. 20 независимых запусков на конфигурацию, бюджет
99 900 вычислений.

## Установка

Из корня курса `labs_evprog`:

```bash
python -m pip install -r requirements.txt
```

Проверено на Python 3.14.7; достаточно Python 3.11+.

## Запуск

Из корня `labs_evprog`:

```bash
python lab1/run_lab1.py
```

Быстрая проверка:

```bash
python lab1/run_lab1.py --runs 3 --budget 10000
```

## Результаты

- отчёт: [`report.md`](report.md);
- прогоны: `results/runs.csv` (200 строк: 10 конфигураций × 20 запусков);
- статистика: `results/summary.csv`, `results/stats_tests.csv`;
- сходимость: `results/convergence.csv`, `results/convergence_band.png`,
  `results/convergence_configs.png`;
- распределение: `results/boxplot_final.png`;
- адаптация масштаба: `results/sigma_adaptation.png`;
- проверка оптимума: `results/minimum_check.json`;
- параметры: `config.json`.

Все операторы (селекция, SBX, арифметический кроссинговер, мутации,
обработка границ, элитизм, адаптация 1/5) реализованы в `common/evolib.py`
и `run_lab1.py`; готовые оптимизаторы не используются.
