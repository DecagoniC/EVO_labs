# Лабораторные работы по эволюционному программированию

Комплекс лабораторных работ № 1–3 по дисциплине «Эволюционное программирование и генетические алгоритмы». Вариант **V = 20**.

**Автор:** Филонов Сергей Константинович, группа Б24-527.

Все эволюционные операторы реализованы самостоятельно (NumPy используется только для численных операций, pandas — для таблиц, matplotlib — для графиков). Готовые эволюционные и оптимизационные пакеты (`deap`, `pymoo`, `scipy.optimize`, `sklearn` и т. п.) не используются.

## Состав работ

| Работа | Задача | Ключевой результат |
|---|---|---|
| ЛР1 | Многомерная оптимизация HGBat, \(d=7\), \([-100,100]^7\) | ГА снижает \(f\) с ~1000 (случайный поиск) до 0.0072 (лучшее), 20 запусков на конфигурацию |
| ЛР2 | Меню на неделю: 42 блюда, 7 дней, целочисленные порции | Лучшее допустимое меню 2222 руб/неделю, 20/20 запусков допустимы, ремонт допустимости vs штрафы, 20 запусков |
| ЛР3 | Настройка параметров игрового ИИ, NSGA-II, 3 критерия | Фронт Парето из 28 точек, HV 1.128 (97.5% опорного объёма), сравнение с взвешенной суммой, 20 запусков |

## Структура проекта

```
labs_evprog/
  README.md
  requirements.txt
  common/
    evolib.py        # селекция, SBX, арифметический кроссинговер, мутации, NDS, crowding, hypervolume
    stats.py         # статистика, CSV, Markdown-таблицы
    plotting.py      # единый стиль matplotlib
  lab1/
    config.json
    run_lab1.py
    report.md
    results/         # создаётся при запуске
  lab2/
    config.json
    generate_dishes.py
    menu_problem.py
    run_lab2.py
    data/dishes.csv
    report.md
    results/
  lab3/
    config.json
    game.py
    nsga2.py
    run_lab3.py
    report.md
    results/
```

## Установка

```bash
cd labs_evprog
python -m pip install -r requirements.txt
```

Версии зафиксированы: Python 3.14.7, NumPy 2.5.5, pandas 3.1.2, matplotlib 3.11.2.

Готовые отчёты в PDF лежат рядом с `report.md`: `lab1/report.pdf`, `lab2/report.pdf`, `lab3/report.pdf`.

## Запуск

Все команды выполняются из корня `labs_evprog` (также можно запускать из любого каталога). Каждая работа запускается одной командой.

### ЛР1. HGBat, d=7

```bash
python lab1/run_lab1.py
```

Полный прогон: 10 конфигураций × 20 запусков × 99 900 вычислений, около 30 секунд. Быстрая проверка:

```bash
python lab1/run_lab1.py --runs 3 --budget 10000
```

Параметры: `lab1/config.json`; seed задаётся через `experiment.seed_base` или `--seed-base`. Результаты: `lab1/results/` (`runs.csv`, `summary.csv`, `stats_tests.csv`, `convergence.csv`, PNG, `summary.md`).

### ЛР2. Меню на неделю

Данные уже сгенерированы (`lab2/data/dishes.csv`, seed 10227). При необходимости пересоздать:

```bash
python lab2/generate_dishes.py --seed 10227
```

Полный эксперимент:

```bash
python lab2/run_lab2.py
```

Полный прогон: 4 конфигурации × 20 запусков по 4000 вычислений + случайный допустимый поиск и жадная эвристика, около 10–12 минут. Быстрая проверка:

```bash
python lab2/run_lab2.py --runs 2 --budget 500 --greedy-restarts 100
```

Параметры и ограничения: `lab2/config.json`; seed — `experiment.seed_base` или `--seed-base`. Результаты: `lab2/results/` (`runs.csv`, `summary.csv`, `best_menu_daily.csv`, `best_menu_long.csv`, `examples.json`, PNG, `summary.md`).

### ЛР3. NSGA-II для игрового ИИ

```bash
python lab3/run_lab3.py
```

Полный прогон: 20 запусков NSGA-II + 3 набора весов × 20 запусков взвешенной суммы, около 8–12 минут. Быстрая проверка:

```bash
python lab3/run_lab3.py --runs 2 --generations 5 --matches 3
```

Самопроверка операторов NSGA-II:

```bash
python lab3/nsga2.py
```

Параметры: `lab3/config.json`; seed — `experiment.seed_base` или `--seed-base`. Для многокритериальной задачи `runs.csv` содержит HV, размер фронта и экстремумы критериев (max win, min time, max div), а статистика best/mean/median/std/worst по HV находится в `summary.csv`. Результаты: `lab3/results/` (`runs.csv`, `fronts.csv`, `merged_front.csv`, `characteristic_solutions.csv`, `weighted_sum_runs.csv`, `hv_comparison.json`, PNG, `summary.md`).

## Воспроизводимость

- Seed всех экспериментов задаётся через конфигурационный файл или CLI (`--seed-base`); серия использует последовательные seed'ы `seed_base + i`.
- Для каждой работы сохраняются `runs.csv` с seed, параметрами, фитнесом, временем и числом вычислений.
- Повторный запуск с теми же seed'ами и параметрами даёт те же результаты (стохастика полностью определяется `numpy.random.default_rng`).
- Число вычислений фиксировано и одинаково для сравниваемых конфигураций.

## Отчёты

- `lab1/report.md` — постановка, HGBat, операторы, блок-схема, 20 запусков, анализ параметров, вывод.
- `lab2/report.md` — целочисленное представление, ограничения, ремонт, операторы, примеры, 20 запусков, сравнение с baselines, вывод.
- `lab3/report.md` — многокритериальная постановка, NSGA-II, фронт Парето, 20 запусков, сравнение с взвешенной суммой, вывод.

