"""Модель задачи «меню на неделю»: представление, ограничения, ремонт, операторы.

Особь — целочисленная матрица S размера 7 x N, где S[d, j] ∈ {0,1,2} —
число порций блюда j в день d.

Жёсткие ограничения:
  * 3..6 блюд в день;
  * не более 2 порций одного блюда за неделю;
  * не менее 20 различных блюд за неделю;
  * не менее 2 различных категорий в день;
  * калорийность дня 1900..2500 ккал;
  * белки >= 60 г/день; жиры 40..100 г/день; углеводы 220..380 г/день;
  * недельная стоимость <= 3500 руб.

Мягкая цель: стоимость + штраф за отклонение от идеальных суточных
показателей (2200 ккал, 90 г белков, 70 г жиров, 300 г углеводов).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DAYS = 7


@dataclass
class Constraints:
    day_dishes_min: int = 3
    day_dishes_max: int = 6
    weekly_dish_max: int = 2
    distinct_min: int = 20
    categories_per_day_min: int = 2
    kcal_min: float = 1900.0
    kcal_max: float = 2500.0
    protein_min: float = 60.0
    fat_min: float = 40.0
    fat_max: float = 100.0
    carbs_min: float = 220.0
    carbs_max: float = 380.0
    weekly_budget: float = 3500.0
    ideal: np.ndarray = field(default_factory=lambda: np.array([2200.0, 90.0, 70.0, 300.0]))
    scales: np.ndarray = field(default_factory=lambda: np.array([200.0, 30.0, 20.0, 50.0]))
    soft_weight: float = 200.0
    penalty_weight: float = 1000.0

    def __post_init__(self) -> None:
        self.ideal = np.asarray(self.ideal, dtype=float)
        self.scales = np.asarray(self.scales, dtype=float)


class MenuProblem:
    """Загрузка данных и все операции над решением."""

    def __init__(self, csv_path: str | Path, constraints: Constraints | None = None):
        self.df = pd.read_csv(csv_path, encoding="utf-8-sig")
        self.constraints = constraints or Constraints()
        self.n = len(self.df)
        if self.n < 30:
            raise ValueError("нужно не менее 30 блюд")
        self.kcal = self.df["kcal"].to_numpy(float)
        self.protein = self.df["protein"].to_numpy(float)
        self.fat = self.df["fat"].to_numpy(float)
        self.carbs = self.df["carbs"].to_numpy(float)
        self.cost = self.df["cost"].to_numpy(float)
        self.macro = np.column_stack([self.kcal, self.protein, self.fat, self.carbs])
        self.category = self.df["category"].to_numpy()
        self.cat_names = sorted(self.df["category"].unique())
        self.cat_index = {c: i for i, c in enumerate(self.cat_names)}
        self.cat_id = np.array([self.cat_index[c] for c in self.category], dtype=int)
        self.n_cat = len(self.cat_names)
        self.cat_onehot = np.zeros((self.n, self.n_cat))
        self.cat_onehot[np.arange(self.n), self.cat_id] = 1.0
        self.vegetarian = self.df["vegetarian"].to_numpy(bool)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def state(self, S: np.ndarray):
        S = np.asarray(S, dtype=int)
        day_macro = S @ self.macro
        day_dishes = (S > 0).sum(axis=1)
        day_categories = ((S @ self.cat_onehot) > 0).sum(axis=1)
        weekly = S.sum(axis=0)
        distinct = int((weekly > 0).sum())
        cost = float((S * self.cost).sum())
        return day_macro, day_dishes, day_categories, weekly, distinct, cost

    def day_violation(self, day_macro: np.ndarray, day_dishes: np.ndarray,
                      day_categories: np.ndarray) -> np.ndarray:
        c = self.constraints
        kcal, protein, fat, carbs = (day_macro[:, 0], day_macro[:, 1],
                                     day_macro[:, 2], day_macro[:, 3])
        v = (np.maximum(0, c.day_dishes_min - day_dishes)
             + np.maximum(0, day_dishes - c.day_dishes_max)
             + np.maximum(0, c.categories_per_day_min - day_categories))
        v = v + (np.maximum(0, c.kcal_min - kcal) + np.maximum(0, kcal - c.kcal_max)) / 1000.0
        v = v + np.maximum(0, c.protein_min - protein) / 50.0
        v = v + (np.maximum(0, c.fat_min - fat) + np.maximum(0, fat - c.fat_max)) / 50.0
        v = v + (np.maximum(0, c.carbs_min - carbs) + np.maximum(0, carbs - c.carbs_max)) / 100.0
        return v

    def total_violation(self, S: np.ndarray) -> tuple[float, float]:
        c = self.constraints
        day_macro, day_dishes, day_cats, weekly, distinct, cost = self.state(S)
        v = float(self.day_violation(day_macro, day_dishes, day_cats).sum())
        v += float(np.maximum(0, weekly - c.weekly_dish_max).sum())
        v += max(0, c.distinct_min - distinct)
        v += max(0.0, cost - c.weekly_budget) / 1000.0
        return v, cost

    def soft_deviation(self, S: np.ndarray) -> float:
        c = self.constraints
        day_macro = np.asarray(S, dtype=int) @ self.macro
        z = (day_macro - c.ideal[None, :]) / c.scales[None, :]
        return float(np.mean(z * z))

    def fitness(self, S: np.ndarray, penalty_weight: float | None = None) -> float:
        v, cost = self.total_violation(S)
        p = self.constraints.penalty_weight if penalty_weight is None else penalty_weight
        return cost + self.constraints.soft_weight * self.soft_deviation(S) + p * v

    def evaluate(self, S: np.ndarray, penalty_weight: float | None = None) -> tuple[float, float, float, float]:
        """Return (fitness, hard violation, cost, soft deviation)."""
        v, cost = self.total_violation(S)
        sd = self.soft_deviation(S)
        p = self.constraints.penalty_weight if penalty_weight is None else penalty_weight
        fit = cost + self.constraints.soft_weight * sd + p * v
        return fit, v, cost, sd

    def components(self, S: np.ndarray) -> dict:
        """Detailed feasibility report for one solution."""
        c = self.constraints
        S = np.asarray(S, dtype=int)
        day_macro, day_dishes, day_cats, weekly, distinct, cost = self.state(S)
        comps = {
            "day_dishes_min": int(np.maximum(0, c.day_dishes_min - day_dishes).sum()),
            "day_dishes_max": int(np.maximum(0, day_dishes - c.day_dishes_max).sum()),
            "weekly_dish_max": int(np.maximum(0, weekly - c.weekly_dish_max).sum()),
            "distinct_min": int(max(0, c.distinct_min - distinct)),
            "categories_per_day_min": int(np.maximum(0, c.categories_per_day_min - day_cats).sum()),
            "kcal": float((np.maximum(0, c.kcal_min - day_macro[:, 0])
                           + np.maximum(0, day_macro[:, 0] - c.kcal_max)).sum()),
            "protein": float(np.maximum(0, c.protein_min - day_macro[:, 1]).sum()),
            "fat": float((np.maximum(0, c.fat_min - day_macro[:, 2])
                          + np.maximum(0, day_macro[:, 2] - c.fat_max)).sum()),
            "carbs": float((np.maximum(0, c.carbs_min - day_macro[:, 3])
                            + np.maximum(0, day_macro[:, 3] - c.carbs_max)).sum()),
            "budget": float(max(0.0, cost - c.weekly_budget)),
        }
        comps["violation"] = float(self.total_violation(S)[0])
        comps["cost"] = cost
        comps["distinct_dishes"] = distinct
        return comps

    # ------------------------------------------------------------------
    # Initialisation and repair
    # ------------------------------------------------------------------
    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        S = np.zeros((DAYS, self.n), dtype=int)
        weekly = np.zeros(self.n, dtype=int)
        for d in range(DAYS):
            k = int(rng.integers(3, 7))
            available = np.where(weekly < self.constraints.weekly_dish_max)[0]
            chosen = rng.choice(available, size=min(k, len(available)), replace=False)
            S[d, chosen] = 1
            weekly[chosen] += 1
        return S

    def structural_repair(self, S: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        c = self.constraints
        S = np.clip(np.asarray(S, dtype=int), 0, 2)
        # 1. weekly limit
        weekly = S.sum(axis=0)
        for j in np.where(weekly > c.weekly_dish_max)[0]:
            while S[:, j].sum() > c.weekly_dish_max:
                days = np.where(S[:, j] > 0)[0]
                d = days[int(np.argmax((S > 0).sum(axis=1)[days]))]
                S[d, j] -= 1
        # 2. daily lower/upper bounds
        for d in range(DAYS):
            while (S[d] > 0).sum() < c.day_dishes_min:
                weekly = S.sum(axis=0)
                available = np.where(weekly < c.weekly_dish_max)[0]
                if len(available) == 0:
                    break
                present = set(np.where(S[d] > 0)[0])
                present_cats = {self.category[j] for j in present}
                preferred = [j for j in available if self.category[j] not in present_cats]
                j = int(rng.choice(preferred if preferred else available))
                S[d, j] += 1
            while (S[d] > 0).sum() > c.day_dishes_max:
                present = np.where(S[d] > 0)[0]
                S[d, int(rng.choice(present))] -= 1
        # 3. distinct dishes
        for _ in range(80):
            weekly = S.sum(axis=0)
            distinct = int((weekly > 0).sum())
            if distinct >= c.distinct_min:
                break
            unused = np.where(weekly == 0)[0]
            if len(unused) == 0:
                break
            # prefer replacing a repeated serving; otherwise add to a non-full day
            repeated = [(d, int(j)) for d in range(DAYS) for j in np.where(S[d] > 0)[0]
                        if weekly[j] >= 2 and (S[d] > 0).sum() > c.day_dishes_min]
            if repeated:
                d, j = repeated[int(rng.integers(len(repeated)))]
                S[d, j] -= 1
                S[d, int(rng.choice(unused))] += 1
            else:
                days = np.where((S > 0).sum(axis=1) < c.day_dishes_max)[0]
                if len(days) == 0:
                    break
                d = int(rng.choice(days))
                S[d, int(rng.choice(unused))] += 1
        # 4. category variety
        for d in range(DAYS):
            for _ in range(15):
                present = np.where(S[d] > 0)[0]
                present_cats = {self.category[j] for j in present}
                if len(present_cats) >= c.categories_per_day_min:
                    break
                weekly = S.sum(axis=0)
                candidates = [j for j in range(self.n)
                              if self.category[j] not in present_cats
                              and weekly[j] < c.weekly_dish_max]
                if not candidates:
                    break
                j = int(rng.choice(present))
                k = int(rng.choice(candidates))
                S[d, j] -= 1
                S[d, k] += 1
        return S

    def _nutrition_pass(self, S: np.ndarray) -> bool:
        """One pass of targeted single-day replacements/additions/removals."""
        c = self.constraints
        changed = False
        for d in range(DAYS):
            for _ in range(4):
                day_macro, day_dishes, day_cats, weekly, distinct, cost = self.state(S)
                dv = float(self.day_violation(day_macro[d:d + 1], day_dishes[d:d + 1],
                                              day_cats[d:d + 1])[0])
                if dv < 1e-9:
                    break
                base_score = dv + max(0.0, cost - c.weekly_budget) / 1000.0
                present = np.where(S[d] > 0)[0]
                base_cat = (S[d] @ self.cat_onehot) > 0
                best_score = base_score
                best_move = None

                # replacements
                cand_k = np.where(weekly < c.weekly_dish_max)[0]
                if len(present) and len(cand_k):
                    P = np.repeat(present, len(cand_k))
                    K = np.tile(cand_k, len(present))
                    keep = P != K
                    P, K = P[keep], K[keep]
                    if len(P):
                        new_macro = day_macro[d][None, :] + self.macro[K] - self.macro[P]
                        new_dishes = np.full(len(P), day_dishes[d])
                        counts = np.zeros(self.n_cat)
                        np.add.at(counts, self.cat_id[present], 1)
                        cj, ck = self.cat_id[P], self.cat_id[K]
                        last = counts[cj] == 1
                        new_cats = (day_cats[d]
                                    + ((~base_cat[ck]) & (ck != cj)).astype(int)
                                    - (last & (ck != cj)).astype(int))
                        new_cost = cost + self.cost[K] - self.cost[P]
                        score = (self.day_violation(new_macro, new_dishes, new_cats)
                                 + np.maximum(0, new_cost - c.weekly_budget) / 1000.0)
                        dd = np.where(weekly[K] == 0, 1, 0) - np.where(weekly[P] == 1, 1, 0)
                        score = score + (np.maximum(0, c.distinct_min - (distinct + dd))
                                         - max(0, c.distinct_min - distinct))
                        idx = int(np.argmin(score))
                        if score[idx] < best_score - 1e-12:
                            best_score = float(score[idx])
                            best_move = ("replace", int(P[idx]), int(K[idx]))

                # additions
                if day_dishes[d] < c.day_dishes_max:
                    cand = np.array([k for k in np.where(weekly < c.weekly_dish_max)[0]
                                     if S[d, k] == 0], dtype=int)
                    if len(cand):
                        new_macro = day_macro[d][None, :] + self.macro[cand]
                        new_dishes = np.full(len(cand), day_dishes[d] + 1)
                        new_cats = day_cats[d] + (~base_cat[self.cat_id[cand]]).astype(int)
                        new_cost = cost + self.cost[cand]
                        score = (self.day_violation(new_macro, new_dishes, new_cats)
                                 + np.maximum(0, new_cost - c.weekly_budget) / 1000.0)
                        dd = np.where(weekly[cand] == 0, 1, 0)
                        score = score + (np.maximum(0, c.distinct_min - (distinct + dd))
                                         - max(0, c.distinct_min - distinct))
                        idx = int(np.argmin(score))
                        if score[idx] < best_score - 1e-12:
                            best_score = float(score[idx])
                            best_move = ("add", int(cand[idx]))

                # removals
                if day_dishes[d] > c.day_dishes_min:
                    new_macro = day_macro[d][None, :] - self.macro[present]
                    new_dishes = np.full(len(present), day_dishes[d] - 1)
                    counts = np.zeros(self.n_cat)
                    np.add.at(counts, self.cat_id[present], 1)
                    new_cats = day_cats[d] - (counts[self.cat_id[present]] == 1).astype(int)
                    new_cost = cost - self.cost[present]
                    score = (self.day_violation(new_macro, new_dishes, new_cats)
                             + np.maximum(0, new_cost - c.weekly_budget) / 1000.0)
                    dd = -np.where(weekly[present] == 1, 1, 0)
                    score = score + (np.maximum(0, c.distinct_min - (distinct + dd))
                                     - max(0, c.distinct_min - distinct))
                    idx = int(np.argmin(score))
                    if score[idx] < best_score - 1e-12:
                        best_score = float(score[idx])
                        best_move = ("remove", int(present[idx]))

                if best_move is None:
                    break
                if best_move[0] == "replace":
                    S[d, best_move[1]] -= 1
                    S[d, best_move[2]] += 1
                elif best_move[0] == "add":
                    S[d, best_move[1]] += 1
                else:
                    S[d, best_move[1]] -= 1
                changed = True
        return changed

    def _budget_pass(self, S: np.ndarray) -> bool:
        c = self.constraints
        changed = False
        for _ in range(12):
            day_macro, day_dishes, day_cats, weekly, distinct, cost = self.state(S)
            if cost <= c.weekly_budget:
                break
            best = None
            for d in range(DAYS):
                present = np.where(S[d] > 0)[0]
                if len(present) == 0:
                    continue
                base_cat = (S[d] @ self.cat_onehot) > 0
                counts = np.zeros(self.n_cat)
                np.add.at(counts, self.cat_id[present], 1)
                for j in present:
                    cand = np.where((weekly < c.weekly_dish_max) & (self.cost < self.cost[j]))[0]
                    for k in cand:
                        if k == j:
                            continue
                        new_cost = cost - self.cost[j] + self.cost[k]
                        new_macro = day_macro[d] + self.macro[k] - self.macro[j]
                        cj, ck = self.cat_id[j], self.cat_id[k]
                        new_cats = (day_cats[d]
                                    - (1 if counts[cj] == 1 and ck != cj else 0)
                                    + (1 if (not base_cat[ck]) and ck != cj else 0))
                        nv = float(self.day_violation(
                            new_macro[None, :], np.array([day_dishes[d]]),
                            np.array([new_cats]))[0])
                        nv += max(0.0, new_cost - c.weekly_budget) / 1000.0
                        score = nv * 1000.0 + new_cost
                        if best is None or score < best[0]:
                            best = (score, d, int(j), int(k))
            if best is None:
                break
            _, d, j, k = best
            S[d, j] -= 1
            S[d, k] += 1
            changed = True
        return changed

    def repair(self, S: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        S = np.array(S, dtype=int, copy=True)
        v, _ = self.total_violation(S)
        if v < 1e-9:
            return S
        S = self.structural_repair(S, rng)
        for _ in range(4):
            ch1 = self._nutrition_pass(S)
            ch2 = self._budget_pass(S)
            if not ch1 and not ch2:
                break
        v, _ = self.total_violation(S)
        if v > 1e-9:
            # stochastic local search as a last resort
            best_S = S.copy()
            best_v = v
            for _ in range(80):
                T = S.copy()
                move = int(rng.integers(0, 3))
                if move == 0:
                    d = int(rng.integers(DAYS))
                    j = int(rng.integers(self.n))
                    T[d, j] = int(np.clip(T[d, j] + int(rng.choice([-1, 1])), 0, 2))
                elif move == 1:
                    d = int(rng.integers(DAYS))
                    present = np.where(T[d] > 0)[0]
                    if len(present) == 0:
                        continue
                    j = int(rng.choice(present))
                    k = int(rng.integers(self.n))
                    T[d, j] -= 1
                    T[d, k] += 1
                else:
                    d1 = int(rng.integers(DAYS))
                    d2 = int(rng.integers(DAYS))
                    j = int(rng.integers(self.n))
                    if T[d1, j] > 0:
                        T[d1, j] -= 1
                        T[d2, j] += 1
                v2, _ = self.total_violation(T)
                if v2 < v - 1e-12:
                    S, v = T, v2
                    if v < best_v:
                        best_v = v
                        best_S = T.copy()
                    if v < 1e-9:
                        break
            S = best_S
        return S

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------
    def crossover_day(self, A: np.ndarray, B: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mask = rng.random(DAYS) < 0.5
        C = np.empty_like(A)
        for d in range(DAYS):
            C[d] = A[d] if mask[d] else B[d]
        return C

    def crossover_uniform(self, A: np.ndarray, B: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mask = rng.random(A.shape) < 0.5
        return np.where(mask, A, B)

    def mutate(self, S: np.ndarray, rng: np.random.Generator,
               pm_cell: float = 0.02, pm_move: float = 0.35) -> np.ndarray:
        S = S.copy()
        mask = rng.random(S.shape) < pm_cell
        delta = rng.choice([-1, 1], size=S.shape)
        S = np.clip(S + mask * delta, 0, 2)
        if rng.random() < pm_move:
            j = int(rng.integers(self.n))
            days = np.where(S[:, j] > 0)[0]
            if len(days):
                d1 = int(rng.choice(days))
                d2 = int(rng.integers(DAYS))
                S[d1, j] -= 1
                S[d2, j] += 1
        if rng.random() < pm_move / 2:
            d = int(rng.integers(DAYS))
            present = np.where(S[d] > 0)[0]
            if len(present):
                j = int(rng.choice(present))
                k = int(rng.integers(self.n))
                S[d, j] -= 1
                S[d, k] += 1
        return np.clip(S, 0, 2)

    # ------------------------------------------------------------------
    # Baselines
    # ------------------------------------------------------------------
    def greedy_menu(self, rng: np.random.Generator, max_dishes: int = 4,
                    temperature: float = 80.0) -> np.ndarray:
        """Randomised constructive heuristic (day by day, cost/nutrition-aware)."""
        c = self.constraints
        S = np.zeros((DAYS, self.n), dtype=int)
        weekly = np.zeros(self.n, dtype=int)
        for d in range(DAYS):
            current_macro = np.zeros(4)
            current_cats = set()
            for _ in range(max_dishes):
                available = np.where((weekly < c.weekly_dish_max) & (S[d] == 0))[0]
                if len(available) == 0:
                    break
                projected = current_macro[None, :] + self.macro[available]
                n_dishes = np.full(len(available), (S[d] > 0).sum() + 1)
                n_cats = np.array([len(current_cats | {self.category[k]}) for k in available])
                dv = self.day_violation(projected, n_dishes, n_cats)
                novelty = np.array([1.0 if self.category[k] not in current_cats else 0.0
                                    for k in available])
                score = self.cost[available] + 300.0 * dv - 40.0 * novelty
                score = score - score.min()
                if temperature > 1e-9:
                    weights = np.exp(-score / temperature)
                    weights /= weights.sum()
                    pick = int(rng.choice(len(available), p=weights))
                else:
                    pick = int(np.argmin(score))
                j = int(available[pick])
                S[d, j] = 1
                weekly[j] += 1
                current_macro += self.macro[j]
                current_cats.add(self.category[j])
        # ensure at least three dishes per day (cheapest available)
        for d in range(DAYS):
            while (S[d] > 0).sum() < c.day_dishes_min:
                available = np.where(S.sum(axis=0) < c.weekly_dish_max)[0]
                if len(available) == 0:
                    break
                cost_eff = np.array([self.cost[k] / max(self.kcal[k], 1.0) for k in available])
                j = int(available[int(np.argmin(cost_eff))])
                S[d, j] += 1
        return S
