"""Генератор синтетического набора блюд для ЛР2.

Данные синтетические, но правдоподобные: калорийность согласована с БЖУ
(4/9/4 ккал на грамм), стоимость зависит от категории и калорийности.
Генерация детерминирована seed = 10227 (10000 + 100*Q + N, Q=2, N=27).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 10227
LAB_DIR = Path(__file__).resolve().parent
OUT = LAB_DIR / "data" / "dishes.csv"

CATEGORIES = {
    "Завтрак": [
        ("Овсянка с бананом", True), ("Гречневая каша с молоком", True),
        ("Омлет с сыром", True), ("Сырники со сметаной", True),
        ("Творог с ягодами", True), ("Бутерброд с индейкой", False),
        ("Пшенная каша с тыквой", True), ("Яичница с овощами", True),
    ],
    "Суп": [
        ("Борщ", True), ("Щи из свежей капусты", True),
        ("Куриный бульон с лапшой", False), ("Грибной крем-суп", True),
        ("Уха", False),
    ],
    "Горячее": [
        ("Куриная грудка с рисом", False), ("Говядина тушёная с картофелем", False),
        ("Рыба запечённая с овощами", False), ("Котлеты из индейки с гречкой", False),
        ("Паста с курицей", False), ("Плов с курицей", False),
        ("Рагу овощное с фасолью", True), ("Свинина с гречкой", False),
    ],
    "Гарнир": [
        ("Рис отварной", True), ("Гречка отварная", True),
        ("Картофельное пюре", True), ("Паста отварная", True),
        ("Овощи на пару", True),
    ],
    "Салат": [
        ("Салат овощной", True), ("Винегрет", True),
        ("Салат «Цезарь» с курицей", False), ("Салат из огурцов и помидоров", True),
        ("Морковь с яблоком", True),
    ],
    "Перекус": [
        ("Яблоко", True), ("Банан", True), ("Йогурт натуральный", True),
        ("Орехи грецкие", True), ("Сэндвич с сыром", True),
        ("Протеиновый батончик", True),
    ],
    "Напиток": [
        ("Чай зелёный", True), ("Кофе с молоком", True),
        ("Компот из сухофруктов", True), ("Сок апельсиновый", True),
        ("Кефир", True),
    ],
}

# (kcal_min, kcal_max, cost_per_kcal_min, cost_per_kcal_max, protein_frac_range)
PARAMS = {
    "Завтрак": (320, 550, 0.14, 0.26, (0.14, 0.28)),
    "Суп": (180, 400, 0.12, 0.24, (0.10, 0.22)),
    "Горячее": (480, 820, 0.15, 0.28, (0.20, 0.36)),
    "Гарнир": (180, 380, 0.07, 0.15, (0.08, 0.15)),
    "Салат": (120, 300, 0.09, 0.20, (0.08, 0.16)),
    "Перекус": (90, 330, 0.08, 0.18, (0.08, 0.16)),
    "Напиток": (40, 180, 0.05, 0.12, (0.06, 0.14)),
}

# Explicit protein-rich dishes get a higher protein calorie fraction.
PROTEIN_RICH = {
    "Куриная грудка с рисом", "Рыба запечённая с овощами",
    "Котлеты из индейки с гречкой", "Творог с ягодами", "Омлет с сыром",
    "Бутерброд с индейкой", "Куриный бульон с лапшой",
    "Салат «Цезарь» с курицей", "Йогурт натуральный",
    "Протеиновый батончик", "Кефир", "Свинина с гречкой",
}


def generate(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    dish_id = 1
    for category, dishes in CATEGORIES.items():
        kcal_lo, kcal_hi, c_lo, c_hi, (p_lo, p_hi) = PARAMS[category]
        for name, vegetarian in dishes:
            target_kcal = rng.uniform(kcal_lo, kcal_hi)
            if name in PROTEIN_RICH:
                protein_frac = rng.uniform(0.27, 0.40)
            else:
                protein_frac = rng.uniform(p_lo, p_hi)
            fat_frac = rng.uniform(0.18, 0.38)
            if protein_frac + fat_frac > 0.72:
                fat_frac = 0.72 - protein_frac
            carb_frac = 1.0 - protein_frac - fat_frac

            protein = protein_frac * target_kcal / 4.0
            fat = fat_frac * target_kcal / 9.0
            carbs = carb_frac * target_kcal / 4.0
            # round macros, then recompute energy for internal consistency
            protein = round(float(protein), 1)
            fat = round(float(fat), 1)
            carbs = round(float(carbs), 1)
            kcal = round(4.0 * protein + 9.0 * fat + 4.0 * carbs, 1)

            cost_per_kcal = rng.uniform(c_lo, c_hi)
            cost = kcal * cost_per_kcal * rng.uniform(0.85, 1.15)
            cost = round(max(15.0, float(cost)), 1)

            rows.append({
                "id": dish_id,
                "name": name,
                "category": category,
                "kcal": kcal,
                "protein": protein,
                "fat": fat,
                "carbs": carbs,
                "cost": cost,
                "vegetarian": vegetarian,
            })
            dish_id += 1
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate lab2 dishes.csv")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    df = generate(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(df)} dishes to {out}")
    print(df.groupby("category").agg(n=("id", "size"), kcal=("kcal", "mean"),
                                     protein=("protein", "mean"), cost=("cost", "mean")).round(1))
    print(f"Vegetarian: {int(df.vegetarian.sum())}/{len(df)}; "
          f"kcal range {df.kcal.min():.0f}-{df.kcal.max():.0f}; "
          f"cost range {df.cost.min():.1f}-{df.cost.max():.1f}")


if __name__ == "__main__":
    main()
