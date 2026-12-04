"""Дешёвый детерминированный симулятор пошагового боя для настройки игрового ИИ.

ИИ управляет одним героем и сражается с одним из трёх скриптовых противников.
Параметры политики — вещественный вектор из 8 чисел в [0, 1]:

    0 aggression      — вес атакующих действий;
    1 defense         — вес защиты;
    2 heal_threshold  — порог HP, ниже которого лечение становится выгодным;
    3 resource_greed  — вес накопления энергии;
    4 risk            — склонность к тяжёлой атаке и риску;
    5 energy_saving   — штраф за расход энергии;
    6 adaptability    — штраф за повторение действия (разнообразие);
    7 planning        — глубина планирования: число оцениваемых действий
                        на одно решение (прокси времени решения).

Критерии (все минимизируются):
    f1 = -доля побед;
    f2 = среднее число оценённых действий на решение (прокси времени);
    f3 = -нормированная энтропия распределения действий.
"""

from __future__ import annotations

import numpy as np

ACTIONS = ["attack", "heavy", "defend", "heal", "gather"]
ACTION_LABELS = {
    "attack": "атака",
    "heavy": "тяжёлая атака",
    "defend": "защита",
    "heal": "лечение",
    "gather": "сбор энергии",
}
N_ACTIONS = len(ACTIONS)

PARAM_NAMES = [
    "aggression", "defense", "heal_threshold", "resource_greed",
    "risk", "energy_saving", "adaptability", "planning",
]
PARAM_LABELS = {
    "aggression": "агрессивность",
    "defense": "защита",
    "heal_threshold": "порог лечения",
    "resource_greed": "сбор ресурсов",
    "risk": "риск",
    "energy_saving": "экономия энергии",
    "adaptability": "адаптивность",
    "planning": "планирование",
}
OPPONENTS = ["aggressive", "defensive", "adaptive"]
OPPONENT_LABELS = {
    "aggressive": "агрессивный",
    "defensive": "защитный",
    "adaptive": "адаптивный",
}

N_PARAMS = len(PARAM_NAMES)
MAX_TURNS = 24
EVALUATION_MATCHES_PER_OPPONENT = 8


def _choose_action(params: np.ndarray, state: tuple[float, float, float, float, int],
                   last_action: int | None, rng: np.random.Generator, n_candidates: int) -> int:
    ag, de, ht, rg, risk, es, adapt, _ = params
    hp, energy, enemy_hp, enemy_energy, _turn = state
    hp_frac = hp / 100.0
    enemy_hp_frac = enemy_hp / 100.0
    energy_frac = energy / 100.0
    threat = 1.0 - hp_frac
    base = np.empty(N_ACTIONS)
    base[0] = (0.60 * ag + 0.30 * risk * (1.0 - enemy_hp_frac)
               + 0.15 * (1.0 - es) - 0.20 * es * (12.0 / 40.0))
    base[1] = (0.80 * ag * risk + 0.40 * risk * (1.0 - enemy_hp_frac)
               - 0.40 * es * (30.0 / 40.0) - 0.10)
    base[2] = 0.70 * de * (0.4 + threat) + 0.15 * (1.0 - ag)
    heal_threshold = 0.15 + 0.55 * ht
    if hp_frac < heal_threshold:
        base[3] = 1.20 * (heal_threshold - hp_frac) * 2.0 + 0.30 * de
    else:
        base[3] = -1.50 + 0.20 * de
    base[4] = 0.80 * rg * (1.0 - energy_frac) + 0.25 * (1.0 - ag) - 0.10
    if last_action is not None:
        base[last_action] -= adapt * 0.60
        base += adapt * 0.08
    if n_candidates <= 1:
        scores = base + rng.normal(0.0, 0.25, N_ACTIONS)
    else:
        scores = base[None, :] + rng.normal(0.0, 0.25, (n_candidates, N_ACTIONS))
        scores = scores.max(axis=0)
    return int(np.argmax(scores))


def simulate(params: np.ndarray, opponent: str, seed: int,
             max_turns: int = MAX_TURNS) -> dict:
    """Run one match. Returns winner score, action list and decision cost."""
    params = np.asarray(params, dtype=float)
    rng = np.random.default_rng(seed)
    ai_hp, ai_energy = 100.0, 70.0
    enemy_hp, enemy_energy = 100.0, 70.0
    last_action = None
    actions: list[int] = []
    decision_cost = 0.0
    n_decisions = 0
    n_candidates = 1 + int(round(15.0 * float(params[7])))
    for turn in range(max_turns):
        action = _choose_action(params, (ai_hp, ai_energy, enemy_hp, enemy_energy, turn),
                                last_action, rng, n_candidates)
        actions.append(action)
        decision_cost += n_candidates
        n_decisions += 1
        block = 0.0
        if action == 0:  # attack
            if ai_energy >= 12:
                ai_energy -= 12
                damage = 10.0 * rng.uniform(0.85, 1.15)
            else:
                damage = 4.0 * rng.uniform(0.85, 1.15)
            enemy_hp -= damage
        elif action == 1:  # heavy attack
            if ai_energy >= 30:
                ai_energy -= 30
                damage = 22.0 * rng.uniform(0.85, 1.15)
            else:
                damage = 6.0 * rng.uniform(0.85, 1.15)
            enemy_hp -= damage
        elif action == 2:  # defend
            ai_energy = min(100.0, ai_energy + 8.0)
            block = 0.6
        elif action == 3:  # heal
            if ai_energy >= 25:
                ai_energy -= 25
                ai_hp = min(100.0, ai_hp + 18.0)
            else:
                ai_hp = min(100.0, ai_hp + 4.0)
        else:  # gather
            ai_energy = min(100.0, ai_energy + 20.0)
        last_action = action
        if enemy_hp <= 0:
            break

        # --- scripted opponent -------------------------------------------
        if opponent == "aggressive":
            if enemy_hp < 25 and enemy_energy >= 25:
                enemy_action = 3
            elif enemy_energy >= 12:
                enemy_action = 0
            else:
                enemy_action = 4
        elif opponent == "defensive":
            if enemy_hp < 35 and enemy_energy >= 25:
                enemy_action = 3
            elif turn % 3 == 0:
                enemy_action = 2
            elif enemy_energy >= 12:
                enemy_action = 0
            else:
                enemy_action = 4
        else:  # adaptive
            if ai_hp < 35 and enemy_energy >= 30:
                enemy_action = 1
            elif enemy_hp < 40 and enemy_energy >= 25:
                enemy_action = 3
            elif enemy_energy < 20:
                enemy_action = 4
            elif enemy_energy >= 12:
                enemy_action = 0
            else:
                enemy_action = 4

        if enemy_action == 0:
            if enemy_energy >= 12:
                enemy_energy -= 12
                damage = 10.0 * rng.uniform(0.85, 1.15)
            else:
                damage = 3.0 * rng.uniform(0.85, 1.15)
            ai_hp -= damage * (1.0 - block)
        elif enemy_action == 1:
            if enemy_energy >= 30:
                enemy_energy -= 30
                damage = 20.0 * rng.uniform(0.85, 1.15)
            else:
                damage = 5.0 * rng.uniform(0.85, 1.15)
            ai_hp -= damage * (1.0 - block)
        elif enemy_action == 2:
            enemy_energy = min(100.0, enemy_energy + 8.0)
        elif enemy_action == 3:
            if enemy_energy >= 25:
                enemy_energy -= 25
                enemy_hp = min(100.0, enemy_hp + 16.0)
        else:
            enemy_energy = min(100.0, enemy_energy + 18.0)

        ai_energy = min(100.0, ai_energy + 2.0)
        enemy_energy = min(100.0, enemy_energy + 2.0)
        ai_hp = max(0.0, ai_hp)
        enemy_hp = max(0.0, enemy_hp)
        if ai_hp <= 0:
            break

    if enemy_hp <= 0 and ai_hp > 0:
        win = 1.0
    elif ai_hp <= 0 and enemy_hp > 0:
        win = 0.0
    else:
        # neither side knocked out: draw (no win by HP comparison)
        win = 0.5
    mean_cost = decision_cost / max(1, n_decisions)
    return {
        "win": win,
        "actions": actions,
        "mean_decision_cost": float(mean_cost),
        "n_decisions": n_decisions,
        "ai_hp": ai_hp,
        "enemy_hp": enemy_hp,
        "turns": turn + 1,
    }


def evaluate_policy(params: np.ndarray, eval_seed: int = 12345,
                    matches_per_opponent: int = EVALUATION_MATCHES_PER_OPPONENT) -> dict:
    """Evaluate one policy on 3 opponents x matches_per_opponent matches."""
    wins = []
    costs = []
    all_actions: list[int] = []
    per_opponent = {}
    for opp_idx, opponent in enumerate(OPPONENTS):
        opp_wins = []
        for k in range(matches_per_opponent):
            seed = eval_seed + 1000 * opp_idx + 37 * k
            result = simulate(params, opponent, seed)
            wins.append(result["win"])
            opp_wins.append(result["win"])
            costs.append(result["mean_decision_cost"])
            all_actions.extend(result["actions"])
        per_opponent[opponent] = float(np.mean(opp_wins))
    win_rate = float(np.mean(wins))
    mean_time = float(np.mean(costs))
    counts = np.bincount(np.array(all_actions, dtype=int), minlength=N_ACTIONS).astype(float)
    probs = counts / counts.sum()
    entropy = -float(np.sum(probs[probs > 0] * np.log(probs[probs > 0])))
    diversity = entropy / np.log(N_ACTIONS)
    return {
        "win_rate": win_rate,
        "mean_time": mean_time,
        "diversity": float(diversity),
        "entropy": entropy,
        "n_decisions": len(all_actions),
        "action_counts": counts.tolist(),
        "action_probs": probs.tolist(),
        "per_opponent": per_opponent,
        "objectives": (-win_rate, mean_time, -diversity),
    }


def parameter_dict(params: np.ndarray) -> dict:
    return {name: float(value) for name, value in zip(PARAM_NAMES, params)}


def describe_policy(params: np.ndarray) -> str:
    """Short human-readable archetype description based on parameters."""
    d = parameter_dict(params)
    tags = []
    if d["aggression"] >= 0.65:
        tags.append("агрессивный")
    if d["defense"] >= 0.6:
        tags.append("защитный")
    if d["planning"] <= 0.1:
        tags.append("быстрый")
    elif d["planning"] >= 0.6:
        tags.append("глубоко планирующий")
    if d["adaptability"] >= 0.6:
        tags.append("адаптивный")
    if d["resource_greed"] >= 0.6:
        tags.append("энергонезависимый")
    if not tags:
        tags.append("сбалансированный")
    return ", ".join(tags)
