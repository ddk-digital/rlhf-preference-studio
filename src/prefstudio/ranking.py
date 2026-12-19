"""Model leaderboard from pairwise human preferences, using the Bradley-Terry model.

P(i beats j) = p_i / (p_i + p_j). Strengths are fitted with Hunter's (2004) MM algorithm;
ties count as half a win for each side. Scores are reported on an Elo-like scale
(400 * log10 strength, centred at 1000) with bootstrap confidence intervals.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict


def fit_bradley_terry(comparisons: list[tuple[str, str, float]], *, iters: int = 1000, tol: float = 1e-9,
                      prior: float = 0.5) -> dict[str, float]:
    """comparisons: (model_i, model_j, outcome) with outcome 1 = i wins, 0 = j wins, 0.5 = tie.

    `prior` adds a virtual tie between every pair of models that met, which keeps strengths finite
    when a model wins or loses every comparison.
    """
    wins: dict[str, float] = defaultdict(float)
    games: dict[tuple[str, str], float] = defaultdict(float)
    models: set[str] = set()
    for i, j, s in comparisons:
        if i == j:
            continue
        models |= {i, j}
        wins[i] += s
        wins[j] += 1 - s
        games[tuple(sorted((i, j)))] += 1
    for (i, j) in list(games):
        wins[i] += prior / 2
        wins[j] += prior / 2
        games[(i, j)] += prior
    if not models:
        return {}
    p = {m: 1.0 for m in models}
    for _ in range(iters):
        new = {}
        for m in models:
            denom = sum(n / (p[m] + p[o]) for (a, b), n in games.items() for o in ((b,) if a == m else (a,) if b == m else ()))
            new[m] = wins[m] / denom if denom else p[m]
        g = math.exp(sum(math.log(v) for v in new.values()) / len(new))  # normalise geometric mean to 1
        new = {m: v / g for m, v in new.items()}
        delta = max(abs(new[m] - p[m]) for m in models)
        p = new
        if delta < tol:
            break
    return p


def to_elo(strengths: dict[str, float]) -> dict[str, float]:
    return {m: 1000 + 400 * math.log10(s) for m, s in strengths.items()}


def leaderboard(comparisons: list[tuple[str, str, float]], *, n_boot: int = 200, seed: int = 0) -> list[dict]:
    point = to_elo(fit_bradley_terry(comparisons))
    rng = random.Random(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        resample = [comparisons[rng.randrange(len(comparisons))] for _ in comparisons]
        for m, v in to_elo(fit_bradley_terry(resample, iters=200, tol=1e-6)).items():
            samples[m].append(v)
    rows = []
    for m, v in sorted(point.items(), key=lambda kv: -kv[1]):
        s = sorted(samples[m]) or [v]
        rows.append({"model": m, "elo": round(v, 1),
                     "ci95": [round(s[int(0.025 * (len(s) - 1))], 1), round(s[int(0.975 * (len(s) - 1))], 1)],
                     "comparisons": sum(1 for c in comparisons if m in c[:2])})
    return rows


def win_probability(strengths: dict[str, float], a: str, b: str) -> float:
    return strengths[a] / (strengths[a] + strengths[b])
