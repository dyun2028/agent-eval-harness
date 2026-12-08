"""Statistics for evaluating non-deterministic agents."""

from __future__ import annotations

import math
from typing import Sequence


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021).

    n: samples drawn per task, c: how many passed, k: budget.
    pass@k = 1 - C(n-c, k) / C(n, k), computed as a stable product.
    """
    if n < 1 or k < 1 or k > n or not 0 <= c <= n:
        raise ValueError(f"invalid arguments n={n} c={c} k={k}")
    if n - c < k:
        return 1.0
    prob_all_fail = 1.0
    for i in range(n - c + 1, n + 1):
        prob_all_fail *= 1.0 - k / i
    return 1.0 - prob_all_fail


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if trials <= 0:
        return (0.0, 1.0)
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def flakiness(outcomes: Sequence[bool]) -> float:
    """0 for always-pass/always-fail, 1 for a 50/50 coin flip.

    Defined as 4 * p * (1 - p), where p is the empirical pass rate. A flaky task
    is one where the agent sometimes passes and sometimes fails, which is exactly
    the behaviour a single-run benchmark hides.
    """
    if not outcomes:
        return 0.0
    p = sum(outcomes) / len(outcomes)
    return 4 * p * (1 - p)
