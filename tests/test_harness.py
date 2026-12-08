import asyncio
import math

import pytest

from agent_eval import builtin_tasks, evaluate, flakiness, pass_at_k, run_in_sandbox, wilson_interval
from agent_eval.agents import NoisyAgent, SelfCorrectingAgent


def test_pass_at_k_known_values():
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 5) == 1.0
    assert math.isclose(pass_at_k(10, 5, 1), 0.5)
    # 1 - C(8,2)/C(10,2) = 1 - 28/45
    assert math.isclose(pass_at_k(10, 2, 2), 1 - 28 / 45)


def test_pass_at_k_monotonic_in_k():
    vals = [pass_at_k(20, 6, k) for k in range(1, 21)]
    assert vals == sorted(vals)


def test_pass_at_k_rejects_bad_args():
    with pytest.raises(ValueError):
        pass_at_k(5, 2, 6)


def test_wilson_interval_contains_rate_and_shrinks():
    lo1, hi1 = wilson_interval(5, 10)
    lo2, hi2 = wilson_interval(50, 100)
    assert lo1 < 0.5 < hi1
    assert (hi2 - lo2) < (hi1 - lo1)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_flakiness_extremes():
    assert flakiness([True] * 5) == 0.0
    assert flakiness([False] * 5) == 0.0
    assert flakiness([True, False] * 5) == 1.0


def test_sandbox_pass_fail_timeout():
    ok = asyncio.run(run_in_sandbox("def f():\n    return 1\n", "assert f() == 1\n"))
    bad = asyncio.run(run_in_sandbox("def f():\n    return 2\n", "assert f() == 1\n"))
    hang = asyncio.run(run_in_sandbox("while True: pass\n", "", timeout=1.0))
    assert ok.passed and not bad.passed
    assert "AssertionError" in bad.stderr
    assert hang.timed_out and not hang.passed


def test_sandbox_environment_is_empty():
    res = asyncio.run(
        run_in_sandbox("import os\n", "import os\nassert 'HOME' not in os.environ\n")
    )
    assert res.passed


def test_perfect_agent_passes_everything():
    reports = asyncio.run(evaluate(NoisyAgent(skill=1.0), builtin_tasks(), n_samples=3))
    assert all(r.c == r.n == 3 for r in reports)


def test_hopeless_agent_fails_everything():
    reports = asyncio.run(evaluate(NoisyAgent(skill=0.0), builtin_tasks(), n_samples=3))
    # "fib" has a slow-but-correct fallback; the wrong candidates for the rest fail tests.
    by_id = {r.task_id: r for r in reports}
    assert by_id["is_palindrome"].c == 0
    assert by_id["merge_intervals"].c == 0
    assert by_id["two_sum"].c == 0


def test_runs_are_reproducible():
    a = asyncio.run(evaluate(NoisyAgent(0.5, seed=7), builtin_tasks(), n_samples=6))
    b = asyncio.run(evaluate(NoisyAgent(0.5, seed=7), builtin_tasks(), n_samples=6))
    assert [r.outcomes for r in a] == [r.outcomes for r in b]


def test_feedback_retries_help_self_correcting_agent():
    base = asyncio.run(
        evaluate(SelfCorrectingAgent(skill=0.3, boost=0.6, seed=1), builtin_tasks(), 20, retries=0)
    )
    retry = asyncio.run(
        evaluate(SelfCorrectingAgent(skill=0.3, boost=0.6, seed=1), builtin_tasks(), 20, retries=2)
    )
    assert sum(r.c for r in retry) > sum(r.c for r in base)
