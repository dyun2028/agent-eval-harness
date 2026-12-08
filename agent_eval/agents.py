"""Agent interface plus two simulated agents used to exercise the harness.

The simulated agents do NOT call a language model. They draw from a fixed pool of
hand-written candidate solutions (some correct, some subtly wrong) using a seeded
RNG, which makes the harness testable offline and deterministic. To evaluate a real
agent, implement the `Agent` protocol (see README) and pass it to `evaluate`.
"""

from __future__ import annotations

import random
from typing import Protocol

from .tasks import Task


class Agent(Protocol):
    name: str

    async def solve(self, task: Task, attempt: int, feedback: str | None = None) -> str:
        """Return Python source defining the function the task asks for."""


# (correct solution, plausible-but-wrong solution) per task.
_CANDIDATES: dict[str, tuple[str, str]] = {
    "is_palindrome": (
        "def is_palindrome(s):\n"
        "    t = [c.lower() for c in s if c.isalnum()]\n"
        "    return t == t[::-1]\n",
        "def is_palindrome(s):\n    return s == s[::-1]\n",
    ),
    "fib": (
        "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",  # correct but exponential
    ),
    "merge_intervals": (
        "def merge_intervals(xs):\n"
        "    out = []\n"
        "    for s, e in sorted(xs):\n"
        "        if out and s <= out[-1][1]:\n"
        "            out[-1][1] = max(out[-1][1], e)\n"
        "        else:\n"
        "            out.append([s, e])\n"
        "    return out\n",
        "def merge_intervals(xs):\n"
        "    out = []\n"
        "    for s, e in sorted(xs):\n"
        "        if out and s < out[-1][1]:\n"  # off-by-one: touching intervals not merged
        "            out[-1][1] = max(out[-1][1], e)\n"
        "        else:\n"
        "            out.append([s, e])\n"
        "    return out\n",
    ),
    "two_sum": (
        "def two_sum(nums, target):\n"
        "    seen = {}\n"
        "    for j, x in enumerate(nums):\n"
        "        if target - x in seen:\n"
        "            return (seen[target - x], j)\n"
        "        seen[x] = j\n",
        "def two_sum(nums, target):\n"
        "    for i in range(len(nums)):\n"
        "        for j in range(len(nums)):\n"
        "            if nums[i] + nums[j] == target:\n"  # can reuse the same element
        "                return (i, j)\n",
    ),
}


class NoisyAgent:
    """Answers correctly with probability `skill`, independently on every attempt."""

    def __init__(self, skill: float = 0.6, seed: int = 0, name: str = "noisy"):
        self.skill = skill
        self.name = name
        self._seed = seed

    async def solve(self, task: Task, attempt: int, feedback: str | None = None) -> str:
        rng = random.Random(f"{self._seed}:{task.task_id}:{attempt}")
        good, bad = _CANDIDATES[task.task_id]
        return good if rng.random() < self.skill else bad


class SelfCorrectingAgent(NoisyAgent):
    """Like NoisyAgent, but a failed attempt's feedback raises its next-try skill."""

    def __init__(self, skill: float = 0.5, boost: float = 0.4, seed: int = 0):
        super().__init__(skill, seed, name="self-correcting")
        self.boost = boost

    async def solve(self, task: Task, attempt: int, feedback: str | None = None) -> str:
        rng = random.Random(f"{self._seed}:{task.task_id}:{attempt}")
        good, bad = _CANDIDATES[task.task_id]
        p = min(1.0, self.skill + (self.boost if feedback else 0.0))
        return good if rng.random() < p else bad
