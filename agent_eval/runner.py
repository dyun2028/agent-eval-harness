"""Concurrent evaluation: n samples per task, bounded parallelism, aggregate metrics."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Sequence

from .agents import Agent
from .metrics import flakiness, pass_at_k, wilson_interval
from .sandbox import run_in_sandbox
from .tasks import Task


@dataclass
class TaskReport:
    task_id: str
    outcomes: list[bool] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.outcomes)

    @property
    def c(self) -> int:
        return sum(self.outcomes)

    def pass_at(self, k: int) -> float:
        return pass_at_k(self.n, self.c, min(k, self.n))

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.c, self.n)

    @property
    def flaky(self) -> float:
        return flakiness(self.outcomes)


async def _one_sample(
    agent: Agent, task: Task, attempt: int, retries: int, sem: asyncio.Semaphore, timeout: float
) -> tuple[bool, float]:
    """One sample = up to `retries`+1 tries, feeding the last failure back to the agent."""
    async with sem:
        feedback: str | None = None
        total = 0.0
        # Offset attempt ids so every (sample, try) pair gets a distinct seed.
        for step in range(retries + 1):
            code = await agent.solve(task, attempt * (retries + 1) + step, feedback)
            res = await run_in_sandbox(code, task.tests, timeout=timeout)
            total += res.seconds
            if res.passed:
                return True, total
            feedback = (res.stderr or "timed out")[-500:]
        return False, total


async def evaluate(
    agent: Agent,
    tasks: Sequence[Task],
    n_samples: int = 10,
    concurrency: int = 8,
    retries: int = 0,
    timeout: float = 5.0,
) -> list[TaskReport]:
    sem = asyncio.Semaphore(concurrency)
    reports = {t.task_id: TaskReport(t.task_id) for t in tasks}

    async def run(task: Task, attempt: int):
        ok, secs = await _one_sample(agent, task, attempt, retries, sem, timeout)
        return task.task_id, ok, secs

    jobs = [run(t, i) for t in tasks for i in range(n_samples)]
    for task_id, ok, secs in await asyncio.gather(*jobs):
        reports[task_id].outcomes.append(ok)
        reports[task_id].seconds.append(secs)
    return [reports[t.task_id] for t in tasks]
