"""agent-eval-harness: a small framework for evaluating non-deterministic coding agents."""

from .metrics import pass_at_k, wilson_interval, flakiness
from .tasks import Task, builtin_tasks
from .sandbox import run_in_sandbox, SandboxResult
from .runner import evaluate, TaskReport

__all__ = [
    "pass_at_k",
    "wilson_interval",
    "flakiness",
    "Task",
    "builtin_tasks",
    "run_in_sandbox",
    "SandboxResult",
    "evaluate",
    "TaskReport",
]
