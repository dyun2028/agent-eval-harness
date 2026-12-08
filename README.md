# agent-eval-harness

A small Python framework for **evaluating non-deterministic coding agents**. A single
run of an agent on a benchmark hides how often it succeeds, so this harness draws
many samples per task, runs generated code in a sandbox, executes the samples
concurrently, and reports statistics that account for run-to-run variance.

Built in December 2026 as a personal project to learn agent-evaluation methodology.

## What it does

- **Sandboxed execution** (`sandbox.py`): each candidate solution runs in a fresh
  subprocess with a wall-clock timeout, CPU and memory rlimits, an empty
  environment and a temporary working directory.
  This is process-level isolation, not a security boundary; run it inside a
  container or VM for hostile code.
- **Concurrent runner** (`runner.py`): `asyncio` with a bounded semaphore evaluates
  `n` samples per task in parallel. Optional feedback retries pass the previous
  failure's stderr back to the agent (self-correction loop).
- **Statistics for non-deterministic behaviour** (`metrics.py`):
  - unbiased **pass@k** estimator (Chen et al., 2021)
  - **Wilson 95% confidence intervals** on pass rate
  - a **flakiness** score (4p(1-p)) that separates "always right/wrong" from "coin flip"
- **Hidden tests** (`tasks.py`): the agent sees only the prompt, never the tests.
- **Pluggable agents** (`agents.py`): implement the `Agent` protocol to evaluate your own.

## Important: the bundled agents are simulated

`NoisyAgent` and `SelfCorrectingAgent` do **not** call a language model. They pick from
a fixed pool of hand-written correct and subtly wrong solutions using a seeded RNG,
so the harness can be tested offline and reproducibly. They exist to validate the
harness and its statistics, not to say anything about real model quality.
To evaluate a real model, write an adapter:

```python
class MyAgent:
    name = "my-model"
    async def solve(self, task, attempt, feedback=None) -> str:
        return await call_my_model(task.prompt, feedback)  # returns Python source
```

## Usage

```bash
python -m pytest -q
python -m agent_eval.cli --agent noisy --skill 0.6 --samples 20 --seed 3
python -m agent_eval.cli --agent self-correcting --samples 20 --retries 2 --seed 3
```

Example output (simulated agent, 80 samples, 8 concurrent workers):

```
agent=noisy samples/task=20 retries=0
task                pass@1  pass@5          95% CI   flaky
is_palindrome         0.60    1.00     [0.39,0.78]    0.96
fib                   0.55    0.99     [0.34,0.74]    0.99
merge_intervals       0.65    1.00     [0.43,0.82]    0.91
two_sum               0.70    1.00     [0.48,0.85]    0.84
```

## Limitations and next steps

- Four toy tasks; the suite is easy to extend by adding `Task` entries.
- POSIX only (uses `resource` rlimits).
- Next: a real LLM adapter, a larger task set, GPU-aware performance tasks, and
  distributing samples across machines rather than local processes.

Requires Python 3.10+ and `pytest` for the tests. No other dependencies.
