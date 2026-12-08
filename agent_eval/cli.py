"""python -m agent_eval.cli --agent self-correcting --samples 20 --retries 2"""

from __future__ import annotations

import argparse
import asyncio
import time

from .agents import NoisyAgent, SelfCorrectingAgent
from .runner import evaluate
from .tasks import builtin_tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a simulated coding agent.")
    ap.add_argument("--agent", choices=["noisy", "self-correcting"], default="noisy")
    ap.add_argument("--skill", type=float, default=0.6)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    agent = (
        NoisyAgent(args.skill, args.seed)
        if args.agent == "noisy"
        else SelfCorrectingAgent(args.skill, seed=args.seed)
    )
    start = time.perf_counter()
    reports = asyncio.run(
        evaluate(agent, builtin_tasks(), args.samples, args.concurrency, args.retries)
    )
    wall = time.perf_counter() - start

    print(f"agent={agent.name} samples/task={args.samples} retries={args.retries}")
    print(f"{'task':<18}{'pass@1':>8}{'pass@5':>8}{'95% CI':>16}{'flaky':>8}")
    for r in reports:
        lo, hi = r.interval
        k5 = r.pass_at(5)
        print(f"{r.task_id:<18}{r.pass_at(1):>8.2f}{k5:>8.2f}{f'[{lo:.2f},{hi:.2f}]':>16}{r.flaky:>8.2f}")
    total = sum(r.n for r in reports)
    print(f"{total} samples in {wall:.2f}s ({total / wall:.1f} samples/s)")


if __name__ == "__main__":
    main()
