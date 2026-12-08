"""Run untrusted, agent-generated code in a separate process with limits.

This is process-level isolation (timeout, CPU/memory rlimits, empty environment,
temporary working directory). It is NOT a security boundary against a determined
attacker; for that, run the harness inside a container or VM.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SandboxResult:
    passed: bool
    stdout: str
    stderr: str
    timed_out: bool
    returncode: int
    seconds: float


def _limits(cpu_seconds: int, memory_mb: int):
    def apply() -> None:  # runs in the child before exec (POSIX only)
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        mem = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

    return apply


async def run_in_sandbox(
    code: str,
    test_code: str,
    timeout: float = 5.0,
    memory_mb: int = 512,
) -> SandboxResult:
    """Execute `code` followed by `test_code`; the run passes iff exit code is 0."""
    program = code + "\n\n" + test_code + "\n"
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as workdir:
        script = os.path.join(workdir, "candidate.py")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(program)
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            script,
            cwd=workdir,
            env={},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            preexec_fn=_limits(max(1, int(timeout) + 1), memory_mb),
        )
        timed_out = False
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            timed_out = True
            proc.kill()
            out, err = await proc.communicate()
    seconds = time.perf_counter() - start
    rc = proc.returncode if proc.returncode is not None else -1
    return SandboxResult(
        passed=(rc == 0 and not timed_out),
        stdout=out.decode(errors="replace")[-2000:],
        stderr=err.decode(errors="replace")[-2000:],
        timed_out=timed_out,
        returncode=rc,
        seconds=seconds,
    )
