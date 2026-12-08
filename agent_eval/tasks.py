"""Benchmark tasks: a prompt plus hidden tests the agent never sees."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    task_id: str
    prompt: str
    tests: str  # appended to the candidate code; must exit non-zero on failure


def builtin_tasks() -> list[Task]:
    return [
        Task(
            "is_palindrome",
            "Write is_palindrome(s) ignoring case and non-alphanumeric characters.",
            "assert is_palindrome('A man, a plan, a canal: Panama')\n"
            "assert not is_palindrome('hello')\n"
            "assert is_palindrome('')\n",
        ),
        Task(
            "fib",
            "Write fib(n) returning the n-th Fibonacci number with fib(0)=0, fib(1)=1.",
            "assert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]\n"
            "assert fib(60) == 1548008755920\n",
        ),
        Task(
            "merge_intervals",
            "Write merge_intervals(xs) that merges overlapping [start, end] intervals.",
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([]) == []\n",
        ),
        Task(
            "two_sum",
            "Write two_sum(nums, target) returning indices i<j with nums[i]+nums[j]==target.",
            "assert two_sum([2,7,11,15], 9) == (0, 1)\n"
            "assert two_sum([3,2,4], 6) == (1, 2)\n",
        ),
    ]
