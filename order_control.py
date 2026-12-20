"""Reorder the tail of each episode for a temporal-locality control.

For equal frame counts within a task, systems receive the same permutation.
The seed depends only on the task's public identifier. Consecutive frames may
coincidentally stay together. A one- or two-frame sequence cannot change.
"""
from random import Random
from codec import summarize_episode


def permuted_indices(n, task):
    if n < 1:
        return []
    order = list(range(1, n))
    Random(f"2026/{task}").shuffle(order)
    return [0, *order]


def summarize_permutation(task, paths, expected_sha256=None):
    paths = list(paths)
    order = permuted_indices(len(paths), task)
    checks = None
    if expected_sha256 is not None:
        checks = list(expected_sha256)
        if len(checks) != len(paths):
            raise ValueError("Wrong number of checksums")
        checks = [checks[i] for i in order]
    result = summarize_episode([paths[i] for i in order], checks)
    return dict(moved_frames=sum(i != j for i, j in enumerate(order)), **result)
