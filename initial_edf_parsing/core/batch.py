"""Shared per-recording target resolution and sequential/parallel execution helpers."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Callable, Iterator, Sequence, TypeVar

from initial_edf_parsing.core.paths import DATA_DIR

T = TypeVar("T")
R = TypeVar("R")


def resolve_edf_names(
    files: Sequence[str] | None = None,
    default_edfs: Sequence[Path] | None = None,
) -> list[str]:
    """Normalizes explicit EDF filenames/stems or falls back to all EDFs in `DATA_DIR`."""
    if files:
        return [f if f.endswith(".edf") else f"{f}.edf" for f in files]
    paths = list(default_edfs) if default_edfs is not None else sorted(DATA_DIR.glob("*.edf"))
    return [p.name for p in paths]


def resolve_workers(workers: int | None = None, default_cap: int = 4) -> int:
    """Returns effective worker process count capped at `default_cap` when `workers` is None."""
    if workers is None:
        return min(default_cap, os.cpu_count() or 1)
    return max(1, int(workers))


def iter_parallel(
    worker_fn: Callable[[T], R],
    tasks: Sequence[T],
    workers: int | None = None,
    default_cap: int = 4,
) -> Iterator[R]:
    """Yields `worker_fn(task)` sequentially or via `ProcessPoolExecutor` in task order."""
    n_workers = resolve_workers(workers, default_cap=default_cap)
    if n_workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield worker_fn(task)
        return
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        yield from pool.map(worker_fn, tasks)


def run_parallel(
    worker_fn: Callable[[T], R],
    tasks: Sequence[T],
    workers: int | None = None,
    default_cap: int = 4,
) -> list[R]:
    """Runs `worker_fn` across `tasks` and returns all results as a list."""
    return list(iter_parallel(worker_fn, tasks, workers=workers, default_cap=default_cap))
