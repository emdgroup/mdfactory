# ABOUTME: Single-node GPU throughput benchmark (scaffold; see the PR plan)
# ABOUTME: Will sweep simulations per GPU and write a campaign config like the CPU benchmark
"""Single-node GPU throughput benchmark.

Planned: run N copies of one system's production mdrun concurrently on one
GPU (with CUDA MPS) for N in a doubling sweep, and recommend the N with the
best aggregate ns/day that keeps per-simulation throughput above a floor.
Nothing here runs yet; the CPU benchmark lives in
:mod:`mdfactory.performance.benchmark`.
"""

from __future__ import annotations

from mdfactory.performance.benchmark import BenchmarkError

#: Simulations per GPU swept by default: one alone, then doublings.
DEFAULT_SIMS_PER_GPU: tuple[int, ...] = (1, 2, 4, 8, 16)


def run_gpu_sweep(*args: object, **kwargs: object) -> None:
    """Refuse to run until the GPU sweep is implemented."""
    raise BenchmarkError("The GPU benchmark is not implemented yet.")
