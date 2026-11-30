# ABOUTME: Tests for the GPU benchmark scaffold
# ABOUTME: Pins the fail-fast behaviour until the sweep is implemented
"""Tests for mdfactory.performance.gpu_benchmark."""

import pytest

from mdfactory.performance.benchmark import BenchmarkError
from mdfactory.performance.gpu_benchmark import run_gpu_sweep


def test_gpu_sweep_refuses_to_run_until_implemented():
    with pytest.raises(BenchmarkError):
        run_gpu_sweep()
