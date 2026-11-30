# ABOUTME: Tests for the pieces shared by the CPU and GPU benchmarks
# ABOUTME: Covers log parsing, default sweeps, pinning, inputs and the campaign config writer
"""Tests for mdfactory.performance.benchmark."""

from pathlib import Path

import pytest
import yaml

from mdfactory.orchestration.config import ExecutorConfig, SlurmExecutorConfig
from mdfactory.orchestration.environment import EnvironmentConfig
from mdfactory.performance.benchmark import (
    BenchmarkError,
    check_inputs,
    doublings,
    is_gpu_config,
    mdrun_time_box,
    parse_ns_per_day,
    pinned,
    production_ns,
    write_campaign_config,
)

MDRUN_LOG_TAIL = """
                 (ns/day)    (hour/ns)
Performance:       57.600        0.417
Finished mdrun on rank 0
"""

GLOBAL_ENV = EnvironmentConfig(modules=["gromacs/2026"], extra_init="source /opt/gmx.sh")


def _equilibrated(sim_dir: Path) -> Path:
    for name in ("md.mdp", "npt.gro", "npt.cpt", "topology.top"):
        (sim_dir / name).write_text("nsteps = 50000000\ndt = 0.002\n")
    return sim_dir


def _write(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def _slurm(**fields) -> dict:
    return {"provider": "slurm", "account": "chem", "partition": "p", **fields}


def test_performance_is_read_from_the_last_performance_line():
    assert parse_ns_per_day("Performance: 1.0 2.0\n" + MDRUN_LOG_TAIL) == 57.6


def test_a_log_without_performance_line_yields_no_throughput():
    assert parse_ns_per_day("Fatal error: something broke\n") is None


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(1, [1]), (8, [1, 2, 4, 8]), (48, [1, 2, 4, 8, 16, 32, 48]), (64, [1, 2, 4, 8, 16, 32, 64])],
)
def test_default_sweep_doubles_up_to_the_configured_node_size(limit, expected):
    assert doublings(limit) == expected


def test_trials_are_time_boxed_and_timed_over_their_second_half():
    assert mdrun_time_box(6.0) == "-nsteps -1 -maxh 0.1000 -resethway -noconfout"


def test_a_pinned_command_confines_the_script_to_the_given_cores():
    assert pinned([4, 5], "gmx mdrun") == ["taskset", "-c", "4,5", "bash", "-c", "gmx mdrun"]


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (ExecutorConfig(), False),
        (SlurmExecutorConfig(**_slurm()), False),
        (SlurmExecutorConfig(**_slurm(gres="gpu:2")), True),
        (SlurmExecutorConfig(**_slurm(stage_overrides={"Production": {"gres": "gpu:1"}})), True),
    ],
    ids=["local", "cpu", "gpu", "gpu-production-only"],
)
def test_the_production_stage_decides_whether_a_config_is_a_gpu_config(config, expected):
    assert is_gpu_config(config) is expected


def test_inputs_need_an_equilibrated_system(tmp_path):
    with pytest.raises(BenchmarkError, match="npt.cpt"):
        check_inputs(tmp_path, SlurmExecutorConfig(**_slurm()), [1, 2], 5.0)


@pytest.mark.parametrize(("counts", "minutes"), [([], 5.0), ([0, 2], 5.0), ([1], 0.0)])
def test_inputs_need_positive_counts_and_minutes(tmp_path, counts, minutes):
    with pytest.raises(BenchmarkError):
        check_inputs(_equilibrated(tmp_path), SlurmExecutorConfig(**_slurm()), counts, minutes)


def test_inputs_need_a_slurm_config(tmp_path):
    with pytest.raises(BenchmarkError):
        check_inputs(_equilibrated(tmp_path), ExecutorConfig(), [1], 5.0)


def test_production_length_comes_from_the_production_mdp(tmp_path):
    assert production_ns(_equilibrated(tmp_path)) == 100.0


def test_campaign_config_never_overwrites_the_input(tmp_path):
    slurm = _write(tmp_path / "in.yaml", _slurm())
    with pytest.raises(BenchmarkError):
        write_campaign_config(slurm, {}, slurm, "")


def test_campaign_config_keeps_non_cpu_stage_overrides(tmp_path):
    overrides = {"EM": {"cpus_per_node": 4, "gmx_binary": "gmx"}, "NVT": {"cpus_per_node": 2}}
    slurm = _write(tmp_path / "in.yaml", _slurm(stage_overrides=overrides))
    out = write_campaign_config(slurm, {"cpus_per_node": 16}, tmp_path / "out.yaml", "# h\n")

    config = ExecutorConfig.from_yaml(out)
    assert config.stage_overrides == {"EM": {"gmx_binary": "gmx"}}
    assert out.read_text().startswith("# h\n")


def test_campaign_init_runs_before_the_users_own_init(tmp_path):
    env = {"modules": ["gromacs/2026"], "extra_init": "source /opt/gmx.sh"}
    slurm = _write(tmp_path / "in.yaml", _slurm(environment=env))
    out = write_campaign_config(slurm, {}, tmp_path / "out.yaml", "", extra_init="start-mps")

    environment = ExecutorConfig.from_yaml(out).environment
    assert environment.modules == ["gromacs/2026"]
    assert environment.extra_init == "start-mps; source /opt/gmx.sh"


def test_campaign_init_keeps_the_global_environment_a_config_relied_on(tmp_path, monkeypatch):
    monkeypatch.setattr(EnvironmentConfig, "load_global", classmethod(lambda cls: GLOBAL_ENV))
    slurm = _write(tmp_path / "in.yaml", _slurm())
    out = write_campaign_config(slurm, {}, tmp_path / "out.yaml", "", extra_init="start-mps")

    environment = ExecutorConfig.from_yaml(out).environment
    assert environment.modules == ["gromacs/2026"]
    assert environment.extra_init == "start-mps; source /opt/gmx.sh"


def test_a_config_without_campaign_init_keeps_using_the_global_environment(tmp_path):
    slurm = _write(tmp_path / "in.yaml", _slurm())
    out = write_campaign_config(slurm, {"cpus_per_node": 8}, tmp_path / "out.yaml", "")
    assert "environment" not in yaml.safe_load(out.read_text())
