# ABOUTME: Tests for the pieces shared by the CPU and GPU benchmarks
# ABOUTME: Covers log parsing, pinned runs, inputs, allocation and the campaign config writer
"""Tests for mdfactory.performance.benchmark."""

import os
from pathlib import Path

import pytest
import yaml

from mdfactory.orchestration.config import ExecutorConfig, SlurmExecutorConfig
from mdfactory.orchestration.environment import EnvironmentConfig
from mdfactory.performance.benchmark import (
    BenchmarkError,
    build_tpr,
    check_inputs,
    is_gpu_config,
    mdrun_time_box,
    parse_ns_per_day,
    production_ns,
    run_pinned,
    sweep_allocation,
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


def test_trials_are_time_boxed_and_timed_over_their_second_half():
    assert mdrun_time_box(6.0) == "-nsteps -1 -maxh 0.1000 -resethway -noconfout"


class _Process:
    """Stand-in for subprocess.Popen that writes the run's log and records its command."""

    commands: list = []

    def __init__(self, command, stdout, stderr):
        _Process.commands.append(command)
        trial_dir = Path(stdout.name).parent
        if trial_dir.name != "silent":
            (trial_dir / "bench.log").write_text(MDRUN_LOG_TAIL)

    def wait(self):
        return 0


def test_runs_start_together_each_pinned_to_its_cores(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(4)), raising=False)
    monkeypatch.setattr("mdfactory.performance.benchmark.subprocess.Popen", _Process)
    _Process.commands = []
    runs = []
    for name in ("a", "silent"):
        (tmp_path / name).mkdir()
        runs.append((tmp_path / name, f"run {name}", [0, 1] if name == "a" else [2, 3]))

    assert run_pinned(runs) == [57.6, None]
    assert _Process.commands == [
        ["taskset", "-c", "0,1", "bash", "-c", "run a"],
        ["taskset", "-c", "2,3", "bash", "-c", "run silent"],
    ]
    assert (tmp_path / "a" / "mdrun.out").exists()


def test_runs_on_cores_outside_the_node_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    with pytest.raises(BenchmarkError):
        run_pinned([(tmp_path, "run", [1, 2])])


def test_a_sweep_allocation_is_one_worker_on_one_node_for_every_trial():
    config = SlurmExecutorConfig(
        **_slurm(nodes=4, max_blocks=8, gmx_binary="gmx", walltime="24h", exclusive=True)
    )
    allocation = sweep_allocation(config, 4, 5.0, cpus_per_node=8)
    assert (allocation.nodes, allocation.max_blocks, allocation.max_workers_per_node) == (1, 1, 1)
    assert (allocation.cpus_per_node, allocation.walltime) == (8, "00:38:00")
    assert (allocation.gmx_binary, allocation.exclusive, allocation.retries) == ("gmx", True, 0)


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


def test_tpr_build_passes_an_empty_dependency_list_to_parsl(tmp_path, monkeypatch):
    captured = {}

    class Done:
        def result(self):
            return None

    def app():
        def run(**kwargs):
            captured.update(kwargs)
            return Done()

        return run

    monkeypatch.setattr("mdfactory.orchestration.apps.get_grompp_app", app)
    sim = tmp_path / "sim"
    sim.mkdir()
    _equilibrated(sim)
    root = sim / ".benchmark"
    root.mkdir()
    build_tpr(sim, root)

    assert captured["inputs"] == []


def test_campaign_config_preserves_quotes_block_style_and_comments(tmp_path):
    text = """# keep me
provider: slurm
account: chem
walltime: "1h"
mem: "64G"
environment:
  extra_init: >-
    source /etc/a.sh;
    source /etc/b.sh;
    module load gromacs
cpu_affinity: none
"""
    slurm = tmp_path / "in.yaml"
    slurm.write_text(text)
    out = write_campaign_config(
        slurm, {"cpus_per_node": 8}, tmp_path / "out.yaml", "# header\n", "start-mps"
    )

    result = out.read_text()
    assert result.startswith("# header\n# keep me\n")
    assert 'walltime: "1h"' in result
    assert 'mem: "64G"' in result
    assert (
        "extra_init: >-\n"
        "    start-mps; source /etc/a.sh;\n"
        "    source /etc/b.sh;\n"
        "    module load gromacs\n"
    ) in result


def test_campaign_config_never_overwrites_the_input(tmp_path):
    slurm = _write(tmp_path / "in.yaml", _slurm())
    with pytest.raises(BenchmarkError):
        write_campaign_config(slurm, {}, slurm, "")


def test_campaign_config_keeps_non_production_stage_overrides(tmp_path):
    overrides = {"EM": {"cpus_per_node": 4, "gmx_binary": "gmx"}, "NVT": {"cpus_per_node": 2}}
    slurm = _write(tmp_path / "in.yaml", _slurm(stage_overrides=overrides))
    out = write_campaign_config(slurm, {"cpus_per_node": 16}, tmp_path / "out.yaml", "# h\n")

    config = ExecutorConfig.from_yaml(out)
    assert config.stage_overrides == overrides
    assert out.read_text().startswith("# h\n")


def test_non_production_cpu_overrides_keep_their_per_worker_count(tmp_path):
    from mdfactory.orchestration.stages import _extract_resource_hints

    overrides = {"EM": {"cpus_per_node": 4}}
    slurm = _write(tmp_path / "in.yaml", _slurm(stage_overrides=overrides))
    out = write_campaign_config(
        slurm,
        {"cpus_per_node": 32, "max_workers_per_node": 16},
        tmp_path / "out.yaml",
        "",
    )

    config = ExecutorConfig.from_yaml(out)
    assert config.stage_overrides == {"EM": {"cpus_per_node": 64}}
    assert _extract_resource_hints(config.get_stage_config("EM")).ntasks == 4


def test_production_cpu_override_is_replaced_by_the_benchmarked_count(tmp_path):
    overrides = {"Production": {"cpus_per_node": 4, "gres": "gpu:1"}}
    slurm = _write(tmp_path / "in.yaml", _slurm(gres="gpu:4", stage_overrides=overrides))
    out = write_campaign_config(
        slurm, {"cpus_per_node": 32, "gres": "gpu:1"}, tmp_path / "out.yaml", ""
    )

    assert ExecutorConfig.from_yaml(out).stage_overrides == {"Production": {"gres": "gpu:1"}}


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


def test_an_explicit_environment_does_not_load_the_global_one(tmp_path, monkeypatch):
    def fail():
        raise ValueError("global environment must not be read")

    monkeypatch.setattr("mdfactory.performance.benchmark._global_environment", fail)
    env = {"modules": ["gromacs/2026"], "extra_init": "source /opt/gmx.sh"}
    slurm = _write(tmp_path / "in.yaml", _slurm(environment=env))
    out = write_campaign_config(slurm, {}, tmp_path / "out.yaml", "", extra_init="start-mps")

    assert ExecutorConfig.from_yaml(out).environment.extra_init == "start-mps; source /opt/gmx.sh"


def test_a_config_without_campaign_init_keeps_using_the_global_environment(tmp_path):
    slurm = _write(tmp_path / "in.yaml", _slurm())
    out = write_campaign_config(slurm, {"cpus_per_node": 8}, tmp_path / "out.yaml", "")
    assert "environment" not in yaml.safe_load(out.read_text())
