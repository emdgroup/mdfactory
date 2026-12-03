# ABOUTME: Tests for the single-node CPU scalability benchmark
# ABOUTME: Covers log parsing, efficiency, recommendation, frozen config and the CLI
"""Tests for mdfactory.performance.cpu_benchmark."""

import os
from pathlib import Path

import pytest

from mdfactory.cli import benchmark
from mdfactory.orchestration.config import ExecutorConfig, SlurmExecutorConfig
from mdfactory.performance.benchmark import BenchmarkError
from mdfactory.performance.cpu_benchmark import (
    Recommendation,
    Trial,
    _trial,
    campaign_fields,
    doublings,
    efficiencies,
    format_report,
    freeze_config,
    prepare_sweep,
    recommend,
    run_sweep,
    trial_script,
)

MDRUN_LOG_TAIL = """
               Core t (s)   Wall t (s)        (%)
       Time:     1200.000      150.000      800.0
                 (ns/day)    (hour/ns)
Performance:       57.600        0.417
Finished mdrun on rank 0
"""

# Synthetic scaling data: efficiency 1.0, 0.95, 0.85, 0.7.
SCALING = [(1, 10.0), (2, 19.0), (4, 34.0), (8, 56.0)]

SLURM_YAML = """\
provider: slurm
account: chem
partition: cpu
walltime: 24h
cpus_per_node: 12
stage_overrides:
  EM:
    cpus_per_node: 4
"""


def _trials(points=SCALING, node_cpus=64):
    return [Trial(cpus, ns, node_cpus) for cpus, ns in points]


def _equilibrated(sim_dir: Path) -> Path:
    for name in ("md.mdp", "npt.gro", "npt.cpt", "topology.top"):
        (sim_dir / name).write_text("nsteps = 50000000\ndt = 0.002\n")
    return sim_dir


def _slurm_config(**fields) -> SlurmExecutorConfig:
    return SlurmExecutorConfig(account="chem", partition="cpu", **fields)


def test_efficiency_is_relative_to_the_smallest_successful_count():
    eff = efficiencies(_trials([(1, None), (2, 20.0), (4, 30.0)]))
    assert eff == {2: 1.0, 4: 0.75}


def test_recommendation_is_the_highest_count_at_or_above_the_threshold():
    rec = recommend(_trials(), 0.75)
    assert (rec.cpus, rec.sims_per_node, rec.node_cpus) == (4, 16, 64)
    assert rec.efficiency == pytest.approx(0.85)


def test_a_lower_threshold_justifies_more_cores():
    assert recommend(_trials(), 0.7).cpus == 8


def test_a_sweep_without_any_throughput_cannot_recommend():
    with pytest.raises(BenchmarkError):
        recommend(_trials([(1, None), (2, None)]), 0.75)


def test_threshold_outside_unit_interval_is_rejected():
    with pytest.raises(BenchmarkError):
        recommend(_trials(), 75)


def test_packed_campaign_uses_exclusive_nodes_with_one_pinned_worker_per_simulation():
    rec = Recommendation(cpus=8, ns_per_day=56.0, efficiency=0.7, sims_per_node=8, node_cpus=64)
    assert campaign_fields(rec) == {
        "cpus_per_node": 64,
        "max_workers_per_node": 8,
        "cpu_affinity": "block",
        "exclusive": True,
    }


def test_a_node_sized_simulation_does_not_request_exclusive():
    rec = Recommendation(cpus=64, ns_per_day=90.0, efficiency=0.8, sims_per_node=1, node_cpus=64)
    assert "exclusive" not in campaign_fields(rec)


def test_report_lists_every_trial_and_the_recommendation():
    trials = _trials([*SCALING, (16, None)])
    report = format_report(trials, recommend(trials, 0.75), production_ns=100.0)
    assert "failed" in report
    assert (
        "Recommended: 4 CPUs per simulation (85% efficiency), 16 simulation(s) "
        "per configured 64-CPU node" in report
    )
    assert "~70.6 h per simulation" in report


def test_frozen_config_keeps_user_fields_and_loads_as_executor_config(tmp_path):
    slurm = tmp_path / "cpu.yaml"
    slurm.write_text(SLURM_YAML)
    out = freeze_config(
        slurm, recommend(_trials(), 0.75), tmp_path / "cpu.benchmark.yaml", tmp_path
    )

    config = ExecutorConfig.from_yaml(out)
    assert slurm.read_text() == SLURM_YAML
    assert (config.account, config.walltime) == ("chem", "24:00:00")
    assert (config.cpus_per_node, config.max_workers_per_node) == (64, 16)
    assert config.cpu_affinity == "block"
    assert config.stage_overrides == {"EM": {"cpus_per_node": 64}}


def test_sweep_runs_on_one_exclusive_node_sized_to_the_configured_node(tmp_path):
    allocation, counts = prepare_sweep(
        _equilibrated(tmp_path), _slurm_config(cpus_per_node=8), [8, 1, 4, 2], 5.0
    )
    assert counts == [1, 2, 4, 8]
    assert (allocation.nodes, allocation.cpus_per_node, allocation.exclusive) == (1, 8, True)
    assert (allocation.max_workers_per_node, allocation.max_blocks) == (1, 1)
    assert allocation.walltime == "00:38:00"


def test_an_explicit_sweep_does_not_shrink_the_campaign_node(tmp_path):
    allocation, counts = prepare_sweep(
        _equilibrated(tmp_path), _slurm_config(cpus_per_node=64), [1, 2, 4, 8], 5.0
    )
    assert counts == [1, 2, 4, 8]
    assert allocation.cpus_per_node == 64


def test_sweep_requires_an_equilibrated_system(tmp_path):
    with pytest.raises(BenchmarkError, match="npt.cpt"):
        prepare_sweep(tmp_path, _slurm_config(), [1, 2], 5.0)


@pytest.mark.parametrize(
    "config",
    [ExecutorConfig(), _slurm_config(gres="gpu:1")],
    ids=["local", "gpu"],
)
def test_sweep_requires_a_cpu_slurm_config(tmp_path, config):
    with pytest.raises(BenchmarkError):
        prepare_sweep(_equilibrated(tmp_path), config, [1, 2], 5.0)


def test_trial_runs_the_production_mdrun_cpu_only_and_time_boxed(tmp_path):
    script = trial_script(tmp_path, 8, "gmx", 6.0)
    assert "NTHR=8" in script
    assert (
        "gmx mdrun -deffnm bench -nt $NTHR -nsteps -1 -maxh 0.1000 -resethway -noconfout" in script
    )
    assert "-nb gpu" not in script


def test_trial_pins_mdrun_to_the_first_cores_and_reads_its_log(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
    calls = []

    class Process:
        def __init__(self, command, stdout, stderr):
            calls.append(command)
            (tmp_path / "bench.log").write_text(MDRUN_LOG_TAIL)

        def wait(self):
            return 0

    monkeypatch.setattr("mdfactory.performance.benchmark.subprocess.Popen", Process)

    assert _trial(str(tmp_path), 2, "gmx mdrun", 4) == Trial(2, 57.6, 4)
    assert calls == [["taskset", "-c", "0,1", "bash", "-c", "gmx mdrun"]]


def test_trial_reports_the_configured_node_size_not_an_exclusive_affinity(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)), raising=False)

    class Process:
        def __init__(self, command, stdout, stderr):
            (tmp_path / "bench.log").write_text(MDRUN_LOG_TAIL)

        def wait(self):
            return 0

    monkeypatch.setattr("mdfactory.performance.benchmark.subprocess.Popen", Process)
    assert _trial(str(tmp_path), 8, "gmx mdrun", 8) == Trial(8, 57.6, 8)


def test_trial_larger_than_the_node_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    with pytest.raises(BenchmarkError):
        _trial(str(tmp_path), 4, "true", 4)


def test_dry_run_writes_nothing(tmp_path):
    (tmp_path / "sim").mkdir()
    sim = _equilibrated(tmp_path / "sim")
    slurm = tmp_path / "cpu.yaml"
    slurm.write_text(SLURM_YAML)

    benchmark(sim, slurm, cpus=[1, 2], dry_run=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cpu.yaml", "sim"]


def test_cli_rejects_an_unequilibrated_system(tmp_path):
    slurm = tmp_path / "cpu.yaml"
    slurm.write_text(SLURM_YAML)
    with pytest.raises(SystemExit):
        benchmark(tmp_path, slurm)


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(1, [1]), (8, [1, 2, 4, 8]), (48, [1, 2, 4, 8, 16, 32, 48]), (64, [1, 2, 4, 8, 16, 32, 64])],
)
def test_default_sweep_doubles_up_to_the_configured_node_size(limit, expected):
    assert doublings(limit) == expected


def test_default_sweep_fits_the_configured_node(tmp_path):
    _, counts = prepare_sweep(_equilibrated(tmp_path), _slurm_config(cpus_per_node=48), None, 5.0)
    assert counts == [1, 2, 4, 8, 16, 32, 48]


def test_cli_rejects_a_local_config_with_a_clear_error(tmp_path):
    slurm = tmp_path / "local.yaml"
    slurm.write_text("provider: local\n")
    with pytest.raises(SystemExit):
        benchmark(_equilibrated(tmp_path), slurm)


def test_sweep_waits_for_each_trial_before_starting_the_next(tmp_path, monkeypatch):
    events = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Future:
        def __init__(self, cpus):
            self.cpus = cpus

        def result(self):
            events.append(("done", self.cpus))
            return Trial(self.cpus, 10.0, 8)

    def app(fn):
        def submit(trial_dir, cpus, script, node_cpus):
            events.append(("submit", cpus))
            return Future(cpus)

        return submit

    monkeypatch.setattr("parsl.python_app", app)
    monkeypatch.setattr("mdfactory.orchestration.session.parsl_session", lambda config: Session())
    monkeypatch.setattr("mdfactory.performance.cpu_benchmark.build_tpr", lambda sim, root: None)
    monkeypatch.setattr("mdfactory.performance.cpu_benchmark.trial_script", lambda *args: "run")

    allocation = _slurm_config(cpus_per_node=8, gmx_binary="gmx")
    trials = run_sweep(_equilibrated(tmp_path), allocation, [1, 2, 4], 1.0)

    assert [t.cpus for t in trials] == [1, 2, 4]
    assert events == [
        ("submit", 1),
        ("done", 1),
        ("submit", 2),
        ("done", 2),
        ("submit", 4),
        ("done", 4),
    ]
