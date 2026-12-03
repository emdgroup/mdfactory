# ABOUTME: Tests for the single-node GPU sharing benchmark
# ABOUTME: Covers gres parsing, core slicing, the trial, recommendation, config and CLI
"""Tests for mdfactory.performance.gpu_benchmark."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

from mdfactory.cli import benchmark
from mdfactory.orchestration.config import ExecutorConfig
from mdfactory.performance.benchmark import BenchmarkError
from mdfactory.performance.gpu_benchmark import (
    MPS_ENV,
    MPS_START,
    GpuTrial,
    Sharing,
    _gpu_trial,
    campaign_fields,
    campaign_init,
    copy_script,
    core_slices,
    format_report,
    freeze_config,
    gpu_count,
    prepare_sweep,
    recommend,
)

MDRUN_LOG = """
                 (ns/day)    (hour/ns)
Performance:       47.000        0.510
Finished mdrun on rank 0
"""

GPU_YAML = """\
provider: slurm
account: chem
partition: gpu
walltime: 24h
cpus_per_node: 32
gres: gpu:4
environment:
  modules: [gromacs/2026]
  extra_init: source /opt/gmx.sh
stage_overrides:
  EM:
    cpus_per_node: 4
"""

# One GPU: 94% per copy at two, 80% at four, 40% at eight.
SHARING = [(1, 50.0), (2, 47.0), (4, 40.0), (8, 20.0)]


def _trials(points=SHARING, cpus=8):
    return [GpuTrial(sims, ns, cpus // sims) for sims, ns in points]


def _equilibrated(sim_dir: Path) -> Path:
    sim_dir.mkdir(exist_ok=True)
    for name in ("md.mdp", "npt.gro", "npt.cpt", "topology.top"):
        (sim_dir / name).write_text("nsteps = 50000000\ndt = 0.002\n")
    return sim_dir


def _config(tmp_path: Path, text: str = GPU_YAML) -> Path:
    path = tmp_path / "gpu.yaml"
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    ("gres", "expected"),
    [
        ("gpu", ("gpu", 1)),
        ("gpu:4", ("gpu", 4)),
        ("gpu:type", ("gpu:type", 1)),
        ("gpu:type:2", ("gpu:type", 2)),
    ],
)
def test_gpu_type_and_count_are_read_from_gres(gres, expected):
    assert gpu_count(gres) == expected


@pytest.mark.parametrize("gres", ["ssd:1", "gpu:1,ssd:1", "gpu:type:x", "gpu:a:b:2"])
def test_unreadable_gres_is_rejected(gres):
    with pytest.raises(BenchmarkError):
        gpu_count(gres)


@pytest.mark.parametrize(
    ("available", "sims", "expected"),
    [
        (list(range(8)), 2, [[0, 1, 2, 3], [4, 5, 6, 7]]),
        (list(range(10)), 4, [[0, 1], [2, 3], [4, 5], [6, 7]]),
        ([4, 5, 6], 1, [[4, 5, 6]]),
    ],
)
def test_cores_are_split_into_contiguous_equal_slices(available, sims, expected):
    assert core_slices(available, sims) == expected


def test_more_simulations_than_cores_is_rejected():
    with pytest.raises(BenchmarkError):
        core_slices([0, 1], 4)


def test_a_copy_runs_the_production_mdrun_on_its_visible_gpu(tmp_path):
    script = copy_script(tmp_path, 4, "gmx", 6.0, mps=False)
    assert "NTHR=4" in script
    assert "-nb gpu -pme gpu -nsteps -1 -maxh 0.1000 -resethway -noconfout" in script
    assert "gpu_id" not in script
    assert MPS_ENV not in script


def test_a_shared_copy_joins_the_trials_mps_daemon(tmp_path):
    assert copy_script(tmp_path, 4, "gmx", 6.0, mps=True).startswith(MPS_ENV + "\n")


def test_sweep_uses_one_gpu_and_its_share_of_the_jobs_cpus(tmp_path):
    config = ExecutorConfig.from_yaml(_config(tmp_path))
    allocation, counts, gpus = prepare_sweep(
        _equilibrated(tmp_path / "sim"), config, [4, 1, 2], 5.0
    )
    assert (counts, gpus) == ([1, 2, 4], 4)
    assert (allocation.gres, allocation.cpus_per_node, allocation.nodes) == ("gpu:1", 8, 1)
    assert (allocation.max_workers_per_node, allocation.available_accelerators) == (1, 0)
    assert allocation.walltime == "00:31:00"


def test_sweep_keeps_the_jobs_placement_instead_of_taking_a_whole_node(tmp_path):
    config = ExecutorConfig.from_yaml(_config(tmp_path))
    allocation, _, _ = prepare_sweep(_equilibrated(tmp_path / "sim"), config, None, 5.0)
    assert allocation.exclusive is False


@pytest.mark.parametrize(
    ("cpus_per_node", "expected"), [(32, [1, 2, 4, 8]), (64, [1, 2, 4, 8, 16])]
)
def test_default_gpu_sweep_fits_one_gpus_cpus(tmp_path, cpus_per_node, expected):
    text = GPU_YAML.replace("cpus_per_node: 32", f"cpus_per_node: {cpus_per_node}")
    config = ExecutorConfig.from_yaml(_config(tmp_path, text))
    _, counts, _ = prepare_sweep(_equilibrated(tmp_path / "sim"), config, None, 5.0)
    assert counts == expected


def test_sweep_needs_a_cpu_per_copy_of_one_gpus_share(tmp_path):
    config = ExecutorConfig.from_yaml(_config(tmp_path))
    with pytest.raises(BenchmarkError, match="share"):
        prepare_sweep(_equilibrated(tmp_path / "sim"), config, [16], 5.0)


def test_sweep_needs_a_gpu_config(tmp_path):
    config = ExecutorConfig.from_yaml(_config(tmp_path, GPU_YAML.replace("gres: gpu:4\n", "")))
    with pytest.raises(BenchmarkError, match="GPU"):
        prepare_sweep(_equilibrated(tmp_path / "sim"), config, [1, 2], 5.0)


def _fake_node(monkeypatch, cores: int, write_logs: int) -> list:
    """Fake a node with ``cores`` CPUs on which the first ``write_logs`` copies finish."""
    commands: list = []
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(cores)), raising=False)

    def run(command, check):
        commands.append(command[2])
        return subprocess.CompletedProcess(command, 0)

    class Copy:
        def __init__(self, command, stdout, stderr):
            commands.append(command)
            copy_dir = Path(stdout.name).parent
            if int(copy_dir.name.removeprefix("copy")) < write_logs:
                (copy_dir / "bench.log").write_text(MDRUN_LOG)

        def wait(self):
            return 0

    monkeypatch.setattr("mdfactory.performance.gpu_benchmark.subprocess.run", run)
    monkeypatch.setattr("mdfactory.performance.benchmark.subprocess.Popen", Copy)
    return commands


def test_shared_trial_starts_mps_pins_every_copy_and_stops_mps(tmp_path, monkeypatch):
    commands = _fake_node(monkeypatch, cores=8, write_logs=2)
    trial_dir = tmp_path / "sims2"
    trial_dir.mkdir()

    assert _gpu_trial(str(trial_dir), 2, 5.0, "gmx", 8) == GpuTrial(2, 47.0, 4)
    assert MPS_START in commands[0]
    assert commands[1][:3] == ["taskset", "-c", "0,1,2,3"]
    assert commands[2][:3] == ["taskset", "-c", "4,5,6,7"]
    assert "quit" in commands[3]
    assert (trial_dir / "copy1" / "bench.tpr").readlink() == tmp_path / "bench.tpr"


def test_an_exclusive_worker_only_uses_the_gpus_cpu_share(tmp_path, monkeypatch):
    _fake_node(monkeypatch, cores=64, write_logs=4)
    (tmp_path / "sims4").mkdir()

    assert _gpu_trial(str(tmp_path / "sims4"), 4, 5.0, "gmx", 8) == GpuTrial(4, 47.0, 2)


def test_a_single_copy_runs_without_mps(tmp_path, monkeypatch):
    commands = _fake_node(monkeypatch, cores=4, write_logs=1)
    (tmp_path / "sims1").mkdir()

    assert _gpu_trial(str(tmp_path / "sims1"), 1, 5.0, "gmx", 4).per_sim_ns == 47.0
    assert all(isinstance(c, list) for c in commands)


def test_a_copy_without_throughput_fails_the_trial(tmp_path, monkeypatch):
    _fake_node(monkeypatch, cores=8, write_logs=1)
    (tmp_path / "sims2").mkdir()

    assert _gpu_trial(str(tmp_path / "sims2"), 2, 5.0, "gmx", 8).per_sim_ns is None


def test_a_trial_fails_when_mps_cannot_start(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(4)), raising=False)

    def run(command, check):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr("mdfactory.performance.gpu_benchmark.subprocess.run", run)
    (tmp_path / "sims2").mkdir()
    with pytest.raises(BenchmarkError, match="MPS"):
        _gpu_trial(str(tmp_path / "sims2"), 2, 5.0, "gmx", 4)


def test_recommendation_maximises_gpu_throughput_among_fast_enough_sharing():
    rec = recommend(_trials(), 0.5, gpus_per_job=4)
    assert (rec.sims, rec.aggregate, rec.speed, rec.cpus_per_sim) == (4, 160.0, 0.8, 2)


def test_a_strict_speed_floor_prefers_less_sharing():
    assert recommend(_trials(), 0.95, gpus_per_job=1).sims == 1


def test_a_sweep_without_throughput_cannot_recommend():
    with pytest.raises(BenchmarkError):
        recommend([GpuTrial(1, None), GpuTrial(2, None)], 0.5, gpus_per_job=1)


def test_min_speed_outside_unit_interval_is_rejected():
    with pytest.raises(BenchmarkError):
        recommend(_trials(), 0, gpus_per_job=1)


def test_report_names_the_sharing_its_speedup_and_production_time():
    trials = [*_trials(), GpuTrial(16, None)]
    report = format_report(trials, recommend(trials, 0.5, gpus_per_job=4), production_ns=100.0)
    assert "CPUs/copy" in report
    assert "CPUs/sim" not in report
    assert "failed" in report
    assert "3.20x" in report
    assert "Recommended: 4 simulation(s) per GPU, 160.0 ns/day per GPU, each at 80%" in report
    assert "~60.0 h per simulation" in report
    assert "4 GPUs per job: 16 simulations" in report


def test_campaign_leaves_gpu_assignment_to_slurm():
    rec = Sharing(sims=4, per_sim_ns=40.0, speed=0.8, cpus_per_sim=2, gpus_per_job=4)
    assert campaign_fields(rec) == {
        "cpus_per_node": 32,
        "max_workers_per_node": 16,
        "available_accelerators": 0,
        "cpu_affinity": "block",
    }


def test_campaign_exports_the_sharing_for_runtime_gpu_selection():
    init = campaign_init(4)
    assert "MDF_GPU_SHARING=4" in init
    assert MPS_START in init
    assert "exit 1" in init
    assert "CUDA_MPS_PIPE_DIRECTORY" in init


def test_an_unshared_campaign_still_selects_its_gpu_without_mps():
    init = campaign_init(1)
    assert "MDF_GPU_SHARING=1" in init
    assert MPS_START not in init


def test_frozen_config_keeps_the_users_job_and_environment(tmp_path):
    slurm = _config(tmp_path)
    rec = Sharing(sims=4, per_sim_ns=40.0, speed=0.8, cpus_per_sim=2, gpus_per_job=4)
    out = freeze_config(slurm, rec, tmp_path / "gpu.benchmark.yaml", tmp_path)

    config = ExecutorConfig.from_yaml(out)
    assert slurm.read_text() == GPU_YAML
    assert (config.gres, config.walltime, config.exclusive) == ("gpu:4", "24:00:00", False)
    assert (config.cpus_per_node, config.max_workers_per_node) == (32, 16)
    assert config.available_accelerators == 0
    assert config.environment.modules == ["gromacs/2026"]
    assert config.environment.extra_init.endswith("; source /opt/gmx.sh")
    assert config.stage_overrides == {"EM": {"cpus_per_node": 64}}


def test_frozen_config_allocates_the_benchmarked_production_gres(tmp_path):
    slurm = _config(
        tmp_path,
        """provider: slurm
account: chem
partition: gpu
walltime: 24h
cpus_per_node: 8
stage_overrides:
  Production:
    gres: gpu:1
""",
    )
    rec = Sharing(sims=2, per_sim_ns=40.0, speed=0.8, cpus_per_sim=4, gpus_per_job=1)
    out = freeze_config(slurm, rec, tmp_path / "gpu.benchmark.yaml", tmp_path)

    data = yaml.safe_load(out.read_text())
    assert data["gres"] == "gpu:1"
    assert data["stage_overrides"] == {"Production": {"gres": "gpu:1"}}


def test_gpu_mdrun_selects_one_of_the_slurm_allocated_devices():
    from mdfactory.orchestration.apps import _build_mdrun_script

    script = _build_mdrun_script("prod", "/sim", gmx_binary="gmx")
    assert "MDF_GPU_SHARING" in script
    assert "PARSL_WORKER_RANK" in script
    assert "CUDA_VISIBLE_DEVICES" in script

    cpu_script = _build_mdrun_script("prod", "/sim", disable_gpu=True, gmx_binary="gmx")
    assert "MDF_GPU_SHARING" not in cpu_script


def test_an_unshared_gpu_needs_no_mps_in_the_campaign(tmp_path):
    rec = Sharing(sims=1, per_sim_ns=50.0, speed=1.0, cpus_per_sim=8, gpus_per_job=4)
    out = freeze_config(_config(tmp_path), rec, tmp_path / "gpu.benchmark.yaml", tmp_path)
    assert MPS_START not in yaml.safe_load(out.read_text())["environment"]["extra_init"]


def test_gpu_dry_run_prints_the_plan_and_writes_nothing(tmp_path):
    slurm = _config(tmp_path)
    benchmark(_equilibrated(tmp_path / "sim"), slurm, sims=[1, 2], dry_run=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["gpu.yaml", "sim"]


def test_cpu_flags_are_rejected_for_a_gpu_config(tmp_path):
    with pytest.raises(SystemExit):
        benchmark(_equilibrated(tmp_path / "sim"), _config(tmp_path), cpus=[1, 2])
