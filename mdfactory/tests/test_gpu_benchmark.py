# ABOUTME: Tests for the single-node GPU throughput benchmark
# ABOUTME: Covers core slicing, copy scripts, MPS lifecycle, recommendation and config
"""Tests for mdfactory.performance.gpu_benchmark."""

import os
from pathlib import Path

import pytest

from mdfactory.cli import benchmark
from mdfactory.orchestration.config import ExecutorConfig
from mdfactory.performance.benchmark import BenchmarkError
from mdfactory.performance.gpu_benchmark import (
    GpuTrial,
    Sharing,
    _gpu_count,
    _gpu_trial,
    campaign_fields,
    copy_scripts,
    core_slices,
    format_report,
    freeze_config,
    is_gpu_config,
    prepare_sweep,
    recommend,
    trial_script,
)
from mdfactory.performance.mps import MPS_START, MPS_STOP

MDRUN_LOG = """
                 (ns/day)    (hour/ns)
Performance:       47.000        0.510
Finished mdrun on rank 0
"""

SLURM_GPU_YAML = """\
provider: slurm
account: chem
partition: gpu
walltime: 24h
nodes: 1
cpus_per_node: 16
gres: gpu:1
stage_overrides:
  EM:
    cpus_per_node: 4
"""

SLURM_CPU_YAML = """\
provider: slurm
account: chem
partition: cpu
cpus_per_node: 16
"""

# 128 ns/day on one GPU: 94% at two copies, 80% at four, 40% at eight
SHARING = [(1, 50.0), (2, 47.0), (4, 40.0), (8, 20.0)]


def _trials(points=SHARING, cpus=16):
    return [GpuTrial(sims, ns, cpus // sims) for sims, ns in points]


def _equilibrated(sim_dir: Path) -> Path:
    for name in ("md.mdp", "npt.gro", "npt.cpt", "topology.top"):
        (sim_dir / name).write_text("nsteps = 50000000\ndt = 0.002\n")
    return sim_dir


def test_a_gpu_config_is_recognised_from_the_production_gres(tmp_path):
    gpu = tmp_path / "gpu.yaml"
    gpu.write_text(SLURM_GPU_YAML)
    cpu = tmp_path / "cpu.yaml"
    cpu.write_text(SLURM_CPU_YAML)

    assert is_gpu_config(ExecutorConfig.from_yaml(gpu))
    assert not is_gpu_config(ExecutorConfig.from_yaml(cpu))
    assert not is_gpu_config(ExecutorConfig())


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


def test_each_copy_runs_the_production_mdrun_cpu_count_and_gpu_flags(tmp_path):
    scripts = copy_scripts(tmp_path, 2, 4, "gmx", 6.0)
    assert len(scripts) == 2
    for script in scripts:
        assert "NTHR=4" in script
        assert "-nb gpu -pme gpu -gpu_id $GPU_ID" in script
        assert "-maxh 0.1000 -resethway -noconfout" in script


def test_a_single_copy_needs_no_mps(tmp_path):
    script = trial_script(1, [[0, 1]], tmp_path)
    assert MPS_START not in script
    assert "trap" not in script
    assert "taskset -c 0,1 bash copy0/run.sh" in script


def test_sharing_starts_mps_and_pins_every_copy_to_its_own_cores(tmp_path):
    script = trial_script(2, [[0, 1], [2, 3]], tmp_path)
    assert MPS_START in script
    assert "ERROR: CUDA MPS could not start" in script
    assert MPS_STOP in script
    assert "trap" in script
    assert "taskset -c 0,1 bash copy0/run.sh" in script
    assert "taskset -c 2,3 bash copy1/run.sh" in script


def test_worker_trial_runs_copies_and_averages_their_throughput(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    seen = []

    def run(command, check):
        assert check
        seen.append(command[2])
        for i in range(2):
            (tmp_path / f"copy{i}" / "bench.log").write_text(MDRUN_LOG)

    monkeypatch.setattr("mdfactory.performance.gpu_benchmark.subprocess.run", run)

    trial = _gpu_trial(str(tmp_path), 2, 5.0, "gmx")
    assert trial == GpuTrial(2, 47.0, 4)
    assert "taskset -c 0,1,2,3 bash copy0/run.sh" in seen[0]
    assert (tmp_path / "copy1" / "run.sh").is_file()


def test_worker_trial_fails_when_a_copy_reports_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(4)), raising=False)
    monkeypatch.setattr(
        "mdfactory.performance.gpu_benchmark.subprocess.run",
        lambda command, check: (tmp_path / "copy0" / "bench.log").write_text(MDRUN_LOG),
    )

    assert _gpu_trial(str(tmp_path), 2, 5.0, "gmx").per_sim_ns is None


def test_recommendation_maximises_aggregate_among_fast_enough_sharing():
    rec = recommend(_trials(), 0.5)
    assert (rec.sims, rec.aggregate, rec.cpus_per_sim) == (4, 160.0, 4)


def test_a_strict_speed_floor_prefers_less_sharing():
    assert recommend(_trials(), 0.95).sims == 1


def test_a_sweep_without_throughput_cannot_recommend():
    with pytest.raises(BenchmarkError):
        recommend([GpuTrial(1, None), GpuTrial(2, None)], 0.5)


def test_min_speed_outside_unit_interval_is_rejected():
    with pytest.raises(BenchmarkError):
        recommend(_trials(), 0)


def test_report_names_the_best_sharing_its_speedup_and_production_time():
    report = format_report(_trials(), recommend(_trials(), 0.5), production_ns=100.0)
    assert "Recommended: 4 simulation(s) per GPU (160.0 ns/day aggregate, 80% of" in report
    assert "3.20x" in report
    assert "~60.0 h per simulation" in report


def _sharing(sims=4, per_sim=40.0, cpus=4, gpus=1):
    return Sharing(sims, per_sim, per_sim * sims, cpus, gpus)


def test_campaign_shares_each_gpu_between_pinned_workers_and_starts_mps():
    fields = campaign_fields(_sharing())
    assert fields["cpus_per_node"] == 16
    assert fields["max_workers_per_node"] == 4
    assert fields["available_accelerators"] == ["0", "0", "0", "0"]
    assert (fields["cpu_affinity"], fields["exclusive"]) == ("block", True)
    assert fields["environment"]["extra_init"].startswith(MPS_START)


def test_an_unshared_gpu_needs_no_mps():
    fields = campaign_fields(_sharing(sims=1, gpus=2))
    assert fields["available_accelerators"] == ["0", "1"]
    assert "environment" not in fields


@pytest.mark.parametrize(
    ("gres", "expected"),
    [
        ("gpu", ("", 1)),
        ("gpu:2", ("", 2)),
        ("gpu:type", (":type", 1)),
        ("gpu:type:4", (":type", 4)),
    ],
)
def test_gpu_count_is_read_from_gres(gres, expected):
    assert _gpu_count(gres) == expected


@pytest.mark.parametrize("gres", [None, "ssd:1", "gpu:1,ssd:1", "gpu:type:x"])
def test_unparseable_gres_is_rejected(gres):
    with pytest.raises(BenchmarkError):
        _gpu_count(gres)


def test_frozen_config_keeps_user_fields_and_loads_as_executor_config(tmp_path):
    slurm = tmp_path / "gpu.yaml"
    slurm.write_text(SLURM_GPU_YAML)
    out = freeze_config(slurm, _sharing(), tmp_path / "gpu.benchmark.yaml", tmp_path)

    config = ExecutorConfig.from_yaml(out)
    assert slurm.read_text() == SLURM_GPU_YAML
    assert (config.account, config.walltime, config.gres) == ("chem", "24:00:00", "gpu:1")
    assert (config.cpus_per_node, config.max_workers_per_node) == (16, 4)
    assert config.available_accelerators == ["0", "0", "0", "0"]
    assert config.stage_overrides == {}
    assert config.environment.extra_init.startswith(MPS_START)


def test_frozen_config_never_overwrites_the_input(tmp_path):
    slurm = tmp_path / "gpu.yaml"
    slurm.write_text(SLURM_GPU_YAML)
    with pytest.raises(BenchmarkError):
        freeze_config(slurm, _sharing(), slurm, tmp_path)


def test_sweep_plan_runs_on_one_exclusive_gpu_from_the_campaign_config(tmp_path):
    config = ExecutorConfig.from_yaml(_write(tmp_path, SLURM_GPU_YAML))
    plan = prepare_sweep(_equilibrated(tmp_path), config, [1, 2, 4], 5.0)

    assert plan.gpus_per_node == 1
    assert plan.allocation.gres == "gpu:1"
    assert (plan.allocation.nodes, plan.allocation.cpus_per_node) == (1, 16)
    assert plan.allocation.exclusive
    assert (plan.allocation.max_workers_per_node, plan.allocation.cpu_affinity) == (1, "none")
    assert plan.allocation.walltime == "00:31:00"


def test_a_multi_gpu_campaign_sweeps_one_gpu_and_keeps_the_rest(tmp_path):
    config = ExecutorConfig.from_yaml(_write(tmp_path, SLURM_GPU_YAML.replace(":1\n", ":2\n")))
    plan = prepare_sweep(_equilibrated(tmp_path), config, [1, 2], 5.0)

    assert (plan.gpus_per_node, plan.allocation.gres) == (2, "gpu:1")


def test_sweep_rejects_configs_without_a_gpu_or_with_too_few_cores(tmp_path):
    local = ExecutorConfig()
    with pytest.raises(BenchmarkError):
        prepare_sweep(_equilibrated(tmp_path), local, [1], 5.0)
    with pytest.raises(BenchmarkError):
        prepare_sweep(
            _equilibrated(tmp_path),
            ExecutorConfig.from_yaml(_write(tmp_path, SLURM_GPU_YAML)),
            [32],
            5.0,
        )


def test_sweep_requires_an_equilibrated_system(tmp_path):
    config = ExecutorConfig.from_yaml(_write(tmp_path, SLURM_GPU_YAML))
    with pytest.raises(BenchmarkError, match="npt.cpt"):
        prepare_sweep(tmp_path, config, [1, 2], 5.0)


def _write(root: Path, text: str) -> Path:
    path = root / "gpu.yaml"
    path.write_text(text)
    return path


def test_gpu_dry_run_writes_nothing(tmp_path):
    (tmp_path / "sim").mkdir()
    sim = _equilibrated(tmp_path / "sim")
    slurm = _write(tmp_path, SLURM_GPU_YAML)

    benchmark(sim, slurm, sims=[1, 2], dry_run=True)
    assert not (tmp_path / "gpu.benchmark.yaml").exists()


def test_cpu_flags_are_rejected_for_a_gpu_config(tmp_path):
    (tmp_path / "sim").mkdir()
    slurm = _write(tmp_path, SLURM_GPU_YAML)
    with pytest.raises(SystemExit):
        benchmark(_equilibrated(tmp_path / "sim"), slurm, cpus=[1, 2])
