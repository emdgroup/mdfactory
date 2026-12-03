# ABOUTME: Single-node GPU sharing benchmark for GROMACS production runs
# ABOUTME: Sweeps simulations per GPU, recommends the sharing, writes a campaign config
"""Single-node GPU sharing benchmark.

Runs the production mdrun of one equilibrated system as N concurrent copies on
one GPU, for increasing N, and recommends the N with the highest aggregate
ns/day whose copies keep a minimum fraction of the single-copy throughput.
The written config runs that many simulations on each GPU of the user's job.

The sweep requests one GPU and that GPU's share of the job's CPUs, the slice
of a node one GPU gets in the campaign. Each copy is pinned to its own
contiguous part of those CPUs, the placement Parsl's ``cpu_affinity: block``
gives packed campaign workers. With more than one copy, CUDA MPS shares the
GPU between them.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from mdfactory.performance.benchmark import (
    BenchmarkError,
    build_tpr,
    check_inputs,
    fresh_trial_root,
    is_gpu_config,
    link_tpr,
    mdrun_time_box,
    run_pinned,
    sweep_allocation,
    write_campaign_config,
)

if TYPE_CHECKING:
    from parsl import AppFuture

    from mdfactory.orchestration.config import ExecutorConfig, SlurmExecutorConfig

#: Simulations per GPU swept by default: one alone, then doublings, capped at
#: one CPU per copy of the GPU's share.
DEFAULT_SIMS_PER_GPU: tuple[int, ...] = (1, 2, 4, 8, 16)

#: MPS pipe and log directories under the job's temp dir: the default system
#: paths may not be writable, and per-job paths keep jobs on one node apart.
#: Every process that talks to the daemon, including mdrun, needs the same pair.
MPS_ENV = (
    'export CUDA_MPS_PIPE_DIRECTORY="${TMPDIR:-/tmp}/mps-pipe-${SLURM_JOB_ID:-$$}" '
    'CUDA_MPS_LOG_DIRECTORY="${TMPDIR:-/tmp}/mps-log-${SLURM_JOB_ID:-$$}"'
)
MPS_START = "nvidia-cuda-mps-control -d"
MPS_STOP = "echo quit | nvidia-cuda-mps-control"


@dataclass(frozen=True)
class GpuTrial:
    """``sims`` concurrent copies on one GPU; ``per_sim_ns`` is None when the trial failed."""

    sims: int
    per_sim_ns: float | None
    cpus_per_sim: int = 0

    @property
    def aggregate(self) -> float | None:
        """Throughput of the whole GPU, in ns/day."""
        return None if self.per_sim_ns is None else self.per_sim_ns * self.sims


@dataclass(frozen=True)
class Sharing:
    """Simulations per GPU justified by the sweep, and the per-copy speed it keeps."""

    sims: int
    per_sim_ns: float
    speed: float
    cpus_per_sim: int
    gpus_per_job: int

    @property
    def aggregate(self) -> float:
        """Throughput of one GPU, in ns/day."""
        return self.per_sim_ns * self.sims


def gpu_count(gres: str) -> tuple[str, int]:
    """Return the ``gpu[:type]`` prefix and the GPU count of a single GPU ``gres``."""
    parts = gres.split(":")
    if "," in gres or parts[0].lower() != "gpu" or len(parts) > 3:
        raise BenchmarkError(f"Expected one GPU resource such as 'gpu:2' in gres, got {gres!r}.")
    if len(parts) == 1:
        return "gpu", 1
    if parts[-1].isdigit():
        return ":".join(parts[:-1]), int(parts[-1])
    if len(parts) == 2:
        return gres, 1
    raise BenchmarkError(f"Cannot read a GPU count from gres {gres!r}.")


def core_slices(available: list[int], sims: int) -> list[list[int]]:
    """Split ``available`` into ``sims`` contiguous slices of equal size.

    Leftover cores at the end stay unused so every copy gets the same count.
    """
    if sims < 1 or sims > len(available):
        raise BenchmarkError(
            f"Cannot run {sims} simulations on {len(available)} cores; "
            "raise cpus_per_node or lower the swept simulation counts."
        )
    size = len(available) // sims
    return [available[i * size : (i + 1) * size] for i in range(sims)]


def copy_script(copy_dir: Path, cpus: int, gmx_binary: str, minutes: float, mps: bool) -> str:
    """Return one copy's GPU production mdrun script, time-boxed to ``minutes``.

    With ``mps`` the script exports the MPS directories first, so its CUDA
    context joins the daemon the trial started instead of time-slicing.
    """
    from mdfactory.orchestration.apps import _build_mdrun_script
    from mdfactory.orchestration.stages import STAGE_BY_NAME

    script = _build_mdrun_script(
        "bench",
        str(copy_dir),
        ntasks=cpus,
        pme_gpu=STAGE_BY_NAME["Production"].supports_pme_gpu,
        gmx_binary=gmx_binary,
        extra_flags=mdrun_time_box(minutes),
    )
    return f"{MPS_ENV}\n{script}" if mps else script


def campaign_init(sims: int) -> str:
    """Return the worker-init line that maps workers to GPUs and starts MPS if sharing.

    ``GPU_SHARING_ENV`` tells every mdrun how many workers share each allocated
    GPU, so each worker can pick one of Slurm's devices at runtime. With more
    than one simulation per GPU, the same line starts MPS once per worker and
    fails the job if it cannot start.
    """
    from mdfactory.orchestration.apps import GPU_SHARING_ENV

    exports = f"export {GPU_SHARING_ENV}={sims}"
    if sims == 1:
        return exports
    return (
        f"{exports}; {MPS_ENV}; {MPS_START} || "
        "{ echo 'ERROR: CUDA MPS could not start' >&2; exit 1; }"
    )


def _mps(command: str, check: bool) -> None:
    subprocess.run(["bash", "-c", f"{MPS_ENV}; {command}"], check=check)


def _gpu_trial(trial_dir: str, sims: int, minutes: float, gmx_binary: str, cpus: int) -> GpuTrial:
    """Run ``sims`` copies of the production mdrun at once on the worker's GPU.

    ``cpus`` is the GPU's share of the job's CPUs; an exclusive allocation can
    expose more, but the copies only use that share. A copy without a
    performance line fails the trial: an average over the surviving copies
    would overstate what the GPU sustains.
    """
    root = Path(trial_dir)
    available = sorted(os.sched_getaffinity(0))
    if len(available) < cpus:
        raise BenchmarkError(f"{cpus} CPUs requested but the node has {len(available)}.")
    slices = core_slices(available[:cpus], sims)
    runs = []
    for i, cores in enumerate(slices):
        copy_dir = root / f"copy{i}"
        link_tpr(copy_dir, root.parent)
        runs.append(
            (copy_dir, copy_script(copy_dir, len(cores), gmx_binary, minutes, sims > 1), cores)
        )

    if sims == 1:
        values = run_pinned(runs)
    else:
        try:
            _mps(MPS_START, check=True)
        except subprocess.CalledProcessError as exc:
            raise BenchmarkError("CUDA MPS could not start on this node.") from exc
        try:
            values = run_pinned(runs)
        finally:
            _mps(MPS_STOP, check=False)
    per_sim = None if None in values else sum(values) / sims
    return GpuTrial(sims, per_sim, len(slices[0]))


def _await_trial(future: "AppFuture", sims: int, trial_dir: Path) -> GpuTrial:
    try:
        trial = future.result()
    except Exception as exc:
        logger.warning(f"sims={sims}: trial failed ({exc!s:.200}); see {trial_dir}/copy*/mdrun.out")
        return GpuTrial(sims, None)
    if trial.per_sim_ns is None:
        logger.warning(f"sims={sims}: a copy has no performance line; see {trial_dir}/copy*/")
    else:
        logger.info(
            f"sims={sims}: {trial.per_sim_ns:.2f} ns/day each, {trial.aggregate:.1f} ns/day per GPU"
        )
    return trial


def recommend(trials: list[GpuTrial], min_speed: float, gpus_per_job: int) -> Sharing:
    """Pick the trial with the best aggregate throughput among the fast-enough ones.

    A copy must reach ``min_speed`` times the throughput of the smallest
    successful count, so sharing never makes each campaign member much slower.
    """
    if not 0 < min_speed <= 1:
        raise BenchmarkError("Minimum speed must be in (0, 1].")
    ok = [t for t in trials if t.per_sim_ns is not None]
    if not ok:
        raise BenchmarkError("No trial produced a performance figure; see the mdrun.out files.")
    base = min(ok, key=lambda t: t.sims).per_sim_ns
    eligible = [t for t in ok if t.per_sim_ns >= min_speed * base]
    best = max(eligible, key=lambda t: (t.aggregate, t.sims))
    return Sharing(
        best.sims, best.per_sim_ns, best.per_sim_ns / base, best.cpus_per_sim, gpus_per_job
    )


def campaign_fields(rec: Sharing) -> dict[str, object]:
    """Return the SLURM config fields that run the campaign as benchmarked.

    ``available_accelerators`` stays 0 so Parsl leaves Slurm's allocated devices
    alone; the mdrun script picks one of them per worker from the sharing
    exported by :func:`campaign_init`. Each GPU gets ``rec.sims`` workers, each
    with its CPU slice.
    """
    workers = rec.sims * rec.gpus_per_job
    return {
        "cpus_per_node": rec.cpus_per_sim * workers,
        "max_workers_per_node": workers,
        "available_accelerators": 0,
        "cpu_affinity": "block",
    }


def format_report(trials: list[GpuTrial], rec: Sharing, production_ns: float | None) -> str:
    """Render the sweep table and the recommended GPU sharing."""
    base = rec.per_sim_ns / rec.speed
    lines = [
        f"{'sims/GPU':>8}  {'ns/day each':>12}  {'GPU ns/day':>10}  "
        f"{'speedup':>8}  {'CPUs/copy':>9}"
    ]
    for t in trials:
        if t.per_sim_ns is None:
            lines.append(f"{t.sims:>8}  {'failed':>12}")
            continue
        lines.append(
            f"{t.sims:>8}  {t.per_sim_ns:>12.2f}  {t.aggregate:>10.1f}  "
            f"{t.aggregate / base:>7.2f}x  {t.cpus_per_sim:>9}"
        )
    lines.append(
        f"Recommended: {rec.sims} simulation(s) per GPU, {rec.aggregate:.1f} ns/day per GPU, "
        f"each at {rec.speed:.0%} of single-run speed"
    )
    if production_ns:
        hours = production_ns / rec.per_sim_ns * 24
        lines.append(f"  Production ({production_ns:g} ns) takes ~{hours:.1f} h per simulation")
    if rec.gpus_per_job > 1:
        lines.append(
            f"  {rec.gpus_per_job} GPUs per job: {rec.sims * rec.gpus_per_job} simulations, "
            f"~{rec.aggregate * rec.gpus_per_job:.0f} ns/day"
        )
    return "\n".join(lines)


def freeze_config(slurm_yaml: Path, rec: Sharing, output: Path, sim_dir: Path) -> Path:
    """Write ``slurm_yaml`` with the recommended GPU sharing to ``output``.

    The measured Production ``gres`` becomes the top-level allocation, because
    Slurm cannot vary GPUs per stage.
    """
    from mdfactory.orchestration.config import ExecutorConfig

    production_gres = ExecutorConfig.from_yaml(slurm_yaml).get_stage_config("Production").gres
    fields = {**campaign_fields(rec), "gres": production_gres}
    header = (
        f"# Written by mdfactory benchmark on {date.today()} from {sim_dir}\n"
        f"# {rec.sims} simulation(s) per GPU: {rec.per_sim_ns:.2f} ns/day each, "
        f"{rec.aggregate:.1f} ns/day per GPU\n"
    )
    return write_campaign_config(slurm_yaml, fields, output, header, campaign_init(rec.sims))


def prepare_sweep(
    sim_dir: Path, config: "ExecutorConfig", sims: list[int] | None, minutes: float
) -> tuple["SlurmExecutorConfig", list[int], int]:
    """Validate the inputs and return one GPU's allocation, the counts and the job's GPUs.

    The config's ``cpus_per_node`` is the campaign job's CPUs for its GPUs, so
    one GPU's share is that divided by the GPU count. The allocation is not
    forced exclusive: Slurm then places that share next to the GPU as it will
    for the campaign, and the worker only sees those CPUs.
    """
    if not is_gpu_config(config):
        raise BenchmarkError("The GPU benchmark needs a config whose Production gres has a GPU.")
    production = config.get_stage_config("Production")
    prefix, gpus = gpu_count(production.gres)
    cpus = production.cpus_per_node // gpus
    counts = sorted(set(sims or [n for n in DEFAULT_SIMS_PER_GPU if n <= cpus]))
    check_inputs(sim_dir, config, counts, minutes)
    if max(counts) > cpus:
        raise BenchmarkError(
            f"{max(counts)} simulations need {max(counts)} CPUs, but one GPU's share of "
            f"cpus_per_node={production.cpus_per_node} is {cpus}."
        )
    allocation = sweep_allocation(
        config,
        len(counts),
        minutes,
        cpus_per_node=cpus,
        gres=f"{prefix}:1",
        available_accelerators=0,
    )
    return allocation, counts, gpus


def run_sweep(
    sim_dir: Path, allocation: "SlurmExecutorConfig", sims: list[int], minutes: float
) -> list[GpuTrial]:
    """Build one production TPR and sweep simulations per GPU until throughput stops growing."""
    from parsl import python_app

    from mdfactory.orchestration.session import parsl_session

    root = fresh_trial_root(sim_dir)
    with parsl_session(allocation):
        build_tpr(sim_dir, root)
        run_trial = python_app(_gpu_trial)
        trials: list[GpuTrial] = []
        for n in sims:
            trial_dir = root / f"sims{n}"
            trial_dir.mkdir()
            future = run_trial(
                str(trial_dir), n, minutes, allocation.gmx_binary, allocation.cpus_per_node
            )
            trials.append(_await_trial(future, n, trial_dir))
            if trials[-1].aggregate is None:
                logger.warning("Stopping the sweep: a trial failed.")
                break
            if len(trials) > 1 and trials[-1].aggregate <= trials[-2].aggregate:
                logger.info("Stopping the sweep: GPU throughput no longer grows.")
                break
        return trials
