# ABOUTME: Single-node GPU throughput benchmark for GROMACS production runs
# ABOUTME: Sweeps simulations per GPU, recommends GPU sharing, writes a campaign config
"""Single-node GPU throughput benchmark.

Runs the production mdrun of one equilibrated system as N concurrent copies on
one GPU, for increasing N, and recommends the N with the highest aggregate
ns/day whose copies keep a minimum fraction of the single-copy throughput.
The written config packs that many simulations onto each GPU of a node.

Every copy is the campaign's own mdrun command (GPU offload flags of the
production stage), time-boxed with ``-maxh`` and timed over its second half
(``-resethway``), pinned to its own contiguous cores, the same placement
Parsl's ``cpu_affinity: block`` gives packed campaign workers.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from mdfactory.performance.benchmark import (
    BenchmarkError,
    parse_ns_per_day,
    sweep_walltime,
    write_campaign_config,
)
from mdfactory.performance.mps import MPS_START, MPS_STOP, campaign_init

if TYPE_CHECKING:
    from parsl import AppFuture

    from mdfactory.orchestration.config import ExecutorConfig, SlurmExecutorConfig

#: Simulations per GPU swept by default: one alone, then doublings.
DEFAULT_SIMS_PER_GPU: tuple[int, ...] = (1, 2, 4, 8, 16)

#: A copy may keep this fraction of the single-copy throughput at most sharing.
DEFAULT_MIN_SPEED = 0.5

TRIAL_ROOT = ".benchmark-gpu"
TRIAL_TPR = "bench.tpr"

_MDRUN_TAIL = "-nsteps -1 -maxh {hours:.4f} -resethway -noconfout"


@dataclass(frozen=True)
class GpuTrial:
    """One time-boxed trial of ``sims`` concurrent copies; throughput is None when it failed."""

    sims: int
    per_sim_ns: float | None
    cpus_per_sim: int = 0
    gpus_per_node: int = 1

    @property
    def aggregate(self) -> float | None:
        """Throughput of the whole GPU, in ns/day."""
        return None if self.per_sim_ns is None else self.per_sim_ns * self.sims


@dataclass(frozen=True)
class Sharing:
    """Simulations per GPU justified by the sweep, and how the campaign uses them."""

    sims: int
    per_sim_ns: float
    aggregate: float
    cpus_per_sim: int
    gpus_per_node: int


@dataclass(frozen=True)
class SweepPlan:
    """The exclusive single-GPU allocation and the points it will measure."""

    allocation: "SlurmExecutorConfig"
    gpus_per_node: int
    sims: tuple[int, ...]
    minutes: float


def is_gpu_config(config: "ExecutorConfig") -> bool:
    """Return True when the config's Production stage requests a GPU."""
    if not hasattr(config, "get_stage_config"):
        return False
    gres = getattr(config.get_stage_config("Production"), "gres", None)
    return bool(gres and "gpu" in gres.lower())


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


def copy_scripts(
    trial_dir: Path, sims: int, cores_per_sim: int, gmx_binary: str, minutes: float
) -> list[str]:
    """Return the GPU mdrun script of each concurrent copy of a trial."""
    from mdfactory.orchestration.apps import _build_mdrun_script
    from mdfactory.orchestration.stages import STAGE_BY_NAME

    return [
        _build_mdrun_script(
            "bench",
            str(trial_dir / f"copy{i}"),
            ntasks=cores_per_sim,
            disable_gpu=False,
            pme_gpu=STAGE_BY_NAME["Production"].supports_pme_gpu,
            gmx_binary=gmx_binary,
            extra_flags=_MDRUN_TAIL.format(hours=minutes / 60),
        )
        for i in range(sims)
    ]


def trial_script(sims: int, cores: list[list[int]], trial_dir: Path) -> str:
    """Return the bash script that runs every copy at once, one core slice each.

    With more than one copy the script starts CUDA MPS first and stops it on
    exit, so the copies share the GPU the way they will in a campaign.
    """
    lines = ["set -uo pipefail", f"cd {trial_dir}"]
    if sims > 1:
        lines += [
            f"if ! {MPS_START}; then echo 'ERROR: CUDA MPS could not start' >&2; exit 1; fi",
            f"trap '{MPS_STOP} >/dev/null 2>&1 || true' EXIT",
        ]
    for i, slice_ in enumerate(cores):
        cpu_list = ",".join(str(c) for c in slice_)
        lines.append(f"taskset -c {cpu_list} bash copy{i}/run.sh > copy{i}/mdrun.out 2>&1 &")
    lines.append("wait")
    return "\n".join(lines)


def _copy_throughput(copy_dir: Path) -> float | None:
    log = copy_dir / "bench.log"
    return parse_ns_per_day(log.read_text()) if log.exists() else None


def _gpu_trial(trial_dir: str, sims: int, minutes: float, gmx_binary: str) -> GpuTrial:
    """Run ``sims`` copies of the production mdrun concurrently on the worker's GPU."""
    node = sorted(os.sched_getaffinity(0))
    slices = core_slices(node, sims)
    root = Path(trial_dir)
    for i, script in enumerate(copy_scripts(root, sims, len(slices[0]), gmx_binary, minutes)):
        copy = root / f"copy{i}"
        copy.mkdir(parents=True)
        (copy / TRIAL_TPR).symlink_to(f"../../{TRIAL_TPR}")
        (copy / "run.sh").write_text(script)
    subprocess.run(["bash", "-c", trial_script(sims, slices, root)], check=True)
    values = [_copy_throughput(root / f"copy{i}") for i in range(sims)]
    per_sim = None if None in values else sum(values) / sims
    return GpuTrial(sims, per_sim, len(slices[0]))


def _await_trial(future: "AppFuture", sims: int, gpus_per_node: int, trial_dir: Path) -> GpuTrial:
    try:
        trial = future.result()
    except Exception as exc:
        logger.warning(
            f"gpu sims={sims}: trial failed ({exc!s:.200}); see {trial_dir}/copy*/mdrun.out"
        )
        return GpuTrial(sims, None, gpus_per_node=gpus_per_node)
    trial = GpuTrial(trial.sims, trial.per_sim_ns, trial.cpus_per_sim, gpus_per_node)
    if trial.per_sim_ns is None:
        logger.warning(f"gpu sims={sims}: no throughput; see {trial_dir}/copy*/mdrun.out")
    else:
        logger.info(
            f"gpu sims={sims}: {trial.per_sim_ns:.2f} ns/day per simulation, "
            f"{trial.aggregate:.1f} ns/day per GPU"
        )
    return trial


def _gpu_count(gres: str | None) -> tuple[str, int]:
    """Return the GPU type suffix and count of a single-resource ``gres`` value."""
    if not gres or "," in gres:
        raise BenchmarkError(f"Expected one GPU resource in gres, got {gres!r}.")
    parts = gres.split(":")
    if parts[0].lower() != "gpu":
        raise BenchmarkError(f"Expected a GPU gres, got {gres!r}.")
    if len(parts) == 1:
        return "", 1
    if len(parts) == 2:
        return ("", int(parts[1])) if parts[1].isdigit() else (f":{parts[1]}", 1)
    if len(parts) == 3 and parts[2].isdigit():
        return f":{parts[1]}", int(parts[2])
    raise BenchmarkError(f"Cannot parse gres {gres!r}.")


def prepare_sweep(
    sim_dir: Path, config: "ExecutorConfig", sims: list[int], minutes: float
) -> SweepPlan:
    """Validate the inputs and return the exclusive single-GPU allocation to sweep in."""
    from mdfactory.orchestration.config import SlurmExecutorConfig
    from mdfactory.orchestration.stages import STAGE_BY_NAME

    if not isinstance(config, SlurmExecutorConfig):
        raise BenchmarkError("The GPU benchmark needs a SLURM config (provider: slurm).")
    production = config.get_stage_config("Production")
    suffix, gpus = _gpu_count(production.gres)
    if not sims or min(sims) < 1:
        raise BenchmarkError("Simulation counts must be positive integers.")
    if minutes <= 0:
        raise BenchmarkError("Trial minutes must be positive.")
    if max(sims) > production.cpus_per_node:
        raise BenchmarkError(
            f"{max(sims)} simulations need at least {max(sims)} cores, but the config "
            f"requests cpus_per_node={production.cpus_per_node}."
        )
    spec = STAGE_BY_NAME["Production"]
    missing = [
        f for f in (spec.mdp_file, spec.gro_in, spec.prereq_cpt) if not (sim_dir / f).exists()
    ]
    if missing:
        raise BenchmarkError(
            f"{sim_dir} is not equilibrated (missing {', '.join(missing)}). "
            f"Run: mdfactory simulate {sim_dir} --stages EM NVT NPT"
        )

    allocation = config.model_copy(
        update={
            "nodes": 1,
            "cpus_per_node": production.cpus_per_node,
            "gres": f"gpu{suffix}:1",
            "exclusive": True,
            "max_workers_per_node": 1,
            "max_blocks": 1,
            "retries": 0,
            "available_accelerators": 0,
            "cpu_affinity": "none",
            "walltime": sweep_walltime(len(sims), minutes),
            "gmx_binary": production.gmx_binary,
            "stage_overrides": {},
        }
    )
    return SweepPlan(allocation, gpus, tuple(sims), minutes)


def run_sweep(sim_dir: Path, plan: SweepPlan) -> list[GpuTrial]:
    """Build one production TPR and sweep simulations per GPU, stopping when throughput drops."""
    from parsl import python_app

    from mdfactory.orchestration.session import parsl_session
    from mdfactory.performance.benchmark import build_tpr

    root = sim_dir / TRIAL_ROOT
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    with parsl_session(plan.allocation):
        build_tpr(sim_dir, root / TRIAL_TPR, root / "grompp.out")
        run_trial = python_app(_gpu_trial)
        trials: list[GpuTrial] = []
        for n in plan.sims:
            trial_dir = root / f"sims{n}"
            trial_dir.mkdir()
            (trial_dir / TRIAL_TPR).symlink_to(f"../{TRIAL_TPR}")
            trial = _await_trial(
                run_trial(str(trial_dir), n, plan.minutes, plan.allocation.gmx_binary),
                n,
                plan.gpus_per_node,
                trial_dir,
            )
            trials.append(trial)
            if trial.aggregate is None:
                logger.warning("Stopping the sweep: a trial failed.")
                break
            if len(trials) > 1 and trial.aggregate <= trials[-2].aggregate:
                logger.info("Stopping the sweep: aggregate throughput no longer grows.")
                break
        return trials


def recommend(trials: list[GpuTrial], min_speed: float) -> Sharing:
    """Pick the trial with the best aggregate throughput among the fast-enough ones.

    A copy must reach ``min_speed`` times the throughput of the smallest
    successful count, so sharing never makes each campaign member much slower.
    """
    if not 0 < min_speed <= 1:
        raise BenchmarkError("Minimum speed must be in (0, 1].")
    ok = [t for t in trials if t.aggregate is not None]
    if not ok:
        raise BenchmarkError("No trial produced a performance figure; see the mdrun.out files.")
    base = min(ok, key=lambda t: t.sims)
    eligible = [t for t in ok if t.per_sim_ns >= min_speed * base.per_sim_ns]
    best = max(eligible, key=lambda t: (t.aggregate, t.sims))
    return Sharing(
        best.sims, best.per_sim_ns, best.aggregate, best.cpus_per_sim, best.gpus_per_node
    )


def campaign_fields(rec: Sharing) -> dict[str, object]:
    """Return the SLURM config fields that run the campaign as benchmarked.

    Each GPU gets ``rec.sims`` workers, all pointed at it, so ``available_accelerators``
    repeats each device id that many times. MPS is started once per block when
    sharing, through the worker init.
    """
    workers = rec.sims * rec.gpus_per_node
    fields: dict[str, object] = {
        "cpus_per_node": rec.cpus_per_sim * workers,
        "max_workers_per_node": workers,
        "available_accelerators": [
            str(g) for g in range(rec.gpus_per_node) for _ in range(rec.sims)
        ],
        "cpu_affinity": "block",
        "exclusive": True,
    }
    if rec.sims > 1:
        fields["environment"] = {"extra_init": campaign_init()}
    return fields


def format_report(trials: list[GpuTrial], rec: Sharing, production_ns: float | None) -> str:
    """Render the sweep table and the recommended GPU sharing."""
    ok = [t for t in trials if t.aggregate is not None]
    base = min(ok, key=lambda t: t.sims).aggregate if ok else None
    lines = [f"{'sims/GPU':>8} {'ns/day each':>12} {'aggregate':>9} {'speedup':>7} {'CPUs/sim':>8}"]
    for t in trials:
        if t.aggregate is None:
            lines.append(f"{t.sims:>8} {'failed':>12}")
            continue
        lines.append(
            f"{t.sims:>8} {t.per_sim_ns:>12.2f} {t.aggregate:>9.1f} "
            f"{t.aggregate / base:>6.2f}x {t.cpus_per_sim:>8}"
        )
    lines.append(
        f"Recommended: {rec.sims} simulation(s) per GPU ({rec.aggregate:.1f} ns/day aggregate, "
        f"{rec.per_sim_ns / min(ok, key=lambda t: t.sims).per_sim_ns:.0%} of single-run speed each)"
    )
    if production_ns:
        hours = production_ns / rec.per_sim_ns * 24
        lines.append(f"  Production ({production_ns:g} ns) takes ~{hours:.1f} h per simulation")
    if rec.gpus_per_node > 1:
        lines.append(
            f"  Node with {rec.gpus_per_node} GPUs: "
            f"~{rec.aggregate * rec.gpus_per_node:.0f} ns/day "
            f"for {rec.sims * rec.gpus_per_node} simulations"
        )
    return "\n".join(lines)


def freeze_config(slurm_yaml: Path, rec: Sharing, output: Path, sim_dir: Path) -> Path:
    """Write ``slurm_yaml`` with the recommended GPU sharing to ``output``."""
    header = (
        f"# Written by mdfactory benchmark on {date.today()} from {sim_dir}\n"
        f"# {rec.sims} simulation(s) per GPU: {rec.per_sim_ns:.2f} ns/day each, "
        f"{rec.aggregate:.1f} ns/day per GPU\n"
    )
    return write_campaign_config(slurm_yaml, campaign_fields(rec), output, header)
