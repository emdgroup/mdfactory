# ABOUTME: Single-node CPU scalability benchmark for GROMACS production runs
# ABOUTME: Sweeps cores per simulation, recommends an allocation, writes a campaign config
"""Single-node CPU scalability benchmark.

Runs the production mdrun of one equilibrated system at increasing core counts
on one exclusive node, picks the highest count whose parallel efficiency stays
at or above a threshold, and writes a campaign-ready SLURM config that packs
that many cores per simulation onto each node.

Every trial is the campaign's own mdrun command, time-boxed with ``-maxh`` and
timed over its second half (``-resethway``), pinned to the node's first N cores
the same way Parsl's ``cpu_affinity: block`` pins packed campaign workers.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from loguru import logger

if TYPE_CHECKING:
    from parsl import AppFuture

    from mdfactory.orchestration.config import ExecutorConfig, SlurmExecutorConfig

#: Per-trial start-up/teardown and one-off worker start + grompp, in minutes.
#: Estimates, padded so the sweep allocation is not killed before the last trial.
TRIAL_OVERHEAD_MINUTES = 2
SETUP_MINUTES = 10

TRIAL_ROOT = ".benchmark"
TRIAL_TPR = "bench.tpr"

_PERFORMANCE_RE = re.compile(r"^\s*Performance:\s+([\d.]+)", re.MULTILINE)


class BenchmarkError(Exception):
    """A benchmark input or outcome that the user must fix."""


@dataclass(frozen=True)
class Trial:
    """One time-boxed mdrun at a fixed core count; ``ns_per_day`` is None when it failed."""

    cpus: int
    ns_per_day: float | None
    node_cpus: int = 0


@dataclass(frozen=True)
class Recommendation:
    """Cores per simulation justified by the sweep, and how many fit on one node."""

    cpus: int
    ns_per_day: float
    efficiency: float
    sims_per_node: int
    node_cpus: int


def doublings(limit: int) -> list[int]:
    """Return 1, 2, 4, ... up to ``limit``, plus ``limit`` itself when it is no power of two."""
    counts = [2**i for i in range(limit.bit_length()) if 2**i <= limit]
    return counts if counts[-1] == limit else [*counts, limit]


def parse_ns_per_day(log_text: str) -> float | None:
    """Return the ns/day of the last ``Performance:`` line of an mdrun log."""
    values = _PERFORMANCE_RE.findall(log_text)
    return float(values[-1]) if values else None


def efficiencies(trials: list[Trial]) -> dict[int, float]:
    """Return the parallel efficiency of each successful trial.

    Efficiency is speedup over the smallest successful core count divided by the
    core ratio, so that baseline is always 1.0.
    """
    ok = [t for t in trials if t.ns_per_day]
    if not ok:
        return {}
    base = min(ok, key=lambda t: t.cpus)
    return {t.cpus: t.ns_per_day / base.ns_per_day * base.cpus / t.cpus for t in ok}


def recommend(trials: list[Trial], threshold: float) -> Recommendation:
    """Pick the highest core count whose efficiency is at least ``threshold``."""
    if not 0 < threshold <= 1:
        raise BenchmarkError("Efficiency must be in (0, 1].")
    eff = efficiencies(trials)
    if not eff:
        raise BenchmarkError("No trial produced a performance figure; see the mdrun.out files.")
    cpus = max(n for n, e in eff.items() if e >= threshold)
    trial = next(t for t in trials if t.cpus == cpus)
    node_cpus = max(t.node_cpus for t in trials)
    return Recommendation(cpus, trial.ns_per_day, eff[cpus], node_cpus // cpus, node_cpus)


def campaign_fields(rec: Recommendation) -> dict[str, object]:
    """Return the SLURM config fields that run the campaign as benchmarked.

    Several simulations per node become one exclusive node with one pinned
    worker per simulation; a single simulation per node requests only its cores.
    """
    fields: dict[str, object] = {
        "cpus_per_node": rec.cpus * rec.sims_per_node,
        "max_workers_per_node": rec.sims_per_node,
        "cpu_affinity": "block",
    }
    if rec.sims_per_node > 1:
        fields["exclusive"] = True
    return fields


def format_report(trials: list[Trial], rec: Recommendation, production_ns: float | None) -> str:
    """Render the sweep table and the recommended allocation."""
    eff = efficiencies(trials)
    lines = [f"{'CPUs':>5} {'ns/day':>9} {'efficiency':>11} {'sims/node':>10} {'node ns/day':>12}"]
    for t in trials:
        if t.ns_per_day is None:
            lines.append(f"{t.cpus:>5} {'failed':>9}")
            continue
        sims = rec.node_cpus // t.cpus
        lines.append(
            f"{t.cpus:>5} {t.ns_per_day:>9.2f} {eff[t.cpus]:>11.0%} {sims:>10} "
            f"{sims * t.ns_per_day:>12.1f}"
        )
    lines.append(
        f"Recommended: {rec.cpus} CPUs per simulation ({rec.efficiency:.0%} efficiency), "
        f"{rec.sims_per_node} simulation(s) per {rec.node_cpus}-CPU node"
    )
    if production_ns:
        days = production_ns / rec.ns_per_day
        lines.append(
            f"  Production ({production_ns:g} ns) takes ~{days * 24:.1f} h per simulation "
            f"at {rec.ns_per_day:.2f} ns/day"
        )
    if rec.sims_per_node > 1:
        lines.append(
            f"  Packed node: ~{rec.sims_per_node * rec.ns_per_day:.0f} ns/day aggregate; "
            "a full node usually clocks lower than this single-run estimate"
        )
    return "\n".join(lines)


def write_campaign_config(
    slurm_yaml: Path, fields: dict[str, object], output: Path, header: str
) -> Path:
    """Write ``slurm_yaml`` with ``fields`` applied to ``output``.

    The input file is never modified. Top-level fields replace their
    counterparts; an ``environment`` mapping merges with the user's. Per-stage
    ``cpus_per_node`` overrides are dropped because they would replace the
    benchmarked core count.
    """
    if output.resolve() == slurm_yaml.resolve():
        raise BenchmarkError(f"Refusing to overwrite the input config {slurm_yaml}.")
    data = yaml.safe_load(slurm_yaml.read_text()) or {}
    fields = dict(fields)
    environment = fields.pop("environment", None)
    data.update(fields)
    if environment:
        data["environment"] = {**data.get("environment", {}), **environment}
    overrides = {
        stage: {k: v for k, v in values.items() if k != "cpus_per_node"}
        for stage, values in data.pop("stage_overrides", {}).items()
    }
    if any(overrides.values()):
        data["stage_overrides"] = {stage: values for stage, values in overrides.items() if values}

    from mdfactory.orchestration.config import SlurmExecutorConfig

    SlurmExecutorConfig.model_validate(data)
    output.write_text(header + yaml.safe_dump(data, sort_keys=False))
    return output


def freeze_config(slurm_yaml: Path, rec: Recommendation, output: Path, sim_dir: Path) -> Path:
    """Write ``slurm_yaml`` with the recommended allocation to ``output``."""
    header = (
        f"# Written by mdfactory benchmark on {date.today()} from {sim_dir}\n"
        f"# {rec.cpus} CPUs/simulation: {rec.ns_per_day:.2f} ns/day, "
        f"{rec.efficiency:.0%} parallel efficiency\n"
    )
    return write_campaign_config(slurm_yaml, campaign_fields(rec), output, header)


def sweep_walltime(trials: int, minutes: float) -> str:
    """Return a SLURM walltime that covers ``trials`` sequential ``minutes`` trials."""
    total = math.ceil(trials * (minutes + TRIAL_OVERHEAD_MINUTES) + SETUP_MINUTES)
    return f"{total // 60:02d}:{total % 60:02d}:00"


def production_ns(sim_dir: Path) -> float | None:
    """Return the production length in ns from the system's production mdp."""
    from mdfactory.orchestration.mdp import get_mdp_value, parse_mdp
    from mdfactory.orchestration.stages import STAGE_BY_NAME

    parsed = parse_mdp(sim_dir / STAGE_BY_NAME["Production"].mdp_file)
    nsteps, dt = get_mdp_value(parsed, "nsteps"), get_mdp_value(parsed, "dt")
    if not nsteps or not dt or int(nsteps) < 0:
        return None
    return int(nsteps) * float(dt) / 1000.0


def prepare_sweep(
    sim_dir: Path, config: "ExecutorConfig", cpu_counts: list[int], minutes: float
) -> "SlurmExecutorConfig":
    """Validate the inputs and return the single exclusive node the sweep runs in.

    The allocation runs one worker so trials execute one after another, sized
    to the largest count, with a walltime that covers every trial.
    """
    from mdfactory.orchestration.config import SlurmExecutorConfig
    from mdfactory.orchestration.stages import STAGE_BY_NAME

    if not isinstance(config, SlurmExecutorConfig):
        raise BenchmarkError("The benchmark needs a SLURM config (provider: slurm).")
    production = config.get_stage_config("Production")
    if production.gres and "gpu" in production.gres.lower():
        raise BenchmarkError("The CPU benchmark needs a config without GPU gres.")
    if not cpu_counts or min(cpu_counts) < 1:
        raise BenchmarkError("CPU counts must be positive integers.")
    if minutes <= 0:
        raise BenchmarkError("Trial minutes must be positive.")
    spec = STAGE_BY_NAME["Production"]
    missing = [
        f for f in (spec.mdp_file, spec.gro_in, spec.prereq_cpt) if not (sim_dir / f).exists()
    ]
    if missing:
        raise BenchmarkError(
            f"{sim_dir} is not equilibrated (missing {', '.join(missing)}). "
            f"Run: mdfactory simulate {sim_dir} --stages EM NVT NPT"
        )

    return config.model_copy(
        update={
            "nodes": 1,
            "cpus_per_node": max(cpu_counts),
            "exclusive": True,
            "max_workers_per_node": 1,
            "max_blocks": 1,
            "retries": 0,
            "cpu_affinity": "none",
            "walltime": sweep_walltime(len(cpu_counts), minutes),
            "gmx_binary": production.gmx_binary,
            "stage_overrides": {},
        }
    )


def trial_script(trial_dir: Path, cpus: int, gmx_binary: str, minutes: float) -> str:
    """Return the CPU-only production mdrun script, time-boxed to ``minutes``."""
    from mdfactory.orchestration.apps import _build_mdrun_script

    return _build_mdrun_script(
        "bench",
        str(trial_dir),
        ntasks=cpus,
        disable_gpu=True,
        gmx_binary=gmx_binary,
        extra_flags=f"-nsteps -1 -maxh {minutes / 60:.4f} -resethway -noconfout",
    )


def pinned(cores: list[int], script: str) -> list[str]:
    """Return the command that runs ``script`` with its threads confined to ``cores``."""
    return ["taskset", "-c", ",".join(map(str, cores)), "bash", "-c", script]


def _trial(trial_dir: str, cpus: int, script: str) -> Trial:
    """Run one trial script on the worker's node, pinned to its first ``cpus`` cores.

    Counts logical CPUs, so on nodes with SMT enabled a "CPU" is a hardware thread.
    """
    node = sorted(os.sched_getaffinity(0))
    if cpus > len(node):
        raise BenchmarkError(f"{cpus} CPUs requested but the node has {len(node)}.")
    with open(Path(trial_dir) / "mdrun.out", "w") as out:
        subprocess.run(
            pinned(node[:cpus], script), stdout=out, stderr=subprocess.STDOUT, check=True
        )
    log = Path(trial_dir) / "bench.log"
    return Trial(cpus, parse_ns_per_day(log.read_text()), len(node))


def _result_or_failure(future: "AppFuture", cpus: int, trial_dir: Path) -> Trial:
    try:
        trial = future.result()
    except Exception as exc:
        logger.warning(f"cpus={cpus}: trial failed ({exc!s:.200}); see {trial_dir}/mdrun.out")
        return Trial(cpus, None)
    if trial.ns_per_day is None:
        logger.warning(f"cpus={cpus}: no performance line; see {trial_dir}/mdrun.out")
    else:
        logger.info(f"cpus={cpus}: {trial.ns_per_day:.2f} ns/day")
    return trial


def build_tpr(sim_dir: Path, tpr_path: Path, log_path: Path) -> None:
    """Run grompp for the production stage inside an active Parsl session.

    ``tpr_path`` must be inside ``sim_dir``; it is passed to grompp relative to it.
    """
    from mdfactory.orchestration.apps import get_grompp_app
    from mdfactory.orchestration.stages import STAGE_BY_NAME, stage_index_file
    from mdfactory.setup.protein import min_gmx_version_for_topology

    spec = STAGE_BY_NAME["Production"]
    grompp = get_grompp_app()(
        mdp_file=spec.mdp_file,
        gro_file=spec.gro_in,
        top_file="topology.top",
        tpr_file=str(tpr_path.relative_to(sim_dir)),
        work_dir=str(sim_dir),
        cpt_file=spec.prereq_cpt,
        maxwarn=spec.maxwarn,
        min_gmx_version=min_gmx_version_for_topology(sim_dir / "topology.top"),
        index_file=stage_index_file(sim_dir),
        stdout=str(log_path),
        stderr=str(log_path),
    )
    try:
        grompp.result()
    except Exception as exc:
        raise BenchmarkError(f"grompp failed; see {log_path}") from exc


def run_sweep(
    sim_dir: Path, allocation: "SlurmExecutorConfig", cpu_counts: list[int], minutes: float
) -> list[Trial]:
    """Build one production TPR and run every trial on the allocation's node."""
    from parsl import python_app

    from mdfactory.orchestration.session import parsl_session

    root = sim_dir / TRIAL_ROOT
    shutil.rmtree(root, ignore_errors=True)
    trial_dirs = {n: root / f"cpus{n}" for n in cpu_counts}
    for trial_dir in trial_dirs.values():
        trial_dir.mkdir(parents=True)
        (trial_dir / TRIAL_TPR).symlink_to(f"../{TRIAL_TPR}")

    with parsl_session(allocation):
        build_tpr(sim_dir, root / TRIAL_TPR, root / "grompp.out")
        run_trial = python_app(_trial)
        futures = {
            n: run_trial(str(d), n, trial_script(d, n, allocation.gmx_binary, minutes))
            for n, d in trial_dirs.items()
        }
        return [_result_or_failure(f, n, trial_dirs[n]) for n, f in futures.items()]
