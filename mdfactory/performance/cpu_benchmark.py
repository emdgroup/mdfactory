# ABOUTME: Single-node CPU scalability benchmark for GROMACS production runs
# ABOUTME: Sweeps cores per simulation, recommends an allocation, writes a campaign config
"""Single-node CPU scalability benchmark.

Runs the production mdrun of one equilibrated system at increasing core counts
on one exclusive node, picks the highest count whose parallel efficiency stays
at or above a threshold, and writes a campaign-ready SLURM config that packs
that many cores per simulation onto each node.

Each trial is pinned to the node's first N cores, the contiguous placement
Parsl's ``cpu_affinity: block`` gives packed campaign workers.
"""

from __future__ import annotations

import os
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
    lines = [
        f"{'CPUs':>5}  {'ns/day':>9}  {'efficiency':>10}  {'sims/node':>9}  {'node ns/day':>11}"
    ]
    for t in trials:
        if t.ns_per_day is None:
            lines.append(f"{t.cpus:>5}  {'failed':>9}")
            continue
        sims = rec.node_cpus // t.cpus
        lines.append(
            f"{t.cpus:>5}  {t.ns_per_day:>9.2f}  {eff[t.cpus]:>10.0%}  {sims:>9}  "
            f"{sims * t.ns_per_day:>11.1f}"
        )
    lines.append(
        f"Recommended: {rec.cpus} CPUs per simulation ({rec.efficiency:.0%} efficiency), "
        f"{rec.sims_per_node} simulation(s) per configured {rec.node_cpus}-CPU node"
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


def freeze_config(slurm_yaml: Path, rec: Recommendation, output: Path, sim_dir: Path) -> Path:
    """Write ``slurm_yaml`` with the recommended allocation to ``output``."""
    header = (
        f"# Written by mdfactory benchmark on {date.today()} from {sim_dir}\n"
        f"# {rec.cpus} CPUs/simulation: {rec.ns_per_day:.2f} ns/day, "
        f"{rec.efficiency:.0%} parallel efficiency\n"
    )
    return write_campaign_config(slurm_yaml, campaign_fields(rec), output, header)


def prepare_sweep(
    sim_dir: Path, config: "ExecutorConfig", cpu_counts: list[int] | None, minutes: float
) -> tuple["SlurmExecutorConfig", list[int]]:
    """Validate the inputs and return the sweep's node and the counts it measures.

    Without ``cpu_counts`` the sweep doubles up to the config's ``cpus_per_node``,
    so it always fits the node the campaign runs on. The node is exclusive and
    sized to the configured node or the largest swept count, whichever is larger.
    """
    counts = sorted(set(cpu_counts or doublings(getattr(config, "cpus_per_node", 1))))
    check_inputs(sim_dir, config, counts, minutes)
    if is_gpu_config(config):
        raise BenchmarkError("The CPU benchmark needs a config without GPU gres.")
    node_cpus = max(*counts, getattr(config, "cpus_per_node", 1))
    allocation = sweep_allocation(
        config, len(counts), minutes, cpus_per_node=node_cpus, exclusive=True
    )
    return allocation, counts


def trial_script(trial_dir: Path, cpus: int, gmx_binary: str, minutes: float) -> str:
    """Return the CPU-only production mdrun script, time-boxed to ``minutes``."""
    from mdfactory.orchestration.apps import _build_mdrun_script

    return _build_mdrun_script(
        "bench",
        str(trial_dir),
        ntasks=cpus,
        disable_gpu=True,
        gmx_binary=gmx_binary,
        extra_flags=mdrun_time_box(minutes),
    )


def _trial(trial_dir: str, cpus: int, script: str, node_cpus: int) -> Trial:
    """Run one trial on the worker's node, pinned to its first ``cpus`` cores.

    ``node_cpus`` is the campaign's configured node size; the worker's affinity
    can be larger under an exclusive allocation.
    """
    node = sorted(os.sched_getaffinity(0))
    if cpus > len(node):
        raise BenchmarkError(f"{cpus} CPUs requested but the node has {len(node)}.")
    [ns_per_day] = run_pinned([(Path(trial_dir), script, node[:cpus])])
    return Trial(cpus, ns_per_day, min(node_cpus, len(node)))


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


def run_sweep(
    sim_dir: Path, allocation: "SlurmExecutorConfig", cpu_counts: list[int], minutes: float
) -> list[Trial]:
    """Build one production TPR and run every trial on the allocation's node."""
    from parsl import python_app

    from mdfactory.orchestration.session import parsl_session

    root = fresh_trial_root(sim_dir)
    trial_dirs = {n: root / f"cpus{n}" for n in cpu_counts}
    for trial_dir in trial_dirs.values():
        link_tpr(trial_dir, root)

    with parsl_session(allocation):
        build_tpr(sim_dir, root)
        run_trial = python_app(_trial)
        trials = []
        for n, trial_dir in trial_dirs.items():
            # One at a time: every trial is pinned from the node's first core, so
            # running them together would make each core count contend with the others.
            future = run_trial(
                str(trial_dir),
                n,
                trial_script(trial_dir, n, allocation.gmx_binary, minutes),
                allocation.cpus_per_node,
            )
            trials.append(_result_or_failure(future, n, trial_dir))
        return trials
