# ABOUTME: Shared pieces of the single-node CPU and GPU benchmarks
# ABOUTME: Input checks, production TPR, pinned trials, log parsing, campaign config writer
"""Shared pieces of the single-node benchmarks.

Both sweeps measure the campaign's own production mdrun of one equilibrated
system, built once by :func:`build_tpr` and run time-boxed with ``-maxh`` and
timed over its second half (``-resethway``). This module holds what the CPU
sweep (:mod:`.cpu_benchmark`) and the GPU sweep (:mod:`.gpu_benchmark`) share:
input checks, the TPR build, pinned trial runs, log parsing, and the writer of
the campaign config derived from the user's.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from ruamel.yaml import YAML
from ruamel.yaml.scalarstring import FoldedScalarString, ScalarString

if TYPE_CHECKING:
    from mdfactory.orchestration.config import ExecutorConfig, SlurmExecutorConfig

#: Per-trial start-up/teardown, and one-off worker start + grompp, in minutes.
#: Estimates, padded so the sweep allocation is not killed before the last trial.
TRIAL_OVERHEAD_MINUTES = 2
SETUP_MINUTES = 3

TRIAL_ROOT = ".benchmark"
TRIAL_TPR = "bench.tpr"

_PERFORMANCE_RE = re.compile(r"^\s*Performance:\s+([\d.]+)", re.MULTILINE)


class BenchmarkError(Exception):
    """A benchmark input or outcome that the user must fix."""


def parse_ns_per_day(log_text: str) -> float | None:
    """Return the ns/day of the last ``Performance:`` line of an mdrun log."""
    values = _PERFORMANCE_RE.findall(log_text)
    return float(values[-1]) if values else None


def read_ns_per_day(log: Path) -> float | None:
    """Return the ns/day of an mdrun log, or None when the log does not exist."""
    return parse_ns_per_day(log.read_text()) if log.exists() else None


def mdrun_time_box(minutes: float) -> str:
    """Return the mdrun flags that run for ``minutes`` and time only the second half."""
    return f"-nsteps -1 -maxh {minutes / 60:.4f} -resethway -noconfout"


def is_gpu_config(config: "ExecutorConfig") -> bool:
    """Return True when the config's Production stage requests a GPU."""
    if not hasattr(config, "get_stage_config"):
        return False
    gres = config.get_stage_config("Production").gres
    return bool(gres and "gpu" in gres.lower())


def check_inputs(
    sim_dir: Path, config: "ExecutorConfig", counts: list[int], minutes: float
) -> "SlurmExecutorConfig":
    """Validate the shared inputs and return the config's Production stage.

    Raises :class:`BenchmarkError` unless the config is a SLURM config, the
    counts and minutes are positive, and ``sim_dir`` has finished NPT.
    """
    from mdfactory.orchestration.config import SlurmExecutorConfig
    from mdfactory.orchestration.stages import STAGE_BY_NAME

    if not isinstance(config, SlurmExecutorConfig):
        raise BenchmarkError("The benchmark needs a SLURM config (provider: slurm).")
    if not counts or min(counts) < 1:
        raise BenchmarkError("Swept counts must be positive integers.")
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
    return config.get_stage_config("Production")


def sweep_allocation(
    config: "SlurmExecutorConfig", trials: int, minutes: float, **fields: object
) -> "SlurmExecutorConfig":
    """Return ``config`` as the one-node allocation a sweep runs in, with ``fields`` on top.

    One worker in one block runs the trials one after another, with the
    Production stage's binary and a walltime that covers every trial.
    """
    total = math.ceil(trials * (minutes + TRIAL_OVERHEAD_MINUTES) + SETUP_MINUTES)
    return config.model_copy(
        update={
            "nodes": 1,
            "max_workers_per_node": 1,
            "max_blocks": 1,
            "retries": 0,
            "cpu_affinity": "none",
            "walltime": f"{total // 60:02d}:{total % 60:02d}:00",
            "gmx_binary": config.get_stage_config("Production").gmx_binary,
            "stage_overrides": {},
            **fields,
        }
    )


def production_ns(sim_dir: Path) -> float | None:
    """Return the production length in ns from the system's production mdp."""
    from mdfactory.orchestration.mdp import get_mdp_value, parse_mdp
    from mdfactory.orchestration.stages import STAGE_BY_NAME

    parsed = parse_mdp(sim_dir / STAGE_BY_NAME["Production"].mdp_file)
    nsteps, dt = get_mdp_value(parsed, "nsteps"), get_mdp_value(parsed, "dt")
    if not nsteps or not dt or int(nsteps) < 0:
        return None
    return int(nsteps) * float(dt) / 1000.0


def fresh_trial_root(sim_dir: Path) -> Path:
    """Return an empty ``<sim_dir>/.benchmark``, removing a previous sweep's outputs."""
    root = sim_dir / TRIAL_ROOT
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    return root


def build_tpr(sim_dir: Path, root: Path) -> None:
    """Build ``root/bench.tpr`` from the production stage, inside an active Parsl session."""
    from mdfactory.orchestration.apps import get_grompp_app
    from mdfactory.orchestration.stages import STAGE_BY_NAME, stage_index_file
    from mdfactory.setup.protein import min_gmx_version_for_topology

    spec = STAGE_BY_NAME["Production"]
    log = root / "grompp.out"
    grompp = get_grompp_app()(
        mdp_file=spec.mdp_file,
        gro_file=spec.gro_in,
        top_file="topology.top",
        tpr_file=str((root / TRIAL_TPR).relative_to(sim_dir)),
        work_dir=str(sim_dir),
        cpt_file=spec.prereq_cpt,
        maxwarn=spec.maxwarn,
        min_gmx_version=min_gmx_version_for_topology(sim_dir / "topology.top"),
        index_file=stage_index_file(sim_dir),
        stdout=str(log),
        stderr=str(log),
        inputs=[],
    )
    try:
        grompp.result()
    except Exception as exc:
        raise BenchmarkError(f"grompp failed; see {log}") from exc


def link_tpr(trial_dir: Path, root: Path) -> None:
    """Create ``trial_dir`` with a ``bench.tpr`` link to the sweep's shared TPR."""
    trial_dir.mkdir(parents=True)
    (trial_dir / TRIAL_TPR).symlink_to(root / TRIAL_TPR)


def run_pinned(runs: list[tuple[Path, str, list[int]]]) -> list[float | None]:
    """Run every ``(trial_dir, script, cores)`` at once, each pinned to its cores.

    Each run's output goes to ``trial_dir/mdrun.out``; the result is each run's
    ns/day from ``trial_dir/bench.log``, or None when it has no performance line.
    Logical CPUs are counted, so with SMT a core here is a hardware thread.
    """
    node = os.sched_getaffinity(0)
    for _, _, cores in runs:
        if not set(cores) <= node:
            raise BenchmarkError(f"Cores {cores} are not all available on this node.")
    started = []
    for trial_dir, script, cores in runs:
        out = open(trial_dir / "mdrun.out", "w")
        command = ["taskset", "-c", ",".join(map(str, cores)), "bash", "-c", script]
        started.append((subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT), out))
    for process, out in started:
        process.wait()
        out.close()
    return [read_ns_per_day(trial_dir / "bench.log") for trial_dir, _, _ in runs]


def _round_trip_yaml() -> YAML:
    """Return a YAML reader/writer that keeps quotes, block styles and comments."""
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    return yaml


def _prepend_init(prefix: str, user_init: object) -> object:
    """Prepend ``prefix`` to the user's init, keeping its scalar style and line breaks."""
    text = f"{prefix}; {user_init}"
    if not isinstance(user_init, ScalarString):
        return text
    result = type(user_init)(text)
    if isinstance(user_init, FoldedScalarString):
        offset = len(prefix) + 2
        result.fold_pos = [position + offset for position in user_init.fold_pos]
    return result


def write_campaign_config(
    slurm_yaml: Path,
    fields: dict[str, object],
    output: Path,
    header: str,
    extra_init: str = "",
) -> Path:
    """Write ``slurm_yaml`` with ``fields`` applied to ``output``.

    The input file is never modified. ``fields`` replace their top-level
    counterparts, and ``extra_init`` runs before the user's own
    ``environment.extra_init``. A config without an ``environment`` section
    keeps using the global environment. The Production ``cpus_per_node``
    override is replaced by the benchmarked count. Other stages keep their
    per-worker CPU count, scaled to the campaign's worker count.
    """
    if output.resolve() == slurm_yaml.resolve():
        raise BenchmarkError(f"Refusing to overwrite the input config {slurm_yaml}.")
    yaml = _round_trip_yaml()
    data = yaml.load(slurm_yaml.read_text()) or {}
    original_workers = data.get("max_workers_per_node", 1) or 1
    new_workers = fields.get("max_workers_per_node", original_workers) or 1
    overrides = data.get("stage_overrides", {})
    data.update(fields)
    if extra_init:
        if "environment" not in data:
            data["environment"] = _global_environment()
        environment = data["environment"]
        user_init = environment.get("extra_init", "")
        environment["extra_init"] = (
            _prepend_init(extra_init, user_init) if user_init else extra_init
        )
    kept = {}
    for stage, values in overrides.items():
        stage_values = dict(values)
        if stage == "Production":
            stage_values.pop("cpus_per_node", None)
        elif "cpus_per_node" in stage_values:
            per_worker = (stage_values["cpus_per_node"] or 0) // original_workers
            stage_values["cpus_per_node"] = per_worker * new_workers
        if stage_values:
            kept[stage] = stage_values
    if kept:
        data["stage_overrides"] = kept
    elif "stage_overrides" in data:
        del data["stage_overrides"]

    from mdfactory.orchestration.config import SlurmExecutorConfig

    SlurmExecutorConfig.model_validate(data)
    with output.open("w") as stream:
        stream.write(header)
        yaml.dump(data, stream)
    return output


def _global_environment() -> dict[str, object]:
    """Return the global environment as YAML data; an explicit section replaces it."""
    from mdfactory.orchestration.environment import EnvironmentConfig

    env = EnvironmentConfig.load_global()
    return env.model_dump(mode="json", exclude_defaults=True) if env else {}
