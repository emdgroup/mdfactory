# ABOUTME: HPC performance optimization package for mdfactory.
# ABOUTME: Cluster autodiscovery, CPU affinity, benchmarking, and GPU MPS management.
"""HPC performance optimization utilities.

Modules
-------
cluster
    SLURM cluster autodiscovery — query partitions, node types, accounts, and QOS.
slurm_config
    SLURM configuration models shared across all submission backends.
    ``BaseSlurmConfig`` provides 3-tier autodiscovery for account and partition.
    ``SlurmConfig`` is the submitit backend configuration.
benchmark
    Pieces shared by the single-node benchmarks: inputs, TPR, pinning, config writer.
cpu_benchmark
    Single-node CPU scalability benchmark that writes a campaign SLURM config.
gpu_benchmark
    Single-node GPU sharing benchmark (CUDA MPS) that writes a campaign SLURM config.
"""

from mdfactory.performance import cluster
from mdfactory.performance.slurm_config import BaseSlurmConfig, SlurmConfig

__all__ = ["cluster", "BaseSlurmConfig", "SlurmConfig"]
