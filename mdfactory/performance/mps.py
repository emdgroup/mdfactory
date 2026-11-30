# ABOUTME: CUDA MPS daemon commands for sharing one GPU between simulations
# ABOUTME: Start/stop snippets used by the GPU benchmark and the config it writes
"""CUDA MPS daemon snippets.

MPS lets independent simulations share one GPU with better throughput than
CUDA's default time-slicing. The daemon is node-wide and must be started before
the first CUDA context is created. It belongs to the allocation's cgroup, so
Slurm kills it when the job ends.
"""

#: Start the daemon. Fails when the driver does not provide MPS.
MPS_START = "nvidia-cuda-mps-control -d"

#: Stop the daemon; the pipe may already be gone, which is not an error.
MPS_STOP = "echo quit | nvidia-cuda-mps-control"


def campaign_init() -> str:
    """Return the worker-init line that starts MPS, tolerating a driver without it.

    Without MPS, concurrent simulations still share the GPU through CUDA's
    time-slicing, only slower.
    """
    return f"{MPS_START} 2>/dev/null || true"
