"""First-class workload corpus for Tenstorrent compiler testing."""

from testing.python.tenstorrent.workloads.registry import (
    ALL_WORKLOADS,
    get_workload,
    workloads_for_stage,
    workloads_with_tag,
)
from testing.python.tenstorrent.workloads.spec import WorkloadCase

__all__ = [
    "ALL_WORKLOADS",
    "WorkloadCase",
    "get_workload",
    "workloads_for_stage",
    "workloads_with_tag",
]
