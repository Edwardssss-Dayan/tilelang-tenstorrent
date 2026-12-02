"""Data model for the Tenstorrent compiler workload corpus."""

from dataclasses import dataclass
import re
from typing import Callable


WORKLOAD_STAGES = frozenset(
    {
        "frontend",
        "device_ir",
        "json",
        "tirx",
        "ttl",
        "hardware",
    }
)
BASE_REQUIRED_STAGES = frozenset({"frontend", "device_ir", "json", "tirx"})

WorkloadFactory = Callable[..., object]


@dataclass(frozen=True)
class WorkloadCase:
    """One stable compiler-test variant of a workload factory."""

    id: str
    factory: WorkloadFactory
    tags: frozenset[str]
    parameters: tuple[tuple[str, object], ...] = ()
    architectures: tuple[str, ...] = ("wormhole_b0", "blackhole")
    required_stages: frozenset[str] = BASE_REQUIRED_STAGES

    def __post_init__(self) -> None:
        if re.fullmatch(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*", self.id) is None:
            raise ValueError(f"invalid workload id {self.id!r}")
        if not callable(self.factory):
            raise TypeError(f"workload {self.id!r} factory must be callable")
        if not self.tags:
            raise ValueError(f"workload {self.id!r} must have at least one tag")
        if not self.architectures:
            raise ValueError(f"workload {self.id!r} must have at least one architecture")
        parameter_names = [name for name, _value in self.parameters]
        if len(parameter_names) != len(set(parameter_names)):
            raise ValueError(f"workload {self.id!r} has duplicate parameters")
        unknown_stages = self.required_stages - WORKLOAD_STAGES
        if unknown_stages:
            raise ValueError(f"workload {self.id!r} has unknown stages: {sorted(unknown_stages)}")

    @property
    def symbol(self) -> str:
        """Return an IR-safe symbol derived from the stable workload ID."""
        return self.id.replace(".", "_")

    @property
    def source_module(self) -> str:
        """Return the Python module owning the canonical factory."""
        return self.factory.__module__

    def build(self):
        """Construct the frontend PrimFunc for this case."""
        return self.factory(**dict(self.parameters))


__all__ = [
    "BASE_REQUIRED_STAGES",
    "WORKLOAD_STAGES",
    "WorkloadCase",
]
