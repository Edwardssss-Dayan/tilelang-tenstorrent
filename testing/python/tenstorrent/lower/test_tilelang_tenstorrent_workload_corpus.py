"""Cross-workload frontend-to-Device-IR completeness tests."""

from pathlib import Path

import pytest

from testing.python.tenstorrent._support.device_ir_roundtrip import (
    lower_and_roundtrip,
)
from testing.python.tenstorrent.workloads import ALL_WORKLOADS, workloads_for_stage


_CORPUS_DIR = Path(__file__).parents[1] / "workloads"
_INFRASTRUCTURE_MODULES = {"__init__", "registry", "spec"}


def _device_ir_cases():
    return tuple(
        pytest.param(case, arch, id=f"{case.id}-{arch}") for case in workloads_for_stage("device_ir") for arch in case.architectures
    )


def test_workload_registry_covers_every_local_kernel_module():
    local_modules = {path.stem for path in _CORPUS_DIR.glob("*.py") if path.stem not in _INFRASTRUCTURE_MODULES}
    registered_local_modules = {
        case.source_module.rsplit(".", 1)[-1]
        for case in ALL_WORKLOADS
        if case.source_module.startswith("testing.python.tenstorrent.workloads.")
    }
    assert registered_local_modules == local_modules
    assert len(ALL_WORKLOADS) == 21
    assert len({case.source_module for case in ALL_WORKLOADS}) == 20


@pytest.mark.parametrize("case,arch", _device_ir_cases())
def test_workload_device_ir_roundtrip(case, arch):
    result = lower_and_roundtrip(case.build(), symbol=case.symbol, arch=arch)
    assert result.tirx_source
