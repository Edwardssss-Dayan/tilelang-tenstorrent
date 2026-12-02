"""Shared in-memory Device IR validation for Tenstorrent workloads."""

from dataclasses import dataclass

from tilelang import tvm
from tilelang.tenstorrent import device_ir as D
from tilelang.tenstorrent import lower_tenstorrent_ir, transform
from tvm import ir
from tvm.script import from_source


@dataclass(frozen=True)
class DeviceIRRoundTrip:
    """The verified modules and textual IR produced by one round-trip."""

    device: object
    restored_json: object
    tirx_source: str
    restored_tirx: object


def _verify(module):
    verified = transform.VerifyTenstorrentDeviceIR()(module)
    assert verified.same_as(module)


def lower_and_roundtrip(function, *, symbol: str, arch: str) -> DeviceIRRoundTrip:
    """Lower and verify a PrimFunc through JSON and textual TIRX round-trips."""
    target = tvm.target.Target({"kind": "tenstorrent", "arch": arch})
    device = lower_tenstorrent_ir(tvm.IRModule({symbol: function}), target)
    _verify(device)

    restored_json = ir.load_json(ir.save_json(device))
    ir.assert_structural_equal(device, restored_json)
    _verify(restored_json)

    tirx_source = D.device_ir_to_tirx(device)
    restored_tirx = from_source(tirx_source)
    _verify(restored_tirx)

    return DeviceIRRoundTrip(
        device=device,
        restored_json=restored_json,
        tirx_source=tirx_source,
        restored_tirx=restored_tirx,
    )


__all__ = ["DeviceIRRoundTrip", "lower_and_roundtrip"]
