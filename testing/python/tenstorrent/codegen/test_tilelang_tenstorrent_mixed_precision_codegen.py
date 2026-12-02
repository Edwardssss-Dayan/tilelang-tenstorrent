"""Required full-K FP32 accumulation is unsupported without a hard compiler API."""

import pathlib
import sys

import pytest

from tilelang import tvm
from tilelang.tenstorrent import codegen, lower_tenstorrent_ir
from tilelang.tenstorrent import language as T

TARGET = tvm.target.Target({"kind": "tenstorrent", "arch": "wormhole_b0"})
METADATA = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}


def mixed_gemm_program():
    @T.prim_func
    def main(A: T.Tensor((64, 64), "bfloat16"), B: T.Tensor((64, 64), "bfloat16"), C: T.Tensor((64, 64), "bfloat16")):
        with T.Kernel(1, 1, threads=1):
            a = T.alloc_shared((64, 64), "bfloat16", annotations=METADATA)
            b = T.alloc_shared((64, 64), "bfloat16", annotations=METADATA)
            accumulator = T.alloc_fragment((64, 64), "float32")
            output = T.alloc_shared((64, 64), "bfloat16", annotations=METADATA)
            T.copy(A, a)
            T.copy(B, b)
            T.clear(accumulator)
            T.gemm(a, b, accumulator)
            T.copy(accumulator, output)
            T.copy(output, C)

    return main


def test_required_full_fp32_is_rejected_before_optional_bindings(monkeypatch):
    from tilelang.tenstorrent import ttlang_adapter
    from tilelang.tenstorrent.ttl_codegen import module
    from tilelang.tenstorrent.ttl_codegen.artifact import TenstorrentTTLModuleNode, build_module_metadata

    device = lower_tenstorrent_ir(tvm.IRModule({"main": mixed_gemm_program()}), TARGET)

    def unexpected_load():
        pytest.fail("unsupported precision must be rejected before loading TT-Lang")

    monkeypatch.setattr(module, "load_bindings", unexpected_load)
    monkeypatch.setattr(ttlang_adapter, "load_bindings", unexpected_load)
    with pytest.raises(NotImplementedError, match="hard-require API"):
        codegen.build_ttl_without_compile(device, TARGET)
    artifact = TenstorrentTTLModuleNode(None, None, build_module_metadata(device), None)
    with pytest.raises(NotImplementedError, match="hard-require API"):
        ttlang_adapter.compile_ttl_module(artifact)


def test_mixed_gemm_rejects_unprovable_full_fp32():
    device = lower_tenstorrent_ir(tvm.IRModule({"main": mixed_gemm_program()}), TARGET)
    with pytest.raises(NotImplementedError, match="hard-require API"):
        codegen.build_ttl_without_compile(device, TARGET)


def test_mixed_attention_rejects_unprovable_full_fp32():
    root = pathlib.Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root / "examples" / "tenstorrent"))
    from flash_attn import make_flash_attention

    program = make_flash_attention(
        batch=1,
        heads=1,
        seq_q=64,
        seq_kv=32,
        head_dim=32,
        core_q=2,
        core_bh=1,
        input_dtype="bfloat16",
        accum_dtype="float32",
        output_dtype="bfloat16",
    )
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    with pytest.raises(NotImplementedError, match="hard-require API"):
        codegen.build_ttl_without_compile(device, TARGET)
