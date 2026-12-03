from __future__ import annotations

import importlib.util
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tilelang import tvm
from tvm.target import Target

from tilelang.tenstorrent import codegen, lower_tenstorrent_ir
from tilelang.tenstorrent.ttl_codegen.artifact import (
    TenstorrentTTLModuleNode,
    build_module_metadata,
)
from tilelang.tenstorrent.ttl_codegen.bindings import TTLANG_REVISION, load_bindings
from testing.python.tenstorrent.workloads.elementwise_add import (
    make_elementwise_add,
)


TARGET = Target({"kind": "tenstorrent", "arch": "wormhole_b0"})


@pytest.mark.parametrize("fail", [False, True])
def test_if_transient_state_isolated_across_nested_branches(fail):
    from tilelang.tenstorrent.ttl_codegen.stmt import TTLStatementEmitterMixin

    emitter = TTLStatementEmitterMixin()
    emitter._reset_transient_state()
    original = object()
    emitter.compute_values[0] = original
    outer_values = emitter.compute_values
    outer_transfers = emitter.completed_pipe_transfers
    emitter.scalar = SimpleNamespace(emit=lambda value: value)
    emitter.bindings = SimpleNamespace(
        ir=SimpleNamespace(InsertionPoint=lambda block: nullcontext()),
        scf=SimpleNamespace(
            IfOp=lambda **kwargs: SimpleNamespace(then_block=object(), else_block=object()),
            YieldOp=lambda values: None,
        ),
    )
    nested = SimpleNamespace(condition=True, then_case="nested_then", else_case="nested_else")

    def emit(branch):
        assert emitter.compute_values == {0: original}
        assert not emitter.completed_pipe_transfers
        if branch == "then":
            emitter.emit_if(nested)
            assert emitter.compute_values == {0: original}
        emitter.compute_values[1] = branch
        emitter.completed_pipe_transfers.add(branch)
        if fail and branch == "else":
            raise RuntimeError("branch failed")

    emitter.emit_statement = emit
    statement = SimpleNamespace(condition=True, then_case="then", else_case="else")
    if fail:
        with pytest.raises(RuntimeError, match="branch failed"):
            emitter.emit_if(statement)
    else:
        emitter.emit_if(statement)
    assert emitter.compute_values is outer_values
    assert emitter.compute_values == {0: original}
    assert emitter.completed_pipe_transfers is outer_transfers
    assert not emitter.completed_pipe_transfers


@pytest.mark.parametrize("fail", [False, True])
def test_loop_restores_scope_and_publishes_only_carried_results(fail):
    from tilelang.tenstorrent.ttl_codegen.stmt import TTLStatementEmitterMixin

    emitter = TTLStatementEmitterMixin()
    emitter._reset_transient_state()

    class Value(str):
        type = "tensor"

    emitter.loop_states[2] = Value("state_init")
    emitter.accumulators[3] = Value("acc_init")
    emitter.context = object()
    emitter.entry_block = object()
    emitter.next_state_cb = 10
    emitter.scalar_values = {"i": "outer_i"}
    emitter.scalar = SimpleNamespace(emit=lambda value: value, index_constant=lambda value: value)
    emitter._loop_carried_bindings = lambda body: (("loop_states", 2), ("accumulators", 3))
    yields = []

    def make_loop(lower, upper, step, carried):
        assert (lower, upper, step) == (0, 2, 1)
        assert carried == []
        return SimpleNamespace(
            body=object(),
            induction_variable="inner_i",
            inner_iter_args=("state_arg", "acc_arg"),
            results=("state_result", "acc_result"),
        )

    class InsertionPoint:
        def __new__(cls, block):
            return nullcontext()

        at_block_begin = staticmethod(lambda block: nullcontext())

    waits = []

    def wait(value_type, cb):
        name = "state" if cb.identifier == 10 else "acc"
        suffix = "arg" if cb.identifier not in waits else "result"
        waits.append(cb.identifier)
        return Value(name + "_" + suffix)

    emitter.bindings = SimpleNamespace(
        ir=SimpleNamespace(
            InsertionPoint=InsertionPoint,
            RankedTensorType=lambda value: SimpleNamespace(shape=[1, 1], element_type="tile"),
            UnitAttr=SimpleNamespace(get=lambda context: object()),
        ),
        ttl=SimpleNamespace(
            CircularBufferType=SimpleNamespace(get=lambda *args: "cb"),
            bind_cb=lambda typ, identifier, **kwargs: SimpleNamespace(identifier=identifier, owner=SimpleNamespace(attributes={})),
            cb_reserve=lambda *args: object(),
            store=lambda *args: None,
            cb_push=lambda *args: None,
            cb_pop=lambda *args: None,
            cb_wait=wait,
            attach_cb=lambda typ, value, cb: value,
        ),
        arith=SimpleNamespace(addi=lambda left, right: left + right),
        scf=SimpleNamespace(ForOp=make_loop, YieldOp=yields.append),
    )

    def emit(body):
        assert emitter.scalar_values["i"] == "inner_i"
        assert emitter.loop_states[2] == "state_arg"
        assert emitter.accumulators[3] == "acc_arg"
        emitter.loop_states[2] = Value("state_yield")
        emitter.accumulators[3] = Value("acc_yield")
        emitter.compute_values[5] = "local"
        if fail:
            raise RuntimeError("loop failed")

    emitter.emit_statement = emit
    statement = SimpleNamespace(min=0, extent=2, loop_var="i", body=object())
    if fail:
        with pytest.raises(RuntimeError, match="loop failed"):
            emitter.emit_for(statement)
        assert emitter.loop_states == {2: "state_init"}
        assert emitter.accumulators == {3: "acc_init"}
    else:
        emitter.emit_for(statement)
        assert yields == [[]]
        assert emitter.loop_states == {2: "state_result"}
        assert emitter.accumulators == {3: "acc_result"}
    assert emitter.scalar_values == {"i": "outer_i"}
    assert not emitter.compute_values


def _device_add():
    frontend = make_elementwise_add(32, 32, core_rows=1, dtype="float32")
    return lower_tenstorrent_ir(tvm.IRModule({"main": frontend}), TARGET)


def test_real_flash_attention_preserves_intra_tile_broadcast():
    _real_bindings()
    from examples.tenstorrent.flash_attn import make_flash_attention
    from ttl.passmanager import PassManager

    program = make_flash_attention(
        batch=1,
        heads=1,
        seq_q=64,
        seq_kv=32,
        head_dim=32,
        core_q=2,
        core_bh=1,
        block_q=32,
        block_kv=32,
        accum_dtype="bfloat16",
    )
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    assert "ttl.block.broadcast" in artifact.inspect_source()
    with artifact.context:
        manager = PassManager.parse("builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})", context=artifact.context)
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()
    assert "unary_bcast" in artifact.inspect_source()


def test_loop_carried_collection_excludes_local_initializers_in_nested_body():
    from tvm import tirx
    from tilelang.tenstorrent.ttl_codegen.stmt import TTLStatementEmitterMixin

    emitter = TTLStatementEmitterMixin()
    emitter.resource_id = lambda operand, kind: int(operand)

    def call(name, *args):
        return tirx.Evaluate(tirx.Call("handle", tvm.ir.Op.get("tl.tt." + name), [tirx.IntImm("int32", arg) for arg in args]))

    body = tirx.SeqStmt(
        [
            call("compute_value_state_init", 5, 0),
            call("compute_value_state_input", 0, 5),
            call("accumulator_init", 7),
            call("gemm_update", 0, 0, 7),
            tirx.For(
                tirx.Var("j", "int32"),
                0,
                2,
                tirx.ForKind.SERIAL,
                tirx.SeqStmt(
                    [
                        call("compute_value_state_yield", 3, 0),
                        call("compute_value_state_input", 0, 1),
                        call("gemm_update", 0, 0, 4),
                    ]
                ),
            ),
        ]
    )
    assert emitter._loop_carried_bindings(body) == (("loop_states", 1), ("loop_states", 3), ("accumulators", 4))


def test_codegen_prepare_trusts_lower_verified_device_ir(monkeypatch):
    device = _device_add()

    def unexpected(*_args, **_kwargs):
        raise AssertionError("Codegen must not repeat Device verification or mapping preflight")

    import tilelang.tenstorrent.transform as transform

    monkeypatch.setattr(transform, "VerifyTenstorrentDeviceIR", unexpected)
    assert codegen.prepare_ttl_codegen(device, TARGET).same_as(device)


def test_codegen_mapping_error_occurs_at_emitter(monkeypatch):
    from tilelang.tenstorrent.ttl_codegen import module

    device = _device_add()
    attempts = []

    def missing_bindings():
        attempts.append(True)
        raise ImportError("pinned TT-Lang unavailable")

    monkeypatch.setattr(module, "load_bindings", missing_bindings)
    with pytest.raises(ImportError, match="pinned TT-Lang unavailable"):
        codegen.build_ttl_without_compile(device, TARGET)
    assert attempts == [True]


def test_codegen_prepare_keeps_target_stage_checks():
    structured = tvm.IRModule().with_attr("tt.ir_stage", "structured")
    with pytest.raises(ValueError, match="requires Device IR"):
        codegen.prepare_ttl_codegen(structured, TARGET)
    device = _device_add()
    with pytest.raises(ValueError, match="architecture mismatch"):
        codegen.prepare_ttl_codegen(
            device,
            Target({"kind": "tenstorrent", "arch": "blackhole"}),
        )


def test_ttl_module_metadata_is_deterministic_and_complete():
    device = _device_add()
    left = build_module_metadata(device)
    right = build_module_metadata(device)
    assert left == right
    assert left.target_arch == "wormhole_b0"
    assert left.launch_grid == (1, 1)
    assert [entry.effect for entry in left.tensor_abi] == ["input", "input", "output"]
    assert [entry.shape for entry in left.tensor_abi] == [(32, 32)] * 3
    assert len(left.contract_digest) == 64
    assert len(left.build_digest) == 64
    assert [entry[0] for entry in left.source_map_summary] == [
        "main_brisc",
        "main_ncrisc",
        "main_trisc",
    ]


class _Module:
    def __init__(self):
        self.operation = object()
        self.body = object()

    def __str__(self):
        return "module { }"


def test_ttl_module_node_owns_module_and_allows_one_pipeline():
    metadata = build_module_metadata(_device_add())
    context = object()
    module = _Module()
    artifact = TenstorrentTTLModuleNode(context, module, metadata, object())
    assert artifact.context is context
    assert artifact.mlir_module is module
    assert artifact.inspect_source() == "module { }"
    with artifact.exclusive_mutation() as owned:
        assert owned is module
        with pytest.raises(RuntimeError, match="concurrent"), artifact.exclusive_mutation():
            pass
    with pytest.raises(RuntimeError, match="already been consumed"), artifact.exclusive_mutation():
        pass


def test_program_hash_includes_compiler_policy(monkeypatch):
    from tilelang.tenstorrent import ttlang_adapter

    metadata = build_module_metadata(_device_add())
    artifact = TenstorrentTTLModuleNode(object(), _Module(), metadata, object())
    monkeypatch.setattr(ttlang_adapter, "_package_version", lambda _name: "test")
    left = ttlang_adapter.stable_program_hash(
        artifact,
        compiler_options=("maximize_dst", True),
    )
    right = ttlang_adapter.stable_program_hash(
        artifact,
        compiler_options=("maximize_dst", False),
    )
    assert left != right
    assert left == ttlang_adapter.stable_program_hash(
        artifact,
        compiler_options=("maximize_dst", True),
    )


def _real_bindings():
    if importlib.util.find_spec("ttl") is None:
        pytest.skip(f"requires pinned TT-Lang compiler {TTLANG_REVISION}")
    return load_bindings()


def test_real_current_add_emits_in_memory_ttl_and_compiles():
    _real_bindings()
    from ttl.passmanager import PassManager

    artifact = codegen.build_ttl_without_compile(_device_add(), TARGET)
    assert isinstance(artifact, TenstorrentTTLModuleNode)
    source = artifact.inspect_source()
    assert source.count("func.func") == 3
    assert "ttl.add" in source
    assert "ttl.cb_push" in source
    assert "ttl.cb_pop" in source
    with artifact.context:
        manager = PassManager.parse(
            "builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})",
            context=artifact.context,
        )
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()
    assert "ttl.add" not in str(artifact)


@pytest.mark.parametrize("storage_format", ["bfp_bf8", "bfp_bf4"])
@pytest.mark.parametrize("route", ["tensor_transfer", "computed_transfer"])
def test_real_bfp_communication_compiles(storage_format, route):
    _real_bindings()
    from ttl.passmanager import PassManager
    from testing.python.tenstorrent.frontend.test_tilelang_tenstorrent_storage_format import communication_program

    program = communication_program(storage_format, route == "computed_transfer")
    device = lower_tenstorrent_ir(tvm.IRModule({"main": program}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    with artifact.context:
        manager = PassManager.parse("builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})", context=artifact.context)
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()


@pytest.mark.parametrize("storage_format", ["", "bfp_bf8", "bfp_bf4"])
@pytest.mark.parametrize("gather", [False, True])
def test_collective_codegen_reports_unsupported_dynamic_resource_selection(storage_format, gather):
    _real_bindings()
    from testing.python.tenstorrent.frontend.test_tilelang_tenstorrent_storage_format import collective_program
    from tilelang.tenstorrent.ttl_codegen.resources import ResourceResolutionError

    device = lower_tenstorrent_ir(tvm.IRModule({"main": collective_program(storage_format, gather)}), TARGET)
    with pytest.raises(ResourceResolutionError, match="dynamic.*family-row selection"):
        codegen.build_ttl_without_compile(device, TARGET)


def test_real_current_loop_state_emits_explicit_dfb_state():
    _real_bindings()
    from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import (
        make_loop_carried_fragment_update,
    )

    frontend = make_loop_carried_fragment_update(8)
    device = lower_tenstorrent_ir(tvm.IRModule({"main": frontend}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    source = artifact.inspect_source()
    assert "scf.for" in source
    assert "iter_args" not in source
    assert "ttl.compiler_allocated" in source
    artifact.operation.verify()


@pytest.mark.parametrize("reduction", ["sum", "max"])
def test_real_current_reduction_compile_only(reduction):
    _real_bindings()
    from ttl.passmanager import PassManager
    from testing.python.tenstorrent.backend.test_tilelang_tenstorrent_capabilities import (
        keepdims_reduction,
    )

    device = lower_tenstorrent_ir(
        tvm.IRModule({"main": keepdims_reduction("float32", reduction)}),
        TARGET,
    )
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    assert "ttl.reduce" in artifact.inspect_source()
    with artifact.context:
        manager = PassManager.parse(
            "builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})",
            context=artifact.context,
        )
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()


def test_real_current_summa_pipenet_compile_only():
    _real_bindings()
    from ttl.passmanager import PassManager
    from examples.tenstorrent.summa import make_summa

    frontend = make_summa(
        core_m=2,
        core_n=2,
        k_stages=2,
        block_m=32,
        block_n=32,
        block_k=32,
        accum_dtype="bfloat16",
    )
    device = lower_tenstorrent_ir(tvm.IRModule({"main": frontend}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    source = artifact.inspect_source()
    assert "ttl.pipenet_foreach_src" in source
    assert "ttl.pipenet_foreach_dst" in source
    assert source.count("func.func") == 3
    with artifact.context:
        manager = PassManager.parse(
            "builtin.module(ttl-to-ttkernel-pipeline{lower-to-emitc=false})",
            context=artifact.context,
        )
        manager.enable_verifier(True)
        manager.run(artifact.operation)
        artifact.operation.verify()


@pytest.mark.parametrize("seq_kv", [32, 64])
def test_real_flash_attention_nested_loop_state_codegen(seq_kv):
    _real_bindings()
    from examples.tenstorrent.flash_attn import make_flash_attention

    frontend = make_flash_attention(
        batch=2,
        heads=1,
        seq_q=128,
        seq_kv=seq_kv,
        head_dim=32,
        core_q=2,
        core_bh=1,
        accum_dtype="bfloat16",
    )
    device = lower_tenstorrent_ir(tvm.IRModule({"main": frontend}), TARGET)
    artifact = codegen.build_ttl_without_compile(device, TARGET)
    assert "iter_args" not in artifact.inspect_source()
    assert "ttl.compiler_allocated" in artifact.inspect_source()
    artifact.operation.verify()


def test_real_dynamic_dfb_family_selection_is_explicitly_unsupported():
    _real_bindings()
    from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_lower_shared_grid_v04 import (
        all_gather,
    )

    device = lower_tenstorrent_ir(tvm.IRModule({"main": all_gather}), TARGET)
    with pytest.raises(NotImplementedError, match="resource-selection support"):
        codegen.build_ttl_without_compile(device, TARGET)
