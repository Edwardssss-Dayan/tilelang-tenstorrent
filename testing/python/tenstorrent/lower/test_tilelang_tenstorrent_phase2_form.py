from __future__ import annotations

import pytest
from tvm import ir, tirx
from tvm.ir import Op

from tilelang import tvm
from tilelang.backend import create_backend_context
from tilelang.tenstorrent import execution_backend, transform

from testing.python.tenstorrent.lower.test_tilelang_tenstorrent_phase0_contract import (
    FRONTEND_PROGRAMS,
)


TARGET_CONFIG = {"kind": "tenstorrent", "arch": "wormhole_b0"}


def _context(monkeypatch):
    monkeypatch.setattr(execution_backend.importlib.util, "find_spec", lambda _: object())
    return create_backend_context(
        TARGET_CONFIG,
        target_host="c",
        execution_backend="ttnn",
    )


def test_form_add_is_deterministic(monkeypatch):
    context = _context(monkeypatch)
    first = context.lower(tvm.IRModule({"add": FRONTEND_PROGRAMS["add"]}))
    second = context.lower(tvm.IRModule({"add": FRONTEND_PROGRAMS["add"]}))
    ir.assert_structural_equal(first, second)
    assert ir.structural_hash(first) == ir.structural_hash(second)
    assert str(first) == str(second)


def test_form_add_rejects_incomplete_dataflow_without_mutating_input(monkeypatch):
    context = _context(monkeypatch)
    malformed = tirx.transform.BindTarget(context.target)(tvm.IRModule({"add": FRONTEND_PROGRAMS["add"]}))
    for compiler_pass in (
        transform.ValidateTenstorrentFrontendIR(),
        transform.CanonicalizeTTElementwise(),
        transform.VerifyTTComputeBlocks(),
        transform.NormalizeTenstorrentLaunch(),
        transform.NormalizeTenstorrentBufferMetadata(),
        transform.NormalizeTenstorrentRegions(),
        transform.InferTenstorrentTensorLayout(),
        transform.LegalizeTenstorrentTileOps(),
        transform.NormalizeTenstorrentTopology(),
    ):
        malformed = compiler_pass(malformed)

    changed = False

    def drop_input_copy(node):
        nonlocal changed
        if isinstance(node, tirx.SeqStmt) and len(node.seq) == 4:
            candidate = node.seq[2]
            if (
                isinstance(candidate, tirx.Evaluate)
                and isinstance(candidate.value, tirx.Call)
                and isinstance(candidate.value.op, Op)
                and candidate.value.op.name == "tl.tt.tile_compute"
            ):
                changed = True
                return tirx.SeqStmt(list(node.seq[1:]))
        return None

    func = malformed["add"]
    body = tirx.stmt_functor.ir_transform(func.body, None, drop_input_copy)
    assert changed
    malformed["add"] = func.with_body(body, func.span)
    before = ir.save_json(malformed)

    with pytest.raises(ValueError, match="read-before-write"):
        transform.FormTenstorrentDeviceProgram()(malformed)

    assert ir.save_json(malformed) == before
