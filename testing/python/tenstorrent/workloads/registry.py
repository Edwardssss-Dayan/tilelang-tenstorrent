"""Canonical registry for Tenstorrent compiler-completeness workloads."""

from examples.tenstorrent.flash_attn import make_flash_attention
from examples.tenstorrent.summa import make_summa
from testing.python.tenstorrent.workloads.broadcast_elementwise import (
    make_broadcast_elementwise,
)
from testing.python.tenstorrent.workloads.deep_unary_chain import (
    make_deep_unary_chain,
)
from testing.python.tenstorrent.workloads.elementwise_add import make_elementwise_add
from testing.python.tenstorrent.workloads.elementwise_broadcast_reduce import (
    make_elementwise_broadcast_reduce,
)
from testing.python.tenstorrent.workloads.fused_elementwise_pipeline import (
    make_fused_elementwise_pipeline,
)
from testing.python.tenstorrent.workloads.layer_norm import make_layer_norm
from testing.python.tenstorrent.workloads.matmul_bias import make_matmul_bias
from testing.python.tenstorrent.workloads.matmul_k_accumulation import (
    make_matmul_k_accumulation,
)
from testing.python.tenstorrent.workloads.max_min_fusion import make_max_min_fusion
from testing.python.tenstorrent.workloads.norm_mlp_residual import (
    make_norm_mlp_residual,
)
from testing.python.tenstorrent.workloads.norm_qkv_projection import (
    make_norm_qkv_projection,
)
from testing.python.tenstorrent.workloads.projection_residual import (
    make_projection_residual,
)
from testing.python.tenstorrent.workloads.rms_norm import make_rms_norm
from testing.python.tenstorrent.workloads.rotary_qk import make_rotary_qk
from testing.python.tenstorrent.workloads.silu_linear import make_silu_linear
from testing.python.tenstorrent.workloads.softmax import make_softmax
from testing.python.tenstorrent.workloads.spec import WORKLOAD_STAGES, WorkloadCase
from testing.python.tenstorrent.workloads.tensor_parallel_linear import (
    make_tensor_parallel_linear,
)
from testing.python.tenstorrent.workloads.transpose_copy import make_transpose_copy


def _case(
    workload_id,
    factory,
    *,
    tags,
    parameters=(),
):
    return WorkloadCase(
        id=workload_id,
        factory=factory,
        tags=frozenset(tags),
        parameters=tuple(parameters),
    )


ALL_WORKLOADS = (
    _case(
        "broadcast_elementwise.default",
        make_broadcast_elementwise,
        tags={"broadcast", "elementwise"},
    ),
    _case(
        "deep_unary_chain.default",
        make_deep_unary_chain,
        tags={"elementwise", "sfpu", "stress"},
    ),
    _case(
        "elementwise_add.multicore",
        make_elementwise_add,
        tags={"elementwise", "multicore"},
    ),
    _case(
        "elementwise_broadcast_reduce.default",
        make_elementwise_broadcast_reduce,
        tags={"broadcast", "elementwise", "reduction"},
    ),
    _case(
        "flash_attention.multicore",
        make_flash_attention,
        tags={"attention", "broadcast", "gemm", "multicore", "reduction"},
        parameters=(
            ("batch", 1),
            ("heads", 1),
            ("seq_q", 64),
            ("seq_kv", 64),
            ("head_dim", 32),
            ("core_q", 2),
            ("core_bh", 1),
            ("block_q", 32),
            ("block_kv", 32),
            ("accum_dtype", "bfloat16"),
        ),
    ),
    _case(
        "fused_elementwise_pipeline.default",
        make_fused_elementwise_pipeline,
        tags={"elementwise", "pipeline", "sfpu"},
    ),
    _case(
        "layer_norm.multicore",
        make_layer_norm,
        tags={"broadcast", "multicore", "normalization", "reduction"},
    ),
    _case(
        "matmul_bias.default",
        make_matmul_bias,
        tags={"elementwise", "gemm"},
    ),
    _case(
        "matmul_k_accumulation.default",
        make_matmul_k_accumulation,
        tags={"accumulator", "gemm", "pipeline"},
    ),
    _case(
        "max_min_fusion.default",
        make_max_min_fusion,
        tags={"elementwise", "sfpu"},
    ),
    _case(
        "norm_mlp_residual.default",
        make_norm_mlp_residual,
        tags={"gemm", "normalization", "reduction", "transformer"},
    ),
    _case(
        "norm_qkv_projection.default",
        make_norm_qkv_projection,
        tags={"gemm", "normalization", "reduction", "transformer"},
    ),
    _case(
        "projection_residual.default",
        make_projection_residual,
        tags={"elementwise", "gemm", "transformer"},
    ),
    _case(
        "rms_norm.default",
        make_rms_norm,
        tags={"normalization", "reduction", "sfpu"},
    ),
    _case(
        "rotary_qk.default",
        make_rotary_qk,
        tags={"elementwise", "transformer"},
    ),
    _case(
        "silu_linear.default",
        make_silu_linear,
        tags={"elementwise", "gemm", "sfpu"},
    ),
    _case(
        "softmax.default",
        make_softmax,
        tags={"reduction", "sfpu"},
    ),
    _case(
        "summa.multicore",
        make_summa,
        tags={"broadcast", "gemm", "multicore"},
        parameters=(
            ("core_m", 2),
            ("core_n", 2),
            ("k_stages", 2),
            ("block_m", 32),
            ("block_n", 32),
            ("block_k", 32),
            ("accum_dtype", "bfloat16"),
        ),
    ),
    _case(
        "tensor_parallel_linear.all_gather",
        make_tensor_parallel_linear,
        tags={"collective", "gemm", "multicore"},
        parameters=(("mode", "all_gather"),),
    ),
    _case(
        "tensor_parallel_linear.all_reduce",
        make_tensor_parallel_linear,
        tags={"collective", "gemm", "multicore", "reduction"},
        parameters=(("mode", "all_reduce"),),
    ),
    _case(
        "transpose_copy.non_square",
        make_transpose_copy,
        tags={"data_movement", "elementwise", "transpose"},
    ),
)

_WORKLOADS_BY_ID = {case.id: case for case in ALL_WORKLOADS}
if len(_WORKLOADS_BY_ID) != len(ALL_WORKLOADS):
    raise ValueError("Tenstorrent workload IDs must be unique")


def get_workload(workload_id: str) -> WorkloadCase:
    """Return one workload by its stable ID."""
    try:
        return _WORKLOADS_BY_ID[workload_id]
    except KeyError:
        raise KeyError(f"unknown Tenstorrent workload {workload_id!r}") from None


def workloads_for_stage(stage: str) -> tuple[WorkloadCase, ...]:
    """Return cases that are required to pass one compiler stage."""
    if stage not in WORKLOAD_STAGES:
        raise ValueError(f"unknown Tenstorrent workload stage {stage!r}")
    return tuple(case for case in ALL_WORKLOADS if stage in case.required_stages)


def workloads_with_tag(tag: str) -> tuple[WorkloadCase, ...]:
    """Return cases carrying a capability tag."""
    return tuple(case for case in ALL_WORKLOADS if tag in case.tags)


__all__ = [
    "ALL_WORKLOADS",
    "get_workload",
    "workloads_for_stage",
    "workloads_with_tag",
]
