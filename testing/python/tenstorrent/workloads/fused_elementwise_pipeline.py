"""Pipelined SFPU-heavy elementwise workload for current Device lowering."""

from tilelang.tenstorrent import language as T


_TILE = 32


def make_fused_elementwise_pipeline(
    blocks: int = 4,
    *,
    num_stages: int = 2,
    input_dtype: str = "bfloat16",
    compute_dtype: str = "float32",
    output_dtype: str = "bfloat16",
):
    """Return an independent-block pipeline using cast, sqrt, log, and tanh."""
    for name, value in (("blocks", blocks), ("num_stages", num_stages)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if num_stages > 32:
        raise ValueError("num_stages must not exceed 32")
    if (input_dtype, compute_dtype, output_dtype) != (
        "bfloat16",
        "float32",
        "bfloat16",
    ):
        raise ValueError("the current workload requires BF16/FP32/BF16")

    annotations = {
        "tt.tile_shape": (_TILE, _TILE),
        "tt.dfb_block_count": min(blocks, num_stages),
    }

    @T.prim_func
    def fused_elementwise_pipeline(
        A: T.Tensor((blocks, _TILE, _TILE), input_dtype),
        Output: T.Tensor((blocks, _TILE, _TILE), output_dtype),
    ):
        with T.Kernel(1, 1, threads=1):
            input_shared = T.alloc_shared((_TILE, _TILE), input_dtype, annotations=annotations)
            output_shared = T.alloc_shared((_TILE, _TILE), output_dtype, annotations=annotations)
            value_fragment = T.alloc_fragment((_TILE, _TILE), compute_dtype)

            for block in T.Pipelined(blocks, num_stages=num_stages):
                T.copy(A[block, 0:_TILE, 0:_TILE], input_shared)
                for row, col in T.Tiles(value_fragment):
                    value_fragment[row, col] = T.tanh(
                        T.log(
                            T.sqrt(
                                T.cast(input_shared[row, col], compute_dtype) * T.cast(input_shared[row, col], compute_dtype)
                                + T.float32(1.0)
                            )
                            + T.float32(1.0)
                        )
                    )
                for row, col in T.Tiles(output_shared):
                    output_shared[row, col] = T.cast(
                        T.min(
                            T.max(
                                value_fragment[row, col],
                                T.float32(-0.75),
                            ),
                            T.float32(0.75),
                        ),
                        output_dtype,
                    )
                T.copy(
                    output_shared,
                    Output[block, 0:_TILE, 0:_TILE],
                )

    return fused_elementwise_pipeline
