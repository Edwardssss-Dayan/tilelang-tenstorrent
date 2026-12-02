"""GEMM, bias, and SiLU fusion adapted from TT-Lang SwiGLU coverage."""

from tilelang.tenstorrent import language as T


def make_silu_linear(size: int = 64):
    """Return the SwiGLU gate path ``silu(A @ B + Bias)``."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 32:
        raise ValueError("size must be a positive multiple of 32")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def silu_linear(
        A: T.Tensor((size, size), "bfloat16"),
        B: T.Tensor((size, size), "bfloat16"),
        Bias: T.Tensor((size, size), "bfloat16"),
        Output: T.Tensor((size, size), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            a_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            b_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            bias_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            accumulator = T.alloc_fragment((size, size), "float32")
            preactivation = T.alloc_fragment((size, size), "float32")
            output_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            T.copy(A, a_shared)
            T.copy(B, b_shared)
            T.copy(Bias, bias_shared)
            T.gemm(a_shared, b_shared, accumulator, clear_accum=True)
            for row, col in T.Tiles(preactivation):
                preactivation[row, col] = accumulator[row, col] + T.cast(bias_shared[row, col], "float32")
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = T.cast(
                    preactivation[row, col] / (T.float32(1.0) + T.exp(-preactivation[row, col])),
                    "bfloat16",
                )
            T.copy(output_shared, Output)

    return silu_linear
