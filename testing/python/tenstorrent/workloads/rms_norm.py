"""Standalone RMSNorm workload adapted from TT-Lang transformer coverage."""

from tilelang.tenstorrent import language as T


def make_rms_norm(rows: int = 64, hidden: int = 64, *, epsilon: float = 1.0e-5):
    """Return BF16 RMSNorm with FP32 statistics and learned scale."""
    if rows <= 0 or hidden <= 0 or rows % 32 or hidden % 32:
        raise ValueError("rows and hidden must be positive multiples of 32")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}
    inv_hidden = T.float32(1.0 / hidden)
    epsilon_value = T.float32(float(epsilon))

    @T.prim_func
    def rms_norm(
        X: T.Tensor((rows, hidden), "bfloat16"),
        Weight: T.Tensor((rows, hidden), "bfloat16"),
        Output: T.Tensor((rows, hidden), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            x_shared = T.alloc_shared((rows, hidden), "bfloat16", annotations=metadata)
            weight_shared = T.alloc_shared((rows, hidden), "bfloat16", annotations=metadata)
            square = T.alloc_fragment((rows, hidden), "float32")
            row_sum = T.alloc_fragment((rows, 1), "float32")
            output_shared = T.alloc_shared((rows, hidden), "bfloat16", annotations=metadata)
            T.copy(X, x_shared)
            T.copy(Weight, weight_shared)
            for row, col in T.Tiles(square):
                square[row, col] = T.cast(x_shared[row, col], "float32") * T.cast(x_shared[row, col], "float32")
            T.reduce_sum(square, row_sum, dim=1, clear=True)
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = T.cast(
                    T.cast(x_shared[row, col], "float32")
                    * T.rsqrt(row_sum[row, 0] * inv_hidden + epsilon_value)
                    * T.cast(weight_shared[row, col], "float32"),
                    "bfloat16",
                )
            T.copy(output_shared, Output)

    return rms_norm
