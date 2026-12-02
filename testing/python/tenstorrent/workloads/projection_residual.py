"""Attention output projection fused with a residual add."""

from tilelang.tenstorrent import language as T


def make_projection_residual(size: int = 64):
    """Return ``Output = Attention @ Weight + Residual``."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 32:
        raise ValueError("size must be a positive multiple of 32")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def projection_residual(
        Attention: T.Tensor((size, size), "bfloat16"),
        Weight: T.Tensor((size, size), "bfloat16"),
        Residual: T.Tensor((size, size), "bfloat16"),
        Output: T.Tensor((size, size), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            attention_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            weight_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            residual_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            projected = T.alloc_fragment((size, size), "float32")
            output_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            T.copy(Attention, attention_shared)
            T.copy(Weight, weight_shared)
            T.copy(Residual, residual_shared)
            T.gemm(attention_shared, weight_shared, projected, clear_accum=True)
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = T.cast(
                    projected[row, col] + T.cast(residual_shared[row, col], "float32"),
                    "bfloat16",
                )
            T.copy(output_shared, Output)

    return projection_residual
