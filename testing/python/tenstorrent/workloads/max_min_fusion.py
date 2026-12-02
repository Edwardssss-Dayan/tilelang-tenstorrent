"""Fused maximum-plus-minimum workload adapted from TT-Lang tests."""

from tilelang.tenstorrent import language as T


def make_max_min_fusion(size: int = 64):
    """Return ``max(A, B) + min(A, B)`` over an aligned BF16 matrix."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 32:
        raise ValueError("size must be a positive multiple of 32")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def max_min_fusion(
        A: T.Tensor((size, size), "bfloat16"),
        B: T.Tensor((size, size), "bfloat16"),
        Output: T.Tensor((size, size), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            a_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            b_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            output_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            T.copy(A, a_shared)
            T.copy(B, b_shared)
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = T.max(a_shared[row, col], b_shared[row, col]) + T.min(a_shared[row, col], b_shared[row, col])
            T.copy(output_shared, Output)

    return max_min_fusion
