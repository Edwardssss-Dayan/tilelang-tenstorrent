"""Deep SFPU-style unary chain adapted from TT-Lang fusion coverage."""

from tilelang.tenstorrent import language as T


def make_deep_unary_chain(size: int = 32):
    """Return a staged sigmoid/tanh/abs/relu expression chain."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 32:
        raise ValueError("size must be a positive multiple of 32")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def deep_unary_chain(
        A: T.Tensor((size, size), "bfloat16"),
        B: T.Tensor((size, size), "bfloat16"),
        C: T.Tensor((size, size), "bfloat16"),
        Output: T.Tensor((size, size), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            a_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            b_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            c_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            value = T.alloc_fragment((size, size), "float32")
            output_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            T.copy(A, a_shared)
            T.copy(B, b_shared)
            T.copy(C, c_shared)
            for row, col in T.Tiles(value):
                value[row, col] = T.tanh(T.tanh(T.abs(T.cast(a_shared[row, col], "float32"))))
            for row, col in T.Tiles(value):
                value[row, col] = T.abs(T.tanh(value[row, col] + T.cast(b_shared[row, col], "float32")))
            for row, col in T.Tiles(value):
                value[row, col] = T.max(
                    value[row, col] + T.cast(c_shared[row, col], "float32"),
                    T.float32(0.0),
                )
            for row, col in T.Tiles(value):
                value[row, col] = T.tanh(T.abs(value[row, col] / (T.float32(1.0) + T.exp(-value[row, col]))))
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = T.cast(T.tanh(T.tanh(T.abs(value[row, col]))), "bfloat16")
            T.copy(output_shared, Output)

    return deep_unary_chain
