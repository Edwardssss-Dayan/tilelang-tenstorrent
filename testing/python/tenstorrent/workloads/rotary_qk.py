"""Simplified fused rotary transform for Q and K tensors."""

from tilelang.tenstorrent import language as T


def make_rotary_qk(rows: int = 64, hidden: int = 64):
    """Return the TT-Lang fixture semantics ``Q*Cos, K*Cos``."""
    if rows <= 0 or hidden <= 0 or rows % 32 or hidden % 32:
        raise ValueError("rows and hidden must be positive multiples of 32")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def rotary_qk(
        Q: T.Tensor((rows, hidden), "bfloat16"),
        K: T.Tensor((rows, hidden), "bfloat16"),
        Cos: T.Tensor((rows, hidden), "bfloat16"),
        QOutput: T.Tensor((rows, hidden), "bfloat16"),
        KOutput: T.Tensor((rows, hidden), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            q_shared = T.alloc_shared((rows, hidden), "bfloat16", annotations=metadata)
            k_shared = T.alloc_shared((rows, hidden), "bfloat16", annotations=metadata)
            cos_shared = T.alloc_shared((rows, hidden), "bfloat16", annotations=metadata)
            q_output = T.alloc_shared((rows, hidden), "bfloat16", annotations=metadata)
            k_output = T.alloc_shared((rows, hidden), "bfloat16", annotations=metadata)
            T.copy(Q, q_shared)
            T.copy(K, k_shared)
            T.copy(Cos, cos_shared)
            for row, col in T.Tiles(q_output):
                q_output[row, col] = q_shared[row, col] * cos_shared[row, col]
            for row, col in T.Tiles(k_output):
                k_output[row, col] = k_shared[row, col] * cos_shared[row, col]
            T.copy(q_output, QOutput)
            T.copy(k_output, KOutput)

    return rotary_qk
