"""RMS normalization fused with three independent Q/K/V projections."""

from tilelang.tenstorrent import language as T


def make_norm_qkv_projection(size: int = 64, *, epsilon: float = 1.0e-5):
    """Return RMSNorm followed by Q, K, and V GEMMs."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 32:
        raise ValueError("size must be a positive multiple of 32")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}
    inv_size = T.float32(1.0 / size)
    epsilon_value = T.float32(float(epsilon))

    @T.prim_func
    def norm_qkv_projection(
        X: T.Tensor((size, size), "bfloat16"),
        WQ: T.Tensor((size, size), "bfloat16"),
        WK: T.Tensor((size, size), "bfloat16"),
        WV: T.Tensor((size, size), "bfloat16"),
        Q: T.Tensor((size, size), "bfloat16"),
        K: T.Tensor((size, size), "bfloat16"),
        V: T.Tensor((size, size), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            x_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            wq_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            wk_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            wv_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            square = T.alloc_fragment((size, size), "float32")
            row_sum = T.alloc_fragment((size, 1), "float32")
            normalized = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            q_accumulator = T.alloc_fragment((size, size), "float32")
            k_accumulator = T.alloc_fragment((size, size), "float32")
            v_accumulator = T.alloc_fragment((size, size), "float32")
            q_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            k_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            v_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            T.copy(X, x_shared)
            T.copy(WQ, wq_shared)
            T.copy(WK, wk_shared)
            T.copy(WV, wv_shared)
            for row, col in T.Tiles(square):
                square[row, col] = T.cast(x_shared[row, col], "float32") * T.cast(x_shared[row, col], "float32")
            T.reduce_sum(square, row_sum, dim=1, clear=True)
            for row, col in T.Tiles(normalized):
                normalized[row, col] = T.cast(
                    T.cast(x_shared[row, col], "float32") * T.rsqrt(row_sum[row, 0] * inv_size + epsilon_value),
                    "bfloat16",
                )
            T.gemm(normalized, wq_shared, q_accumulator, clear_accum=True)
            T.gemm(normalized, wk_shared, k_accumulator, clear_accum=True)
            T.gemm(normalized, wv_shared, v_accumulator, clear_accum=True)
            for row, col in T.Tiles(q_shared):
                q_shared[row, col] = T.cast(q_accumulator[row, col], "bfloat16")
            for row, col in T.Tiles(k_shared):
                k_shared[row, col] = T.cast(k_accumulator[row, col], "bfloat16")
            for row, col in T.Tiles(v_shared):
                v_shared[row, col] = T.cast(v_accumulator[row, col], "bfloat16")
            T.copy(q_shared, Q)
            T.copy(k_shared, K)
            T.copy(v_shared, V)

    return norm_qkv_projection
