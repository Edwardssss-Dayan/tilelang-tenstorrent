"""RMSNorm, two-layer MLP, squared ReLU, and residual fusion."""

from tilelang.tenstorrent import language as T


def make_norm_mlp_residual(size: int = 64, *, epsilon: float = 1.0e-5):
    """Return the fused Transformer MLP fixture from TT-Lang coverage."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0 or size % 32:
        raise ValueError("size must be a positive multiple of 32")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise ValueError("epsilon must be positive")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}
    inv_size = T.float32(1.0 / size)
    epsilon_value = T.float32(float(epsilon))

    @T.prim_func
    def norm_mlp_residual(
        X: T.Tensor((size, size), "bfloat16"),
        Residual: T.Tensor((size, size), "bfloat16"),
        WFC: T.Tensor((size, size), "bfloat16"),
        WProj: T.Tensor((size, size), "bfloat16"),
        Output: T.Tensor((size, size), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            x_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            residual_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            wfc_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            wproj_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            square = T.alloc_fragment((size, size), "float32")
            row_sum = T.alloc_fragment((size, 1), "float32")
            normalized = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            hidden = T.alloc_fragment((size, size), "float32")
            activation = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            projected = T.alloc_fragment((size, size), "float32")
            output_shared = T.alloc_shared((size, size), "bfloat16", annotations=metadata)
            T.copy(X, x_shared)
            T.copy(Residual, residual_shared)
            T.copy(WFC, wfc_shared)
            T.copy(WProj, wproj_shared)
            for row, col in T.Tiles(square):
                square[row, col] = T.cast(x_shared[row, col], "float32") * T.cast(x_shared[row, col], "float32")
            T.reduce_sum(square, row_sum, dim=1, clear=True)
            for row, col in T.Tiles(normalized):
                normalized[row, col] = T.cast(
                    T.cast(x_shared[row, col], "float32") * T.rsqrt(row_sum[row, 0] * inv_size + epsilon_value),
                    "bfloat16",
                )
            T.gemm(normalized, wfc_shared, hidden, clear_accum=True)
            for row, col in T.Tiles(activation):
                activation[row, col] = T.cast(
                    T.max(hidden[row, col], T.float32(0.0)) * T.max(hidden[row, col], T.float32(0.0)),
                    "bfloat16",
                )
            T.gemm(activation, wproj_shared, projected, clear_accum=True)
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = T.cast(
                    projected[row, col] + T.cast(residual_shared[row, col], "float32"),
                    "bfloat16",
                )
            T.copy(output_shared, Output)

    return norm_mlp_residual
