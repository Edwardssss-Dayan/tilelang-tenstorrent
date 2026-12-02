"""Broadcast-heavy elementwise expressions with row and column reductions."""

from tilelang.tenstorrent import language as T


def make_elementwise_broadcast_reduce(rows: int = 64, cols: int = 64):
    """Return the paired reduction workload from the TT-Lang specification."""
    if rows <= 0 or cols <= 0 or rows % 32 or cols % 32:
        raise ValueError("rows and cols must be positive multiples of 32")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def elementwise_broadcast_reduce(
        A: T.Tensor((rows, cols), "bfloat16"),
        B: T.Tensor((rows, 32), "bfloat16"),
        C: T.Tensor((32, cols), "bfloat16"),
        D: T.Tensor((32, 32), "bfloat16"),
        Y: T.Tensor((rows, 32), "bfloat16"),
        Z: T.Tensor((32, cols), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            a_shared = T.alloc_shared((rows, cols), "bfloat16", annotations=metadata)
            b_shared = T.alloc_shared((rows, 32), "bfloat16", annotations=metadata)
            c_shared = T.alloc_shared((32, cols), "bfloat16", annotations=metadata)
            d_shared = T.alloc_shared((32, 32), "bfloat16", annotations=metadata)
            expanded_y = T.alloc_fragment((rows, cols), "float32")
            expanded_z = T.alloc_fragment((rows, cols), "float32")
            row_sum = T.alloc_fragment((rows, 1), "float32")
            col_sum = T.alloc_fragment((1, cols), "float32")
            y_shared = T.alloc_shared((rows, 32), "bfloat16", annotations=metadata)
            z_shared = T.alloc_shared((32, cols), "bfloat16", annotations=metadata)
            T.copy(A, a_shared)
            T.copy(B, b_shared)
            T.copy(C, c_shared)
            T.copy(D, d_shared)
            for row, col in T.Tiles(expanded_y):
                expanded_y[row, col] = T.sqrt(
                    T.cast(a_shared[row, col], "float32") * T.cast(a_shared[row, col], "float32")
                    + T.cast(b_shared[row, 0], "float32") * T.cast(b_shared[row, 0], "float32")
                    + T.cast(c_shared[0, col], "float32") * T.cast(c_shared[0, col], "float32")
                    + T.cast(d_shared[0, 0], "float32") * T.cast(d_shared[0, 0], "float32")
                )
            for row, col in T.Tiles(expanded_z):
                expanded_z[row, col] = T.sqrt(
                    T.cast(a_shared[row, col], "float32") * T.cast(a_shared[row, col], "float32")
                    - T.cast(b_shared[row, 0], "float32") * T.cast(b_shared[row, 0], "float32")
                    - T.cast(c_shared[0, col], "float32") * T.cast(c_shared[0, col], "float32")
                    - T.cast(d_shared[0, 0], "float32") * T.cast(d_shared[0, 0], "float32")
                )
            T.reduce_sum(expanded_y, row_sum, dim=1, clear=True)
            T.reduce_sum(expanded_z, col_sum, dim=0, clear=True)
            for row, col in T.Tiles(y_shared):
                y_shared[row, col] = T.cast(row_sum[row, 0], "bfloat16")
            for row, col in T.Tiles(z_shared):
                z_shared[row, col] = T.cast(col_sum[0, col], "bfloat16")
            T.copy(y_shared, Y)
            T.copy(z_shared, Z)

    return elementwise_broadcast_reduce
