"""Numerically stable standalone row-wise softmax workload."""

from tilelang.tenstorrent import language as T


def make_softmax(rows: int = 64, cols: int = 64):
    """Return max-subtract, exp, sum, and normalization over the final axis."""
    if rows <= 0 or cols <= 0 or rows % 32 or cols % 32:
        raise ValueError("rows and cols must be positive multiples of 32")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": 2}

    @T.prim_func
    def softmax(
        Input: T.Tensor((rows, cols), "bfloat16"),
        Output: T.Tensor((rows, cols), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            input_shared = T.alloc_shared((rows, cols), "bfloat16", annotations=metadata)
            scores = T.alloc_fragment((rows, cols), "float32")
            row_max = T.alloc_fragment((rows, 1), "float32")
            exponentials = T.alloc_fragment((rows, cols), "float32")
            row_sum = T.alloc_fragment((rows, 1), "float32")
            output_shared = T.alloc_shared((rows, cols), "bfloat16", annotations=metadata)
            T.copy(Input, input_shared)
            for row, col in T.Tiles(scores):
                scores[row, col] = T.cast(input_shared[row, col], "float32")
            T.reduce_max(scores, row_max, dim=1, clear=True)
            for row, col in T.Tiles(exponentials):
                exponentials[row, col] = T.exp(scores[row, col] - row_max[row, 0])
            T.reduce_sum(exponentials, row_sum, dim=1, clear=True)
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = T.cast(exponentials[row, col] / row_sum[row, 0], "bfloat16")
            T.copy(output_shared, Output)

    return softmax
