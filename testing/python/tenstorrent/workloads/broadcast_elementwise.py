"""Elementwise multiply-add with an explicit row-vector broadcast."""

from tilelang.tenstorrent import language as T


_TILE = 32


def make_broadcast_elementwise(rows: int = 64, cols: int = 64):
    """Return ``A * B + C`` with C broadcast from one physical tile row."""
    if rows <= 0 or cols <= 0 or rows % _TILE or cols % _TILE:
        raise ValueError("rows and cols must be positive multiples of 32")
    metadata = {"tt.tile_shape": (_TILE, _TILE), "tt.dfb_block_count": 2}

    @T.prim_func
    def broadcast_elementwise(
        A: T.Tensor((rows, cols), "bfloat16"),
        B: T.Tensor((rows, cols), "bfloat16"),
        C: T.Tensor((_TILE, cols), "bfloat16"),
        Output: T.Tensor((rows, cols), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            a_shared = T.alloc_shared((rows, cols), "bfloat16", annotations=metadata)
            b_shared = T.alloc_shared((rows, cols), "bfloat16", annotations=metadata)
            c_shared = T.alloc_shared((_TILE, cols), "bfloat16", annotations=metadata)
            output_shared = T.alloc_shared((rows, cols), "bfloat16", annotations=metadata)
            T.copy(A, a_shared)
            T.copy(B, b_shared)
            T.copy(C, c_shared)
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = a_shared[row, col] * b_shared[row, col] + c_shared[0, col]
            T.copy(output_shared, Output)

    return broadcast_elementwise
