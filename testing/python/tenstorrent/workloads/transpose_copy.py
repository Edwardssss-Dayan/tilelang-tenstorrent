"""Standalone non-square transpose followed by elementwise re-entry."""

from tilelang.tenstorrent import language as T


_TILE = 32


def make_transpose_copy(
    rows: int = 64,
    cols: int = 96,
    *,
    dtype: str = "bfloat16",
):
    """Return a standalone transpose that adds one before materialization."""
    for name, value in (("rows", rows), ("cols", cols)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if value % _TILE:
            raise ValueError(f"{name} must be divisible by {_TILE}")
    if dtype not in ("bfloat16", "float32"):
        raise ValueError("dtype must be bfloat16 or float32")

    annotations = {"tt.tile_shape": (_TILE, _TILE), "tt.dfb_block_count": 2}
    one = T.bfloat16(1.0) if dtype == "bfloat16" else T.float32(1.0)

    @T.prim_func
    def transpose_copy(
        A: T.Tensor((rows, cols), dtype),
        Output: T.Tensor((cols, rows), dtype),
    ):
        with T.Kernel(1, 1, threads=1):
            input_shared = T.alloc_shared((rows, cols), dtype, annotations=annotations)
            transposed = T.alloc_fragment((cols, rows), dtype)

            T.copy(A, input_shared)
            T.transpose(input_shared, transposed)
            for row, col in T.Tiles(transposed):
                transposed[row, col] = transposed[row, col] + one
            T.copy(transposed, Output)

    return transpose_copy
