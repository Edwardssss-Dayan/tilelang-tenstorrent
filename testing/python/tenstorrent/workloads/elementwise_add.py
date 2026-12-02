"""Static multicore elementwise-add workload for current Device lowering."""

from tilelang.tenstorrent import language as T


_TILE = 32


def make_elementwise_add(
    rows: int = 64,
    cols: int = 64,
    *,
    core_rows: int = 2,
    dtype: str = "bfloat16",
):
    """Return a row-partitioned BF16 or FP32 elementwise-add PrimFunc."""
    for name, value in (("rows", rows), ("cols", cols), ("core_rows", core_rows)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if rows % core_rows:
        raise ValueError("rows must be divisible by core_rows")
    block_rows = rows // core_rows
    if block_rows % _TILE or cols % _TILE:
        raise ValueError("each local block must be divisible by 32")
    if dtype not in ("bfloat16", "float32"):
        raise ValueError(f"dtype must be bfloat16 or float32, got {dtype!r}")

    metadata = {"tt.tile_shape": (_TILE, _TILE), "tt.dfb_block_count": 2}

    @T.prim_func
    def elementwise_add(
        A: T.Tensor((rows, cols), dtype),
        B: T.Tensor((rows, cols), dtype),
        Output: T.Tensor((rows, cols), dtype),
    ):
        with T.Kernel(1, core_rows, threads=1) as (_core_x, core_y):
            begin = core_y * block_rows
            a_shared = T.alloc_shared((block_rows, cols), dtype, annotations=metadata)
            b_shared = T.alloc_shared((block_rows, cols), dtype, annotations=metadata)
            output_shared = T.alloc_shared((block_rows, cols), dtype, annotations=metadata)
            T.copy(A[begin : begin + block_rows, 0:cols], a_shared)
            T.copy(B[begin : begin + block_rows, 0:cols], b_shared)
            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = a_shared[row, col] + b_shared[row, col]
            T.copy(output_shared, Output[begin : begin + block_rows, 0:cols])

    return elementwise_add
