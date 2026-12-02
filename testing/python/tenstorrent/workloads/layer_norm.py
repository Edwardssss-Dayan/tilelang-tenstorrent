"""LayerNorm workload for reduction, broadcast, and SFPU Device lowering."""

from tilelang.tenstorrent import language as T


_TILE = 32


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def make_layer_norm(
    rows: int = 64,
    hidden: int = 64,
    *,
    core_rows: int = 2,
    input_dtype: str = "bfloat16",
    stats_dtype: str = "float32",
    output_dtype: str | None = None,
    epsilon: float = 1.0e-5,
):
    """Return an aligned row-parallel LayerNorm PrimFunc.

    Weight and Bias are row-expanded because the current shared-DFB contract
    requires tile-aligned allocation extents. Statistics remain FP32 until the
    final output materialization.
    """
    output_dtype = input_dtype if output_dtype is None else output_dtype
    for name, value in (("rows", rows), ("hidden", hidden), ("core_rows", core_rows)):
        _positive_int(name, value)
    if rows % core_rows:
        raise ValueError(f"rows={rows} must be divisible by core_rows={core_rows}")
    block_rows = rows // core_rows
    if block_rows % _TILE or hidden % _TILE:
        raise ValueError("local row blocks and hidden must be divisible by 32")
    if (input_dtype, stats_dtype, output_dtype) not in {
        ("bfloat16", "float32", "bfloat16"),
        ("float32", "float32", "float32"),
    }:
        raise ValueError("supported LayerNorm dtype triples are BF16/FP32/BF16 and FP32/FP32/FP32")
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon!r}")

    annotations = {"tt.tile_shape": (_TILE, _TILE), "tt.dfb_block_count": 2}
    parameter_annotations = {"tt.tile_shape": (_TILE, _TILE), "tt.dfb_block_count": 1}
    inv_hidden = T.float32(1.0 / hidden)
    epsilon_value = T.float32(float(epsilon))

    @T.prim_func
    def layer_norm(
        X: T.Tensor((rows, hidden), input_dtype),
        Weight: T.Tensor((block_rows, hidden), input_dtype),
        Bias: T.Tensor((block_rows, hidden), input_dtype),
        Output: T.Tensor((rows, hidden), output_dtype),
    ):
        with T.Kernel(1, core_rows, threads=1) as (_core_x, core_y):
            row_begin = core_y * block_rows
            x_shared = T.alloc_shared((block_rows, hidden), input_dtype, annotations=annotations)
            weight_shared = T.alloc_shared((block_rows, hidden), input_dtype, annotations=parameter_annotations)
            bias_shared = T.alloc_shared((block_rows, hidden), input_dtype, annotations=parameter_annotations)
            output_shared = T.alloc_shared((block_rows, hidden), output_dtype, annotations=annotations)
            centered_square = T.alloc_fragment((block_rows, hidden), stats_dtype)
            row_sum = T.alloc_fragment((block_rows, 1), stats_dtype)
            row_variance_sum = T.alloc_fragment((block_rows, 1), stats_dtype)

            T.copy(X[row_begin : row_begin + block_rows, 0:hidden], x_shared)
            T.copy(Weight, weight_shared)
            T.copy(Bias, bias_shared)

            T.reduce_sum(x_shared, row_sum, dim=1, clear=True)
            for row, col in T.Tiles(centered_square):
                centered_square[row, col] = T.cast(x_shared[row, col], stats_dtype) - row_sum[row, 0] * inv_hidden
            for row, col in T.Tiles(centered_square):
                centered_square[row, col] = centered_square[row, col] * centered_square[row, col]
            T.reduce_sum(centered_square, row_variance_sum, dim=1, clear=True)

            for row, col in T.Tiles(output_shared):
                output_shared[row, col] = T.cast(
                    (T.cast(x_shared[row, col], stats_dtype) - row_sum[row, 0] * inv_hidden)
                    * T.rsqrt(row_variance_sum[row, 0] * inv_hidden + epsilon_value)
                    * T.cast(weight_shared[row, col], stats_dtype)
                    + T.cast(bias_shared[row, col], stats_dtype),
                    output_dtype,
                )

            T.copy(
                output_shared,
                Output[row_begin : row_begin + block_rows, 0:hidden],
            )

    return layer_norm
