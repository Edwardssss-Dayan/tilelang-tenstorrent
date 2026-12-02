"""Pipelined full-K GEMM accumulation adapted from TT-Lang coverage."""

from tilelang.tenstorrent import language as T


def make_matmul_k_accumulation(blocks: int = 4, *, num_stages: int = 2):
    """Return a BF16 GEMM that retains an FP32 accumulator across K blocks."""
    for name, value in (("blocks", blocks), ("num_stages", num_stages)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if num_stages > 32:
        raise ValueError("num_stages must not exceed 32")
    metadata = {"tt.tile_shape": (32, 32), "tt.dfb_block_count": num_stages}

    @T.prim_func
    def matmul_k_accumulation(
        A: T.Tensor((32, blocks * 32), "bfloat16"),
        B: T.Tensor((blocks * 32, 32), "bfloat16"),
        Output: T.Tensor((32, 32), "bfloat16"),
    ):
        with T.Kernel(1, 1, threads=1):
            a_shared = T.alloc_shared((32, 32), "bfloat16", annotations=metadata)
            b_shared = T.alloc_shared((32, 32), "bfloat16", annotations=metadata)
            accumulator = T.alloc_fragment((32, 32), "float32")
            T.clear(accumulator)
            for block in T.Pipelined(blocks, num_stages=num_stages):
                begin = block * 32
                T.copy(A[0:32, begin : begin + 32], a_shared)
                T.copy(B[begin : begin + 32, 0:32], b_shared)
                T.gemm(a_shared, b_shared, accumulator)
            T.copy(accumulator, Output)

    return matmul_k_accumulation
