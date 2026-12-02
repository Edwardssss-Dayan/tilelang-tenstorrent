# Tenstorrent compiler workload corpus

This directory owns complete TileLang programs used as shared inputs for
Tenstorrent compiler-completeness tests. Workloads are not pytest tests,
generated Device IR, runtime kernels, or public TileLang APIs.

`registry.py` is the authoritative catalog. It assigns every test variant a
stable ID, factory parameters, capability tags, required compiler stages, and
architectures. `tensor_parallel_linear.py` therefore contributes two cases
without duplicating its source.

SUMMA and FlashAttention remain canonical public examples under
`examples/tenstorrent`. The registry imports their factories instead of keeping
test-only copies. All other corpus factories live in this directory.

## Validation boundaries

Every active case currently requires frontend construction, Device lowering,
Device verification, JSON serialization, and textual TIRX parse/reverification
on Wormhole B0 and Blackhole. These stages run from
`lower/test_tilelang_tenstorrent_workload_corpus.py`.

TTL compilation and hardware execution are separate stages. A workload must
not claim either stage until the corresponding codegen or hardware test consumes
it from the registry. Passing the base corpus does not establish physical L1/DFB
allocation, numerical correctness, deadlock freedom, or performance.

Generated `.tirx` files do not belong here. Parser compatibility fixtures, when
needed, belong under `device_ir/fixtures/`; ad hoc exports belong under `build/`.

## Adding a workload

1. Add one factory module with no pytest assertions or artifact-writing entry
   point.
2. Add every supported variant to `ALL_WORKLOADS` with a stable ID and tags.
3. Extend stage-specific tests before adding `ttl` or `hardware` to the case's
   required stages.
4. Keep expected failures and intentionally unsupported programs in focused
   negative tests rather than the active workload corpus.
