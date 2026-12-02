# Tenstorrent tests

Tenstorrent-specific tests are grouped by compiler and execution boundary:

- `frontend/`: DSL construction, TIRX capture, allocation metadata, topology,
  transfers, and collectives.
- `lower/`: Tenstorrent pass-pipeline, structured fallback, shared-grid
  formation, compute, accumulator, and composition tests.
- `device_ir/`: Device IR schema, verification, compaction, resource, and
  lifetime tests.
- `semantics/`: CPU/NumPy logical reference models. These are not hardware
  execution tests.
- `backend/`: target registration, capabilities, and lazy backend imports.
- `codegen/`: TTL emission and optional TT-Lang boundary tests.
- `hardware/`: gated end-to-end tests that execute compiled kernels through
  TTNN on a Tenstorrent device; see its README for environment requirements.
- `workloads/`: the first-class kernel corpus shared by compiler-stage tests.
  Its registry records stable variants, capability tags, required stages, and
  architectures; workload modules contain no pytest assertions or generated IR.
- `_support/`: reusable non-test modules. It currently contains the shared
  Device IR mutation/traversal helpers, round-trip validation, and NumPy
  reference models. Modules in this directory must not use the `test_` prefix.

Superseded Device IR, PipeNet, and versioned TTL-emitter tests are removed from
active collection; Git history remains their archive. Environment-gated tests
must correspond to a compiler or hardware path that is still supported.

Run the dedicated suite from the repository root:

```bash
python -m pytest -q testing/python/tenstorrent
```

Run the complete frontend-to-Device-IR workload matrix with:

```bash
python -m pytest -q \
  testing/python/tenstorrent/lower/test_tilelang_tenstorrent_workload_corpus.py
```

Changes to native Tenstorrent passes must be rebuilt before running the suite.
Passing frontend, Lower, Device IR, or CPU reference tests does not establish
TTL compilation, TTNN execution, device numerical correctness, or performance.
