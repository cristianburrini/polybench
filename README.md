# `polybench`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**`polybench`** is a modular, solver-neutral, MIT-licensed framework for evaluating **both numerical accuracy and runtime performance** of univariate polynomial root-finders across arbitrary degrees, arbitrary precisions, warm-start continuation trajectories, and certified/diagnosed solvers.

See [DESIGN.md](DESIGN.md) for the complete architecture and [spec/pbench_format_v1.md](spec/pbench_format_v1.md) for the byte-level `.pbench` v1 interchange specification.

## Key Capabilities

- **Zero-Dependency C++17 Header-Only Core (`include/polybench/`) + Pure Python/NumPy Package (`python/polybench/`)**: Read immutable `.pbench` shards, run standardized & custom evaluators, enforce CI gates, and export JSON/Markdown/Pareto reports with zero link dependency on GMP/MPFR/MPSolve.
- **Strict Inversion of Control**: `polybench` has zero awareness of any concrete solver. External libraries implement a single unified multi-lane `ISolverAdapter::solve(MultiLaneRequest, MultiLaneResponse)` (or derive from the two lean CRTP helpers `ScalarLaneAdapter` / `ScalarWarmLaneAdapter`).
- **Federated Curated Shards & AI-Searchable Catalog**: Auto-generated `manifest.json` v1 (`polybench index build`), JSONL/RAG export (`polybench catalog export`), structured filtering (`polybench catalog query`), and a thin companion Agent Skill ([skills/polybench-selector/SKILL.md](skills/polybench-selector/SKILL.md)).
- **Globally Unique `case_id` & `coeff_hash`**: Every polynomial carries `<dataset_id>/<local_id>` + 64-bit FNV-1a content fingerprint across logs, reports, `--case` filters, and auto-exported 1-case repro shards.
- **Arbitrary-Precision 3-Tier Compatibility Model**: High-precision offline oracle roots (`256`–`1024` bits) evaluate solvers across `FP32`, `FP64`, `DD106`, `QD212`, `MP_DYADIC`, and `MP_RATIONAL` with mathematically sound precision rules (`coeff_exact_bits` vs `oracle_bits`).

## Quick Start

### C++17 (CMake / Header-Only)

```cmake
include(FetchContent)
FetchContent_Declare(
  polybench
  GIT_REPOSITORY https://github.com/cristianburrini/polybench.git
  GIT_TAG v1.0.0
)
FetchContent_MakeAvailable(polybench)
target_link_libraries(my_eval PRIVATE polybench::polybench)
```

### Python

```bash
pip install -e .
polybench catalog query --manifest manifests/public_manifest.json --tag quartic
polybench catalog export --manifest manifests/public_manifest.json --format jsonl
```

## Building & Testing

```bash
# C++17 self-tests
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# Python self-tests (including cross-language C++ <-> Python .pbench binary tests)
pytest tests/
```
