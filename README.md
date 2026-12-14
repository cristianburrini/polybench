# `polybench`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open Workbench In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/polybench_workbench.ipynb)

**`polybench`** is a modular, solver-neutral, MIT-licensed framework and open evaluation hub for measuring **both numerical accuracy and runtime performance** of univariate polynomial root-finders across arbitrary degrees, precisions, warm-start continuation trajectories, interval/first-root graphics queries, and certified/diagnosed solvers.

*Governance & Transparency Note: Originally created by the authors of `polypp` as an open MIT benchmark standard. Core `polybench` is strictly solver-agnostic and zero-dependency; all adapters in `adapters/` (open-source and commercial/evaluation SDKs alike) are listed alphabetically under identical accuracy, timeout, and layout-neutral timing rules, and community PRs for new solvers and datasets are welcome.*

See [DESIGN.md](DESIGN.md) for the architecture and [spec/pbench_format_v1.md](spec/pbench_format_v1.md) for the `.pbench` v1 interchange specification.

## Key Capabilities

- **Zero-Dependency C++17 Header-Only Core (`include/polybench/`) + Pure Python/NumPy Package (`python/polybench/`)**: Read immutable `.pbench` shards, run standardized & custom evaluators (with `--min-bench-ms` sustained timing windows and `P50 / P90 / P99` latency + error percentiles), enforce CI gates, and build zero-CDN HTML/Markdown dashboards (`polybench dashboard`).
- **51 Curated 2-Oracle Shards (`datasets-v5`)**: 256-bit & 512-bit MPFR+MPSolve dual-oracle shards covering ACM TOMS 1010, Jenkins–Traub TOMS 493, MPSolve `pol_tests`, Aurentz 1–20, real & complex quartics, degrees $D = 1..70$, warm-start trajectories, FP32 Tier-A, high-volume 16k/8k/4k/2k soak suites, and graphics ray-tracing interval/first-root workloads.
- **Universal Generic Adapters (`CallableAdapter`, `SubprocessCliAdapter`, `build_cpp_cli_adapter`)**: Evaluate any solver in Python, any CLI language (C++, Rust, Go, Julia, Fortran, MATLAB) over JSON-lines stdio, or any C++ header library with automatic POSIX `fork()+alarm()` per-case hang isolation.
- **Symmetric Community Solver Registry ([`adapters/registry.json`](adapters/registry.json))**: Alphabetical catalog of optional MIT adapter wrappers (`eigen3`, `ferrari`, `gsl`, `mpsolve`, `numpy`, `polypp`, `scipy`, `yuksel`) with uniform license, website, download/install, and capability metadata.
- **Interactive Collaborative Troubleshooting Notebooks ([`notebooks/`](notebooks/))**:
  - [polybench_workbench.ipynb](notebooks/polybench_workbench.ipynb) — interactive multi-solver evaluation & visual root-plane / $P(x)$ debugger
  - [repros/yuksel_cyPolynomial_toms_audit.ipynb](notebooks/repros/yuksel_cyPolynomial_toms_audit.ipynb) — 1-click Colab repro for `cyPolynomial.h` on ACM TOMS 1010 & extreme-scale quartics

## Quick Start

### C++17 (CMake / Header-Only)

```cmake
include(FetchContent)
FetchContent_Declare(
  polybench
  GIT_REPOSITORY https://github.com/cristianburrini/polybench.git
  GIT_TAG v1.4.0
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

# Python self-tests (including C++ <-> Python interop, generic adapters, registry & notebook visualizer)
pytest tests/
```
