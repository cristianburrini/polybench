# `polybench`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open Workbench In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/polybench_workbench.ipynb)

**`polybench`** is a modular, MIT-licensed framework for measuring **numerical accuracy and runtime performance** of univariate polynomial root-finders across degrees, precisions, warm-start continuation trajectories, interval/first-root queries, and certified/diagnosed solvers.

*Note: `polybench` was created by the authors of `polypp` and is maintained as a standalone MIT-licensed benchmark repository. Core `polybench` has no solver dependencies; adapters in `adapters/` are listed alphabetically and evaluated under the same accuracy, timeout, and timing harness. Contributions adding solvers or datasets are welcome.*

See [docs/README.md](docs/README.md) for product documentation (datasets, Python/C++ APIs, CLI, and off-band issue reporting), [DESIGN.md](DESIGN.md) for architecture, and [spec/pbench_format_v1.md](spec/pbench_format_v1.md) for the `.pbench` v1 interchange specification.

## Key Capabilities

- **Zero-Dependency C++17 Header-Only Core (`include/polybench/`) + Pure Python/NumPy Package (`python/polybench/`)**: Read immutable `.pbench` shards, run standardized & custom evaluators (with `--min-bench-ms` sustained timing windows and `P50 / P90 / P99` latency + error percentiles), enforce CI gates, and build zero-CDN HTML/Markdown dashboards (`polybench dashboard`).
- **126 Curated 2-Oracle Public Benchmark Shards (`datasets-v9`)**: 256-bit & 512-bit MPFR+MPSolve dual-oracle shards covering ACM TOMS 1010, Jenkins–Traub TOMS 493, MPSolve `pol_tests`, Aurentz 1–20, real & complex quartics, degrees $D = 1..70$, warm-start trajectories, FP32 Tier-A, throughput suites, graphics ray-tracing interval/first-root workloads, and robotics SLAM/IK & DSP Root-MUSIC domain benchmarks. Supports combining public manifests with private authenticated GitHub Release manifests (`POLYBENCH_GITHUB_TOKEN` / `GITHUB_TOKEN`).
- **Universal Generic Adapters (`CallableAdapter`, `SubprocessCliAdapter`, `build_cpp_cli_adapter`)**: Evaluate any solver in Python, any CLI language (C++, Rust, Go, Julia, Fortran, MATLAB) over JSON-lines stdio, or any C++ header library with automatic POSIX `fork()+alarm()` per-case hang isolation.
- **Community Solver Registry ([`adapters/registry.json`](adapters/registry.json))**: Alphabetical catalog of optional MIT adapter wrappers (`eigen3`, `ferrari`, `gsl`, `mpsolve`, `numpy`, `polypp`, `scipy`, `yuksel`) with license, website, download/install, and capability metadata.
- **Interactive Notebooks ([`notebooks/`](notebooks/))**:
  - [dataset_solver_explorer.ipynb](notebooks/dataset_solver_explorer.ipynb) — interactive 3-step Dataset & Solver Explorer (browse 126 public shards, compare built-in solvers on latency & accuracy, drill into any case, and export failures as an Issue Bundle)
  - [issue_report.ipynb](notebooks/issue_report.ipynb) — generic multi-issue report runner accepting off-band JSON bundles or `pbissue1:...` tokens with 3-level Issue → Dataset → Case drilldown
  - [01_api_and_case_analysis.ipynb](notebooks/01_api_and_case_analysis.ipynb) — hands-on Python API demo (single case, dataset subset, custom adapters, and matplotlib diagnostics)
  - [polybench_workbench.ipynb](notebooks/polybench_workbench.ipynb) — code-first multi-solver evaluation workbench and Solver Registry explorer

## Quick Start

### C++17 (CMake / Header-Only)

```cmake
include(FetchContent)
FetchContent_Declare(
  polybench
  GIT_REPOSITORY https://github.com/cristianburrini/polybench.git
  GIT_TAG v1.12.0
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
