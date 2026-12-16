# `polybench` Documentation

`polybench` is a modular, MIT-licensed evaluation and benchmarking framework for univariate polynomial root-finders in C++17 and Python. It separates **oracle dataset generation**, **solver execution**, **accuracy/timing evaluation**, and **interactive reporting** via a deterministic binary `.pbench` shard format.

## Documentation Index

| Document | Contents |
| :--- | :--- |
| **[Architecture & Design Concepts](concepts.md)** | Why decoupled offline oracles + procedural soak (Option B), 3-tier precision compatibility, `(L × T)` multi-lane execution, zero-dep `.pbench.gz` compression, mathematical certification (`cert_hash`), and repro promotion |
| **[CLI & Offline Tooling Reference](cli_tools.md)** | Complete guide to `polybench index`, `certify`, `catalog query/export/docs`, `fetch`, `inspect`, `soak`, `dashboard`, `issue`, and offline producers |
| **[Datasets & Shard Catalog](datasets.md)** | Auto-generated (`polybench catalog docs`) catalog of all certified public & deep-oracle `.pbench(.gz)` shards, scenario classes, certification hashes, and soak working sets |
| **[Python API Reference](api_python.md)** | `DatasetStore`, `Runner` (in-memory, streaming, procedural soak), `GatePolicy`, `SolverAdapter`, `certify`, `catalog_docs`, `generators`, and `polybench.notebook` |
| **[C++17 Header-Only API Reference](api_cpp.md)** | `<polybench/polybench.hpp>`, zero-dep `gzip.hpp`, `ISolverAdapter`, untimed `prepare()`, multi-lane views, `compare_streaming`, `generators.hpp`, and CMake integration |
| **[Off-Band Multi-Issue Reporting](issue_reporting.md)** | Creating, encoding, and running multi-issue bug report bundles via `notebooks/issue_report.ipynb` or `polybench issue` CLI |
| **[Solver Registry & Adapters](../adapters/README.md)** | Optional MIT adapter wrappers (`adapters/registry.json`) and PR checklist for adding solvers |

## Interactive Notebooks

| Notebook | Purpose | Colab |
| :--- | :--- | :--- |
| **[`notebooks/dataset_solver_explorer.ipynb`](../notebooks/dataset_solver_explorer.ipynb)** | Interactive 3-step Dataset & Solver Explorer: browse 51 shards, compare built-in solvers on latency & error rate, drill into cases, and build Issue Bundles | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/dataset_solver_explorer.ipynb) |
| **[`notebooks/issue_report.ipynb`](../notebooks/issue_report.ipynb)** | Generic multi-issue bug report runner accepting an off-band `.json` bundle or `pbissue1:` token via drag-and-drop or textarea | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/issue_report.ipynb) |
| **[`notebooks/01_api_and_case_analysis.ipynb`](../notebooks/01_api_and_case_analysis.ipynb)** | Hands-on API demo: querying shards, running a solver on a single case vs. subset vs. full dataset, custom adapters, and matplotlib diagnostics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/01_api_and_case_analysis.ipynb) |
| **[`notebooks/polybench_workbench.ipynb`](../notebooks/polybench_workbench.ipynb)** | Code-first multi-solver evaluation workbench with Solver Registry and Dataset → Test Case drilldown | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/polybench_workbench.ipynb) |

## Architecture Overview

```mermaid
flowchart LR
    M["Federated Manifests (JSON)"] --> S["DatasetStore (SHA-256 Verified Cache)"]
    S --> L["LoadedDataset (.pbench v1 Shards)"]
    L --> R["Runner (Multi-Lane Request + Timed Window)"]
    A["ISolverAdapter / SolverAdapter"] --> R
    R --> E["Composable Evaluators (Fwd, Bwd, Real, Interval, First-Root, Cert, Warm, Perf)"]
    E --> O1["JSON / Markdown Reports"]
    E --> O2["CI Regression Dashboard (HTML / MD)"]
    E --> O3["Interactive Notebook Drilldown (Issue -> Dataset -> Case)"]
```

## Installation

### Python (core requires only `numpy>=1.22`)

```bash
git clone https://github.com/cristianburrini/polybench.git
pip install -e polybench
```

Optional extras:
- `pip install -e "polybench[dev]"` (`pytest`)
- `pip install -e "polybench[producers]"` (`mpmath` for generating new oracle shards)
- `pip install matplotlib` (optional, for high-DPI `plot_case_diagnostics` figures; inline SVG plots inside dashboards require no extra packages)

### C++17 (header-only, zero external dependencies)

Add `polybench/include` to your include path (or via CMake `add_subdirectory(polybench)` and link `polybench::polybench`), then:

```cpp
#include <polybench/polybench.hpp>
```
