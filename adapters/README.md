# `polybench` Community Solver Registry & Adapters

This directory contains **optional, MIT-licensed solver adapters** and the symmetric solver catalog (`registry.json`).

- **Core `polybench` (`include/polybench/` and `python/polybench/`) stays 100% solver-agnostic and zero-dependency.** Installing `polybench` never pulls any solver library.
- **No GPL source or competitor binaries are vendored here.** Every adapter is a thin MIT wrapper that compiles against or imports a solver only when the user installs or fetches it.
- **Symmetric rules:** All solvers (open-source and commercial/evaluation SDKs alike) are listed alphabetically in `registry.json` with identical metadata fields (`license`, `website`, `download_url`, `install_cmd`, `capabilities`) and evaluated under identical accuracy, timeout, and layout-neutral `prepare()` timing rules.

## Adding a New Solver Adapter (PR Checklist)

1. Implement `polybench::ISolverAdapter` (C++ in `adapters/cpp/<id>_adapter.hpp`) or `polybench.SolverAdapter` (Python in `adapters/python/<id>_adapter.py`) — OR wrap any language/CLI solver via `polybench.SubprocessCliAdapter` / `polybench.CallableAdapter`.
2. Ensure all data layout conversion (e.g. SoA → AoS) and workspace allocation happen in untimed `prepare(req)`.
3. Add an alphabetical entry to `adapters/registry.json` with `license`, `website`, `download_url`, `install_cmd`, and `capabilities`.
4. Verify with `pytest tests/test_polybench_py.py`.
