# `polybench` Community Solver Registry & Adapters

This directory contains **optional, MIT-licensed solver adapters** and the solver catalog (`registry.json`).

- **Core `polybench` (`include/polybench/` and `python/polybench/`) has no solver dependencies.** Installing `polybench` does not pull any solver library.
- **No GPL source or solver binaries are vendored here.** Every adapter is a thin MIT wrapper that compiles against or imports a solver only when the user installs or fetches it.
- **Uniform registry format:** Solvers are listed alphabetically in `registry.json` with the same metadata fields (`license`, `website`, `download_url`, `install_cmd`, `capabilities`) and evaluated under the same accuracy, timeout, and `prepare()` timing harness.

## Adding a New Solver Adapter (PR Checklist)

1. Implement `polybench::ISolverAdapter` (C++ in `adapters/cpp/<id>_adapter.hpp`) or `polybench.SolverAdapter` (Python in `adapters/python/<id>_adapter.py`) — OR wrap any language/CLI solver via `polybench.SubprocessCliAdapter` / `polybench.CallableAdapter`.
2. Ensure all data layout conversion (e.g. SoA → AoS) and workspace allocation happen in untimed `prepare(req)`.
3. Add an alphabetical entry to `adapters/registry.json` with `license`, `website`, `download_url`, `install_cmd`, and `capabilities`.
4. Verify with `pytest tests/test_polybench_py.py`.
