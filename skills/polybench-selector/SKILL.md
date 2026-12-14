---
name: polybench-selector
description: Select, combine, and inspect polybench polynomial evaluation datasets via persisted manifest catalogs without hardcoding dataset lists. Use when investigating numerical accuracy bugs, selecting targeted shards for a solver change, exporting RAG catalogs, or reproducing a failing case_id.
---

# `polybench` Dataset Selector Skill

Never hardcode dataset filenames or shard lists. Always query the persisted `manifest.json` catalog(s) generated from `.pbench` headers.

## 1. Query Available Shards Before Downloading Binaries

```bash
# Filter by failure mode, math family, tag, degree, or coefficient precision tier
polybench catalog query \
  --manifest <path-or-url-to-manifest.json> \
  [--manifest <private_manifest.json>] \
  [--tag <tag>] \
  [--family <math_family>] \
  [--failure-mode <mode>] \
  [--domain <real|complex>] \
  [--kind <independent|sequence>] \
  [--max-bits <24|53|106|0>] \
  [--recommended-for <pr_gate|targeted_debug|pareto_bench|nightly>] \
  [--json]
```

## 2. Selection Heuristics

- **Targeted bug triage:** Match `--failure-mode` or `--family` first; run with `--mode full` on the matching 1–3 small shards for sub-second iteration.
- **Exact case reproduction:** When a log or `report.json` reports a failing `case_id` (e.g., `quartic_toms_table1_26/case_19`), run with `--case <case_id>` or run directly against the exported 1-case repro `.pbench` file.
- **Cross-precision validation:** Check `coeff_exact_bits` vs. target solver `precision_bits`:
  - `coeff_exact_bits <= solver.precision_bits`: bit-exact evaluation (forward error + Rouché soundness enabled).
  - `coeff_exact_bits > solver.precision_bits`: skipped by default; only pass `--allow-coeff-downcast` when explicitly measuring backward stability on rounded coefficients.
- **Large federated catalogs (1,000+ shards):** Export JSONL for vector/RAG search:
  ```bash
  polybench catalog export --manifest public_manifest.json --manifest private_manifest.json --format jsonl > catalog.jsonl
  ```

## 3. Promoting Failing Cases to Permanent Regressions

1. Reproduce locally using the auto-exported `repro_<dataset>_<local>.pbench` (which preserves the original `case_id` and `coeff_hash`).
2. Fix the solver bug and verify the repro passes.
3. Place the repro shard into the repository's permanent regression directory and regenerate its manifest with `polybench index build`.
