# Python API & CLI Reference

Core `polybench` requires only `numpy>=1.22` and has no solver dependencies.

---

## 1. Loading & Filtering Datasets

```python
import polybench as pb

store = pb.DatasetStore.from_manifests(
    ["manifests/public_manifest.json"],
    cache_dir="/tmp/polybench_cache",
)

# Query metadata without downloading binary shards
entries = store.query(
    tags=["quartic"],
    exclude_tags=["soak"],
    domain="real",
    max_bits=53,
    recommended_for="pr_gate",
)

# Fetch, SHA-256 verify, and load selected shards (transparently inflates .pbench.gz)
datasets = store.select(ids=["quartic_toms_table1_26", "quartic_extreme_scales"])
ds = datasets[0]

print(ds.dataset_id, ds.num_polys, ds.case_ids[:3])
```

### Selecting a Single Case or Subset

```python
# Look up by local_id or full case_id
idx = pb.notebook.find_case_index(ds, "case_22")
single_case_ds = ds.subset_lanes([idx])  # LoadedDataset with 1 polynomial

# Or let Runner filter directly via case_ids=[...]
report = runner.run_solver(adapter, [ds], mode="full", case_ids=["case_22", "case_14"])
```

---

## 2. Wrapping Solvers (`SolverAdapter`)

### A. Any Python Callable (`CallableAdapter`)

```python
import numpy as np
import polybench as pb

# Scalar callable: receives 1D ascending array c[0..D]
np_roots = pb.CallableAdapter("np-roots", lambda c: np.roots(c[::-1]))

# Batched SoA callable: receives 2D array of shape (D+1, N)
def batched_quad(v):
    b, c = v[1] / v[2], v[0] / v[2]
    d = np.sqrt(np.maximum(0.0, b * b - 4.0 * c))
    return np.stack([0.5 * (-b + d), 0.5 * (-b - d)], axis=1), np.full(v.shape[1], 2, dtype=np.int32)

quad_batch = pb.CallableAdapter("quad-batch", batched_quad, batched=True, real_only=True)
```

### B. Any Language or Binary via CLI (`SubprocessCliAdapter`)

Communicates over newline-delimited JSON (`stdin`/`stdout`) with per-case timeout and automatic worker restart if a polynomial hangs:

- **Input line:** `{"case_id": "...", "degree": D, "is_complex": false, "coeffs": [c0, ..., cD]}`
- **Output line:** `{"status": "ok"|"timeout"|"error", "nreal": k, "roots": [[re, im], ...]}`

```python
cli_adapter = pb.SubprocessCliAdapter(
    "my-rust-solver",
    ["./target/release/my_poly_worker"],
    timeout_s=2.0,
)
```

### C. Self-Contained C++ Snippet with Hang Isolation (`build_cpp_cli_adapter`)

Compiles once into a SHA-256 cached binary (`~/.cache/polybench/cpp_adapters`) with POSIX `fork()` + `alarm()` isolation per polynomial:

```python
cpp_adapter = pb.build_cpp_cli_adapter(
    "my-cpp-quad",
    includes_cpp="#include <cmath>",
    solve_body_cpp="""
        double b = c_real[1] / c_real[2], c = c_real[0] / c_real[2];
        double d = std::sqrt(std::max(0.0, b * b - 4.0 * c));
        out.nreal = 2;
        out.roots[0] = {0.5 * (-b - d), 0.0};
        out.roots[1] = {0.5 * (-b + d), 0.0};
    """,
    real_only=True,
    supported_degrees=[2],
    timeout_s=2.0,
)
```

### D. Full `SolverAdapter` Subclass (Batch / Warm-Start / Certified)

Subclass `pb.SolverAdapter`, implement `metadata() -> pb.SolverMetadata`, optional untimed `prepare(req)` for layout conversion/workspace allocation, and `solve(req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus`. See [`adapters/python/numpy_adapters.py`](../adapters/python/numpy_adapters.py) for reference implementations.

---

## 3. Running Evaluations (`Runner`, `GatePolicy`, Evaluators)

```python
runner = pb.Runner(evaluators=[
    pb.ForwardAccuracyEvaluator(),
    pb.BackwardStabilityEvaluator(),
    pb.RealRootEvaluator(),
    pb.PerformanceEvaluator(warmup=1, repeats=5, min_bench_ms=0.0),
])

report = runner.compare(
    adapters=[np_roots],
    datasets=datasets,
    mode="full",                  # or "sample" with per_dataset=64 / fraction=0.1
    eval_mode=pb.EvalMode.STANDARD,  # STANDARD | REAL_ONLY | REAL_INTERVAL | FIRST_ROOT
    capture_cases=True,           # retains per-case details for interactive drilldown
    gate=pb.GatePolicy(max_bwd_err=1e-10, max_non_finite=0.0),
)

print(report.to_markdown())
report.write_json("report.json")
```

### Available Standard Evaluators

| Evaluator | Metrics Produced |
| :--- | :--- |
| `ForwardAccuracyEvaluator` | `fwd_median`, `fwd_p90`, `fwd_p95`, `fwd_p99`, `fwd_p999`, `fwd_max`, `non_finite_count`, `cond_norm_max` |
| `BackwardStabilityEvaluator` | `bwd_median`, `bwd_p90`, `bwd_p99`, `bwd_p999`, `bwd_max` |
| `RealRootEvaluator` | `nreal_exact_match_rate`, `nreal_mismatch_count`, `real_fwd_max` |
| `IntervalRealRootEvaluator` | `interval_nreal_exact_match_rate`, `interval_nreal_well_cond_mismatches`, `interval_fwd_max` |
| `FirstRootEvaluator` | `hit_rate`, `false_miss_count`, `false_hit_count`, `first_root_fwd_max` |
| `CertificationSoundnessEvaluator` | `false_certifications`, `rouche_bijection_failures`, `certified_rate` |
| `DiagnosticsCalibrationEvaluator` | `cond_est_ratio_median`, `diag_flagged_rate` |
| `WarmStartEvaluator` | `warm_hit_rate_pct` |
| `PerformanceEvaluator` | `ns_per_poly_median`, `ns_per_poly_p90`, `ns_per_poly_p99`, `mpolys_per_sec`, `timed_window_ms`, `working_set_bytes`, `soak_batch_p99_ms` |
| `ProceduralGraphicsSanityEvaluator` | `gfx_interval_violations`, `gfx_first_root_violations`, `gfx_non_finite_count` (oracle-free sanity checks on procedural soak) |

### Streaming Soak & Procedural Generators (`v1.9.0`)

```python
# Bounded-RAM shard-by-shard streaming evaluation
entries = store.query(recommended_for="nightly_soak")
report = runner.compare_streaming([adapter], store, entries, mode="full")

# Deterministic SplitMix64 procedural soak (zero disk footprint)
print(pb.list_procedural_recipes())
soak_report = runner.run_procedural_soak(
    [adapter],
    recipe="near_biquad_fam123_real",
    total_polys=262_144,
    chunk_size=65_536,
    seed=0x504F4C5942454E43,
)
```

### Offline Mathematical Certification & Catalog Doc Generation (`v1.9.0`)

```python
# Certify a static shard with exact dyadic/rational arithmetic + Vieta factor-expansion proof
cert = pb.certify_shard("shards/quartic_toms_table1_26.pbench.gz", verify_bits=256)
assert cert.passed
print(cert.cert_hash, cert.max_vieta_err, cert.max_residual_err)

# O(1) manifest certification verification (no mpmath or shard download needed)
ok, issues = pb.verify_manifest_certifications("manifests/public_manifest.json")
assert ok, issues

# Generate deterministic Markdown / HTML catalog docs
md = pb.generate_catalog_markdown(
    ["manifests/public_manifest.json", "manifests/soak_manifest.json"],
    title="polybench Public & Soak Dataset Catalog",
)
```

---

## 4. Interactive Notebook & Diagnostics API (`polybench.notebook`)

| Function | Purpose |
| :--- | :--- |
| `show_solver_registry(path)` | Display alphabetical HTML table of `adapters/registry.json` |
| `show_troubleshooting_dashboard(report, ...)` | 2-level interactive Dataset → Test Cases → Case Inspector HTML dashboard with inline SVG plots |
| `show_issue_report(bundle_run_result)` | 3-level interactive Issue → Dataset → Test Cases → Case Inspector HTML dashboard |
| `inspect_case_summary(ds, case_id, ...)` | Return structured dict of coefficients, 256-bit oracle roots, solver roots, `fwd_err`, `bwd_err` |
| `render_case_diagnostics_svg(case_result, ...)` | Return crisp inline SVG (complex plane + `asinh(P(x)/scale)`) without matplotlib |
| `plot_case_diagnostics(ds, case_id, ...)` | Render high-DPI matplotlib figure (complex plane + `asinh(P(x)/scale)`) |

---

## 5. CLI Reference (`polybench`)

See [`docs/cli_tools.md`](cli_tools.md) for full flag documentation and workflows.

```bash
polybench index build --dir shards/ --name my-v1 --compress gzip --certify --output manifest.json
polybench certify path/to/shard.pbench.gz --verify-bits 256 --workers 8
polybench certify --verify-manifest manifests/public_manifest.json --verify-manifest manifests/soak_manifest.json
polybench catalog query --manifest manifests/public_manifest.json --tag quartic --exclude-tag soak
polybench catalog export --manifest manifests/public_manifest.json --output catalog.jsonl
polybench catalog docs --manifest manifests/public_manifest.json --manifest manifests/soak_manifest.json --output docs/datasets.md
polybench catalog docs --manifest manifests/public_manifest.json --manifest manifests/soak_manifest.json --check docs/datasets.md
polybench inspect path/to/shard.pbench.gz --cases 5
polybench fetch --manifest manifests/public_manifest.json --recommended-for pr_gate --exclude-tag soak --verify-cert --cache-dir /tmp/pb_cache
polybench dashboard ingest --report r.json --history h.jsonl --platform linux-x86_64
polybench dashboard build --history h.jsonl --out-dir _site
polybench dashboard check --history h.jsonl --max-slowdown-pct 15
polybench issue validate bundle.json
polybench issue encode bundle.json
polybench issue decode "pbissue1:..."
polybench issue run bundle.json --manifest manifests/public_manifest.json --html-out report.html
```
