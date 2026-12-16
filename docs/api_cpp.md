# C++17 Header-Only API Reference

The C++ core lives under [`include/polybench/`](../include/polybench/) and requires only a C++17 compiler (no external dependencies).

---

## 1. CMake Integration

```cmake
# Option A: add_subdirectory
add_subdirectory(path/to/polybench)
target_link_libraries(my_bench PRIVATE polybench::polybench)

# Option B: header-only include path
target_include_directories(my_bench PRIVATE path/to/polybench/include)
```

---

## 2. Implementing `ISolverAdapter`

All solvers implement the unified multi-lane interface `polybench::ISolverAdapter`. Put **all layout conversion (e.g., SoA → AoS) and workspace allocation inside `prepare(req)`** so the timed `solve(req, resp)` loop measures pure solver computation:

```cpp
#include <polybench/polybench.hpp>
#include <cmath>
#include <vector>

class MyQuadraticAdapter : public polybench::ISolverAdapter {
public:
    polybench::SolverMetadata metadata() const override {
        polybench::SolverMetadata m;
        m.name = "my-quad-fp64";
        m.version = "1.0.0";
        m.isa = "scalar";
        m.threads = 1;
        m.coeff_type = polybench::NumericType::FP64;
        m.precision_bits = 53;
        m.caps = polybench::CAP_NONE;
        m.preferred_layout = polybench::LayoutPreference::SoA_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        // Untimed pre-packing or scratch workspace allocation
        scratch_.resize(req.num_polys);
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.degree != 2 || req.is_complex) return polybench::SolveStatus::UNSUPPORTED;
        auto fv = req.flat_view<double>(); // contiguous (D+1) x N SoA
        const std::size_t N = req.num_polys;
        const double* c0 = fv.data + 0 * N;
        const double* c1 = fv.data + 1 * N;
        const double* c2 = fv.data + 2 * N;
        for (std::size_t i = 0; i < N; ++i) {
            double b = c1[i] / c2[i], c = c0[i] / c2[i];
            double disc = b * b - 4.0 * c;
            auto* dst = resp.poly_roots(i);
            if (disc >= 0.0) {
                double s = std::sqrt(disc);
                dst[0] = {0.5 * (-b - s), 0.0};
                dst[1] = {0.5 * (-b + s), 0.0};
            } else {
                double s = std::sqrt(-disc);
                dst[0] = {-0.5 * b,  0.5 * s};
                dst[1] = {-0.5 * b, -0.5 * s};
            }
        }
        return polybench::SolveStatus::OK;
    }

private:
    std::vector<double> scratch_;
};
```

For real-world adapter examples (Eigen3, GSL, MPSolve, `polypp` Binary SDK, Yuksel `cyPolynomial`), see [`adapters/cpp/`](../adapters/cpp/).

---

## 3. Loading Shards & Running Evaluations

```cpp
#include <polybench/polybench.hpp>
#include <iostream>

int main() {
    using namespace polybench;

    DatasetStore store("/tmp/polybench_cache");
    store.add_manifest_file("manifests/public_manifest.json");

    CatalogQuery q;
    q.ids = {"poly_well_cond_d02"};
    std::vector<LoadedDataset> datasets;
    for (const auto& entry : store.query(q)) {
        datasets.push_back(store.load_entry(entry));
    }

    RunConfig cfg;
    cfg.sampling.mode = SamplingMode::FULL;
    cfg.bench_warmup = 1;
    cfg.bench_repeats = 15;
    cfg.min_bench_ms = 5000.0; // sustained 5-second timed window for P50/P90/P99
    cfg.default_gate.max_bwd_err = 1e-12;
    cfg.default_gate.max_non_finite = 0.0;

    MyQuadraticAdapter adapter;
    Runner runner;
    BenchmarkReport rep = runner.compare({&adapter}, datasets, cfg);

    std::cout << Reporter::to_markdown(rep);
    Reporter::write_json_file("report.json", rep);
    return rep.all_passed() ? 0 : 1;
}
```

---

## 4. Multi-Lane Views & Modes

| Request View / Field | When to Use |
| :--- | :--- |
| `req.flat_view<T>()` | Uniform-degree independent batch (`(D+1) x N` SoA) |
| `req.step_view<T>(t)` | Uniform-steps continuation sequence (`(D+1) x L` at step `t`) for warm-start solvers |
| `req.lane_coeffs<T>(m, t)` | General AoS access for variable-degree datasets |
| `req.eval_mode` | `STANDARD`, `REAL_ONLY`, `CERTIFIED`, `DIAGNOSED`, `REAL_INTERVAL`, `FIRST_ROOT` |
| `req.options` | `interval_min`, `interval_max`, `rel_tol`, `abs_tol`, `target_digits`, `polish_level` |

---

## 5. Transparent `.pbench.gz` Decompression (`gzip.hpp`)

`PbenchReader::load_file()` and `PbenchReader::load_bytes()` automatically detect the RFC 1952 gzip magic bytes (`0x1f 0x8b`) and inflate `.pbench.gz` streams in-memory using the zero-dependency header-only inflater in [`include/polybench/gzip.hpp`](../include/polybench/gzip.hpp) (with RFC 1952 CRC-32 and ISIZE verification).

`DatasetStore` supports both compressed `.pbench.gz` shards and pre-decompressed `.pbench` caches:
- `CatalogQuery::exclude_tags` filters out heavy tiers (e.g., `q.exclude_tags = {"soak", "tier_c"}`).
- `ManifestDataset` exposes `compression`, `compressed_size_bytes`, `uncompressed_size_bytes`, `uncompressed_sha256`, and `cert_hash` / `cert_version`.

---

## 6. Bounded-RAM Streaming Soak & Procedural Generators (`v1.9.0`)

### A. Streaming Multi-Shard Evaluation (`Runner::compare_streaming`)

Instead of pre-loading every shard into RAM simultaneously, stream shards one by one through `DatasetStore`:

```cpp
CatalogQuery q;
q.recommended_for = "nightly_soak";
auto entries = store.query(q);

RunConfig cfg;
cfg.bench_repeats = 5;
cfg.min_bench_ms = 2000.0;
BenchmarkReport rep = runner.compare_streaming({&adapter}, store, entries, cfg);
```

Each shard is loaded, evaluated, and destroyed before the next shard is inflated, keeping peak memory bounded by the largest single shard. `PerformanceEvaluator` records `working_set_bytes`, `soak_polys_evaluated`, `soak_batch_p50_ms`, `soak_batch_p99_ms`, and `soak_batch_max_ms`.

### B. Deterministic Procedural Soak (`generators.hpp` & `Runner::run_procedural_soak`)

For 256k–100M polynomial DRAM / OpenMP / CUDA soak runs without gigabyte disk shards, use the deterministic SplitMix64 generator library in [`include/polybench/generators.hpp`](../include/polybench/generators.hpp):

```cpp
ProceduralSoakConfig soak;
soak.recipe = "near_biquad_fam123_real"; // or list via list_procedural_recipes()
soak.total_polys = 1'000'000;
soak.chunk_size = 65536;
soak.seed = 0x504F4C5942454E43ULL;

BenchmarkReport rep = runner.run_procedural_soak({&adapter}, soak, cfg);
```

Oracle-free evaluators (`BackwardStabilityEvaluator`, `PerformanceEvaluator`, `CertificationSoundnessEvaluator`, `ProceduralGraphicsSanityEvaluator`) run automatically while oracle-dependent evaluators safely skip empty oracle arrays.

---

## 7. Binary Interop Guarantee

`.pbench` and `.pbench.gz` files written by Python (`polybench.write_pbench_file`) and C++ (`polybench::write_pbench_file`) are byte-compatible and verified by `test_cpp_python_binary_interop` and `test_gzip_cpp_python_interop`.
