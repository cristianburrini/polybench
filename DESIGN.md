# `polybench` — Modular Polynomial Solver Evaluation & Benchmarking Framework

**Status:** Approved (v1.1) — *(incorporates AI-searchable persisted catalog, globally unique `case_id`, arbitrary-precision 3-tier compatibility model, and unified multi-lane `ISolverAdapter`)*  
**Target Repository:** `polybench` *(Standalone, Solver-Neutral, Public Repository)*  
**License:** MIT (`SPDX-License-Identifier: MIT`) for format spec, reader, runner, evaluators, and adapter contracts; external offline oracle producers invoke third-party tools out-of-process with zero link contamination.  
**Scope:** A reusable, vendor-neutral standard for evaluating **both numerical accuracy and runtime performance** of univariate polynomial root-finders across arbitrary degrees, arbitrary precisions, warm-start trajectories, and certified/diagnosed solvers.

---

## 1. Design Philosophy & Goals

Existing polynomial benchmarks suffer from three recurring failures:
1. **Speed without accuracy (or accuracy without speed):** Throughput benchmarks quote raw ns/poly on easy random polynomials while hiding catastrophic branch failures on near-degenerate inputs; conversely, academic accuracy tests rarely measure vectorized throughput or warm-start latency.
2. **Tight coupling to a single solver or oracle:** Tests are hardcoded against one library’s data structures or rely on heavyweight GPL/proprietary math software (MPSolve, Mathematica, FLINT) at test-execution time, breaking cross-platform CI on Windows/macOS and creating commercial licensing friction.
3. **Monolithic, opaque test suites:** Giant mixed datasets make targeted troubleshooting slow, invite silent overfitting to fixed PRNG seeds, and give neither humans nor AI agents structured visibility into what failure modes each dataset tests.

`polybench` resolves all three through six core principles:

1. **Federated, Curated Modular Datasets with an AI-Searchable Catalog:** Small, single-purpose immutable `.pbench` shards, each capturing one mathematical or domain scenario (e.g., *TOMS Table 1–26*, *near-biquadratic Family 3*, *Wilkinson/Mignotte*, *6R robotics IK*, *warm-start trajectories*). A persisted, auto-generated `manifest.json` catalog (plus JSONL export for RAG and a thin companion Agent Skill) lets humans and AI agents select and combine exact shard subsets without downloading binaries first.
2. **Globally Unique, Stable Test Case IDs (`case_id`):** Every individual polynomial carries a canonical `<dataset_id>/<local_id>` identifier plus a 64-bit content hash (`coeff_hash`) propagated through all logs, JSON reports, `--case` filters, and auto-exported 1-case repro files.
3. **Decoupled Offline Oracles & Arbitrary-Precision Interchange Format:** Ground-truth roots are computed offline once at maximum precision (`256`–`1024` bits) by any high-precision oracle (MPSolve `secsolve`, FLINT/Arb, `mpmath`, Mathematica, or 2-oracle consensus) and stored alongside exact binary or lossless arbitrary-precision (`MP_DYADIC` / `MP_RATIONAL`) coefficients. Three clean coefficient-precision tiers (`<= 24`-bit, `<= 53`-bit, Arbitrary) maximize cross-precision reuse while preventing false rounding/certification failures.
4. **Unified 2D Multi-Lane Batch Execution (`L` Lanes × `T` Steps):** Both independent datasets (`L = N, T = 1`) and warm-start continuation trajectories (`L = M, T >= 2`) share **one** binary format, **one** `ISolverAdapter::solve(req, resp)` method, and **one** result/evaluator pipeline—with strict Inversion of Control (`polybench` has zero awareness of any concrete solver).
5. **Zero-Overhead Timing Hygiene:** Input views (SoA/AoS, ascending/descending) are pre-materialized outside timed regions (plus an optional `prepare()` hook) so adapter layout conversions are never charged to solver throughput.
6. **Anti-Overfitting Stratified Sampling with 100% Reproducibility:** Runs 100% of mandatory regression shards alongside deterministic logged-seed stratified random samples across large pools, with automatic 1-case failing-shard export.

---

## 2. Five-Layer Modular Architecture & Ownership Boundary

```mermaid
flowchart TD
    subgraph L1["Layer 1: Dataset Federation, AI Catalog & Storage (polybench)"]
        M["Federated Manifests (manifest.json v1)\nAuto-Generated from Shard Headers + JSONL/RAG Export"]
        Skill["Thin Companion Agent Skill\n(polybench-selector: reads manifest, never hardcodes lists)"]
        F["Fetchers: Local FS / HTTPS / Pluggable CLI Hook\n+ SHA-256 Verification + Local Disk Cache"]
        Filter["Filter by Dataset ID, Case ID, Tags, Family, Failure Mode, Precision"]
        Skill -.->|"Queries"| M
        M --> F --> Filter
    end

    subgraph L2["Layer 2: Reader, Precision Bridge & Multi-Lane Engine (polybench)"]
        Parse["Zero-Dep C++17 & Python .pbench Parser\n(FP32/FP64/DD106/QD212/MP_DYADIC/MP_RATIONAL)"]
        Tensor["Pre-Timed Multi-Lane Views (L lanes x T steps)\nflat_view (cold) | step_view(t) (SIMD warm) | lane(m) (scalar)\n+ Trajectory-Safe Stratified Sampler"]
        Parse --> Tensor
    end

    subgraph L3["Layer 3: Solver Invocation Contract — Strict Inversion of Control"]
        Contract["polybench Owns ONLY:\n- ISolverAdapter::solve(MultiLaneRequest, MultiLaneResponse)\n- ScalarLaneAdapter & ScalarWarmLaneAdapter (CRTP helpers)"]
        Ext["External Repos Own Concrete Adapters:\n- polypp (internal C++ & C11 ISA adapters)\n- polypp-community (SDK, NumPy, Eigen, GSL, MPSolve)\n- Third-party solver repos"]
        Ext -.->|"Implements"| Contract
    end

    subgraph L4["Layer 4: Composable Evaluation & KPI Pipeline (polybench + plugins)"]
        EStd["Built-In Evaluators (uniform over lane m, step t):\nForwardAccuracy | BackwardStability | RealRoot |\nCertificationSoundness | DiagnosticsCalibration |\nWarmStart (auto when max T > 1) | Performance"]
        ECust["Custom User Evaluators (IEvaluator):\nDomain Residuals (6R IK, Ray-Torus, Root-MUSIC,\nAlways-D20 Monotonicity, TOMS Table 2 Audit, etc.)"]
    end

    subgraph L5["Layer 5: Reporting, Policy Gates & Repro Export (polybench)"]
        Rep["Per-Dataset + By-Tag + Global Reports\n(JSON Schema + Markdown/Console Tables + Pareto Data\nwith exact case_id & coeff_hash on every failure)"]
        Gate["Declarative GatePolicy (Pass/Fail Thresholds)"]
        Repro["Auto-Export Failing Cases as 1-Poly .pbench Repro"]
    end

    L1 --> L2
    L2 --> Contract
    L2 -->|"Oracle Ground Truth"| L4
    Contract -->|"MultiLaneResponse + Timings"| L4
    L4 --> L5
```

### Layer Responsibilities & Strict Package Ownership

| Layer | Owned By | Owns | Explicitly Does NOT Know |
| :--- | :--- | :--- | :--- |
| **1. Federation & AI Catalog** | `polybench` | Merging manifests, AI-searchable catalog metadata + JSONL export, downloading/caching `.pbench` shards, SHA-256 verification, tag/ID/precision filtering | Binary polynomial layout, root matching, any solver API |
| **2. Reader & Multi-Lane Views** | `polybench` | Zero-dep parsing of `.pbench`, pre-timed SoA/AoS/ascending/descending views of `(L lanes × T steps)`, trajectory-safe stratified sampling, precision compatibility checks | How any solver executes or what KPIs are computed |
| **3a. Adapter Contract & Scalar Helpers** | `polybench` | Abstract `ISolverAdapter::solve(req, resp)` + `MultiLaneRequest`/`MultiLaneResponse` + 2 header-only CRTP helpers (`ScalarLaneAdapter`, `ScalarWarmLaneAdapter`) | **Any concrete solver library** (`polypp`, Eigen, GSL, NumPy, MPSolve, etc.) |
| **3b. Concrete Solver Adapters** | **Each solver's own repo** *(or community benchmark repo)* | Thin ~10–25 line adapter wrapping the target library (`solve_batch`, `solve_one`, etc.) into `ISolverAdapter` | File I/O, manifest fetching, oracle roots, error metrics, reporting |
| **4. Evaluation & KPIs** | `polybench` + user plugins | Composable `IEvaluator` pipeline iterating `(m, t)` uniformly for accuracy, stability, soundness, warm-start, performance, and custom domain KPIs | How datasets were fetched or how the solver is implemented |
| **5. Reporting & Gates** | `polybench` | Per-dataset + aggregated rollups, JSON/Markdown/Pareto output, `case_id`-indexed failure tracking, threshold gates, automatic 1-case `.pbench` repro export | Low-level numerical matching internals |

---

## 3. Binary Interchange Format Specification (`.pbench` v1)

A `.pbench` file is a **little-endian, self-describing, immutable binary shard** containing one homogeneous dataset family.

### 3.1 File Layout

| Section | Size / Format | Purpose |
| :--- | :--- | :--- |
| **1. Fixed Header** | 128 bytes | Magic `"PBENCH01"`, `format_version = 1`, `dataset_kind` (`0 = INDEPENDENT` where `T=1`, `1 = SEQUENCE` where `T >= 2`), `coeff_encoding` (`FP32`, `FP64`, `DD106`, `QD212`, `MP_DYADIC`, `MP_RATIONAL`), `coeff_exact_bits` (minimum exact bit width of input coefficients, e.g., `24`, `53`, `106`, or `0 = exact rational/arbitrary`), `is_complex_coeffs` (`0`/`1`), `root_encoding` (`DD106`, `QD212`, `MP_DYADIC`), `oracle_bits` (e.g., `256`, `512`, `1024`), `flags` (`UNIFORM_STEPS`, `HAS_CASE_NAMES`, `HAS_ORACLE_RADII`, `HAS_CLUSTERS`, `HAS_KAPPA`, `HAS_EXACT_NREAL`, `HAS_STEP_DELTAS`, `HAS_PLANTED_ROOTS`), `num_polys` ($N$), `num_lanes` ($L$), `degree_min`, `degree_max`, `total_coeffs`, `total_roots`, section table offset, `header_crc32`. |
| **2. Metadata Block** | UTF-8 JSON blob | Self-describing provenance and AI discovery metadata: `dataset_id`, `summary`, `math_family`, `failure_modes_targeted[]`, `domain_tags[]`, `tags[]`, `producer`, `oracle_bits`, `oracle_max_radius`, `coeff_exact_bits`, `condition_number_summary`, `multiplicity_max`, `recommended_for[]`, `prng_seed`, `created_utc`, `license`. |
| **3. Polynomial Index** | $N$ records | Per-polynomial `degree`, `coeff_offset`, `root_offset`, `uint64_t coeff_hash` (canonical 64-bit content fingerprint), `exact_nreal`, `case_name_offset` (optional UTF-8 local name in string table; defaults to zero-padded index or `seq<m>_step<t>`). |
| **4. Lane / Step Grouping** *(only if `dataset_kind == SEQUENCE`)* | `uint32_t lane_offsets[L + 1]` + optional `double step_delta[N]` | Groups the $N$ polynomials into $L$ independent lanes: lane $m$ consists of consecutive ordered steps `lane_offsets[m] .. lane_offsets[m+1] - 1`. When all lanes share step count $T$, flag `UNIFORM_STEPS` guarantees zero-copy 3D step-major SoA layout `(T, D+1, L)` directly consumable by SIMD kernels. |
| **5. Exact Coefficients** | Raw binary arrays or lossless arbitrary-precision blobs (ascending $c_0, \dots, c_D$) | Bit-exact `float` (`FP32`), `double` (`FP64`), `DD106` (2 doubles), `QD212` (4 doubles) — interleaved `(re, im)` if complex — or lossless `MP_DYADIC` (exact signed binary mantissa limbs + `int32 exp2` / canonical C99 hex-float `"0x1.921fb54442d18p+1"`) / `MP_RATIONAL` (`"p/q"`). Guarantees solver and oracle operate on the **exact same mathematical polynomial**. |
| **6. Ground-Truth Oracle Roots** | `DD106` (32 B/root), `QD212` (64 B/root), and/or `MP_DYADIC` | `DD106`: four little-endian IEEE-754 doubles `(re_hi, re_lo, im_hi, im_lo)` ($\approx 31$ decimal digits — exact to $< 0.001$ FP64 ULP with zero multiprecision library in the reader). `QD212` (64 B/root, $\approx 63$ digits) and `MP_DYADIC` (`oracle_bits` up to 1024+ bits) support arbitrary-precision solvers cleanly. |
| **7. Optional Oracle Metadata** | Parallel arrays | `double oracle_radii[total_roots]`, `int32_t oracle_cluster_ids[total_roots]`, `double oracle_kappa[total_roots]` (precomputed Gautschi/Wilkinson condition numbers $\kappa^*(z_i)$), and optional `planted_roots[total_roots]` (pre-rounding synthetic Vieta roots for paper-protocol datasets like ACM TOMS Table 1 & Samples $\mathcal{A}$–$\mathcal{E}$). |

### 3.2 Globally Unique, Stable Test Case ID (`case_id`)

Every individual polynomial test case has a canonical, globally unique identifier:

```text
<dataset_id>/<local_id>
```

- **Curated named shards** store explicit names in the shard string table: e.g., `quartic_toms_table1_26/case_19`, `poly_aurentz_1_20/case_17_concentric_d60`.
- **Bulk generated shards** derive zero-overhead deterministic IDs from `(lane, step)`:
  - `INDEPENDENT` (`T = 1`): `quartic_near_biquad_fam3_dneg/004821`
  - `SEQUENCE` (`T >= 2`): `warm_quartic_delta_1e-4/seq0142_step07`
- **Traceability across repro exports:** Every console warning, `report.json` outlier/failure entry, CLI filter (`--case quartic_toms_table1_26/case_19`), and auto-exported 1-case repro `.pbench` carries both the original `case_id` and its 64-bit `coeff_hash`—preserving exact provenance even after promotion into a permanent regression shard.

### 3.3 Arbitrary Precision & Cross-Precision Evaluation Rules (`coeff_exact_bits` vs. `oracle_bits`)

A central mathematical asymmetry governs cross-precision reuse:

- **Oracle roots downcast losslessly ($P_{\text{solver}} \le \text{oracle\_bits}$):** Ground-truth roots computed **once** at maximum precision (`256`–`1024` bits) evaluate every solver at precision $\le \text{oracle\_bits}$ with zero re-computation.
- **Polynomial coefficients upcast losslessly ($P_{\text{solver}} \ge \text{coeff\_exact\_bits}$), NOT downcast:** Rounding high-precision coefficients $P_X \to P_P = \text{fl}_P(P_X)$ ($P < X$) perturbs coefficients by $\sim \epsilon_P/2$, which changes the true mathematical roots by $\kappa \epsilon_P$ (or $\epsilon_P^{1/m}$ on multiple roots, e.g., $1.22 \times 10^{-8}$ on ACM TOMS Case 19 in FP64) and causes **false Rouché certification failures** if a precision-$P$ certified solver’s disks for $P_P$ are checked against oracle roots of $P_X \neq P_P$.

Therefore, `polybench` minimizes dataset footprint using **three coefficient-precision tiers**, all backed by a single high-precision oracle:

| Coefficient Tier (`coeff_exact_bits`) | Oracle Roots (`oracle_bits`) | Solvers Evaluated **Bit-Exactly** (Exact Forward Error + Rouché Soundness) | Lower-Precision Solvers ($P_{\text{solver}} < \text{coeff\_exact\_bits}$) |
| :--- | :---: | :--- | :--- |
| **Tier A: `<= 24`-bit** *(FP32-exact & small integers)* | `256` bits | **ALL precisions:** FP32, FP64, FP80, DD-106, FP128, QD-212, MPFR *(one shared shard tests every solver!)* | *(Lowest tier)* |
| **Tier B: `<= 53`-bit** *(FP64-exact: TOMS 1–26, near-biquad, Sample $\mathcal{F}$)* | `256` bits | **FP64 and all higher:** FP64, FP80, DD-106, FP128, QD-212, MPFR | Skipped by default; opt-in `--allow-coeff-downcast` evaluates **backward error $\eta(z_i)$ on the rounded $P_P$** + conditioning-aware forward bound (automatically disables tight Rouché gate to prevent false alarms) |
| **Tier C: Arbitrary / Rational** *(>53-bit: $W_{30}$, Aurentz 1–20, deg-252)* | `512`–`1024` bits | **Any solver with $P_{\text{solver}} \ge \text{coeff\_exact\_bits}$** (DD-106, QD-212, MPFR) | Same opt-in `--allow-coeff-downcast` backward-stability mode |

### 3.4 Storage Footprint Example

| Curated Modular Dataset | Count | Lanes × Steps | Coeff Tier | Raw `.pbench` Size | Compressed (`.zst`) |
| :--- | ---: | :--- | :--- | ---: | ---: |
| `quartic_toms_table1_26` | 28 | `28 × 1` | `53`-bit | ~6 KB | ~3 KB |
| `quartic_sample_f_shard01` | 25,000 | `25000 × 1` | `53`-bit | ~4.8 MB | ~3.5 MB |
| `quartic_near_biquad_fam3_dneg` | 20,000 | `20000 × 1` | `53`-bit | ~3.8 MB | ~2.6 MB |
| `poly_dense_real_d16_24b` | 2,048 | `2048 × 1` | `24`-bit *(all precisions)* | ~1.5 MB | ~1.1 MB |
| `warm_quartic_delta_1e-4` | 20,480 | `2048 × 10` | `53`-bit | ~4.0 MB | ~2.8 MB |
| `poly_aurentz_1_20` | 20 | `20 × 1` | `MP_RATIONAL` (`512`-bit oracle) | ~180 KB | ~60 KB |

---

## 4. Federated Manifests, AI-Searchable Catalog & Anti-Overfitting Sampling

### 4.1 Persisted Standard Catalog (`manifest.json` v1) & RAG / AI Discovery

`manifest.json` is **auto-generated directly from `.pbench` shard headers** via `polybench index build`, serving as a zero-drift Single Source of Truth for CI, CLI filtering, direct LLM context selection, and optional RAG indexing:

```json
{
  "manifest_version": 1,
  "name": "polybench-public-v1",
  "datasets": [
    {
      "id": "quartic_near_biquad_fam3_dneg",
      "file": "quartic_near_biquad_fam3_dneg.pbench.zst",
      "url": "https://github.com/<org>/polybench/releases/download/datasets-v1/quartic_near_biquad_fam3_dneg.pbench.zst",
      "sha256": "<64-hex-chars>",
      "summary": "20,000 monic real near-biquadratic quartics x^4 + c3*x^3 + b*x^2 + c1*x + d (d in [-20, -0.05], log10|b| in [-20,-8] or 0, log10|c1|,|c3| in [-18,-8]) targeting d2~0 scale collapse, FMA cancellation, and exact-zero biquadratic gate blind spots.",
      "math_family": "near-biquadratic",
      "failure_modes_targeted": ["d2_near_zero_scale_collapse", "fma_cancellation", "always_d20_inversion"],
      "domain_tags": ["ellipsoid_md", "toms1010_remark"],
      "tags": ["quartic", "near-biquad", "real", "statistical"],
      "kind": "independent",
      "degree_range": [4, 4],
      "coeff_domain": "real",
      "coeff_exact_bits": 53,
      "oracle_bits": 256,
      "multiplicity_max": 1,
      "condition_number_summary": { "median": 1.4, "p95": 3.1, "max": 12.8 },
      "recommended_for": ["pr_gate", "targeted_debug", "pareto_bench"],
      "cost_hint": { "count": 20000, "lanes": 20000, "steps": 1, "size_bytes": 2720000, "est_eval_ms_fp64": 8 },
      "sampling_policy": "stratified",
      "default_sample_count": 2500,
      "default_gates": { "max_bwd_err": 1e-10 }
    }
  ]
}
```

- **Zero-RAG scale (~1–200 shards):** A merged catalog across public + private manifests is ~10–20 KB—an AI agent reads it directly in one shot (or filters via `polybench catalog query --failure-mode fma_cancellation --max-bits 53`) without downloading any binary shard.
- **RAG scale (1,000+ community shards):** `polybench catalog export --manifest public.json --manifest private.json --format jsonl` emits one self-contained JSON document per shard (combining `summary` + structured filter metadata) ready for direct vector-store / RAG ingestion.
- **Thin Companion Agent Skill (`skills/polybench-selector/SKILL.md`):** Shipped inside `polybench` with **zero hardcoded dataset lists**; teaches any AI agent how to query the persisted catalog, combine shards for a code change or bug investigation, run targeted `--case` / `--dataset` debugging, and promote failing cases into permanent regression shards.

### 4.2 Sampling Modes & Reproducibility

1. **`--mode full`:** Executes 100% of every selected shard (used for targeted debugging, nightly runs, pre-release sign-off, and published benchmarks).
2. **`--mode sample --seed <uint64> [--fraction p | --per-dataset K]`:**
   - Shards marked `sampling_policy: "always_full"` (mandatory regressions, Table 1–26, Aurentz 1–20, exact multiplicities) **always run 100%**.
   - Shards marked `"stratified"` draw a deterministic, without-replacement random subset of **whole lanes** (`L` polynomials for `T=1`, or whole trajectories `m` for `T>=2` so warm chains are never broken) using `SplitMix64(seed ^ hash(dataset_id))`.
   - Every run logs the exact reproduction command (`polybench run --manifest ... --seed 0x...`) and the exact `case_id` of every failure, and writes failing cases to `--repro-dir` as standalone 1-case `.pbench` shards.

---

## 5. Layer 2–4 Interfaces (Lean Multi-Lane C++17 Core & Python API)

### 5.1 Layer 2: Unified Multi-Lane Workload (`MultiLaneRequest` / `MultiLaneResponse`)

Every dataset is presented uniformly as **`L` independent lanes**, where lane `m ∈ [0, L)` is an ordered sequence of `T_m >= 1` polynomials:
- **Across lanes (`m = 0 .. L-1`):** strictly independent — adapters may execute lanes in parallel via SIMD and/or OpenMP, or loop sequentially.
- **Within a lane (`t = 0 .. T_m-1`):** strictly ordered — warm-start adapters carry per-lane hints from `t` to `t+1`; cold adapters ignore warm state.
- **Pre-timed view preparation:** Before starting the benchmark timer, Layer 2 materializes the memory layout(s) requested by `adapter.metadata().preferred_layout` (`SoA` vs `AoS`, `Ascending` vs `Descending`) once in RAM, and invokes optional `adapter.prepare(req)` outside the timed loop—guaranteeing adapter layout conversion is **never** billed to solver compute time.

### 5.2 Layer 3: Single Unified `ISolverAdapter` & Two Lean Scalar Helpers

`polybench` owns **only** the abstract contract and two tiny CRTP/template helpers for scalar solvers—never any concrete solver implementation:

```cpp
namespace polybench {

enum class NumericType : std::uint8_t {
    FP32, FP64, FP80, DD106, FP128, QD212, MP_DYADIC, MP_RATIONAL
};

struct SolverMetadata {
    std::string name;
    std::string version;
    std::string isa;
    int threads = 1;
    NumericType coeff_type = NumericType::FP64;
    int precision_bits = 53;          // 24, 53, 64, 106, 113, 212, or 0 = dynamic MP
    CapabilityMask caps = CAP_NONE;   // COMPLEX_COEFFS | REAL_ONLY | WARM_STATE | CERTIFIED | DIAGNOSED
    LayoutPreference preferred_layout = LayoutPreference::SoA_Ascending;
};

struct MultiLaneRequest {
    int degree;                       // uniform degree within shard (or -1 if variable)
    std::size_t num_lanes;            // L independent lanes (L = N when T = 1)
    std::size_t uniform_steps;        // T >= 1 if UNIFORM_STEPS, else 0 (ragged)
    bool is_complex;
    NumericType coeff_type;
    EvalMode mode;                    // STANDARD | REAL_ONLY | CERTIFIED | DIAGNOSED
    EvalOptions options;              // rel_tol, abs_tol, target_digits, polish_level, etc.

    // Zero-copy typed accessors (available when coeff_type matches T):
    template <typename T> SoABatchView<T> flat_view() const;              // (D+1, L*T) when uniform_steps >= 1
    template <typename T> SoABatchView<T> step_view(std::size_t t) const; // (D+1, L) for step t in [0, T)
    template <typename T> LaneView<T>     lane(std::size_t m) const;      // ordered steps [0, T_m) for lane m
};

struct MultiLaneResponse {
    // Mirrors MultiLaneRequest's exact (lane m, step t) geometry:
    //   - Roots: flat_roots<T>() / step_roots<T>(t) / lane_roots<T>(m)
    //   - Optional capability channels (non-null when requested & supported):
    //       nreal, radii, cluster_ids, root_status, cond, berr, effective_degree,
    //       lane_status, warm_hit_mask (per-(m,t) uint8)
    WarmStats warm_stats;
};

class ISolverAdapter {
public:
    virtual ~ISolverAdapter() = default;
    virtual SolverMetadata metadata() const = 0;

    // Optional pre-timing hook (allocate scratch buffers / warm hint pools outside timer)
    virtual void prepare(const MultiLaneRequest& /*req*/) {}

    // ONE unified entry point for all solvers, precisions, and dataset kinds
    virtual SolveStatus solve(const MultiLaneRequest& req, MultiLaneResponse& resp) = 0;
};

// --- Two Lean Header-Only CRTP Helpers in polybench (zero per-poly virtual call!) ---
// Native batched SIMD/GPU/NumPy solvers implement ISolverAdapter::solve() directly
// using req.flat_view<T>() (1 line cold) or for (t) req.step_view<T>(t) (3 lines warm).

template <typename Derived, typename CoeffT, typename RealT = CoeffT>
class ScalarLaneAdapter : public ISolverAdapter {
    // Loops across lanes m (sequentially or in parallel) & steps t, calling
    // Derived::solve_one(deg, coeffs_ptr, roots_out, opt_out) inline!
};

template <typename Derived, typename CoeffT, typename RealT, typename HintStateT>
class ScalarWarmLaneAdapter : public ISolverAdapter {
    // Loops across independent lanes m (sequentially or in parallel), resets HintStateT
    // at t = 0, steps t = 0..T_m-1 in strict order calling
    // Derived::solve_step(deg, coeffs_ptr, hint, roots_out) -> bool hit,
    // and accumulates resp.warm_hit_mask / resp.warm_stats automatically!
};

} // namespace polybench
```

*(The Python API mirrors the exact same contract: `SolverAdapter.solve(req, resp)` with zero-copy NumPy `req.flat_view()` / `req.step_view(t)` plus `ScalarLaneAdapter` / `ScalarWarmLaneAdapter` helpers.)*

### 5.3 Layer 4: Composable Evaluators & Complete KPI Catalog

The runner uses a **hybrid evaluator model**: built-in standard evaluators enabled automatically by solver capabilities and dataset shape (`T == 1` vs `T > 1`), **plus an open `IEvaluator` plugin interface** for custom benchmark- or domain-specific KPIs. Every evaluator iterates `(lane m, step t)` uniformly and reports failures keyed by `case_id`.

```cpp
class IEvaluator {
public:
    virtual ~IEvaluator() = default;
    virtual std::string name() const = 0;
    virtual bool supports(const DatasetMeta& ds, const SolverMetadata& solver) const = 0;
    virtual void evaluate_dataset(const LoadedDataset& ds,
                                  const MultiLaneResponse& resp,
                                  const TimingStats& timing,
                                  DatasetMetrics& out_metrics,
                                  FailureCollector& failures) = 0;
    virtual void aggregate(const std::vector<DatasetMetrics>& per_dataset,
                           AggregateMetrics& out_agg) const = 0;
};
```

#### Built-In Standard Evaluators & KPIs

| Evaluator | KPIs Computed (Per-Dataset & Aggregated) | Mathematical Definition / Notes |
| :--- | :--- | :--- |
| **`ForwardAccuracyEvaluator`** | `fwd_median`, `fwd_p95`, `fwd_p99`, `fwd_p999`, `fwd_max`, survival CDF $F(>10^{-14}, 10^{-12}, 10^{-10}, 10^{-8}, 10^{-6}, 10^{-4})$, `cond_norm_max` ($\max_i \varepsilon_i / (\kappa_i^* \epsilon_m)$), `non_finite_count` | Exact minimum-bottleneck bijection ($D \le 12$) / Hungarian matching ($D > 12$) against oracle roots (and optionally `planted_roots` when `HAS_PLANTED_ROOTS` is set). |
| **`BackwardStabilityEvaluator`** | `bwd_median`, `bwd_p99`, `bwd_p999`, `bwd_max`, `vieta_max`, `conj_sym_max`, `bwd_fail_count` ($> \tau$) | Overflow-safe Oettli–Prager normwise backward error $\eta(z_i) = |P(z_i)| / \sum_k |c_k| |z_i|^k$ (reversed Horner for $|z_i| > 1$) + Vieta reconstruction + conjugate pairing. Always valid even under `--allow-coeff-downcast`. |
| **`RealRootEvaluator`** | `nreal_exact_match_rate`, `nreal_mismatch_count`, `real_fwd_max`, `real_bwd_max` | Compares `nreal` and sorted real roots against oracle `exact_nreal` and real oracle roots. |
| **`CertificationSoundnessEvaluator`** | `false_certifications` *(hard invariant: must be 0)*, `rouche_bijection_failures` *(must be 0)*, `exact_multiplicity_matches`, `certification_rate`, `radius_tightness_median` ($r_i / \varepsilon_i$), `escalation_rate` | Exact Kuhn bipartite matching verifying Bini & Fiorentino (2000) Theorem 2.1. Requires `solver.precision_bits >= shard.coeff_exact_bits` (disabled automatically under coeff downcast). |
| **`DiagnosticsCalibrationEvaluator`** | `kappa_rel_err_median`, `eta_rel_err_max`, `bound_consistency_rate` ($\varepsilon_i \le C \kappa_i \max(\eta_i, \epsilon_m)$), `degenerate_contract_pass_rate` | Audits reported $\kappa_i, \eta_i$ against oracle $\kappa_i^*$ and true forward error; verifies leading/trailing-zero & NaN/all-zero contracts. |
| **`WarmStartEvaluator`** *(auto when $\max T_m > 1$)* | `warm_hit_rate_pct` ($t \ge 1$), `step_drift_max` (max accuracy loss along any lane $m$ from $t=0 \to T_m-1$), `warm_vs_cold_max_diff`, `miss_safety_violations` | Evaluates continuation accuracy & hit rate along every multi-step lane. |
| **`PerformanceEvaluator`** | `ns_per_poly_median`, `ns_per_poly_iqr`, `ns_per_poly_min`, `mpolys_per_sec`, `speedup_vs_baseline`, `warm_vs_cold_speedup`, **Pareto tuple `(ns_per_poly, bwd_p999, fwd_p999, fail_rate)`** | Warmup passes + configurable repeats (`--bench-repeats`, default 7), volatile sink anti-DCE guard, timing strictly around `adapter.solve()` (all view prep & `prepare()` outside timer). |

#### Custom Evaluator Extensibility Examples
Users register additional `IEvaluator` instances alongside standard ones:
- **Domain KPIs:** 6R IK end-effector pose error, 5-point essential matrix epipolar residual, ray-torus smallest positive real root $t > 0$ accuracy, Root-MUSIC DOA angular error.
- **Solver-specific invariants:** e.g., ACM TOMS Remark 2024 `always_d20` monotonicity check, or TOMS Table 2 dual-reference audit.

---

## 6. Offline Multi-Oracle Dataset Producers

Producers live under `polybench/producers/` and run **offline** whenever a new dataset shard is created or rotated—never inside consumer CI:

1. **Bit-exact input rule:** Every FP32/FP64/DD106 polynomial is fed to the oracle as exact binary dyadic rationals (`mpq_set_d` in C++ or `fractions.Fraction(val)` in Python)—never truncated decimal text.
2. **Algorithmic diversity & 2-oracle consensus:**
   - Primary producer: **MPSolve 3.2** (`MPS_ALGORITHM_SECULAR_GA` / `secsolve` at `256` bits for Tier A/B shards; `512`–`1024` bits for Tier C arbitrary-precision shards).
   - Secondary cross-check producer: **FLINT/Arb** (rigorous ball arithmetic) or **`mpmath`**. In `--consensus` mode, a polynomial is rejected if two independent oracles disagree by $> 10^{-50}$ or if any oracle radius exceeds $10^{-50} \max(1, |z^*|)$.
3. **Automatic index generation & validation:** `polybench index build` scans validated `.pbench` headers, computes SHA-256 checksums and condition-number quantiles, and deterministically regenerates `manifest.json` (plus optional `catalog.jsonl`).

---

## 7. Standardized Output, `case_id` Diagnostics & Aggregation (Layer 5)

Every run emits:
1. **Per-dataset metrics** (exact KPIs for each individual shard, making regressions immediately localized to the exact mathematical family).
2. **Exact failing `case_id` list** (with `coeff_hash`, lane/step coordinates, computed vs. oracle metrics, and exported 1-case repro path).
3. **Tag-grouped rollups** (e.g., all `quartic`, all `near-biquad`, all `certified`, all `sequence`).
4. **Global summary + Pareto table** in:
   - **JSON (`report.json`)**: versioned schema consumable by Jupyter notebooks, matplotlib Pareto plots, AI triage agents, and CI regression trackers.
   - **Markdown / Console tables**: readable directly in GitHub Actions step summaries and community benchmark whitepapers.

---

## 8. Repository Structure (`polybench`)

```text
polybench/
  LICENSE                           # MIT
  README.md
  DESIGN.md                         # This specification
  spec/
    pbench_format_v1.md             # Byte-level binary format, case_id & manifest JSON schema
    report_schema_v1.json           # JSON schema for runner output
  skills/
    polybench-selector/
      SKILL.md                      # Thin companion Agent Skill for querying manifest/catalog
  include/polybench/                # Zero-dependency header-only C++17 library
    format.hpp                      # .pbench binary structs, NumericType & precision tiers
    reader.hpp                      # Zero-dep binary reader + pre-timed MultiLaneRequest views
    manifest.hpp                    # Manifest/catalog parser, SHA-256 verifier, dataset store
    sampler.hpp                     # Full & lane-safe stratified random sampler
    adapter.hpp                     # ISolverAdapter + ScalarLaneAdapter + ScalarWarmLaneAdapter
    evaluators.hpp                  # Built-in standard evaluators + IEvaluator base
    runner.hpp                      # Execution orchestration, precision checks, gates, repro export
    reporter.hpp                    # JSON & Markdown/console reporting (case_id indexed)
  python/polybench/                 # Pure Python / NumPy bindings & CLI (`polybench run|catalog|index`)
  producers/                        # Offline oracle dataset generators (NOT linked by runner)
    mpsolve_producer.py             # Exact Fraction() -> mpsolve CLI (secsolve)
    mpsolve_fast_producer.cpp       # Optional high-throughput libmps batch producer
    mpmath_producer.py              # Secondary consensus producer
    validate_shard.py               # Verifies format, SHA-256, oracle radii, consensus, manifest sync
  manifests/
    public_manifest.json            # Auto-generated AI-searchable catalog of public shards
  tests/                            # Self-tests for reader, sampler, Kuhn matching, CRTP helpers, evaluators
```
