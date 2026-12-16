# `polybench` Architecture & Design Concepts

This guide explains the core engineering and mathematical ideas behind `polybench` — why datasets, oracles, solvers, and evaluators are structured the way they are, and how to use each mechanism effectively.

---

## 1. Why Decoupled Offline Oracles (`.pbench`) + Hybrid Procedural Soak?

Polynomial root-finding benchmarks must simultaneously measure **numerical accuracy** (including catastrophic cancellation, tight root clusters, exact multiplicities, and near-tangent ray intersections) **and runtime throughput** (scalar, SIMD, OpenMP, and GPU).

`polybench` solves this with a **Hybrid Architecture (Option B)**:

### A. Immutable, Pre-Certified Binary Shards (`.pbench` / `.pbench.gz`)
- **Problem:** The hardest real-world polynomials are defined in **coefficient space** (Sample $\mathcal{F}$, near-biquadratic Families 1–3, 3D ray–torus / Bézier / CCD intersections, Aurentz 1–20, Jenkins–Traub, MPSolve `pol_tests`). They have no closed-form roots, and computing 256–512-bit ground-truth roots requires heavy/GPL multiprecision oracles (MPSolve, FLINT, `mpmath`) that are $100\times\text{–}1000\times$ slower than fast solvers.
- **Why planted-root (Vieta) generation is not enough:** Expanding $\prod (x - r_i)$ into IEEE-754 FP64 coefficients $\tilde{c}_k = \text{fl}(c_k)$ perturbs the true mathematical roots by $\sim \kappa \epsilon_m$ (or $\epsilon_m^{1/m}$ on multiplicity $m$). Evaluating a certified solver's Rouché disks against *planted* roots instead of the 256-bit oracle roots of $\tilde{P}(x)$ causes false certification failures.
- **Solution:** Compute 256-bit / 512-bit ground-truth roots **once offline**, store exact binary coefficients + `DD106`/`MP_DYADIC` oracle roots in compact little-endian `.pbench` (or `.pbench.gz`) shards, and certify every shard mathematically via `polybench certify`. At test time, C++17 and Python runners have **zero oracle dependencies**, run on Linux/macOS/Windows/CUDA, and feed **bit-identical coefficients** to every solver and competitor.

### B. Deterministic Procedural Soak Generators (`generators.hpp` / `generators.py`)
- **Problem:** Small shards ($N \le 16\text{k}$) fit inside modern CPU L2/L3 caches (`< 2 MB`) and finish in `~15–20 µs` on GPUs; conversely, uploading gigabytes of static `.pbench` binaries for $10^6\text{–}10^8$ soak sweeps wastes storage and risks seed overfitting.
- **Solution:** `polybench` ships portable `SplitMix64` procedural generators (bit-identical across GCC, Clang, MSVC, and Python) implementing **domain-targeted edge-case recipes** (`near_biquad_fam123_real`, `near_biquad_cmplx`, `toms_sample_a..f`, `quartic_balanced_real`, `gfx_ray_torus_01` + grazing, `gfx_ray_bezier_d06_01`, `poly_gaussian_dense`, `fp32_tier_a_24b`, `warm_continuation`).
- **Oracle-free self-verifying checks:** Procedural soak chunks (`oracle_bits = 0`) seamlessly run `BackwardStabilityEvaluator` ($\eta(z_i) \le 10^{-10}$, Vieta reconstruction, conjugate symmetry, `0` NaN/Inf), `ProceduralGraphicsSanityEvaluator` (bounds + hit residual), `WarmStartEvaluator`, custom monotonicity/differential evaluators (`always_d20`, AVX2 vs. scalar, FP32 vs. FP64), and **auto-export any failing polynomial as a 1-lane `.pbench` repro** for offline certification and permanent regression storage.

### C. Deep-Oracle Static Soak Shards (`soak_manifest.json`)
- Bridges both worlds with 3 high-value 100k–200k `.pbench.gz` certified shards (`soak_quartic_near_biquad_200k`, `soak_quartic_sample_f_100k`, `soak_gfx_ray_torus_d04_100k`) for deep $10^{-5}$-tail forward-error CDFs and exact `false_miss`/`false_hit` verification.

---

## 2. Three-Tier Precision Compatibility Model

Because rounding high-precision coefficients to lower precision changes the true mathematical roots, `polybench` enforces an explicit exactness contract via `coeff_exact_bits` vs. `solver.precision_bits`:

| Tier | `coeff_exact_bits` | `oracle_bits` | Bit-Exact Solvers | Lower-Precision Solvers |
| :--- | :---: | :---: | :--- | :--- |
| **Tier A** | `24` (FP32-exact) | `256` | FP32, FP64, DD-106, MPFR | *(Lowest tier)* |
| **Tier B** | `53` (FP64-exact) | `256` | FP64, DD-106, MPFR | Skipped by default; `--allow-coeff-downcast` runs backward-stability-only mode (disables Rouché gate) |
| **Tier C** | `0` (exact rational / arbitrary) | `512`+ | Dynamic MP (`precision_bits == 0`) | Same opt-in `--allow-coeff-downcast` mode |

---

## 3. Unified Multi-Lane Execution `(L × T)` & Timing Hygiene

- Every workload — independent batches ($L = N, T = 1$) and warm-start continuation trajectories ($L = M, T \ge 2$) — flows through **one** `ISolverAdapter::solve(MultiLaneRequest, MultiLaneResponse)` contract.
- **Untimed `prepare()`:** Layout conversions (SoA/AoS, ascending/descending), scratch allocations, and GPU device uploads occur inside `prepare(req)` strictly **outside** the benchmark timer so adapter plumbing is never billed to solver compute time.
- **Sustained Timing & Working-Set Telemetry:** `min_bench_ms` calibrates inner iterations to fill a multi-second measurement window (e.g., `5000` ms) and reports `ns_per_poly_{min,p50,p90,p99,iqr}`, `mpolys_per_sec`, `working_set_bytes`, `soak_iterations`, and `soak_total_polys`.
- **Bounded-RAM Streaming:** `Runner::compare_streaming(store, entries, adapters, cfg)` loads **one shard at a time** (including `.pbench.gz`), runs all adapters and evaluators, and frees the buffer before loading the next shard.

---

## 4. Zero-Dependency `.pbench.gz` Compression

- `.pbench` shards are already compact little-endian binary (raw IEEE-754 floats/doubles and 32 B/root `DD106` oracle roots).
- Container-level RFC 1952 gzip (`.pbench.gz`) reduces multi-MB shards by ~34–69% with **zero external dependencies**:
  - **C++17:** Header-only `include/polybench/gzip.hpp` transparently detects gzip magic (`0x1f 0x8b`), inflates in memory, and checks CRC-32 + `ISIZE`.
  - **Python:** Stdlib `gzip` handles compression/decompression transparently.
- `polybench fetch --decompress` can optionally store pre-inflated `.pbench` files in disk cache while verifying both wire `sha256` and `uncompressed_sha256`.

---

## 5. Mathematical Shard Certification (`polybench certify` & `cert_hash`)

Every static oracle shard can be certified once offline at $\ge 256$-bit precision (`polybench certify`):

1. **Exact Input Reconstruction:** Decodes `FP32`/`FP64`/`DD106`/`MP_DYADIC`/`MP_RATIONAL` coefficients with zero rounding loss.
2. **Arbitrary-Precision Normwise Residual:** Evaluates $\eta_{\text{cert}}(z_j) = |P(z_j)| / \sum_k |c_k| |z_j|^k$ using overflow-safe reversed Horner.
3. **Exact Scale-Invariant Vieta Factor-Expansion Proof:** Expands $\hat{P}(z) = c_D \prod_{j=1}^D (z - z_j)$ and magnitude envelope $M_k = |c_D| [x^k] \prod_j (x + |z_j|)$, asserting $\max_k |\hat{c}_k - c_k| / \max(|c_k|, M_k) \le \tau_{\text{vieta}}$. By the Fundamental Theorem of Algebra, this mathematically proves **zero missing, duplicated, or spurious roots** (including exact multiplicities) across arbitrary scales ($10^{-300}\dots 10^{+300}$).
4. **Conjugate Symmetry & `exact_nreal`:** Verifies conjugate pairing and real-root count for every real-coefficient polynomial.
5. **Tamper-Evident `cert_hash` Attestation:** Computes a canonical SHA-256 over the certification record (binding `raw_pbench_sha256`, `wire_sha256`, `verify_bits`, `polys_verified`, `max_vieta_rel_err`, `max_bwd_err_hp`, `nreal_mismatches: 0`). Consumers and CI run `polybench certify --verify-manifest` in **O(1)** without re-running multiprecision arithmetic.

---

## 6. Anti-Overfitting Sampling, Tiered Fetching & Repro Promotion

- **Tier-aware fetching:** Use `polybench fetch --recommended-for pr_gate --exclude-tag soak --exclude-tag tier_c` on PR CI so commits never download large soak shards; reserve full catalogs and `soak_manifest.json` for `master` and Nightly runs.
- **Deterministic lane-safe sampling:** `SplitMix64(seed ^ fnv1a_64(dataset_id))` samples whole lanes without replacement on `stratified` shards while running `always_full` shards at 100%.
- **1-case repro promotion:** Every failure prints its canonical `case_id` (`<dataset_id>/<local_id>`) + `coeff_hash` and writes a standalone 1-lane `.pbench` repro under `--repro-dir`, ready to be promoted into permanent regression suites.
