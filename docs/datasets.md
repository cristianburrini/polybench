# Datasets & `.pbench` Binary Format

`polybench` organizes benchmark polynomials into a **federation of small, curated `.pbench` shards** rather than one monolithic dataset. Each shard carries structured metadata (tags, degree bounds, numeric encoding, oracle precision, sampling policy) and a unique `case_id` (`<dataset_id>/<local_id>`) plus a 64-bit FNV-1a `coeff_hash` for every polynomial.

---

## Precision & Dual-Oracle Model

- **Reference roots** are precomputed offline using dual high-precision oracles (**256-bit** MPFR + MPSolve for FP64/FP32 shards; **512-bit** exact rational/dyadic for multiprecision shards) and stored in double-double (`DD106`, 106-bit significand) or hex-dyadic (`MP_DYADIC`) form.
- **Exactness invariant:** Each shard records `coeff_exact_bits` (`24` for FP32-exact, `53` for FP64-exact, `0` for arbitrary-precision rational).
  - By default, a solver with `precision_bits < coeff_exact_bits` skips the shard (because rounding coefficients changes the true roots of ill-conditioned polynomials).
  - Passing `allow_coeff_downcast=True` runs the solver in **backward-stability-only mode** (checking residuals against the downcast polynomial without penalizing forward error against the higher-precision oracle).

## Public Dataset Catalog (`datasets-v5`, 51 Shards)

Manifest: [`manifests/public_manifest.json`](../manifests/public_manifest.json)

### 1. Quartic Curated & Stress Suites (11 shards)

| Dataset ID | Polys | Deg | Domain | Precision / Oracle | Purpose |
| :--- | ---: | :---: | :---: | :---: | :--- |
| `quartic_toms_table1_26` | 28 | 4 | real | 53b / 256b | ACM TOMS Algorithm 1010 Tables 1–26 classic stress quartics |
| `quartic_extreme_scales` | 15 | 4 | real | 53b / 256b | Extreme coefficient scaling ($10^{\pm 70}$ to $10^{307}$) & unit-scale edge cases (`biquad_zero_d`) |
| `quartic_extreme_scales_cmplx` | 12 | 4 | complex | 53b / 256b | Complex-coefficient extreme scale & overflow/underflow stress |
| `quartic_near_biquad_stress` | 4,000 | 4 | real | 53b / 256b | Near-biquadratic cancellation stress ($c_3 \approx 0, c_1 \approx 0$) |
| `quartic_cmplx_near_biquad` | 2,000 | 4 | complex | 53b / 256b | Complex near-biquadratic stress (ACM TOMS Remark 2024) |
| `quartic_cmplx_c1_c3` | 2,000 | 4 | complex | 53b / 256b | Complex quartic statistical sweep |
| `quartic_sample_a` .. `quartic_sample_f` | 2,000 each | 4 | real | 53b / 256b | ACM TOMS 1010 statistical root-geometry families A–F (distinct real, close pairs, clusters, complex pairs) |

### 2. Graphics, Ray-Tracing & Interval Queries (6 shards)

| Dataset ID | Polys | Deg | Domain | Purpose |
| :--- | ---: | :---: | :---: | :--- |
| `gfx_grazing_tangent_d04` | 512 | 4 | real | Near-tangent grazing ray intersections on $[0, 1]$ |
| `gfx_ray_torus_d04_16k` | 16,384 | 4 | real | Ray–torus intersection workload (mixed hits and misses on $[0, 1]$) |
| `gfx_ray_torus_hits_d04_8k` | 8,192 | 4 | real | Ray–torus intersections conditioned on hits in $[0, 1]$ |
| `gfx_ray_bezier_d06_8k` | 8,192 | 6 | real | Degree-6 Bézier ray intersection workload |
| `gfx_ray_patch_d09_4k` | 4,096 | 9 | real | Degree-9 bicubic surface patch ray intersection workload |
| `gfx_ccd_swept_d12_4k` | 4,096 | 12 | real | Degree-12 continuous collision detection (CCD) swept queries |

### 3. Industry Classics, Multiplicity & Multiprecision (6 shards)

| Dataset ID | Polys | Deg | Domain | Precision / Oracle | Purpose |
| :--- | ---: | :---: | :---: | :---: | :--- |
| `poly_jenkins_traub_493` | 12 | 4–12 | real | 53b / 256b | Classic Jenkins–Traub ACM TOMS 493 test suite |
| `poly_mpsolve_poltests` | 10 | 7–15 | real | 53b / 256b | Standard MPSolve benchmark polynomials (Mignotte, Wilkinson, Mandelbrot, etc.) |
| `poly_wilkinson_mignotte_ortho` | 9 | 8–16 | real | 53b / 256b | Wilkinson, Mignotte, and orthogonal polynomial families |
| `poly_exact_multiplicity` | 4 | 6–11 | real | 53b / 256b | High exact multiplicity roots for cluster & certification testing |
| `poly_tight_clusters` | 6 | 5–6 | real | 53b / 256b | Tightly separated root clusters ($\delta = 10^{-4}..10^{-7}$) |
| `poly_aurentz_mp` | 22 | 5–252 | real | exact rational / 512b | High-degree / multiprecision benchmark suite |

### 4. Well-Conditioned Degree Sweep & FP32 Tier-A (17 shards)

- **Real FP64 sweep:** `poly_well_cond_d01`, `d02`, `d03`, `d05`, `d08`, `d12`, `d16`, `d20`, `d32`, `d64`, `d70` (64–512 polys each).
- **Complex FP64 sweep:** `poly_well_cond_cmplx_d08` (512), `poly_well_cond_cmplx_d16` (256).
- **FP32-exact Tier-A (24-bit):** `fp32_tier_a_d04`, `fp32_tier_a_d08`, `fp32_tier_a_cmplx_d04`, `fp32_tier_a_cmplx_d08` (512 polys each).

### 5. Warm-Start Continuation Sequences (5 shards)

Each sequence shard stores $L$ independent lanes of $T$ temporally ordered perturbed polynomials (`DatasetKind.SEQUENCE`), allowing solvers with `CAP_WARM_STATE` to reuse roots across steps $t = 0 \dots T-1$:

- `warm_quartic_delta_1e-6` (2,560 polys), `warm_quartic_delta_1e-4` (2,560 polys)
- `warm_cmplx_quartic_delta_1e-4` (1,280 polys)
- `warm_poly_d08_delta_1e-4` (1,280 polys), `warm_cmplx_poly_d08_delta_1e-4` (640 polys)

### 6. Sustained Throughput & Soak Shards (5 shards)

Sized for multi-second sustained timing windows (`--min-bench-ms 5000` or `30000`):
- `perf_quartic_real_16k` (16,384), `perf_quartic_cmplx_8k` (8,192)
- `perf_poly_d08_8k` (8,192), `perf_poly_d16_4k` (4,096), `perf_poly_d32_2k` (2,048)

---

## Querying & Inspecting Shards

```bash
# Query catalog metadata without downloading binaries
polybench catalog query --manifest manifests/public_manifest.json --tag quartic --domain real

# Fetch and SHA-256 verify specific shards
polybench fetch --manifest manifests/public_manifest.json --id quartic_toms_table1_26 --cache-dir /tmp/pb_cache

# Inspect a local shard header and sample case IDs
polybench inspect /tmp/pb_cache/quartic_toms_table1_26.pbench --cases 5
```

## Creating a Custom `.pbench` Shard in Python

```python
import numpy as np
import polybench as pb

# Ascending coefficients: c[0] + c[1]*x + c[2]*x^2
coeffs = [
    np.array([-2.0, -1.0, 1.0]),   # (x - 2)(x + 1)
    np.array([6.0, -5.0, 1.0]),    # (x - 2)(x - 3)
]
# Double-double roots per polynomial: shape (D, 4) = [re_hi, re_lo, im_hi, im_lo]
roots_dd = [
    np.array([[2.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]),
    np.array([[2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]]),
]
pb.write_pbench_file(
    "my_custom_quads.pbench",
    dataset_id="my_custom_quads",
    meta={"summary": "Custom quadratic test cases", "tags": ["quadratic", "custom"]},
    coeffs_list=coeffs,
    roots_dd_list=roots_dd,
    case_names=["q0", "q1"],
    exact_nreal=[2, 2],
)
```
