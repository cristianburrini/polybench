# SPDX-License-Identifier: MIT
"""Offline generator for the 3 deep-oracle static soak shards in `soak_manifest.json` (datasets-v6).

Generates 400,000 certified 256-bit MPSolve-backed quartics compressed as `.pbench.gz`:
  1. soak_quartic_near_biquad_200k.pbench.gz (200,000 real near-biquadratics, Families 1-3)
  2. soak_quartic_sample_f_100k.pbench.gz    (100,000 ACM TOMS Remark 2022 Sample F)
  3. soak_gfx_ray_torus_d04_100k.pbench.gz   (100,000 authentic 3D ray-torus [0, 1] quartics)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import polybench as pb  # noqa: E402
from mpsolve_producer import solve_batch_libmps  # noqa: E402

CREATED_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _solve_parallel_libmps(
    coeffs_list: Sequence[np.ndarray],
    *,
    kind: str = "R64",
    bits: int = 256,
    workers: int = 8,
    chunk_size: int = 5000,
    binary_path: Path | None = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int]]:
    n = len(coeffs_list)
    chunks = [coeffs_list[i : i + chunk_size] for i in range(0, n, chunk_size)]

    def _run(ch: Sequence[np.ndarray]):
        r_dd, rad, kap, nr, _ = solve_batch_libmps(
            ch, kind=kind, bits=bits, emit_mp_hex=False, binary_path=binary_path
        )
        return r_dd, rad, kap, nr

    roots_dd: List[np.ndarray] = []
    radii: List[np.ndarray] = []
    kappa: List[np.ndarray] = []
    nreal: List[int] = []

    if workers <= 1 or len(chunks) <= 1:
        results = [_run(ch) for ch in chunks]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run, chunks))

    for r_dd, rad, kap, nr in results:
        roots_dd.extend(r_dd)
        radii.extend(rad)
        kappa.extend(kap)
        nreal.extend(nr)
    return roots_dd, radii, kappa, nreal


def _generate_one(
    out_dir: Path,
    *,
    dataset_id: str,
    recipe: str,
    count: int,
    seed: int,
    meta: Dict[str, Any],
    workers: int,
    binary_path: Path | None,
    force: bool,
) -> Path:
    gz_path = out_dir / f"{dataset_id}.pbench.gz"
    if not force and gz_path.exists() and gz_path.stat().st_size > 1024:
        print(f"Cached    {gz_path.name:42s} ({gz_path.stat().st_size / (1024 * 1024):6.2f} MB)")
        return gz_path

    t0 = time.perf_counter()
    proc_ds = pb.generate_procedural_dataset(
        pb.ProceduralSpec(recipe=recipe, count=count, degree=4, seed=seed)
    )
    coeffs_list = proc_ds.coeffs_f64
    roots_dd, radii, kappa, nreal = _solve_parallel_libmps(
        coeffs_list, kind="R64", bits=256, workers=workers, binary_path=binary_path
    )
    meta_full = dict(meta)
    meta_full.setdefault("producer", "mpsolve-3.2-libmps-256bit")
    meta_full.setdefault("created_utc", CREATED_UTC)
    meta_full.setdefault("license", "MIT")
    meta_full["oracle_bits"] = 256
    meta_full["coeff_exact_bits"] = 53
    meta_full["prng_seed"] = f"0x{seed:08x}"

    raw_bytes = pb.write_pbench_bytes(
        dataset_id=dataset_id,
        meta=meta_full,
        coeffs_list=coeffs_list,
        roots_dd_list=roots_dd,
        coeff_encoding=pb.NumericType.FP64,
        root_encoding=pb.NumericType.DD106,
        is_complex_coeffs=False,
        coeff_exact_bits=53,
        oracle_bits=256,
        exact_nreal=nreal,
        oracle_radii=radii,
        oracle_kappa=kappa,
    )
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6, mtime=0)
    gz_path.parent.mkdir(parents=True, exist_ok=True)
    gz_path.write_bytes(gz_bytes)
    dt = time.perf_counter() - t0
    print(
        f"Generated {gz_path.name:42s} | N={count:7,d} | "
        f"raw={len(raw_bytes) / (1024 * 1024):5.2f} MB -> gz={len(gz_bytes) / (1024 * 1024):5.2f} MB "
        f"({len(gz_bytes) / len(raw_bytes) * 100:4.1f}%) | {dt:.1f}s"
    )
    return gz_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 3 deep-oracle .pbench.gz soak shards (datasets-v6)")
    ap.add_argument("--out-dir", required=True, help="Output directory for soak .pbench.gz shards")
    ap.add_argument("--workers", type=int, default=8, help="Parallel mpsolve_fast_producer worker processes")
    ap.add_argument("--binary", default=None, help="Optional path to compiled mpsolve_fast_producer binary")
    ap.add_argument("--force", action="store_true", help="Regenerate even if cached")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = Path(args.binary) if args.binary else None

    specs = [
        (
            "soak_quartic_near_biquad_200k",
            "near_biquad_fam123_real",
            200_000,
            0x20260601,
            {
                "summary": (
                    "200,000 real near-biquadratic quartics across Families 1-3 (d<0 & d>0, "
                    "log10|b| in [-20,-8] U {0}, log10|c1|,|c3| in [-18,-8]) matching ACM TOMS "
                    "Remark 2024 failure campaign scale with 256-bit MPSolve oracle roots."
                ),
                "math_family": "near-biquadratic",
                "failure_modes_targeted": [
                    "d2_near_zero_scale_collapse",
                    "fma_cancellation",
                    "always_d20_inversion",
                    "statistical_tail_soak",
                ],
                "domain_tags": ["toms1010_remark", "ellipsoid_md"],
                "tags": ["quartic", "near-biquad", "real", "soak", "large_n_soak", "statistical"],
                "recommended_for": ["soak", "nightly", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": 20000,
            },
        ),
        (
            "soak_quartic_sample_f_100k",
            "toms_sample_f",
            100_000,
            0x20260602,
            {
                "summary": (
                    "100,000 ACM TOMS Remark 2022 Sample F quartics (monic random coeffs in [-10, 10], d=1) "
                    "with 256-bit MPSolve oracle roots for deep 1e-5 survival CDF verification."
                ),
                "math_family": "toms1010_sample_f",
                "failure_modes_targeted": ["statistical_tail", "vieta_cancellation", "remark2022_errfa"],
                "domain_tags": ["toms1010_remark"],
                "tags": ["quartic", "sample_f", "real", "soak", "large_n_soak", "statistical"],
                "recommended_for": ["soak", "nightly", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": 10000,
            },
        ),
        (
            "soak_gfx_ray_torus_d04_100k",
            "gfx_ray_torus_01",
            100_000,
            0x20260603,
            {
                "summary": (
                    "100,000 authentic 3D ray-torus intersection quartics on [0, 1] (20% hit / 75% miss / "
                    "5% grazing silhouettes) with 256-bit MPSolve oracle roots for deep false-miss/hit & GPU soak."
                ),
                "math_family": "ray_torus_intersection",
                "failure_modes_targeted": ["false_miss", "false_hit", "grazing_tangent", "gpu_soak"],
                "domain_tags": ["graphics", "ray_tracing"],
                "tags": ["graphics", "ray_tracing", "quartic", "real", "soak", "large_n_soak", "pareto"],
                "recommended_for": ["soak", "nightly", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": 10000,
            },
        ),
    ]

    for ds_id, rec, cnt, seed, meta in specs:
        _generate_one(
            out_dir,
            dataset_id=ds_id,
            recipe=rec,
            count=cnt,
            seed=seed,
            meta=meta,
            workers=args.workers,
            binary_path=bin_path,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
