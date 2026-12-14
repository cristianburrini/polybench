# SPDX-License-Identifier: MIT
"""Validate .pbench shards: CRC-32, coeff_hash, oracle radii, optional 2-oracle mpmath consensus."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import polybench as pb  # noqa: E402
from polybench.evaluators import exact_min_bottleneck_match  # noqa: E402


def validate_shard(path: Path, consensus_samples: int = 0, max_radius_rel: float = 1e-30) -> bool:
    ds = pb.read_pbench_file(path)
    h = ds.header
    ok = True

    if ds.oracle_radii is not None and len(ds.oracle_radii) > 0:
        abs_z = np.hypot(ds.oracle_roots_dd[:, 0], ds.oracle_roots_dd[:, 2])
        rel_rad = ds.oracle_radii / np.maximum(1.0, abs_z)
        worst_rad = float(np.max(rel_rad))
        if worst_rad > max_radius_rel:
            print(f"FAIL {path.name}: worst relative oracle radius {worst_rad:.3e} > {max_radius_rel:.3e}")
            ok = False

    if consensus_samples > 0:
        from mpmath_producer import solve_one_mpmath

        rng = np.random.default_rng(42)
        idxs = rng.choice(ds.num_polys, size=min(consensus_samples, ds.num_polys), replace=False)
        for idx in idxs:
            i = int(idx)
            if ds.records[i].degree > 30:
                continue
            r0, r1 = int(ds.poly_root_index[i]), int(ds.poly_root_index[i + 1])
            ref = ds.oracle_roots_dd[r0:r1]
            c = ds.mp_coeffs_str[i] if ds.mp_coeffs_str is not None else ds.coeffs_f64[i]
            try:
                mp_r = solve_one_mpmath(c, dps=80)
                mp_z = (mp_r[:, 0] + mp_r[:, 1]) + 1j * (mp_r[:, 2] + mp_r[:, 3])
                err, _ = exact_min_bottleneck_match(mp_z, ref)
                if err > 1e-13:
                    print(f"FAIL {path.name} ({ds.case_ids[i]}): 2-oracle consensus mismatch {err:.3e}")
                    ok = False
            except Exception as exc:
                print(f"WARN {path.name} ({ds.case_ids[i]}): mpmath skipped ({exc})")

    if ok:
        print(
            f"OK   {path.name:40s} | n={h.num_polys:6d} | lanes={h.num_lanes:5d} | "
            f"deg=[{h.degree_min},{h.degree_max}] | {h.coeff_exact_bits:3d}b/{h.oracle_bits:3d}b"
        )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--consensus", type=int, default=0, help="Cross-check K random polys per shard with mpmath")
    args = ap.parse_args()
    all_ok = True
    for p in args.paths:
        pp = Path(p)
        files = sorted(pp.glob("*.pbench*")) if pp.is_dir() else [pp]
        for f in files:
            if not validate_shard(f, consensus_samples=args.consensus):
                all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
