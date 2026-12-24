# SPDX-License-Identifier: MIT
"""Deterministic offline generator for polybench public benchmark shards (49 shards).

Uses bit-exact IEEE-754 binary dyadic / exact rational input into MPSolve 3.2 (libmps)
at 256-bit (Tier A/B) and 512-bit (Tier C complete Aurentz 1-20) precision.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import polybench as pb  # noqa: E402
from mpsolve_producer import solve_batch_libmps  # noqa: E402

CREATED_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _poly_from_roots_f64(roots: Sequence[complex], real_coeffs: bool = True) -> np.ndarray:
    c = np.array([1.0 + 0.0j], dtype=np.complex128)
    for r in roots:
        c = np.convolve(c, np.array([-r, 1.0 + 0.0j], dtype=np.complex128))
    return c.real.copy() if real_coeffs else c


def _roots_to_dd(roots: Sequence[complex]) -> np.ndarray:
    out = np.zeros((len(roots), 4), dtype=np.float64)
    for i, z in enumerate(roots):
        c = complex(z)
        out[i] = [c.real, 0.0, c.imag, 0.0]
    return out


def _poly_from_frac_roots_exact(roots: Sequence[Fraction]) -> List[Fraction]:
    c = [Fraction(1)]
    for r in roots:
        nxt = [Fraction(0)] * (len(c) + 1)
        for i, v in enumerate(c):
            nxt[i] -= v * r
            nxt[i + 1] += v
        c = nxt
    return c


def _poly_from_complex_frac_pairs_exact(
    real_roots: Sequence[Fraction],
    conj_pairs: Sequence[Tuple[Fraction, Fraction]],
) -> List[Fraction]:
    """Build exact real rational poly from real roots and (re, im) conjugate pairs."""
    c = _poly_from_frac_roots_exact(real_roots)
    for re_f, im_f in conj_pairs:
        # (x - (re + i*im))(x - (re - i*im)) = x^2 - 2*re*x + (re^2 + im^2)
        q0 = re_f * re_f + im_f * im_f
        q1 = -2 * re_f
        q2 = Fraction(1)
        nxt = [Fraction(0)] * (len(c) + 2)
        for i, v in enumerate(c):
            nxt[i] += v * q0
            nxt[i + 1] += v * q1
            nxt[i + 2] += v * q2
        c = nxt
    return c


def _write_shard_via_libmps(
    out_dir: Path,
    *,
    dataset_id: str,
    coeffs_list: Sequence[Any],
    kind: str,  # R64 | C64 | R32 | RAT | CRAT
    bits: int,
    meta: Dict[str, Any],
    dataset_kind: pb.DatasetKind = pb.DatasetKind.INDEPENDENT,
    lane_offsets: Sequence[int] | None = None,
    case_names: Sequence[str] | None = None,
    step_deltas: Sequence[float] | None = None,
    planted_roots_dd: Sequence[np.ndarray] | None = None,
    emit_mp_hex: bool = False,
    compress: bool = False,
    force: bool = False,
) -> Path:
    ext = ".pbench.gz" if compress else ".pbench"
    out_path = out_dir / f"{dataset_id}{ext}"
    if not force and out_path.exists() and out_path.stat().st_size > 128:
        print(f"Cached    {out_path.name:42s} ({out_path.stat().st_size / 1024:7.1f} KB)")
        return out_path
    roots_dd, radii, kappa, nreal, mp_hex = solve_batch_libmps(
        coeffs_list, kind=kind, bits=bits, emit_mp_hex=emit_mp_hex
    )
    enc_map = {
        "R32": (pb.NumericType.FP32, False, 24),
        "R64": (pb.NumericType.FP64, False, 53),
        "C64": (pb.NumericType.FP64, True, 53),
        "RAT": (pb.NumericType.MP_RATIONAL, False, 0),
        "CRAT": (pb.NumericType.MP_RATIONAL, True, 0),
    }
    coeff_enc, is_cpx, exact_bits = enc_map[kind]
    meta_full = dict(meta)
    meta_full.setdefault("producer", f"mpsolve-3.2-libmps-{bits}bit")
    meta_full.setdefault("created_utc", CREATED_UTC)
    meta_full.setdefault("license", "MIT")
    meta_full["oracle_bits"] = bits
    meta_full["coeff_exact_bits"] = exact_bits

    pb.write_pbench_file(
        out_path,
        dataset_id=dataset_id,
        meta=meta_full,
        coeffs_list=coeffs_list,
        roots_dd_list=roots_dd,
        dataset_kind=dataset_kind,
        coeff_encoding=coeff_enc,
        root_encoding=pb.NumericType.MP_DYADIC if emit_mp_hex else pb.NumericType.DD106,
        is_complex_coeffs=is_cpx,
        coeff_exact_bits=exact_bits,
        oracle_bits=bits,
        lane_offsets=lane_offsets,
        case_names=case_names,
        exact_nreal=None if is_cpx else nreal,
        step_deltas=step_deltas,
        oracle_radii=radii,
        oracle_kappa=kappa,
        planted_roots_dd=planted_roots_dd,
        mp_roots_str=mp_hex,
    )
    print(f"Generated {out_path.name:42s} (n={len(coeffs_list):5d}, {out_path.stat().st_size / 1024:7.1f} KB)")
    return out_path


def gen_toms_table1_26(out_dir: Path) -> None:
    S = 1e30
    s305 = math.sqrt(305.0)
    r26_re = math.sqrt(0.5 * (11.0 + s305))
    r26_im = math.sqrt(0.5 * (s305 - 11.0))

    cases: List[Tuple[str, Tuple[float, float, float, float], List[complex]]] = [
        ("case_01", (-1001001001.0, 1001002001001000.0, -1.001001001e18, 1e18), [1e9, 1e6, 1e3, 1.0]),
        ("case_02", (-8.006, 24.036011, -32.072044006, 16.048044012), [2.003, 2.002, 2.001, 2.0]),
        ("case_03", (-1.001101e53, 1.1011011e103, -1.011001e152, 1e199), [1e53, 1e50, 1e49, 1e47]),
        ("case_04", (-100000000000002.0, 199999999999999.0, 100000000000002.0, -200000000000000.0), [1e14, 2.0, 1.0, -1.0]),
        ("case_05", (10000000.0, -200000000000001.0, -10000000.0, 200000000000000.0), [-2e7, 1e7, 1.0, -1.0]),
        ("case_06", (-9000002.0, -9999981999998.0, 19999982000000.0, -20000000000000.0), [1e7, -1e6, 1+1j, 1-1j]),
        ("case_07", (2000011.0, 1010022000028.0, 11110056000000.0, 28280000000000.0), [-7.0, -4.0, -1e6+1e5j, -1e6-1e5j]),
        ("case_08", (-100002011.0, 201101022001.0, -102200111000011.0, 1100001100000000.0), [1e8, 11.0, 1e3+1j, 1e3-1j]),
        ("case_09", (-20000002.0, 101000040000005.0, -202000100000000.0, 505000000000000.0), [1e7+1e6j, 1e7-1e6j, 1+2j, 1-2j]),
        ("case_10", (-19986.0, 100720058.0, -18600979874.0, 100004909000441.0), [1e4+3j, 1e4-3j, -7+1e3j, -7-1e3j]),
        ("case_11", (-4.002, 55.996006, -104.036032002, 675.791976032005), [1.001+4.998j, 1.001-4.998j, 1+5.001j, 1-5.001j]),
        ("case_12", (-4000.0, 6000010.0, -4000020000.0, 1000010000009.0), [1e3+3j, 1e3-3j, 1e3+1j, 1e3-1j]),
        ("case_13", (-6.0, 101000013.0, -204000012.0, 100000104000004.0), [2+1e4j, 2-1e4j, 1+1e3j, 1-1e3j]),
        ("case_14", (-4000.0, 6000000.0, -4000000000.0, 1000000000000.0), [1000.0, 1000.0, 1000.0, 1000.0]),
        ("case_15", (-3000.0, 3000000.0, -1000000000.0, 1e-6), [1000.0, 1000.0, 1000.0, 1e-15]),
        ("case_16", (-2e16, 1.0000000000000004e32, -2e32, 1.01e32), [1+0.1j, 1-0.1j, 1e16+1e7j, 1e16-1e7j]),
        ("case_17", (-40111.0, 603331110.0, -4033322201000.0, 1.011111101e16), [10000.0, 10001.0, 10010.0, 10100.0]),
        ("case_18", (-140000.0, 7349090000.0, -171925400000000.0, 1.51848541e18), [40000+300j, 40000-300j, 30000+7000j, 30000-7000j]),
        ("case_19", (-1.00000000000002e44, 2.00000000000001e74, -1e104, 1e104), [1e44, 1e30, 1e30, 1.0]),
        ("case_20", (-100000020000001.0, 2.00000020000002e21, -1.00000020000001e28, 1e28), [1e14, 1e7, 1e7, 1.0]),
        ("case_21", (-1000000020000001.0, 2.000000110000002e22, -1.000000200000001e29, 1e29), [1e15, 1e7, 1e7, 1.0]),
        ("case_22", (-1.01e154, 1e306, -1.1e307, 1e307), [1e154, 1e152, 10.0, 1.0]),
        ("case_23", (1.0, 1.0, 3.0 / 8.0, 1e-3), [-0.25+0.8283503412389396j, -0.25-0.8283503412389396j, -0.49731414806004853, -0.0026858519399514894]),
        ("case_24", (-(1.0 + 1.0 / S), 1.0 / S - S * S, S * S + S, -S), [-S, S, 1.0, 1.0 / S]),
        ("case_25", (2.2459773428819827, -14.480985471938862, -17.678187643398402, 1.0), [-4.5606920701105187, -1.1771714324731462, 0.054182761032154754, 3.4377033986695276]),
        ("case_26", (0.0, -11.0, 0.0, -46.0), [r26_re, -r26_re, 1j * r26_im, -1j * r26_im]),
        ("case_115", (-3000.0, 3000000.0, -1000000000.0, 3.552713678800501e-6), [1000.0, 1000.0, 1000.0, 2.0 ** -48]),
        ("case_118", (-860000.0, 208949090000.0, -1.03592054e16, 1.5184008541e20), [4e5+300j, 4e5-300j, 30000+7000j, 30000-7000j]),
    ]
    coeffs = [[d, c, b, a, 1.0] for _, (a, b, c, d), _ in cases]
    names = [nm for nm, _, _ in cases]
    planted = [_roots_to_dd(rs) for _, _, rs in cases]

    _write_shard_via_libmps(
        out_dir,
        dataset_id="quartic_toms_table1_26",
        coeffs_list=coeffs,
        kind="R64",
        bits=256,
        case_names=names,
        planted_roots_dd=planted,
        meta={
            "summary": "All 26 canonical ACM TOMS Algorithm 1010 Table 1 + Remark 2022/2024 cases (+115, +118) with 256-bit MPSolve roots and exact planted Vieta roots.",
            "math_family": "toms1010_table1",
            "failure_modes_targeted": ["catastrophic_cancellation", "extreme_scale_separation", "multiple_roots", "d2_near_zero", "biquadratic"],
            "domain_tags": ["toms1010", "toms1010_remark2022", "toms1010_remark2024"],
            "tags": ["quartic", "toms1010", "real", "curated", "mandatory"],
            "multiplicity_max": 4,
            "recommended_for": ["pr_gate", "targeted_debug", "pareto_bench"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15},
        },
    )


def gen_quartic_samples_a_to_f(out_dir: Path, n_per_sample: int) -> None:
    rng = np.random.default_rng(20261214)

    def log_u(lo: float, hi: float, size: int) -> np.ndarray:
        signs = rng.choice([-1.0, 1.0], size=size)
        return signs * (10.0 ** rng.uniform(lo, hi, size=size))

    specs = {
        "a": ("4 real roots, log-uniform in [-1e6, 1e6]", ["quartic", "sample_a", "real", "statistical"]),
        "b": ("4 real roots, 2 orders-of-magnitude spread", ["quartic", "sample_b", "real", "statistical"]),
        "c": ("2 real + 1 complex conjugate pair", ["quartic", "sample_c", "real", "statistical"]),
        "d": ("2 complex conjugate pairs", ["quartic", "sample_d", "real", "statistical"]),
        "e": ("Random coefficients in [-1e4, 1e4]", ["quartic", "sample_e", "real", "statistical"]),
        "f": ("Remark 2022 Sample F: random monic coeffs in [-20, 20] with d=1", ["quartic", "sample_f", "real", "statistical"]),
    }

    for key, (desc, tags) in specs.items():
        coeffs = []
        planted: List[np.ndarray] | None = []
        if key == "a":
            for _ in range(n_per_sample):
                rs = list(log_u(-2.0, 6.0, 4))
                coeffs.append(_poly_from_roots_f64(rs, True))
                planted.append(_roots_to_dd(rs))
        elif key == "b":
            for _ in range(n_per_sample):
                rs = list(rng.uniform(-100.0, 100.0, 4))
                coeffs.append(_poly_from_roots_f64(rs, True))
                planted.append(_roots_to_dd(rs))
        elif key == "c":
            for _ in range(n_per_sample):
                r1, r2 = log_u(-2.0, 4.0, 2)
                re, im = rng.uniform(-100.0, 100.0), float(10.0 ** rng.uniform(-2.0, 3.0))
                rs = [r1, r2, complex(re, im), complex(re, -im)]
                coeffs.append(_poly_from_roots_f64(rs, True))
                planted.append(_roots_to_dd(rs))
        elif key == "d":
            for _ in range(n_per_sample):
                re1, re2 = rng.uniform(-100.0, 100.0, 2)
                im1, im2 = 10.0 ** rng.uniform(-2.0, 3.0, 2)
                rs = [complex(re1, im1), complex(re1, -im1), complex(re2, im2), complex(re2, -im2)]
                coeffs.append(_poly_from_roots_f64(rs, True))
                planted.append(_roots_to_dd(rs))
        elif key == "e":
            planted = None
            for _ in range(n_per_sample):
                d, c, b, a = rng.uniform(-1e4, 1e4, 4)
                coeffs.append([float(d), float(c), float(b), float(a), 1.0])
        elif key == "f":
            planted = None
            for _ in range(n_per_sample):
                a, b, c = rng.uniform(-20.0, 20.0, 3)
                coeffs.append([1.0, float(c), float(b), float(a), 1.0])

        _write_shard_via_libmps(
            out_dir,
            dataset_id=f"quartic_sample_{key}",
            coeffs_list=coeffs,
            kind="R64",
            bits=256,
            planted_roots_dd=planted,
            meta={
                "summary": f"{n_per_sample} real quartics from ACM TOMS Sample {key.upper()}: {desc}.",
                "math_family": f"toms1010_sample_{key}",
                "failure_modes_targeted": ["statistical_tail", "vieta_cancellation"],
                "domain_tags": ["toms1010"],
                "tags": tags,
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": min(1000, n_per_sample),
                "prng_seed": 20261214,
            },
        )


def gen_quartic_cmplx_c1_c3(out_dir: Path, n_cpx: int) -> None:
    rng = np.random.default_rng(20261215)

    coeffs_cpx = []
    for i in range(n_cpx):
        mode = i % 3
        if mode == 0:
            rs = [complex(rng.uniform(-10, 10), rng.uniform(-10, 10)) for _ in range(4)]
            coeffs_cpx.append(_poly_from_roots_f64(rs, real_coeffs=False))
        elif mode == 1:
            exps = rng.uniform(-4.0, 6.0, 4)
            ang = rng.uniform(0, 2 * math.pi, 4)
            rs = [complex((10.0 ** e) * math.cos(th), (10.0 ** e) * math.sin(th)) for e, th in zip(exps, ang)]
            coeffs_cpx.append(_poly_from_roots_f64(rs, real_coeffs=False))
        else:
            d = complex(rng.uniform(-20, -0.1), rng.uniform(-5, 5))
            b = complex(rng.normal(0, 1e-10), rng.normal(0, 1e-10))
            c1 = complex(rng.normal(0, 1e-10), rng.normal(0, 1e-10))
            c3 = complex(rng.normal(0, 1e-10), rng.normal(0, 1e-10))
            coeffs_cpx.append(np.array([d, c1, b, c3, 1.0 + 0j], dtype=np.complex128))

    _write_shard_via_libmps(
        out_dir,
        dataset_id="quartic_cmplx_c1_c3",
        coeffs_list=coeffs_cpx,
        kind="C64",
        bits=256,
        meta={
            "summary": f"{n_cpx} complex-coefficient quartics covering well-separated (C1), wide-scale (C2), and complex near-biquadratic (C3) regimes.",
            "math_family": "complex_quartic",
            "failure_modes_targeted": ["complex_branch_cut", "complex_near_biquadratic"],
            "domain_tags": ["complex_quartic", "signal_processing"],
            "tags": ["quartic", "complex", "statistical"],
            "recommended_for": ["pr_gate", "pareto_bench"],
            "sampling_policy": "stratified",
            "default_sample_count": min(1000, n_cpx),
        },
    )


def gen_general_degree_and_certified(out_dir: Path) -> None:
    rng = np.random.default_rng(20261216)

    # 1. Complete degree ladder: closed-form D=1..3, SIMD Aberth D=5..64, high-degree fallback D=70!
    deg_counts = [
        (1, 512), (2, 512), (3, 512),
        (5, 512), (8, 512), (12, 512), (16, 512),
        (20, 256), (32, 256), (64, 128), (70, 64),
    ]
    for deg, n in deg_counts:
        coeffs = []
        for _ in range(n):
            c = rng.normal(0.0, 1.0, deg + 1)
            c[-1] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 2.0))
            coeffs.append(c)
        _write_shard_via_libmps(
            out_dir,
            dataset_id=f"poly_well_cond_d{deg:02d}",
            coeffs_list=coeffs,
            kind="R64",
            bits=256,
            meta={
                "summary": f"{n} well-conditioned Gaussian real polynomials of degree {deg}.",
                "math_family": "gaussian_dense",
                "failure_modes_targeted": ["general_degree_throughput", "ehrlich_aberth_convergence" if deg >= 5 else "closed_form_low_degree"],
                "tags": ["general_poly", f"deg{deg}", "real", "statistical"],
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": min(256, n),
            },
        )

    # 2. Complex general-degree shards (D=8, D=16)
    for deg, n in [(8, 512), (16, 256)]:
        coeffs_c = []
        for _ in range(n):
            cr = rng.normal(0.0, 1.0, deg + 1)
            ci = rng.normal(0.0, 1.0, deg + 1)
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            mag = float(rng.uniform(0.5, 2.0))
            cr[-1], ci[-1] = mag * math.cos(ang), mag * math.sin(ang)
            coeffs_c.append(cr + 1j * ci)
        _write_shard_via_libmps(
            out_dir,
            dataset_id=f"poly_well_cond_cmplx_d{deg:02d}",
            coeffs_list=coeffs_c,
            kind="C64",
            bits=256,
            meta={
                "summary": f"{n} well-conditioned Gaussian complex polynomials of degree {deg}.",
                "math_family": "gaussian_dense_complex",
                "failure_modes_targeted": ["complex_aberth_convergence", "complex_batch_simd"],
                "tags": ["general_poly", f"deg{deg}", "complex", "statistical"],
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": min(256, n),
            },
        )

    # 3. Wilkinson, Mignotte, Orthogonal (always_full)
    wmo_coeffs = []
    wmo_names = []
    for d in (10, 12, 14, 15):
        c = [float(x) for x in _poly_from_frac_roots_exact([Fraction(k) for k in range(1, d + 1)])]
        wmo_coeffs.append(c)
        wmo_names.append(f"wilkinson_{d}")
    for d in (8, 10, 12):
        c = [0.0] * (d + 1)
        c[0] = 1.0
        c[1] = -200.0
        c[2] = 10000.0
        c[d] = 1.0
        wmo_coeffs.append(c)
        wmo_names.append(f"mignotte_d{d}")
    for d in (12, 16):
        c = np.polynomial.chebyshev.cheb2poly([0.0] * d + [1.0])
        wmo_coeffs.append([float(x) for x in c])
        wmo_names.append(f"chebyshev_T{d}")

    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_wilkinson_mignotte_ortho",
        coeffs_list=wmo_coeffs,
        kind="R64",
        bits=256,
        case_names=wmo_names,
        meta={
            "summary": "Classic ill-conditioned & orthogonal polynomials: Wilkinson W10-W15, Mignotte d8-d12, Chebyshev T12/T16.",
            "math_family": "ill_conditioned_classic",
            "failure_modes_targeted": ["high_condition_number", "tight_real_pair", "dd_escalation"],
            "tags": ["general_poly", "ill_conditioned", "certified", "mandatory"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
        },
    )


    # 6. Tier A (<= 24-bit FP32 exact) shared across FP32, FP64, DD106, MPFR!
    for deg in (4, 8):
        n = 512
        coeffs_f32 = []
        for _ in range(n):
            c = np.asarray(rng.integers(-64, 65, size=deg + 1), dtype=np.float32) / np.float32(4.0)
            c[-1] = np.float32(1.0)
            coeffs_f32.append(c)
        _write_shard_via_libmps(
            out_dir,
            dataset_id=f"fp32_tier_a_d{deg:02d}",
            coeffs_list=coeffs_f32,
            kind="R32",
            bits=256,
            meta={
                "summary": f"{n} Tier-A (<=24-bit exact FP32) degree-{deg} polynomials backed by 256-bit MPSolve oracle; evaluates FP32, FP64, DD106, and MPFR bit-exactly.",
                "math_family": "tier_a_cross_precision",
                "failure_modes_targeted": ["fp32_precision_parity", "cross_precision_consistency"],
                "tags": ["fp32", "tier_a", f"deg{deg}", "real"],
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": 256,
            },
        )


def gen_warm_sequences(out_dir: Path) -> None:
    rng = np.random.default_rng(20261217)
    # Real warm-start sequences
    for deg, delta, lanes, steps in [(4, 1e-6, 256, 10), (4, 1e-4, 256, 10), (8, 1e-4, 128, 10)]:
        coeffs = []
        deltas = []
        lane_offsets = [0]
        for _ in range(lanes):
            base = rng.normal(0.0, 1.0, deg + 1)
            base[-1] = 1.0
            cur = base.copy()
            for t in range(steps):
                if t > 0:
                    pert = rng.normal(0.0, delta, deg + 1)
                    pert[-1] = 0.0
                    cur = cur + pert
                coeffs.append(cur.copy())
                deltas.append(0.0 if t == 0 else delta)
            lane_offsets.append(len(coeffs))
        d_tag = "1e-6" if delta == 1e-6 else "1e-4"
        ds_id = f"warm_{'quartic' if deg == 4 else f'poly_d{deg:02d}'}_delta_{d_tag}"
        _write_shard_via_libmps(
            out_dir,
            dataset_id=ds_id,
            coeffs_list=coeffs,
            kind="R64",
            bits=256,
            dataset_kind=pb.DatasetKind.SEQUENCE,
            lane_offsets=lane_offsets,
            step_deltas=deltas,
            meta={
                "summary": f"{lanes} independent real warm-start continuation trajectories x {steps} steps (deg={deg}, delta={d_tag}).",
                "math_family": "warm_start_continuation",
                "failure_modes_targeted": ["warm_drift", "warm_miss_fallback", "trajectory_tracking"],
                "tags": ["sequence", "warm_start", f"deg{deg}", "real"],
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": lanes // 2,
                "default_gates": {"max_bwd_err": 1e-11},
            },
        )

    # Complex warm-start sequences (exercises solve_batch_warm_cmplx_double!)
    for deg, delta, lanes, steps in [(4, 1e-4, 128, 10), (8, 1e-4, 64, 10)]:
        coeffs_c = []
        deltas = []
        lane_offsets = [0]
        for _ in range(lanes):
            base = rng.normal(0.0, 1.0, deg + 1) + 1j * rng.normal(0.0, 1.0, deg + 1)
            base[-1] = 1.0 + 0.0j
            cur = base.copy()
            for t in range(steps):
                if t > 0:
                    pert = rng.normal(0.0, delta, deg + 1) + 1j * rng.normal(0.0, delta, deg + 1)
                    pert[-1] = 0.0
                    cur = cur + pert
                coeffs_c.append(cur.copy())
                deltas.append(0.0 if t == 0 else delta)
            lane_offsets.append(len(coeffs_c))
        ds_id = f"warm_cmplx_{'quartic' if deg == 4 else f'poly_d{deg:02d}'}_delta_1e-4"
        _write_shard_via_libmps(
            out_dir,
            dataset_id=ds_id,
            coeffs_list=coeffs_c,
            kind="C64",
            bits=256,
            dataset_kind=pb.DatasetKind.SEQUENCE,
            lane_offsets=lane_offsets,
            step_deltas=deltas,
            meta={
                "summary": f"{lanes} independent complex warm-start continuation trajectories x {steps} steps (deg={deg}, delta=1e-4).",
                "math_family": "warm_start_continuation_complex",
                "failure_modes_targeted": ["complex_warm_drift", "complex_warm_miss_fallback"],
                "tags": ["sequence", "warm_start", f"deg{deg}", "complex"],
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": lanes // 2,
                "default_gates": {"max_bwd_err": 1e-11},
            },
        )


def gen_aurentz_1_20(out_dir: Path, force: bool = False) -> None:
    """Complete Tier-C MP_RATIONAL shard: ALL 20 Aurentz et al. (2015) cases + W30 + Mignotte-14 + shifted triple."""
    cases: List[Tuple[str, List[str]]] = []

    def add_fracs(nm: str, fracs: Sequence[Fraction]) -> None:
        cases.append((nm, [f"{x.numerator}/{x.denominator}" for x in fracs]))

    # Cases 1, 2, 3 (+ bonus W_30): Wilkinson W_10, W_15, W_20, W_30
    for idx, d in enumerate([10, 15, 20], 1):
        add_fracs(f"aurentz_c{idx:02d}_wilkinson_W{d}", _poly_from_frac_roots_exact([Fraction(k) for k in range(1, d + 1)]))
    add_fracs("bonus_wilkinson_W30", _poly_from_frac_roots_exact([Fraction(k) for k in range(1, 31)]))

    # Case 4: Degree 20 uniform real: -2.1 + 0.2*k = (-21 + 2k)/10
    add_fracs("aurentz_c04_uniform20", _poly_from_frac_roots_exact([Fraction(-21 + 2 * k, 10) for k in range(20)]))

    # Cases 5, 6, 7: Reciprocal Wilkinson 1/k for D = 10, 15, 20
    for idx, d in enumerate([10, 15, 20], 5):
        add_fracs(f"aurentz_c{idx:02d}_recip_W{d}", _poly_from_frac_roots_exact([Fraction(1, k) for k in range(1, d + 1)]))

    # Case 8 & 9: Geometric powers of 2: 2^(i-10) and 2^(i-10) - 3
    p2 = [Fraction(1, 1 << (10 - i)) if i < 10 else Fraction(1 << (i - 10)) for i in range(20)]
    add_fracs("aurentz_c08_pow2_d20", _poly_from_frac_roots_exact(p2))
    add_fracs("aurentz_c09_pow2_shift_d20", _poly_from_frac_roots_exact([x - 3 for x in p2]))

    # Cases 10 & 11: Degree 20 unit-circle conjugate pairs (exact decimal rationals)
    unit_re = [
        "-0.988830826225128545", "-0.900968867902419126", "-0.733051871829826328",
        "-0.5", "-0.222520933956314404", "0.074730093586424254",
        "0.365341024366395014", "0.623489801858733530", "0.826238774315994871",
        "0.955572805786140732",
    ]
    unit_im = [
        "0.149042266176174446", "0.433883739117558120", "0.680172737770919390",
        "0.866025403784438646", "0.974927912181823607", "0.997203797181180148",
        "0.930873748644204255", "0.781831482468029808", "0.563320058063622027",
        "0.294755174410904216",
    ]
    add_fracs("aurentz_c10_c11_unit20", _poly_from_complex_frac_pairs_exact(
        [], [(Fraction(r), Fraction(im)) for r, im in zip(unit_re, unit_im)]
    ))

    # Case 12: Degree 24 with two exact double real roots (-352 x2, 752 x2) + 20 simple roots
    c12_real = [Fraction(s) for s in ["-352", "-352", "-274.892372", "-201.4171531", "-125.5366582",
                                      "-95.99999999", "-16", "82.3178509855", "201.41715312",
                                      "274.89237213", "752", "752"]]
    c12_pairs = [
        (Fraction("-283.71450777"), Fraction("299.20517772")),
        (Fraction("-278.67414048"), Fraction("610.05469197")),
        (Fraction("-88.692435121"), Fraction("550.09607430")),
        (Fraction("88.692435121"), Fraction("550.096074303")),
        (Fraction("192.93739373"), Fraction("1608.65921259")),
        (Fraction("911.06065"), Fraction("1.5722")),
    ]
    add_fracs("aurentz_c12_deg24_double_roots", _poly_from_complex_frac_pairs_exact(c12_real, c12_pairs))

    # Cases 13 & 14: Vanni Noferini deg 12 & deg 35 (deterministic scaled rational roots + 1e9, 1e12)
    rng_n = np.random.default_rng(1314)
    for idx, d in [(13, 12), (14, 35)]:
        rs = []
        for i in range(d):
            v = round(float(rng_n.normal(0.0, 1.0)), 4)
            if abs(v) < 0.05:
                v = 0.5 if v >= 0 else -0.5
            fr = Fraction(str(v))
            if i == 0:
                fr *= Fraction(10**9)
            if i == 1:
                fr *= Fraction(10**12)
            rs.append(fr)
        add_fracs(f"aurentz_c{idx}_noferini_d{d}", _poly_from_frac_roots_exact(rs))

    # Cases 15, 16, 18: Geometric powers of 10^-1
    add_fracs("aurentz_c15_pow10_d10", _poly_from_frac_roots_exact([Fraction(1, 10**k) for k in range(1, 11)]))
    add_fracs("aurentz_c16_pow10_d20", _poly_from_frac_roots_exact([Fraction(1, 10**k) for k in range(1, 21)]))
    add_fracs("aurentz_c18_pow10_d20_from1", _poly_from_frac_roots_exact([Fraction(1, 10**k) for k in range(0, 20)]))

    # Case 17: Degree 60 concentric circles (r=0.9 & r=1.0, exact rounded rational trig coords)
    m = 15
    c17_pairs: List[Tuple[Fraction, Fraction]] = []
    for ii in range(-m + 1, 1):
        th = ii * math.pi / (2 * m)
        c17_pairs.append((Fraction(f"{0.9 * math.cos(th):.12f}"), Fraction(f"{abs(0.9 * math.sin(th)):.12f}")))
    for ii in range(m + 1, 2 * m + 1):
        th = ii * math.pi / (2 * m)
        c17_pairs.append((Fraction(f"{math.cos(th):.12f}"), Fraction(f"{abs(math.sin(th)):.12f}")))
    add_fracs("aurentz_c17_concentric_d60", _poly_from_complex_frac_pairs_exact([], c17_pairs))

    # Case 19: 19-fold root at 1000 + simple root at 10^-15
    add_fracs("aurentz_c19_19fold_1000_plus_1e-15", _poly_from_frac_roots_exact([Fraction(1000)] * 19 + [Fraction(1, 10**15)]))

    # Case 20: Degree 252 exact integer benchmark polynomial from examples/accuracytest.cpp
    kCase20 = [
        "1", "0", "0", "4", "10", "24", "84", "287", "951", "2997",
        "9178", "27687", "82556", "243856", "714585", "2078280", "5998812", "17186929", "48889915", "138114909",
        "387573696", "1080521975", "2993201892", "8239628896", "22541699645", "61292110635", "165648278291", "444993617790", "1188285124297", "3154274100432",
        "8323365625136", "21833611738404", "56935515935122", "147595804188348", "380362965100104", "974440000395468", "2481664860255580", "6282905072767168", "15812679064764308", "39561848766737000",
        "98394972185596224", "243273059572206656", "597915751348686336", "1460869301670406400", "3548207176726510080", "8567100294413053952", "20563028996235599872", "49064758617351913472", "116381070793653321728", "274426190054250119168",
        "643278853540344102912", "1499004645324515442688", "3472446557055584567296", "7996415371966953816064", "18305431438069837332480", "41656854387498307026944", "94234787788137850470400", "211909348279228041265152", "473694408447087991586816", "1052568436777891030630400",
        "2324879849307308480790528", "5104373412871347225231360", "11139593594723103393447936", "24164291696373902792982528", "52101361251502338774925312", "111657134497566932808499200", "237836287050758294069051392", "503518607597445749023965184", "1059473209511917061794693120", "2215605877396960945316560896",
        "4604833195011426891960680448", "9511406079677090563654418432", "19524292560534994205148184576", "39828666195714777692629893120", "80741344554785612573215555584", "162654321296352351206435192832", "325607251868991338477894238208", "647695000342969251316757430272", "1280218095487171208167548780544", "2514334119407674428612822433792",
        "4906547729325344180676568547328", "9513300235029901647092291469312", "18326365856000555274851628089344", "35075108112717762154127788343296", "66693950162339302062002502893568", "125986945792112789790299961425920", "236430200489990805496042138632192", "440762802678721830515691455774720", "816239227408104183250564289658880", "1501502833203250379860951907172352",
        "2743571645769631815459708484976640", "4979352399564455799232439573807104", "8975950305969163218962282820141056", "16070274849360973522304285450174464", "28574943948058538856813091060973568", "50460351882391898970962784208027648", "88491430062273439471679863051517952", "154106554106558019948014499436429312", "266497125222998597768899131112161280", "457612308230538312643860357065998336",
        "780222557140420494375925900657033216", "1320798271021936915091765993945432064", "2219897253784442962955699750323617792", "3704149579364669041625579761466081280", "6135980096438938379287269652142489600", "10090189738586806503777788386181382144", "16470793417469466685589527965842014208", "26687567124836071614160683109846089728", "42920211312746756367063073247987761152", "68509671385517767040534587471330017280",
        "108531918568469332879801996482912976896", "170630499708668241530265247767282581504", "266211660290453694151517509710686191616", "412141140152976250539039674805900017664", "633126077448923733342974299403412570112", "965019801895808146374559595055626059776", "1459352049289286810995420551824451567616", "2189461698425262217944576072592950034432", "3258691420167757100164258410823560462336", "4811189386004281275988190015434767990784",
        "7045945286624261765055759355116886425600", "10234755621571758859992587645078728605696", "14744851525146654482665753510523336392704", "21066911571041400178689631622315315822592", "29849097615744058262036918446561781874688", "41937565309697396252573434798373806800896", "58423581459647120679505253302554293436416", "80696897271874605460890884150107972829184", "110504353330505868305411554307482685800448", "150011812562140627270303805258897352032256",
        "201866431716627522494646539026214617612288", "269255014741534253041731641335670951116800", "355952799665216325013644146528870396329984", "466355609884295839132228271941245091184640", "605486989712979058452765860912115675561984", "778970924164994874198768646082318909308928", "992960232256249032485244768203090012667904", "1254010962349185448786573279743186403590144", "1568894348038134518783397007325216116834304", "1944340313672929438982927208545983286738944",
        "2386710290672834973745175360491547176992768", "2901602249256742790644486097724846471380992", "3493397243661753161273988713215146648928256", "4164764106885675813665124537142252346015744", "4916146706938452238935086555467217845092352", "5745265688926011629652129432133116255797248", "6646673014599326964285276948327598848475136", "7611401919759035200650815460341001104654336", "8626756193531783862226927284642308356571136", "9676280126159358933845113582818615237804032",
        "10739943524440086529045311636179566228144128", "11794564704560525876199464137987995656519680", "12814478690342377208897566319437749759770624", "13772438877482643268574553907663154475696128", "14640719623275077521154445624778614321971200", "15392366493912262657218958449523639768317952", "16002522440229883626433602004348944972251136", "16449744216963850380312202468669591058907136", "16717215915016695763893227970111814961725440", "16793767022807396408179700007422512697704448",
        "16674611678186333431892591228080091524235264", "16361743474512921424042848940476933127274496", "15863945093374810969001816781866002443927552", "15196401970917802932755434351574230792929280", "14379941265884801841729224034291086568456192", "13439948297574846856541452442242502252036096", "12405039087829421916587128860441661927325696", "11305586834509163800196259405738392611192832", "10172210036085060851789246830147781036867584", "9034329629688998439522441905668205270007808",
        "7918892153562551338857855103338447542157312", "6849337013239235415200503544369888232472576", "5844860785148600951544295841517998299938816", "4920003115154670463753477050350448800694272", "4084550353907705282245218116270109315039232", "3343727594225425263185622084572499968786432", "2698629637235855202056382198717471908691968", "2146828173097010294873456596265900655509504", "1683086715798839331300492859057215394283520", "1300116237494349314023738047511302684803072",
        "989311875821176700393870984103251140411392", "741422863731658968783929080263566249951232", "547122026447575869733711486401822028988416", "397455904810095173143348679589044718403584", "284170166302694553075186557246369718861824", "199916251641761889101855522988826531201024", "138353477114239222813333574351865560170496", "94165866155856300446720956778414952415232", "63015031255763107492509971451159785766912", "41449981596817408305079312754403650306048",
        "26792470274130959031999195208700533932032", "17013133556865719075593870650932205715456", "10609867226949952735093248294399120506880", "6496156256555611593367103533932351586304", "3903788548934274822671070465559873191936", "2301745351369922606679541083287159046144", "1331136136949366146707489541650311544832", "754796472288282473585429586304579928064", "419490453862031049598547679680128876544", "228421063935254058058402680632281923584",
        "121815664156547198985350858414009352192", "63598640934015290489279417378972631040", "32492893522631782775131930881463156736", "16238125637316784496455155365131059200", "7934032971656751534988919055488909312", "3788422497234760307876358665988472832", "1766918012141675464728346105533693952", "804537498221816915238613554768642048", "357451274396562029151565329387749376", "154876901626909503677695413748498432",
        "65403861944406301212223947937939456", "26903150172348839661387682894839808", "10772325932769008965854733824688128", "4195973050453187506646315780014080", "1588797906223844658361896573861888", "584383407679091485472892173418496", "208633583083104706882371353313280", "72239316450388826421336203067392", "24237771243762963775168259817472", "7873121699317726657162449518592",
        "2473541944423162821141126447104", "750875002985972505460042891264", "220000191260424911291603222528", "62142246279022240376387796992", "16901619952372627042170044416", "4420593332141187577132613632", "1110293065896595462415187968", "267392905433875403384029184", "61648022056008524167643136", "13582916117819982048395264",
        "2854684982536065129644032", "571126909604570217840640", "108531611296180597686272", "19542488870688730906624", "3325460310307654598656", "533213823047865270272", "80300708407938711552", "11317031962306707456", "1486526260201046528", "181149002760529248",
        "20371911509824784", "2101421454112735", "197416860698809", "16748342652361", "1270113848134", "85022516111", "4944696540", "244703088", "10016937", "325563",
        "7875", "126", "1",
    ]
    cases.append(("aurentz_c20_exact_int_d252", [f"{v}/1" for v in kCase20]))

    # Bonus Mignotte-14 (gap ~ 2e-24) & shifted triple cluster
    mig14 = ["0/1"] * 15
    mig14[0], mig14[1], mig14[2], mig14[14] = "-1/1", "2000/1", "-1000000/1", "1/1"
    cases.append(("bonus_mignotte_14_gap2e-24", mig14))

    p3 = [Fraction(-10**9) - Fraction(1, 10**18), Fraction(3 * 10**6), Fraction(-3000), Fraction(1)]
    p2_f = [Fraction(-10), Fraction(3), Fraction(1)]
    p5 = [Fraction(0)] * 6
    for i, a in enumerate(p3):
        for j, b in enumerate(p2_f):
            p5[i + j] += a * b
    add_fracs("bonus_shifted_triple_cluster_1000", p5)

    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_aurentz_mp",
        coeffs_list=[c for _, c in cases],
        kind="RAT",
        bits=512,
        emit_mp_hex=True,
        case_names=[nm for nm, _ in cases],
        force=force,
        meta={
            "summary": "Complete Tier-C exact rational high-precision suite: ALL 20 Aurentz et al. (2015) cases (W10-W20, uniform-20, recip W10-W20, powers of 2/10^-1, unit-20, Case 12 double roots, Vanni Noferini d12/d35, concentric d60, 19-fold+1e-15, deg-252 Case 20) + W30, Mignotte-14, shifted triple cluster solved at 512-bit MPSolve precision.",
            "math_family": "aurentz_multiprecision",
            "failure_modes_targeted": ["multiprecision_escalation", "extreme_multiplicity", "ultra_tight_cluster", "high_degree_252"],
            "domain_tags": ["aurentz2015", "mpfr_tier3"],
            "tags": ["general_poly", "multiprecision", "tier_c", "mandatory"],
            "multiplicity_max": 19,
            "recommended_for": ["pr_gate", "nightly"],
            "sampling_policy": "always_full",
        },
    )


def gen_v3_gap_and_industry_shards(out_dir: Path) -> None:
    rng = np.random.default_rng(20261214)

    # 3. Complex FP32 Tier-A shards (24-bit exact complex64 coefficients -> valid across FP32/FP64/DD106!)
    for deg in (4, 8):
        n_f32 = 512
        c_list: List[np.ndarray] = []
        for _ in range(n_f32):
            cr = rng.normal(0.0, 1.0, size=deg + 1).astype(np.float32)
            ci = rng.normal(0.0, 1.0, size=deg + 1).astype(np.float32)
            if math.hypot(float(cr[deg]), float(ci[deg])) < 0.25:
                cr[deg] = np.float32(1.0)
            c_cpx = (cr.astype(np.float64) + 1j * ci.astype(np.float64)).astype(np.complex64)
            c_list.append(c_cpx.astype(np.complex128))
        # Write via C64 (exact FP32 values represented bit-identically in FP64), overriding coeff_exact_bits=24
        roots_dd, radii, kappa, nreal, _ = solve_batch_libmps(c_list, kind="C64", bits=256, emit_mp_hex=False)
        out_path = out_dir / f"fp32_tier_a_cmplx_d{deg:02d}.pbench"
        pb.write_pbench_file(
            out_path,
            dataset_id=f"fp32_tier_a_cmplx_d{deg:02d}",
            meta={
                "producer": "mpsolve-3.2-libmps-256bit",
                "created_utc": CREATED_UTC,
                "license": "MIT",
                "oracle_bits": 256,
                "coeff_exact_bits": 24,
                "summary": f"{n_f32} complex degree-{deg} polynomials with bit-exact 24-bit IEEE-754 float32 coefficients and 256-bit oracle roots (Tier-A cross-precision FP32/FP64/DD106).",
                "math_family": "well_conditioned_cmplx_fp32",
                "failure_modes_targeted": ["fp32_cmplx_accuracy", "cross_precision_parity"],
                "domain_tags": ["fp32", "tier_a", "complex"],
                "tags": ["fp32", "tier_a", "complex", "general_poly"],
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": 256,
            },
            coeffs_list=[c.astype(np.complex64) for c in c_list],
            roots_dd_list=roots_dd,
            dataset_kind=pb.DatasetKind.INDEPENDENT,
            coeff_encoding=pb.NumericType.FP32,
            root_encoding=pb.NumericType.DD106,
            is_complex_coeffs=True,
            coeff_exact_bits=24,
            oracle_bits=256,
            exact_nreal=None,
            oracle_radii=radii,
            oracle_kappa=kappa,
        )
        print(f"Generated {out_path.name:42s} (n={n_f32:5d}, {out_path.stat().st_size / 1024:7.1f} KB)")

    # 4. Industry Classic Suite A: Jenkins-Traub (ACM TOMS 493, 1975) 12 classic test families
    def poly_from_real_roots_f64(rs: Sequence[float]) -> np.ndarray:
        p = np.array([1.0], dtype=np.float64)
        for r in rs:
            p = np.convolve(p, np.array([-float(r), 1.0], dtype=np.float64))
        return p

    def poly_from_cpx_real_f64(rs: Sequence[complex]) -> np.ndarray:
        p = np.array([1.0 + 0.0j], dtype=np.complex128)
        for r in rs:
            p = np.convolve(p, np.array([-complex(r), 1.0 + 0.0j], dtype=np.complex128))
        return np.real(p).astype(np.float64)

    jt_cases: List[Tuple[str, np.ndarray]] = [
        ("jt01_well_sep_d5", poly_from_real_roots_f64([-5.0, -2.0, 0.5, 3.0, 10.0])),
        ("jt02_multiple_root_4", poly_from_real_roots_f64([1.0, 1.0, 1.0, 1.0, -2.0, 3.0])),
        ("jt03_near_multiple_1e-3", poly_from_real_roots_f64([1.0, 1.001, 1.002, 1.003])),
        ("jt04_wide_scale_1e8", poly_from_real_roots_f64([1e4, 1e2, 1.0, 1e-2, 1e-4])),
        ("jt05_equimodular_x8_m1", np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)),
        ("jt06_equimodular_x10_p1", np.array([1.0] + [0.0] * 9 + [1.0], dtype=np.float64)),
        ("jt07_wilkinson_w10", poly_from_real_roots_f64(list(range(1, 11)))),
        ("jt08_recip_wilkinson_w10", poly_from_real_roots_f64(list(range(1, 11)))[::-1].copy()),
        ("jt09_clustered_cmplx_pairs", poly_from_cpx_real_f64([1.0 + 0.01j, 1.0 - 0.01j, 1.001 + 0.01j, 1.001 - 0.01j, -3.0, 4.0])),
        ("jt10_geom_powers_2", poly_from_real_roots_f64([2.0 ** k for k in range(-4, 5)])),
        ("jt11_triple_plus_distant", poly_from_real_roots_f64([0.1, 0.1, 0.1, 1e4, -1e4])),
        ("jt12_sym_unit_circle_d12", poly_from_cpx_real_f64([np.exp(2j * math.pi * k / 12) for k in range(12)])),
    ]
    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_jenkins_traub_493",
        coeffs_list=[c for _, c in jt_cases],
        kind="R64",
        bits=256,
        case_names=[nm for nm, _ in jt_cases],
        meta={
            "summary": "12 classic Jenkins-Traub (ACM TOMS 493, 1975) univariate polynomial test families (multiple roots, clusters, wide scales, equimodular roots, Wilkinson & reciprocal Wilkinson).",
            "math_family": "jenkins_traub_493",
            "failure_modes_targeted": ["multiplicity", "equimodular_stalling", "wide_scale", "cluster"],
            "domain_tags": ["industry_classic", "toms493", "jenkins_traub"],
            "tags": ["general_poly", "industry_classic", "certified", "mandatory"],
            "multiplicity_max": 4,
            "recommended_for": ["pr_gate", "targeted_debug", "pareto_bench"],
            "sampling_policy": "always_full",
        },
    )

    # 5. Industry Classic Suite B: MPSolve pol_tests (Bini-Fiorentino 2000 / Bini-Robol 2014)
    def mandelbrot_poly(k: int) -> np.ndarray:
        # p_0(z) = 0, p_{n+1}(z) = z * p_n(z)^2 + 1  (deg 2^k - 1)
        p = np.array([1.0], dtype=np.float64)  # p_1 = 1 (deg 0)
        for _ in range(1, k + 1):
            p2 = np.convolve(p, p)
            p = np.concatenate(([0.0], p2))
            p[0] += 1.0
        return p

    def chebyshev_t(n: int) -> np.ndarray:
        t0, t1 = np.array([1.0]), np.array([0.0, 1.0])
        for _ in range(2, n + 1):
            t2 = np.zeros(len(t1) + 1)
            t2[1:] += 2.0 * t1
            t2[:len(t0)] -= t0
            t0, t1 = t1, t2
        return t1

    def legendre_p_scaled(n: int) -> np.ndarray:
        # Scale by 2^n * n! denominator avoided via exact recurrence in float64
        p0, p1 = np.array([1.0]), np.array([0.0, 1.0])
        for k in range(1, n):
            p2 = np.zeros(len(p1) + 1)
            p2[1:] += ((2 * k + 1) / (k + 1)) * p1
            p2[:len(p0)] -= (k / (k + 1)) * p0
            p0, p1 = p1, p2
        return p1

    def hermite_h(n: int) -> np.ndarray:
        h0, h1 = np.array([1.0]), np.array([0.0, 2.0])
        for k in range(1, n):
            h2 = np.zeros(len(h1) + 1)
            h2[1:] += 2.0 * h1
            h2[:len(h0)] -= 2.0 * k * h0
            h0, h1 = h1, h2
        return h1

    def laguerre_l(n: int) -> np.ndarray:
        l0, l1 = np.array([1.0]), np.array([1.0, -1.0])
        for k in range(1, n):
            l2 = np.zeros(len(l1) + 1)
            l2[:len(l1)] += ((2 * k + 1) / (k + 1)) * l1
            l2[1:] -= (1.0 / (k + 1)) * l1
            l2[:len(l0)] -= (k / (k + 1)) * l0
            l0, l1 = l1, l2
        return l1

    # Kamran-like polynomial, spiral roots, Mignotte-10, shifted Wilkinson, Sendov
    spiral_roots = [((0.85 ** k) * np.exp(1j * k * 0.7)) for k in range(1, 7)]
    spiral_all = spiral_roots + [np.conj(z) for z in spiral_roots]
    mignotte_10 = np.zeros(11, dtype=np.float64)
    mignotte_10[10] = 1.0
    mignotte_10[2] = -100.0
    mignotte_10[1] = 20.0
    mignotte_10[0] = -1.0

    # Shifted Wilkinson W8(x - 20)
    w8_shift = poly_from_real_roots_f64([20.0 + k for k in range(1, 9)])
    # Kamran-style clustered-on-circle + origin
    kamran_10 = np.array([1.0, -10.0, 45.0, -120.0, 210.0, -252.0, 210.0, -120.0, 45.0, -10.0, 1.0], dtype=np.float64)
    kamran_10[0] -= 1e-10  # slight perturbation of (x-1)^10

    mps_cases: List[Tuple[str, np.ndarray]] = [
        ("mps_mandelbrot_m3_d7", mandelbrot_poly(3)),
        ("mps_mandelbrot_m4_d15", mandelbrot_poly(4)),
        ("mps_spiral_d12", poly_from_cpx_real_f64(spiral_all)),
        ("mps_mignotte_d10", mignotte_10),
        ("mps_kamran_perturbed_d10", kamran_10),
        ("mps_wilkinson_shifted_d8", w8_shift),
        ("mps_chebyshev_t12", chebyshev_t(12)),
        ("mps_legendre_p12", legendre_p_scaled(12)),
        ("mps_hermite_h10", hermite_h(10)),
        ("mps_laguerre_l10", laguerre_l(10)),
    ]
    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_mpsolve_poltests",
        coeffs_list=[c for _, c in mps_cases],
        kind="R64",
        bits=256,
        case_names=[nm for nm, _ in mps_cases],
        meta={
            "summary": "10 classic MPSolve pol_tests (Bini-Fiorentino 2000 / Bini-Robol 2014) FP64-representable benchmarks: Mandelbrot M3/M4, spiral, Mignotte-10, perturbed Kamran, shifted Wilkinson, Chebyshev T12, Legendre P12, Hermite H10, Laguerre L10.",
            "math_family": "mpsolve_poltests",
            "failure_modes_targeted": ["mandelbrot_fractal_roots", "mignotte_pair", "orthogonal_clustering", "high_sensitivity"],
            "domain_tags": ["industry_classic", "mpsolve", "bini_fiorentino"],
            "tags": ["general_poly", "industry_classic", "certified", "mandatory"],
            "multiplicity_max": 1,
            "recommended_for": ["pr_gate", "targeted_debug", "pareto_bench"],
            "sampling_policy": "always_full",
        },
    )


def gen_v4_soak_shards(out_dir: Path) -> None:
    """High-volume 2-oracle validated throughput/soak shards (datasets-v4) exceeding L1/L2 cache
    so prolonged 5s-30s soak benchmarks reflect realistic memory & multi-core scaling."""
    # 1. perf_quartic_real_16k: 16,384 well-conditioned real quartics (mixed 4R / 2R+2C / 4C)
    rng = np.random.default_rng(40401)
    q_real: List[np.ndarray] = []
    for i in range(16384):
        kind = i % 3
        if kind == 0:
            roots = [complex(float(x), 0.0) for x in rng.uniform(-5.0, 5.0, size=4)]
            q_real.append(_poly_from_roots_f64(roots, real_coeffs=True))
        elif kind == 1:
            r1, r2 = rng.uniform(-5.0, 5.0, size=2)
            a = float(rng.uniform(-4.0, 4.0))
            b = float(rng.uniform(0.3, 4.0))
            q_real.append(_poly_from_roots_f64([complex(float(r1), 0.0), complex(float(r2), 0.0), complex(a, b), complex(a, -b)], real_coeffs=True))
        else:
            a1, a2 = rng.uniform(-4.0, 4.0, size=2)
            b1, b2 = rng.uniform(0.3, 4.0, size=2)
            q_real.append(_poly_from_roots_f64([complex(float(a1), float(b1)), complex(float(a1), float(-b1)), complex(float(a2), float(b2)), complex(float(a2), float(-b2))], real_coeffs=True))
    _write_shard_via_libmps(
        out_dir,
        dataset_id="perf_quartic_real_16k",
        coeffs_list=q_real,
        kind="R64",
        bits=256,
        meta={
            "summary": "16,384 well-conditioned real quartics (balanced 4R / 2R2C / 4C) for sustained 5s-30s throughput soak & out-of-L1/L2 memory benchmarking.",
            "math_family": "well_conditioned_quartic_soak",
            "failure_modes_targeted": ["cache_streaming", "omp_scaling", "branch_mix"],
            "domain_tags": ["soak", "throughput", "quartic"],
            "tags": ["quartic", "real", "soak", "throughput", "pareto"],
            "multiplicity_max": 1,
            "recommended_for": ["pareto_bench", "soak"],
            "sampling_policy": "stratified",
            "default_sample_count": 256,
        },
    )

    # 2. perf_quartic_cmplx_8k: 8,192 well-conditioned complex quartics
    rng_c = np.random.default_rng(40402)
    q_cmplx: List[np.ndarray] = []
    for _ in range(8192):
        re = rng_c.uniform(-5.0, 5.0, size=4)
        im = rng_c.uniform(-5.0, 5.0, size=4)
        roots = [complex(float(r), float(ii)) for r, ii in zip(re, im)]
        c = np.array([1.0 + 0.0j], dtype=np.complex128)
        for z in roots:
            c = np.convolve(c, np.array([-z, 1.0 + 0.0j], dtype=np.complex128))
        q_cmplx.append(c)
    _write_shard_via_libmps(
        out_dir,
        dataset_id="perf_quartic_cmplx_8k",
        coeffs_list=q_cmplx,
        kind="C64",
        bits=256,
        meta={
            "summary": "8,192 well-conditioned complex-coefficient quartics for sustained 5s-30s complex throughput soak benchmarking.",
            "math_family": "well_conditioned_cmplx_quartic_soak",
            "failure_modes_targeted": ["cache_streaming", "omp_scaling", "complex_simd"],
            "domain_tags": ["soak", "throughput", "complex_quartic"],
            "tags": ["quartic", "complex", "soak", "throughput", "pareto"],
            "multiplicity_max": 1,
            "recommended_for": ["pareto_bench", "soak"],
            "sampling_policy": "stratified",
            "default_sample_count": 256,
        },
    )

    # 3-5. perf_poly_d08_8k, perf_poly_d16_4k, perf_poly_d32_2k
    for deg, cnt, seed in [(8, 8192, 40408), (16, 4096, 40416), (32, 2048, 40432)]:
        rng_d = np.random.default_rng(seed)
        polys: List[np.ndarray] = []
        for _ in range(cnt):
            # Well-conditioned roots on perturbed annulus (balanced real & conjugate pairs)
            n_real = 2 if (deg % 2 == 0) else 1
            roots_c: List[complex] = [complex(float(x), 0.0) for x in rng_d.uniform(-2.0, 2.0, size=n_real)]
            n_pairs = (deg - n_real) // 2
            angles = np.linspace(0.15, math.pi - 0.15, n_pairs) + rng_d.uniform(-0.08, 0.08, size=n_pairs)
            radii = rng_d.uniform(0.6, 1.8, size=n_pairs)
            for rad, ang in zip(radii, angles):
                z = complex(float(rad * math.cos(ang)), float(rad * math.sin(ang)))
                roots_c.append(z)
                roots_c.append(z.conjugate())
            polys.append(_poly_from_roots_f64(roots_c, real_coeffs=True))
        _write_shard_via_libmps(
            out_dir,
            dataset_id=f"perf_poly_d{deg:02d}_{cnt // 1024}k",
            coeffs_list=polys,
            kind="R64",
            bits=256,
            meta={
                "summary": f"{cnt:,} well-conditioned real degree-{deg} polynomials for sustained 5s-30s throughput soak & cache-streaming benchmarks.",
                "math_family": f"well_conditioned_d{deg}_soak",
                "failure_modes_targeted": ["cache_streaming", "omp_scaling", "general_degree_throughput"],
                "domain_tags": ["soak", "throughput", "general_poly"],
                "tags": ["general_poly", "real", "soak", "throughput", "pareto"],
                "multiplicity_max": 1,
                "recommended_for": ["pareto_bench", "soak"],
                "sampling_policy": "stratified",
                "default_sample_count": 256,
            },
        )


def _ray_torus_quartic(
    O: np.ndarray, D: np.ndarray, R: float = 2.0, r: float = 0.6
) -> np.ndarray:
    """Exact ascending degree-4 ray-torus intersection polynomial c0 + c1*t + ... + c4*t^4."""
    a = float(np.dot(D, D))
    b = 2.0 * float(np.dot(O, D))
    c = float(np.dot(O, O)) + R * R - r * r
    p = 4.0 * R * R * float(D[0] * D[0] + D[1] * D[1])
    q = 8.0 * R * R * float(O[0] * D[0] + O[1] * D[1])
    s = 4.0 * R * R * float(O[0] * O[0] + O[1] * O[1])
    return np.array(
        [c * c - s, 2.0 * b * c - q, 2.0 * a * c + b * b - p, 2.0 * a * b, a * a],
        dtype=np.float64,
    )


def _has_real_root_in_01(c_asc: np.ndarray) -> bool:
    rs = np.roots(c_asc[::-1])
    for z in rs:
        if abs(z.imag) <= 1e-9 * max(1.0, abs(z)) and -1e-9 <= z.real <= 1.0 + 1e-9:
            return True
    return False


def gen_v5_graphics_shards(out_dir: Path) -> None:
    """Graphics & ray-tracing [0, 1] 2-oracle validated shards (datasets-v5):
    - gfx_ray_torus_d04_16k       (16,384 quartics, 20% hit / 80% miss on [0, 1])
    - gfx_ray_torus_hits_d04_8k   (8,192 quartics, 100% hit on [0, 1])
    - gfx_ray_bezier_d06_8k       (8,192 deg-6 ray-Bezier-curve, 20% hit / 80% miss)
    - gfx_ray_patch_d09_4k        (4,096 deg-9 ray-bicubic-patch, 20% hit / 80% miss)
    - gfx_ccd_swept_d12_4k        (4,096 deg-12 swept CCD, 25% hit / 75% miss)
    """
    R, r = 2.0, 0.6

    def sample_torus_hit(rng: np.random.Generator) -> np.ndarray:
        while True:
            # Pick a point on the torus surface and shoot a ray through it at t_hit in [0.1, 0.9]
            u = float(rng.uniform(0.0, 2.0 * math.pi))
            v = float(rng.uniform(0.0, 2.0 * math.pi))
            pt = np.array([(R + r * math.cos(v)) * math.cos(u),
                           (R + r * math.cos(v)) * math.sin(u),
                           r * math.sin(v)], dtype=np.float64)
            # Random camera origin outside torus bounding sphere
            dir_u = rng.normal(size=3)
            dir_u /= max(1e-12, float(np.linalg.norm(dir_u)))
            dist = float(rng.uniform(3.5, 7.5))
            O = pt - dir_u * dist
            t_hit = float(rng.uniform(0.12, 0.88))
            D = (pt - O) / t_hit
            c = _ray_torus_quartic(O, D, R=R, r=r)
            if abs(c[4]) > 1e-6 and _has_real_root_in_01(c):
                return c

    def sample_torus_miss(rng: np.random.Generator) -> np.ndarray:
        while True:
            # Realistic BVH-leaf miss: ray inside torus AABB [-2.6,2.6]^2 x [-0.6,0.6] that misses tube
            O = np.array([float(rng.uniform(-4.5, 4.5)),
                          float(rng.uniform(-4.5, 4.5)),
                          float(rng.uniform(-1.5, 1.5))], dtype=np.float64)
            target = np.array([float(rng.uniform(-3.0, 3.0)),
                               float(rng.uniform(-3.0, 3.0)),
                               float(rng.uniform(-1.2, 1.2))], dtype=np.float64)
            D = target - O
            if float(np.dot(D, D)) < 0.25:
                continue
            c = _ray_torus_quartic(O, D, R=R, r=r)
            if abs(c[4]) > 1e-6 and not _has_real_root_in_01(c):
                return c

    # 1. gfx_ray_torus_d04_16k (20% hit / 80% miss, shuffled)
    rng1 = np.random.default_rng(50501)
    n_tot = 16384
    n_hits = int(round(0.20 * n_tot))
    torus_16k: List[np.ndarray] = [sample_torus_hit(rng1) for _ in range(n_hits)]
    torus_16k.extend(sample_torus_miss(rng1) for _ in range(n_tot - n_hits))
    perm1 = rng1.permutation(n_tot)
    torus_16k = [torus_16k[int(k)] for k in perm1]
    _write_shard_via_libmps(
        out_dir,
        dataset_id="gfx_ray_torus_d04_16k",
        coeffs_list=torus_16k,
        kind="R64",
        bits=256,
        meta={
            "summary": "16,384 authentic 3D ray-torus intersection quartics on [0, 1] (20% hit / 80% BVH-leaf miss) for graphics & ray-tracing benchmarking.",
            "math_family": "ray_torus_quartic",
            "failure_modes_targeted": ["bvh_miss_rejection", "first_root_early_exit", "ray_packet_simd"],
            "domain_tags": ["graphics", "ray_tracing", "torus", "interval_01"],
            "tags": ["graphics", "ray_tracing", "quartic", "real", "soak", "pareto"],
            "multiplicity_max": 1,
            "recommended_for": ["pareto_bench", "graphics_bench", "soak"],
            "sampling_policy": "stratified",
            "default_sample_count": 256,
        },
    )

    # 2. gfx_ray_torus_hits_d04_8k (100% hit)
    rng2 = np.random.default_rng(50502)
    torus_hits = [sample_torus_hit(rng2) for _ in range(8192)]
    _write_shard_via_libmps(
        out_dir,
        dataset_id="gfx_ray_torus_hits_d04_8k",
        coeffs_list=torus_hits,
        kind="R64",
        bits=256,
        meta={
            "summary": "8,192 authentic 3D ray-torus intersection quartics with 100% hit rate in [0, 1] (mix of 2-hit and 4-hit torus intersections).",
            "math_family": "ray_torus_quartic_hits",
            "failure_modes_targeted": ["first_root_accuracy", "multi_hit_ordering", "simd_real_quartic"],
            "domain_tags": ["graphics", "ray_tracing", "torus", "interval_01"],
            "tags": ["graphics", "ray_tracing", "quartic", "real", "pareto"],
            "multiplicity_max": 1,
            "recommended_for": ["pareto_bench", "graphics_bench"],
            "sampling_policy": "stratified",
            "default_sample_count": 256,
        },
    )


    # Helper for higher-degree graphics polynomials on [0, 1] with controlled hit/miss ratio
    def gen_graphics_deg_shard(
        dataset_id: str, deg: int, cnt: int, hit_frac: float, seed: int, summary: str, family: str
    ) -> None:
        rng = np.random.default_rng(seed)
        n_hit = int(round(hit_frac * cnt))
        polys: List[np.ndarray] = []
        # Hits: 1..min(3, deg) real roots in (0.06, 0.94), rest outside [0, 1] or complex pairs
        for i in range(n_hit):
            k_in = 1 if (i % 3 != 0) else min(3, deg if deg % 2 == 1 else 2)
            roots_c: List[complex] = [complex(float(x), 0.0) for x in rng.uniform(0.06, 0.94, size=k_in)]
            rem = deg - k_in
            if rem % 2 == 1:
                r_out = float(rng.uniform(1.3, 3.0)) if (i % 2 == 0) else float(rng.uniform(-2.0, -0.3))
                roots_c.append(complex(r_out, 0.0))
                rem -= 1
            for _ in range(rem // 2):
                re = float(rng.uniform(-1.5, 2.5))
                im = float(rng.uniform(0.25, 1.8))
                roots_c.append(complex(re, im))
                roots_c.append(complex(re, -im))
            scale = float(rng.uniform(0.5, 2.5)) * (1.0 if (i % 2 == 0) else -1.0)
            polys.append(scale * _poly_from_roots_f64(roots_c, real_coeffs=True))
        # Misses: 65% clearly separated outside [0,1] + 35% closer complex roots above [0,1] (non-trivial hull)
        for i in range(cnt - n_hit):
            roots_c = []
            rem = deg
            if rem % 2 == 1:
                r_out = float(rng.uniform(1.25, 3.0)) if (i % 2 == 0) else float(rng.uniform(-2.0, -0.25))
                roots_c.append(complex(r_out, 0.0))
                rem -= 1
            tricky = (i % 100) >= 65
            for p_idx in range(rem // 2):
                if tricky and p_idx == 0:
                    re = float(rng.uniform(0.15, 0.85))
                    im = float(rng.uniform(0.12, 0.45))
                else:
                    re = float(rng.uniform(-1.5, 2.5))
                    im = float(rng.uniform(0.45, 2.0))
                roots_c.append(complex(re, im))
                roots_c.append(complex(re, -im))
            scale = float(rng.uniform(0.5, 2.5)) * (1.0 if (i % 2 == 0) else -1.0)
            polys.append(scale * _poly_from_roots_f64(roots_c, real_coeffs=True))
        perm = rng.permutation(cnt)
        polys = [polys[int(k)] for k in perm]
        _write_shard_via_libmps(
            out_dir,
            dataset_id=dataset_id,
            coeffs_list=polys,
            kind="R64",
            bits=256,
            meta={
                "summary": summary,
                "math_family": family,
                "failure_modes_targeted": ["bernstein_miss_rejection", "de_casteljau_subdivision", "first_root_early_exit"],
                "domain_tags": ["graphics", "ray_tracing", "interval_01"],
                "tags": ["graphics", "ray_tracing", "general_poly", "real", "soak", "pareto"],
                "multiplicity_max": 1,
                "recommended_for": ["pareto_bench", "graphics_bench", "soak"],
                "sampling_policy": "stratified",
                "default_sample_count": 256,
            },
        )

    # 4. gfx_ray_bezier_d06_8k
    gen_graphics_deg_shard(
        "gfx_ray_bezier_d06_8k", 6, 8192, 0.20, 50506,
        "8,192 degree-6 ray-cubic-Bezier / swept-curve intersection polynomials on [0, 1] (20% hit / 80% miss).",
        "ray_bezier_curve_d06",
    )
    # 5. gfx_ray_patch_d09_4k
    gen_graphics_deg_shard(
        "gfx_ray_patch_d09_4k", 9, 4096, 0.20, 50509,
        "4,096 degree-9 ray-bicubic-patch / implicit surface intersection polynomials on [0, 1] (20% hit / 80% miss).",
        "ray_bicubic_patch_d09",
    )
    # 6. gfx_ccd_swept_d12_4k
    gen_graphics_deg_shard(
        "gfx_ccd_swept_d12_4k", 12, 4096, 0.25, 50512,
        "4,096 degree-12 continuous-collision-detection (CCD) swept intersection polynomials on [0, 1] (25% hit / 75% miss).",
        "ccd_swept_d12",
    )


def gen_v8_domain_showcase_shards(out_dir: Path) -> None:
    """Domain showcase shards (datasets-v8): robotics 5-pt SLAM / 6R IK & DSP Root-MUSIC."""
    # 1. Robotics 5-pt SLAM (D=10) & 6R IK (D=16) real-root-rich workloads
    for deg, name, seed in ((10, "robotics_slam_d10", 2026121910), (16, "robotics_ik_d16", 2026121911)):
        rng = np.random.default_rng(seed)
        polys: List[np.ndarray] = []
        for i in range(512):
            n_real = 4 if deg == 10 else 6
            if i % 3 == 0:
                n_real = deg - 2
            rs: List[complex] = [complex(float(x), 0.0) for x in rng.uniform(-10.0, 10.0, size=n_real)]
            for _ in range((deg - n_real) // 2):
                re = float(rng.uniform(-6.0, 6.0))
                im = float(rng.uniform(0.3, 4.0))
                rs.extend([complex(re, im), complex(re, -im)])
            polys.append(_poly_from_roots_f64(rs, real_coeffs=True))
        _write_shard_via_libmps(
            out_dir,
            dataset_id=name,
            coeffs_list=polys,
            kind="R64",
            bits=256,
            meta={
                "summary": f"512 degree-{deg} real-root-rich polynomials modeling 5-point visual SLAM / 6R inverse kinematics workloads.",
                "math_family": name,
                "failure_modes_targeted": ["real_only_throughput", "robotics_slam_ik"],
                "domain_tags": ["robotics", "slam", "inverse_kinematics"],
                "tags": ["general_poly", "real", "robotics", "pareto"],
                "multiplicity_max": 1,
                "recommended_for": ["pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": 256,
            },
        )

    # 2. DSP Root-MUSIC complex D=32 (8 unit-circle signal roots + 24 interior noise roots)
    rng = np.random.default_rng(2026121912)
    polys_dsp: List[np.ndarray] = []
    for _ in range(256):
        n_sig = 8
        angs = np.linspace(0.0, 2.0 * math.pi, n_sig, endpoint=False) + rng.uniform(-0.15, 0.15, size=n_sig)
        roots = [np.exp(1j * float(a)) for a in angs]
        for _ in range(32 - n_sig):
            roots.append(float(rng.uniform(0.3, 0.85)) * np.exp(1j * float(rng.uniform(0.0, 2.0 * math.pi))))
        polys_dsp.append(_poly_from_roots_f64(roots, real_coeffs=False))
    _write_shard_via_libmps(
        out_dir,
        dataset_id="dsp_root_music_cmplx_d32",
        coeffs_list=polys_dsp,
        kind="C64",
        bits=256,
        meta={
            "summary": "256 complex degree-32 Root-MUSIC array-processing polynomials (8 unit-circle signal roots + 24 interior noise roots).",
            "math_family": "root_music_cmplx",
            "failure_modes_targeted": ["unit_circle_accuracy", "complex_d32_throughput"],
            "domain_tags": ["dsp", "array_processing", "unit_circle"],
            "tags": ["general_poly", "complex", "dsp", "pareto"],
            "multiplicity_max": 1,
            "recommended_for": ["pareto_bench"],
            "sampling_policy": "stratified",
            "default_sample_count": 256,
        },
    )


def _write_shard_closed_form(
    out_dir: Path,
    *,
    dataset_id: str,
    cases: Sequence[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]],
    meta: Dict[str, Any],
    bits: int = 320,
    force: bool = False,
) -> Path:
    """Write a real FP64 shard whose polynomials are products of rational
    linear or quadratic factors with multiplicities.  The coefficients must
    be exact in binary64; the oracle roots come from the factors in closed
    form at `bits` bits (mpmath), so no root finder is involved."""
    import mpmath as mp

    out_path = out_dir / f"{dataset_id}.pbench"
    if not force and out_path.exists() and out_path.stat().st_size > 128:
        print(f"Cached    {out_path.name:42s} ({out_path.stat().st_size / 1024:7.1f} KB)")
        return out_path
    mp.mp.prec = bits
    coeffs_list: List[np.ndarray] = []
    roots_list: List[List[Any]] = []
    for name, factors in cases:
        c = [Fraction(1)]
        zs: List[Any] = []
        for f, mult in factors:
            for _ in range(mult):
                nxt = [Fraction(0)] * (len(c) + len(f) - 1)
                for i, u in enumerate(c):
                    for j, v in enumerate(f):
                        nxt[i + j] += u * v
                c = nxt
            fm = [mp.mpf(x.numerator) / x.denominator for x in f]
            if len(f) == 1:
                fr: List[Any] = []
            elif len(f) == 2:
                fr = [-fm[0] / fm[1]]
            elif len(f) == 3:
                disc = fm[1] * fm[1] - 4 * fm[2] * fm[0]
                sq = mp.sqrt(disc) if disc >= 0 else mp.mpc(0, mp.sqrt(-disc))
                fr = [(-fm[1] - sq) / (2 * fm[2]), (-fm[1] + sq) / (2 * fm[2])]
            else:
                raise ValueError(f"{name}: factors of degree > 2 are not supported")
            zs.extend(fr * mult)
        if any(Fraction(float(x)) != x for x in c):
            raise ValueError(f"{name}: coefficients are not exact in binary64")
        coeffs_list.append(np.array([float(x) for x in c], dtype=np.float64))
        roots_list.append(zs)
    return _write_mp_root_shard(out_path, dataset_id, [nm for nm, _ in cases], coeffs_list, roots_list,
                                meta, bits, f"closed-form-mpmath-{bits}bit")


def _write_mp_root_shard(
    out_path: Path,
    dataset_id: str,
    case_names: Sequence[str],
    coeffs_list: Sequence[np.ndarray],
    roots_list: Sequence[Sequence[Any]],
    meta: Dict[str, Any],
    bits: int,
    producer: str,
    is_complex: bool = False,
    exact_bits: int = 53,
    planted_roots_dd: Sequence[np.ndarray] | None = None,
) -> Path:
    """Shared tail of the mpmath-oracle writers: DD106 roots, radii, Gautschi
    condition numbers and exact real-root counts (real coefficients only),
    then write the shard."""
    import mpmath as mp

    roots_dd: List[np.ndarray] = []
    radii: List[np.ndarray] = []
    kappas: List[np.ndarray] = []
    nreal: List[int] = []
    for cf, zs in zip(coeffs_list, roots_list):
        dd = np.zeros((len(zs), 4), dtype=np.float64)
        for i, z in enumerate(zs):
            z = mp.mpc(z)
            rh = float(z.real)
            ih = float(z.imag)
            dd[i] = [rh, float(z.real - rh), ih, float(z.imag - ih)]
        az = [abs(complex(dd[i, 0], dd[i, 2])) for i in range(len(zs))]
        # DD106 storage error of each root, relative to max(1, |z|)
        radii.append(np.array([2.0 ** -104 * max(1.0, a) for a in az]))
        # Gautschi-style condition number, as in mpsolve_fast_producer.cpp
        kap = []
        for i in range(len(zs)):
            z = complex(dd[i, 0], dd[i, 2])
            deg = len(cf) - 1
            s_ = abs(cf[deg])
            for k in range(deg - 1, -1, -1):
                s_ = s_ * abs(z) + abs(cf[k])
            dp = complex(deg * cf[deg])
            for k in range(deg - 1, 0, -1):
                dp = dp * z + k * cf[k]
            den = max(1.0, abs(z)) * abs(dp)
            if not (np.isfinite(s_) and np.isfinite(den)):      # |z|^deg beyond binary64
                az_ = mp.mpf(abs(z))
                s_ = sum(mp.mpf(abs(cf[k])) * az_ ** k for k in range(deg + 1))
                dp_ = sum(k * mp.mpc(cf[k]) * mp.mpc(z) ** (k - 1) for k in range(1, deg + 1))
                den = max(mp.mpf(1), az_) * abs(dp_)
            kap.append(1e30 if den <= 0 else float(min(1e30, s_ / den)))
        kappas.append(np.array(kap))
        roots_dd.append(dd)
        nreal.append(sum(1 for i in range(len(zs)) if dd[i, 2] == 0.0 and dd[i, 3] == 0.0))
    meta_full = dict(meta)
    meta_full.setdefault("producer", producer)
    meta_full.setdefault("created_utc", CREATED_UTC)
    meta_full.setdefault("license", "MIT")
    meta_full["oracle_bits"] = bits
    meta_full["coeff_exact_bits"] = exact_bits
    pb.write_pbench_file(
        out_path,
        dataset_id=dataset_id,
        meta=meta_full,
        coeffs_list=coeffs_list,
        roots_dd_list=roots_dd,
        coeff_encoding=pb.NumericType.FP64,
        root_encoding=pb.NumericType.DD106,
        is_complex_coeffs=is_complex,
        coeff_exact_bits=exact_bits,
        oracle_bits=bits,
        case_names=list(case_names),
        exact_nreal=None if is_complex else nreal,
        oracle_radii=radii,
        oracle_kappa=kappas,
        planted_roots_dd=planted_roots_dd,
    )
    print(f"Generated {out_path.name:42s} (n={len(coeffs_list):5d}, {out_path.stat().st_size / 1024:7.1f} KB)")
    return out_path


def _exact_nreal_squarefree(c: Sequence[float]) -> int:
    """Number of real roots of a square-free polynomial with binary64
    coefficients (ascending), by a Sturm sequence over the rationals."""

    def trim(q: List[Fraction]) -> List[Fraction]:
        while len(q) > 1 and q[-1] == 0:
            q = q[:-1]
        return q

    def rem(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
        a = list(a)
        while len(a) >= len(b) and any(a):
            f = a[-1] / b[-1]
            sh = len(a) - len(b)
            for i, v in enumerate(b):
                a[i + sh] -= f * v
            a = trim(a[:-1]) if len(a) > 1 else [Fraction(0)]
        return trim(a)

    def changes(vals: List[Fraction]) -> int:
        v = [x for x in vals if x != 0]
        return sum(1 for u, w in zip(v, v[1:]) if (u > 0) != (w > 0))

    p = trim([Fraction(float(x)) for x in c])
    seq = [p, trim([k * p[k] for k in range(1, len(p))])]
    while len(seq[-1]) > 1:
        r = rem(seq[-2], seq[-1])
        if not any(r):
            raise ValueError("polynomial is not square-free")
        seq.append([-x for x in r])
    at_pos = [q[-1] for q in seq]
    at_neg = [q[-1] * (1 if (len(q) - 1) % 2 == 0 else -1) for q in seq]
    return changes(at_neg) - changes(at_pos)


def _write_shard_mp_polyroots(
    out_dir: Path,
    *,
    dataset_id: str,
    cases: Sequence[Tuple[str, Sequence[float]]],
    meta: Dict[str, Any],
    bits: int = 320,
    force: bool = False,
) -> Path:
    """Write a real FP64 shard of polynomials with simple roots, given by
    their ascending binary64 coefficients.  The oracle roots come from
    mpmath.polyroots on the exact coefficients at `bits` bits; real roots are
    those whose imaginary part is below the working precision, and every
    root must leave a relative residual below 2^-(bits - 16)."""
    import mpmath as mp

    out_path = out_dir / f"{dataset_id}.pbench"
    if not force and out_path.exists() and out_path.stat().st_size > 128:
        print(f"Cached    {out_path.name:42s} ({out_path.stat().st_size / 1024:7.1f} KB)")
        return out_path
    mp.mp.prec = bits
    coeffs_list: List[np.ndarray] = []
    roots_list: List[List[Any]] = []
    for name, c in cases:
        cf = np.array([float(x) for x in c], dtype=np.float64)
        cm = [mp.mpf(Fraction(float(x)).numerator) / Fraction(float(x)).denominator for x in cf]
        zs = mp.polyroots(list(reversed(cm)), maxsteps=400, extraprec=bits)
        tol = mp.mpf(2) ** -(bits - 16)
        clean: List[Any] = []
        for z in zs:
            z = mp.mpc(z)
            if abs(z.imag) <= mp.mpf(2) ** -(bits - 8) * max(1, abs(z)):
                z = mp.mpc(z.real, 0)
            pz = mp.mpc(0)
            sz = mp.mpf(0)
            for k in range(len(cm) - 1, -1, -1):
                pz = pz * z + cm[k]
                sz = sz * abs(z) + abs(cm[k])
            if abs(pz) > tol * sz:
                raise ValueError(f"{name}: residual {mp.nstr(abs(pz) / sz, 5)} above 2^-{bits - 16}")
            clean.append(z)
        n_cplx = sum(1 for z in clean if z.imag != 0)
        if n_cplx % 2:
            raise ValueError(f"{name}: odd number of non-real roots")
        n_exact = _exact_nreal_squarefree(cf)
        if len(clean) - n_cplx != n_exact:
            raise ValueError(f"{name}: {len(clean) - n_cplx} real roots, Sturm count {n_exact}")
        clean.sort(key=lambda z: (z.imag != 0, float(z.real), float(z.imag)))
        coeffs_list.append(cf)
        roots_list.append(clean)
    return _write_mp_root_shard(out_path, dataset_id, [nm for nm, _ in cases], coeffs_list, roots_list,
                                meta, bits, f"mpmath-polyroots-{bits}bit")


def gen_v9_quartic_double_real_curated(out_dir: Path) -> None:
    """Quartics with exact binary64 coefficients and real double roots (datasets-v9)."""
    F = Fraction
    # factors as ascending coefficients, with multiplicity
    cases = [
        # (t^2 - t + 13/64)^2: roots 1/2 -+ sqrt(3)/8, both double
        ("double_real_pair_t2_t_13_64", [((F(13, 64), F(-1), F(1)), 2)]),
        # the same quartic times 3: the solver's monic form is exact again
        ("double_real_pair_t2_t_13_64_times_3", [((F(3),), 1), ((F(13, 64), F(-1), F(1)), 2)]),
        # roots scaled by 1024: (t^2 - 1024 t + 212992)^2
        ("double_real_pair_scaled_2p10", [((F(212992), F(-1024), F(1)), 2)]),
        # (3t - 1)^2 (t - 1)^2: integer coefficients, monic form inexact
        ("double_real_third_and_one", [((F(-1), F(3)), 2), ((F(-1), F(1)), 2)]),
        # (2t^2 - 2t - 1)^2: irrational double roots (1 -+ sqrt(3))/2
        ("double_real_pair_irrational", [((F(-1), F(-2), F(2)), 2)]),
        # (t - 1/2)^2 (t - 1/2 - 2^-10)^2: two double roots 2^-10 apart
        ("double_real_pair_close_2m10", [((F(-1, 2), F(1)), 2), ((F(-513, 1024), F(1)), 2)]),
        # (5t - 2)^2 (t + 1)(t - 3): double root next to two simple roots
        ("double_real_plus_two_simple", [((F(-2), F(5)), 2), ((F(1), F(1)), 1), ((F(-3), F(1)), 1)]),
        # (t - 3/4)^2 (t^2 + t/4 + 1): double root next to a complex pair
        ("double_real_plus_complex_pair", [((F(-3, 4), F(1)), 2), ((F(1), F(1, 4), F(1)), 1)]),
    ]
    _write_shard_closed_form(
        out_dir,
        dataset_id="quartic_multiplicity_double_real_curated",
        cases=cases,
        meta={
            "summary": "8 quartics with exact binary64 coefficients and real double roots, including (t^2 - t + 13/64)^2; closed-form 320-bit oracle roots.",
            "math_family": "quartic_double_real_roots",
            "failure_modes_targeted": ["multiple_roots", "double_real_root_split", "real_root_count"],
            "domain_tags": ["multiplicity", "tangency"],
            "tags": ["quartic", "real", "curated", "multiplicity"],
            "multiplicity_max": 2,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15},
        },
    )


def gen_v9_quartic_near_biquad_reported(out_dir: Path) -> None:
    """Near-biquadratic quartics reported against a published solver (datasets-v9)."""
    # ascending coefficients c0 + c1 x + c2 x^2 + c3 x^3 + x^4
    cases = [
        ("reported_x4_minus_2", [-2.0, 0.0, 0.0, 0.0, 1.0]),
        ("reported_b_1e-12_d_minus_7", [-7.0, 0.0, 1e-12, 0.0, 1.0]),
        ("reported_b_1e-20_d_minus_7", [-7.0, 0.0, 1e-20, 0.0, 1.0]),
        ("reported_b_tiny_negative", [-0.065139928095658176, 0.0, -1.4428631441851541e-16, 0.0, 1.0]),
        # tiny nonzero odd coefficients, as biquadratics come out of ellipse geometry
        ("reported_odd_tiny_1", [-16.302550333525453, 1.654283853266962e-15, -1.2751434898642051e-19, 7.2266724313624045e-17, 1.0]),
        ("reported_odd_tiny_2", [-2.5767847229531573, -6.1324695815865916e-14, -3.5165921610565117e-17, -1.4555619810699415e-15, 1.0]),
        ("control_x4_minus_1", [-1.0, 0.0, 0.0, 0.0, 1.0]),
    ]
    _write_shard_mp_polyroots(
        out_dir,
        dataset_id="quartic_near_biquad_reported_cases",
        cases=cases,
        meta={
            "summary": "6 near-biquadratic quartics x^4 + b x^2 + d (d < 0, |b| <= 1e-12, some with tiny odd coefficients) on which a published solver returned four roots near zero, plus the control x^4 - 1; 320-bit mpmath oracle roots.",
            "math_family": "quartic_near_biquadratic",
            "failure_modes_targeted": ["d2_near_zero_scale_collapse", "biquadratic_gate_blind_spot", "always_d20_inversion"],
            "domain_tags": ["toms1010_remark2024", "geometry"],
            "tags": ["quartic", "real", "curated", "regression", "near_biquadratic"],
            "multiplicity_max": 1,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-12},
        },
    )


def gen_v9_quartic_multiplicity_ulp_perturbed(out_dir: Path) -> None:
    """Quartics with a real double root whose constant term is moved by a few
    ulps (datasets-v9).  Each move decides the real-root count: P + delta for
    a sum of squares P has no real root when delta > 0, and two close real
    pairs when delta < 0."""
    F = Fraction
    u57 = 2.0 ** -57   # one ulp of 169/4096
    cases: List[Tuple[str, List[float]]] = []
    # (t^2 - t + 13/64)^2 + m 2^-57: real roots 4 for m < 0, 0 for m > 0
    base = [169.0 / 4096.0, -13.0 / 32.0, 45.0 / 32.0, -2.0, 1.0]
    for m in (-40, -29, -28, -6, -5, -2, -1, 1, 2, 5, 6, 28, 29, 40):
        c = list(base)
        c[0] = base[0] + m * u57
        cases.append((f"t2_t_13_64_sq_d_{'plus' if m > 0 else 'minus'}_{abs(m)}ulp", c))
    # the same times 3 (exact): one ulp of 507/4096 is 2^-56
    for m in (-1, 1, 2):
        c = [3.0 * x for x in base]
        c[0] = 3.0 * base[0] + m * 2.0 ** -56
        cases.append((f"t2_t_13_64_sq_times_3_d_{'plus' if m > 0 else 'minus'}_{abs(m)}ulp", c))
    # 0.7 times the quartic with every coefficient rounded, constant term moved
    # by k ulps: the rounding already decides the count (4, 4, 4, 2 for k = -1..2)
    for k in (-1, 0, 1, 2):
        c = [0.7 * x for x in base]
        for _ in range(abs(k)):
            c[0] = math.nextafter(c[0], math.copysign(math.inf, k))
        tag = "as_rounded" if k == 0 else f"d_{'plus' if k > 0 else 'minus'}_{abs(k)}ulp"
        cases.append((f"t2_t_13_64_sq_times_0p7_rounded_{tag}", c))
    # roots scaled by 1024: (t^2 - 1024 t + 212992)^2 + m 2^-17 (one ulp of 212992^2)
    for m in (-1, 1):
        c = [float(F(212992) ** 2) + m * 2.0 ** -17, -436207616.0, 1474560.0, -2048.0, 1.0]
        cases.append((f"scaled_2p10_sq_d_{'plus' if m > 0 else 'minus'}_1ulp", c))
    # tangent quartics with a generic leading coefficient, constant term moved
    # by one ulp; the monic form is rounded, so only the original coefficients
    # decide the count
    for name, hexes in (
        ("generic_c4_tangent_a_d_plus_1ulp", ("0x1.5ee22d6853350p+5", "-0x1.e53247aac1307p+6", "0x1.f2804c0e60ff1p+5", "0x1.c058bd584c220p+4", "0x1.599fcd3d2f444p+2")),
        ("generic_c4_tangent_b_d_minus_1ulp", ("-0x1.fb325ce6ee101p-1", "0x1.53af5abc574b5p+2", "-0x1.4d0f6bf1e3a5ep+2", "-0x1.8cc31928782c3p+2", "0x1.2bb4352ae024ep+1")),
        ("generic_c4_tangent_c_d_plus_1ulp", ("0x1.9a1164069b061p+4", "-0x1.6a2b45e3d99b6p+6", "0x1.7740e104c9cddp+6", "-0x1.ab27a957e3cc2p+4", "0x1.5df537391d511p+2")),
        ("generic_c4_tangent_d_d_minus_1ulp", ("-0x1.197f45facfbfep+4", "-0x1.7b59ea80891cap+6", "-0x1.836ce3c6f7f92p+5", "0x1.0b670b2c6c92fp+4", "0x1.3795600bbc110p+3")),
        # grazing ray-torus tangencies with the constant term raised by one ulp
        ("grazing_tangent_a_d_plus_1ulp", ("0x1.27fc880000001p+0", "-0x1.522fa00000000p+2", "0x1.02c8800000000p+3", "-0x1.2f00000000000p+2", "0x1.0000000000000p+0")),
        ("grazing_tangent_b_d_plus_1ulp", ("0x1.2a3c200000001p-3", "-0x1.e652800000000p+0", "0x1.bd19000000000p+2", "-0x1.3d00000000000p+2", "0x1.0000000000000p+0")),
    ):
        cases.append((name, [float.fromhex(h) for h in hexes]))
    _write_shard_mp_polyroots(
        out_dir,
        dataset_id="quartic_multiplicity_ulp_perturbed",
        cases=cases,
        meta={
            "summary": "29 quartics with a real double root, or a tangency, whose constant term is moved by 1 to 40 ulps, including (t^2 - t + 13/64)^2 + m 2^-57; the move decides the real-root count (Sturm-verified); 320-bit mpmath oracle roots.",
            "math_family": "quartic_double_root_ulp_perturbation",
            "failure_modes_targeted": ["real_root_count", "double_real_root_split", "spurious_tangency", "monic_rounding"],
            "domain_tags": ["multiplicity", "tangency", "contact_detection"],
            "tags": ["quartic", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 1,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0},
        },
    )


def _aberth_newton_polygon(cm: Sequence[Any], mp: Any) -> List[Any]:
    """All roots of sum cm[k] x^k at the working precision, by the
    Ehrlich-Aberth iteration from the radii of the Newton polygon:
    mpmath.polyroots starts all of them at modulus about one, too far away
    when the roots span hundreds of binary orders."""
    n = len(cm) - 1
    lg = [mp.log(abs(c), 2) if c != 0 else None for c in cm]
    idx = [k for k in range(n + 1) if lg[k] is not None]
    if idx[0] != 0 or idx[-1] != n:
        raise ValueError("zero end coefficient")
    hull: List[int] = []
    for k in idx:
        while len(hull) >= 2:
            i, j = hull[-2], hull[-1]
            if (lg[j] - lg[i]) * (k - i) <= (lg[k] - lg[i]) * (j - i):
                hull.pop()
            else:
                break
        hull.append(k)
    z: List[Any] = []
    for i, j in zip(hull, hull[1:]):
        r = mp.mpf(2) ** ((lg[i] - lg[j]) / (j - i))
        z += [r * mp.expjpi(2 * mp.mpf(t) / (j - i) + mp.mpf(3) / 7) for t in range(j - i)]
    for _ in range(4000):
        worst = mp.mpf(0)
        for j in range(n):
            p, d = mp.mpc(0), mp.mpc(0)
            for k in range(n, -1, -1):
                d = d * z[j] + p
                p = p * z[j] + cm[k]
            if p == 0:
                continue
            step = 1 / (d / p - sum(1 / (z[j] - z[k]) for k in range(n) if k != j))
            z[j] -= step
            worst = max(worst, abs(step) / abs(z[j]))
        if worst < mp.mpf(2) ** -(mp.mp.prec // 2):
            return z
    raise ValueError("no convergence")


def _write_shard_audit(
    out_dir: Path,
    dataset_id: str,
    sqfree: Sequence[Tuple[str, Sequence[float]]],
    closed: Sequence[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]],
    meta: Dict[str, Any],
    bits: int = 320,
    force: bool = False,
    newton_polygon: bool = False,
    closed_cmplx: Sequence[Tuple[str, int, int, Sequence[Tuple[int, int]]]] = (),
    exact_bits: int = 53,
    planted_roots_dd: Sequence[np.ndarray] | None = None,
) -> None:
    """Shard of square-free cases (mpmath.polyroots, Newton-polished, checked
    against an exact Sturm count) and closed-form cases (rational factors
    with multiplicities).  Square-free cases may have complex coefficients:
    then the whole shard is complex and the Sturm check is left out.
    closed_cmplx holds (name, s, t, roots): 2^t prod (z - 2^s (x + iy)) over
    the Gaussian integers (x, y), repeated for a multiple root.  exact_bits is
    24 when every coefficient is exact in binary32: FP32 solvers then run.
    planted_roots_dd holds the roots the coefficients were rounded from, one
    array for each case."""
    import mpmath as mp

    out_path = out_dir / f"{dataset_id}.pbench"
    if not force and out_path.exists() and out_path.stat().st_size > 128:
        print(f"Cached    {out_path.name:42s} ({out_path.stat().st_size / 1024:7.1f} KB)")
        return
    mp.mp.prec = bits
    names: List[str] = []
    coeffs_list: List[np.ndarray] = []
    roots_list: List[List[Any]] = []
    is_cpx = bool(closed_cmplx) or any(isinstance(x, complex) for _, c in sqfree for x in c)

    def mp_exact(x: float) -> Any:
        q = Fraction(float(x))
        return mp.mpf(q.numerator) / q.denominator

    for name, c in sqfree:
        if is_cpx:
            cf = np.array([complex(x) for x in c], dtype=np.complex128)
            cm = [mp.mpc(mp_exact(x.real), mp_exact(x.imag)) for x in cf]
        else:
            cf = np.array([float(x) for x in c], dtype=np.float64)
            cm = [mp_exact(x) for x in cf]
        dcm = [k * cm[k] for k in range(1, len(cm))]
        if newton_polygon:
            nz = next(k for k, x in enumerate(cm) if x != 0)                     # exact roots at 0
            with mp.workprec(2 * bits):
                zs = [mp.mpc(0)] * nz + _aberth_newton_polygon(cm[nz:], mp)
        else:
            zs = mp.polyroots(list(reversed(cm)), maxsteps=2000, extraprec=2 * bits)
        clean: List[Any] = []
        for z in zs:
            z = mp.mpc(z)
            with mp.workprec(2 * bits):         # Newton polish to the full working precision
                for _ in range(60):
                    pz, dz = mp.mpc(0), mp.mpc(0)
                    for k in range(len(cm) - 1, -1, -1):
                        pz = pz * z + cm[k]
                    for k in range(len(dcm) - 1, -1, -1):
                        dz = dz * z + dcm[k]
                    if dz == 0:
                        break
                    step = pz / dz
                    z -= step
                    if abs(step) <= mp.mpf(2) ** -(2 * bits - 8) * abs(z):
                        break
            if abs(z.imag) <= mp.mpf(2) ** -(bits - 8) * abs(z):
                z = mp.mpc(z.real, 0)
            pz, sz = mp.mpc(0), mp.mpf(0)
            for k in range(len(cm) - 1, -1, -1):
                pz = pz * z + cm[k]
                sz = sz * abs(z) + abs(cm[k])
            if abs(pz) > mp.mpf(2) ** -(bits - 16) * sz:
                raise ValueError(f"{name}: residual {mp.nstr(abs(pz) / sz, 5)} above 2^-{bits - 16}")
            clean.append(z)
        n_cplx = sum(1 for z in clean if z.imag != 0)
        if not is_cpx and (n_cplx % 2 or len(clean) - n_cplx != _exact_nreal_squarefree(cf)):
            raise ValueError(f"{name}: real-root count disagrees with the Sturm count")
        clean.sort(key=lambda z: (z.imag != 0, float(z.real), float(z.imag)))
        names.append(name)
        coeffs_list.append(cf)
        roots_list.append(clean)
    for name, factors in closed:
        c = [Fraction(1)]
        zs2: List[Any] = []
        for f, mult in factors:
            for _ in range(mult):
                nxt = [Fraction(0)] * (len(c) + len(f) - 1)
                for i, u in enumerate(c):
                    for j, v in enumerate(f):
                        nxt[i + j] += u * v
                c = nxt
            fm = [mp.mpf(x.numerator) / x.denominator for x in f]
            if len(f) == 1:  # constant factor (a common scale)
                fr = []
            elif len(f) == 2:
                fr = [-fm[0] / fm[1]]
            elif len(f) > 3:
                # binomial x^m + a: roots |a|^(1/m) exp(i pi (2j + 1) / m) for
                # a > 0 or |a|^(1/m) exp(2 i pi j / m) for a < 0, with the real
                # ones set to +-|a|^(1/m)
                m_ = len(f) - 1
                if f[-1] != 1 or f[0] == 0 or any(x != 0 for x in f[1:-1]):
                    raise ValueError(f"{name}: only x^m + a factors of degree > 2 are supported")
                rho = mp.mpf(1) if abs(f[0]) == 1 else mp.root(abs(fm[0]), m_)  # |a|^(1/m)
                fr = []
                for j in range(m_):
                    num = 2 * j + 1 if f[0] > 0 else 2 * j      # angle = pi num / m
                    if (2 * num) % (2 * m_) == 0:
                        fr.append(rho if (num // m_) % 2 == 0 else -rho)
                    else:
                        fr.append(rho * mp.expjpi(mp.mpf(num) / m_))
            else:
                disc = fm[1] * fm[1] - 4 * fm[2] * fm[0]
                sq = mp.sqrt(disc) if disc >= 0 else mp.mpc(0, mp.sqrt(-disc))
                fr = [(-fm[1] - sq) / (2 * fm[2]), (-fm[1] + sq) / (2 * fm[2])]
            zs2.extend(fr * mult)
        if any(Fraction(float(x)) != x for x in c):
            raise ValueError(f"{name}: coefficients are not exact in binary64")
        names.append(name)
        coeffs_list.append(np.array([float(x) for x in c], dtype=np.complex128 if is_cpx else np.float64))
        roots_list.append(zs2)
    for name, sc, lead, rts in closed_cmplx:
        cc = [(Fraction(1), Fraction(0))]                                        # ascending, (re, im)
        for x, y in rts:
            nx = [(Fraction(0), Fraction(0))] * (len(cc) + 1)
            for i, (u, v) in enumerate(cc):
                nx[i] = (nx[i][0] - u * x + v * y, nx[i][1] - u * y - v * x)
                nx[i + 1] = (nx[i + 1][0] + u, nx[i + 1][1] + v)
            cc = nx
        n_ = len(rts)
        cc = [(u * Fraction(2) ** (sc * (n_ - i) + lead), v * Fraction(2) ** (sc * (n_ - i) + lead)) for i, (u, v) in enumerate(cc)]
        if any(Fraction(float(w)) != w for uv in cc for w in uv):
            raise ValueError(f"{name}: coefficients are not exact in binary64")
        names.append(name)
        coeffs_list.append(np.array([complex(float(u), float(v)) for u, v in cc], dtype=np.complex128))
        roots_list.append([mp.mpc(mp.ldexp(x, sc), mp.ldexp(y, sc)) for x, y in rts])
    if exact_bits == 24 and any(np.any(c.astype(np.complex64) != c) for c in coeffs_list):
        raise ValueError(f"{dataset_id}: coefficients are not exact in binary32")
    _write_mp_root_shard(out_path, dataset_id, names, coeffs_list, roots_list, meta, bits,
                         f"mpmath-polyroots-and-closed-form-{bits}bit", is_complex=is_cpx, exact_bits=exact_bits,
                         planted_roots_dd=planted_roots_dd)


def gen_v9_audit_reported_cases(out_dir: Path) -> None:
    """Polynomials from an external audit of polypp's fixed-precision solvers
    (datasets-v9), in two shards: four quartics and three quintics.  The
    audit's x^n - 2^100 x + 2^-1000 is left out: its root near 2^-1100 is
    below the binary64 range, so the stored root would be 0."""
    F = Fraction
    h, q, e = F(1, 2 ** 27), F(1, 2 ** 25), F(1, 2 ** 48)
    _write_shard_audit(
        out_dir,
        "quartic_audit_reported_cases",
        sqfree=[
            # x^4 + 2^-39 x^3 - 2^-93 x + 5/8 and x^4 + 2^-26 x^3 - 2^-80 x + 1/2:
            # a tiny c next to a l3 in the LDLT step (two complex pairs each)
            ("ldlt_tiny_c_2m93", [0.625, -2.0 ** -93, 0.0, 2.0 ** -39, 1.0]),
            ("ldlt_tiny_c_2m80", [0.5, -2.0 ** -80, 0.0, 2.0 ** -26, 1.0]),
        ],
        closed=[
            # [(x-1)^2 - 2^-27][(x-1)^2 - 2^-25]: four real roots within 2^-12.5 of 1
            ("four_real_cluster_at_1", [((1 - h, F(-2), F(1)), 1), ((1 - q, F(-2), F(1)), 1)]),
            # (x-1)^2 [(x-1)^2 + 2^-48]: a double root and the pair 1 +- 2^-24 i
            ("double_root_and_pair_at_1", [((F(-1), F(1)), 2), ((1 + e, F(-2), F(1)), 1)]),
        ],
        meta={
            "summary": "4 quartics from an external audit of fixed-precision solvers: a tiny c next to a l3 in the LDLT step, and four roots in one cluster at 1 (four real; a double root and a close complex pair); 320-bit mpmath oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["real_root_count", "root_clusters", "ldlt_candidate_selection", "multiple_roots"],
            "domain_tags": ["multiplicity", "clusters"],
            "tags": ["quartic", "real", "curated", "regression"],
            "multiplicity_max": 2,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0},
        },
    )
    _write_shard_audit(
        out_dir,
        "poly_audit_reported_cases_d05",
        sqfree=[
            # 2^-600 x^5 - 2^600: roots 2^240 times the fifth roots of unity
            ("scale_2p600", [-2.0 ** 600, 0.0, 0.0, 0.0, 0.0, 2.0 ** -600]),
        ],
        closed=[
            # [(x - 1/2)^2 + 2^-52] (x^3 + 1): the pair 1/2 +- 2^-26 i, one real root
            ("near_real_pair", [((F(1, 4) + F(1, 2 ** 52), F(-1), F(1)), 1), ((F(1), F(1)), 1),
                                ((F(1), F(-1), F(1)), 1)]),
            # (x - 1)^3 (x^2 + 1): a triple root at 1
            ("triple_root_at_1", [((F(-1), F(1)), 3), ((F(1), F(0), F(1)), 1)]),
        ],
        meta={
            "summary": "3 quintics from an external audit of fixed-precision solvers: a near-real complex pair, a triple root and a 2^1200 coefficient range; 320-bit mpmath oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["real_root_count", "multiple_roots", "extreme_scaling"],
            "domain_tags": ["multiplicity", "scaling"],
            "tags": ["general_degree", "real", "curated", "regression"],
            "multiplicity_max": 3,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15},
        },
    )

def gen_v9_audit_kit_cases(out_dir: Path) -> None:
    """Polynomials from the follow-up verification kit of the same audit
    (datasets-v9), in three shards: 93 quartics, 30 quintics and 29
    polynomials of degree 8.

    The close pairs are q (x^(n-2) + 1/8) with q = (x - 1/2)(x - 1/2 - 2 k u)
    + j u / 2 and u = 2^-53, so every expanded coefficient is exact.  For
    j = 0 the roots 1/2 and 1/2 + 2 k u are both binary64 numbers, 2 k ulp
    apart; j = 1 gives a conjugate pair for small k, and j = -1 two real
    roots about 2^-27 apart."""
    F = Fraction
    u = F(1, 2 ** 53)
    ks = (0, 1, 2, 3, 8, 256, 65536, 2 ** 20, 2 ** 24, 2 ** 25)

    def pair_factors(k: int, j: int) -> List[Tuple[Sequence[Fraction], int]]:
        if j == 0:
            if k == 0:
                return [((F(-1, 2), F(1)), 2)]
            return [((F(-1, 2), F(1)), 1), ((-(F(1, 2) + 2 * k * u), F(1)), 1)]
        return [((F(1, 4) + k * u + j * u / 2, -1 - 2 * k * u, F(1)), 1)]

    # x^4 + 2^-7 x^3 + s 2^-e x + d: a tiny c next to a l3 in the LDLT step;
    # the factor refinement stopped on the relative error weighted by 1/|c|
    lfam = [(-7, 1, 61), (-7, 1, 75), (-7, 1, 77), (-7, 1, 78)]
    lfam += [(-7, sg, e) for e in range(79, 94) for sg in (-1, 1)]
    lfam += [(-6, -1, 61), (-6, -1, 63), (-6, 1, 64), (-6, -1, 65), (-6, 1, 66), (-6, -1, 67),
             (-6, 1, 68), (-6, -1, 69), (-6, 1, 70), (-6, -1, 71), (-6, 1, 72), (-6, -1, 73),
             (-6, 1, 74), (-6, -1, 75), (-6, -1, 76), (-6, -1, 77), (-6, 1, 77), (-6, -1, 78),
             (-6, -1, 79)]
    lfam += [(-5, -1, 61), (-5, -1, 65), (-5, 1, 67), (-5, -1, 69), (-5, 1, 71), (-5, -1, 73),
             (-5, 1, 78), (-5, 1, 79)]
    sqfree4: List[Tuple[str, Sequence[float]]] = [
        # four complex roots of modulus 8.5e-16
        ("tiny_quartet_q5", [float.fromhex(h) for h in (
            "0x1.aead2c012a121p-201", "0x1.2e1b66b23a06bp-247", "0x0.0p+0",
            "0x1.41cc82c662ed1p-132", "0x1.0000000000000p+0")]),
        # four roots within 1.5e-4 of 1, two of them real
        ("cluster_at_1_q6", [float.fromhex(h) for h in (
            "0x1.ffffffffffffbp-1", "-0x1.ffffffffffffep+1", "0x1.7ffffffffffffp+2",
            "-0x1.0000000000000p+2", "0x1.0000000000000p+0")]),
    ]
    for d, sg, e in lfam:
        sqfree4.append((f"ldlt_tiny_c_d{-d}_{'p' if sg > 0 else 'm'}2m{e}",
                        [float(d), sg * 2.0 ** -e, 0.0, 2.0 ** -7, 1.0]))
    closed4 = []
    closed5 = []
    sqfree8: List[Tuple[str, Sequence[float]]] = []
    for k in ks:
        for j in (-1, 0, 1):
            tag = f"pair_k{k}_j{'m1' if j < 0 else j}"
            fac = pair_factors(k, j)
            closed4.append((tag, fac + [((F(1, 8), F(0), F(1)), 1)]))
            closed5.append((tag, fac + [((F(1, 2), F(1)), 1), ((F(1, 4), F(-1, 2), F(1)), 1)]))
            if k == 0 and j == 0:
                continue                        # a double root: not square-free
            q = [F(1, 4) + k * u + j * u / 2, -1 - 2 * k * u, F(1)]
            c8 = [F(0)] * 9
            for i in range(3):
                c8[i] += q[i] / 8
                c8[6 + i] += q[i]
            sqfree8.append((tag, [float(x) for x in c8]))
    _write_shard_audit(
        out_dir,
        "quartic_audit_kit_cases",
        sqfree=sqfree4,
        closed=closed4,
        meta={
            "summary": "93 quartics from an external audit's verification kit: 61 with a tiny c next to a l3 in the LDLT step, four complex roots of modulus 8.5e-16, four roots within 1.5e-4 of 1, and 30 close pairs (two real roots 2 to 2^26 ulp apart, double roots, near-real conjugate pairs); 320-bit mpmath oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["real_root_count", "double_real_root_split", "ldlt_candidate_selection", "factor_refinement", "root_clusters"],
            "domain_tags": ["multiplicity", "clusters", "contact_detection"],
            "tags": ["quartic", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 2,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0},
        },
    )
    _write_shard_audit(
        out_dir,
        "poly_audit_close_pairs_d05",
        sqfree=[],
        closed=closed5,
        meta={
            "summary": "30 quintics q (x^3 + 1/8) from an external audit's verification kit, where q has two real roots 2 to 2^26 ulp apart, a double root at 1/2, or a near-real conjugate pair; 320-bit closed-form oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["real_root_count", "double_real_root_split", "multiple_roots"],
            "domain_tags": ["multiplicity", "contact_detection"],
            "tags": ["general_degree", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 2,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15},
        },
    )
    _write_shard_audit(
        out_dir,
        "poly_audit_close_pairs_d08",
        sqfree=sqfree8,
        closed=[],
        meta={
            "summary": "29 degree-8 polynomials q (x^6 + 1/8) from an external audit's verification kit, where q has two real roots 2 to 2^26 ulp apart or a near-real conjugate pair; 320-bit mpmath oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["real_root_count", "double_real_root_split"],
            "domain_tags": ["contact_detection"],
            "tags": ["general_degree", "real", "curated", "regression"],
            "multiplicity_max": 1,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15},
        },
    )


def gen_v9_audit_v3_cases(out_dir: Path) -> None:
    """Polynomials from the third round of the same external audit
    (datasets-v9), in seven shards; gen_v9_audit_v3_pairs adds five more.

    quartic_audit_v3_cases: x^4 + 2^-26 x^3 - x^2 + 2^-101 x + 2^-9 (a root
    pair decided only by the low parts of the monic coefficients); the
    reciprocal quartics t x^4 + x^3 - x^2 + x + t, t = 2^-k, k = 20 to 129,
    whose small root is near -t; x^4 + 2^-k x^2 + 2^-k, whose four complex
    roots have modulus 2^(-k/4); and three quartics with multiple roots.

    gfx_audit_v3_interval_dNN (one shard per degree, 2 to 8: the batch and
    interval solvers take one degree per call): polynomials with roots at
    the ends of [0, 1], two roots 2 ulp apart at 1/2, a near-real pair at
    1/2, and multiple roots of order 2 to 8 in [0, 1].

    Left out: the audit's x^n - 2^960 x + 2^-1000 style cases, whose smallest
    root is below the binary64 range (the stored root would be 0), and
    x^8 - 3 * 2^-1074, whose constant term has 2 significant bits, so the
    backward error of exact roots evaluates to 1/6."""
    F = Fraction
    u = F(1, 2 ** 52)
    sqfree4: List[Tuple[str, Sequence[float]]] = [
        ("low_part_pair_q1", [2.0 ** -9, 2.0 ** -101, -1.0, 2.0 ** -26, 1.0]),
    ]
    for k in range(20, 130):
        t = 2.0 ** -k
        sqfree4.append((f"reciprocal_t2m{k}", [t, 1.0, -1.0, 1.0, t]))
    for k in list(range(1, 131)) + list(range(140, 901, 20)):
        t = 2.0 ** -k
        sqfree4.append((f"biquad_2m{k}", [t, 0.0, t, 0.0, 1.0]))
    mult4 = [
        # x^2 (3x - 1)^2: double roots at 0 and 1/3
        ("double_roots_0_and_third", [((F(0), F(1)), 2), ((F(-1), F(3)), 2)]),
        # (3x - 2)^3 (4x - 3): a triple root next to a simple one
        ("triple_root_two_thirds", [((F(-2), F(3)), 3), ((F(-3), F(4)), 1)]),
        # 18 (x - 1/3)^2 (x + 2) (x - 3/2): exact in binary32 too
        ("double_root_third_fp32_exact", [((F(-1), F(3)), 2), ((F(2), F(1)), 1), ((F(-3), F(2)), 1)]),
    ]
    _write_shard_audit(
        out_dir,
        "quartic_audit_v3_cases",
        sqfree=sqfree4,
        closed=mult4,
        meta={
            "summary": "283 quartics from the third round of an external audit: a root pair decided by the low parts of the monic coefficients, 110 reciprocal quartics t x^4 + x^3 - x^2 + x + t (t = 2^-20 to 2^-129), 169 quartics x^4 + 2^-k x^2 + 2^-k (k = 1 to 900), and three quartics with double and triple roots; 320-bit oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["real_root_count", "multiple_roots", "factor_refinement", "extreme_scaling", "vieta_reconstruction"],
            "domain_tags": ["multiplicity", "scaling"],
            "tags": ["quartic", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 3,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0},
        },
    )
    half = F(1, 2)
    closed_g = [
        # (x + 1)(2x - 1)(4x - 1)(x + 2)(2x - 3): two roots in (0, 1)
        ("five_simple_roots", [((F(1), F(1)), 1), ((F(-1), F(2)), 1), ((F(-1), F(4)), 1),
                               ((F(2), F(1)), 1), ((F(-3), F(2)), 1)]),
        # x (2x - 1)(x + 1): a root at the left end
        ("left_end_root_x_2x1_x1", [((F(0), F(1)), 1), ((F(-1), F(2)), 1), ((F(1), F(1)), 1)]),
        # x (4x - 3)(x - 1): roots at both ends
        ("both_end_roots_x_4x3_x1", [((F(0), F(1)), 1), ((F(-3), F(4)), 1), ((F(-1), F(1)), 1)]),
        # x (2x - 1)(3x - 2)
        ("left_end_root_x_2x1_3x2", [((F(0), F(1)), 1), ((F(-1), F(2)), 1), ((F(-2), F(3)), 1)]),
        # (x - 1)(2x - 1)(3x - 2): a root at the right end
        ("right_end_root_x1_2x1_3x2", [((F(-1), F(1)), 1), ((F(-1), F(2)), 1), ((F(-2), F(3)), 1)]),
        # x^2 - x + 1/4 + 2^-52: the conjugate pair 1/2 +- 2^-26 i
        ("near_real_pair_at_half", [((F(1, 4) + u, F(-1), F(1)), 1)]),
        # (x^4 - 1)(x - 1/2)(x - 1/2 - 2^-52): two real roots 2 ulp apart
        ("two_ulp_pair_at_half", [((-half, F(1)), 1), ((-half - u, F(1)), 1), ((F(-1), F(1)), 1),
                                  ((F(1), F(1)), 1), ((F(1), F(0), F(1)), 1)]),
        # (3x - 1)^2, (2x - 1)^3, x^2 (3x - 1)^2, (3x - 2)^3 (4x - 3),
        # 18 (x - 1/3)^2 (x + 2)(x - 3/2), (x - 1)^6, (2x - 1)^8, (x - 1)^6 (x^2 + 1)
        ("double_root_third", [((F(-1), F(3)), 2)]),
        ("triple_root_half", [((F(-1), F(2)), 3)]),
        ("double_roots_0_and_third", [((F(0), F(1)), 2), ((F(-1), F(3)), 2)]),
        ("triple_root_two_thirds", [((F(-2), F(3)), 3), ((F(-3), F(4)), 1)]),
        ("double_root_third_fp32_exact", [((F(-1), F(3)), 2), ((F(2), F(1)), 1), ((F(-3), F(2)), 1)]),
        ("sixfold_root_at_1", [((F(-1), F(1)), 6)]),
        ("eightfold_root_at_half", [((F(-1), F(2)), 8)]),
        ("sixfold_root_at_1_x2p1", [((F(-1), F(1)), 6), ((F(1), F(0), F(1)), 1)]),
    ]
    by_degree: Dict[int, List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]]] = {}
    for name, fac in closed_g:
        deg = sum((len(f) - 1) * mult for f, mult in fac)
        by_degree.setdefault(deg, []).append((name, fac))
    for deg in sorted(by_degree):
        cases = by_degree[deg]
        mmax = max(mult for _, fac in cases for _, mult in fac)
        _write_shard_audit(
            out_dir,
            f"gfx_audit_v3_interval_d{deg:02d}",
            sqfree=[],
            closed=cases,
            meta={
                "summary": f"{len(cases)} degree-{deg} polynomials from the third round of an external audit, for [0, 1] interval solvers: " + ", ".join(n.replace("_", " ") for n, _ in cases) + "; 320-bit closed-form oracle roots.",
                "math_family": "audit_reported_cases",
                "failure_modes_targeted": ["real_root_count", "multiple_roots", "endpoint_roots", "contact_detection"],
                "domain_tags": ["multiplicity", "contact_detection"],
                "tags": ["graphics", "general_poly", "real", "curated", "regression"] + (["multiplicity"] if mmax > 1 else []),
                "multiplicity_max": mmax,
                "recommended_for": ["pr_gate", "targeted_debug"],
                "sampling_policy": "always_full",
                "default_gates": {"max_bwd_err": 5e-15},
            },
        )


def gen_v9_audit_v3_pairs(out_dir: Path) -> None:
    """Close real pairs times x^m +- 1 (datasets-v9), from the pairs.py
    family of the third round of the same audit, one shard per degree
    3, 4, 5, 8 and 16: g (x - 1/2)(x - 1/2 - s u)(x^m + e), u = 2^-53,
    s = 0, 2, 4, 8, 16 (the double root and pairs 2 to 16 ulp apart; odd s
    would make 1 + s u inexact), e = +-1, common scale g = 1, 2^-500,
    2^500.  Cases whose expanded coefficients are not exact are left out."""
    F = Fraction
    u = F(1, 2 ** 53)
    for n in (3, 4, 5, 8, 16):
        m = n - 2
        closed = []
        for s_ in (0, 2, 4, 8, 16):
            for e in (1, -1):
                binom = tuple([F(e)] + [F(0)] * (m - 1) + [F(1)])
                for gname, g in (("1", F(1)), ("2m500", F(1, 2 ** 500)), ("2p500", F(2 ** 500))):
                    fac = [((g,), 1)]
                    if s_ == 0:
                        fac.append(((F(-1, 2), F(1)), 2))
                    else:
                        fac += [((F(-1, 2), F(1)), 1), ((-(F(1, 2) + s_ * u), F(1)), 1)]
                    fac.append((binom, 1))
                    c = [F(1)]
                    for f, mult in fac:
                        for _ in range(mult):
                            nxt = [F(0)] * (len(c) + len(f) - 1)
                            for i, a in enumerate(c):
                                for j, b in enumerate(f):
                                    nxt[i + j] += a * b
                            c = nxt
                    if any(F(float(x)) != x for x in c):
                        continue
                    closed.append((f"pair_s{s_}_{'p' if e > 0 else 'm'}1_g{gname}", fac))
        _write_shard_audit(
            out_dir,
            f"poly_audit_pairs_pm1_d{n:02d}",
            sqfree=[],
            closed=closed,
            meta={
                "summary": f"{len(closed)} degree-{n} polynomials g (x - 1/2)(x - 1/2 - s u)(x^{m} +- 1) from the third round of an external audit: a double root (s = 0) or two real roots 2 to 16 ulp apart at 1/2, next to the roots of x^{m} +- 1, at common scales 1 and 2^-+500; 320-bit closed-form oracle roots.",
                "math_family": "audit_reported_cases",
                "failure_modes_targeted": ["real_root_count", "multiple_roots", "root_clusters"],
                "domain_tags": ["multiplicity", "clusters"],
                "tags": ["general_poly", "real", "curated", "regression", "multiplicity"] + (["quartic"] if n == 4 else []),
                "multiplicity_max": 2,
                "recommended_for": ["pr_gate", "targeted_debug"],
                "sampling_policy": "always_full",
                "default_gates": {"max_bwd_err": 5e-15},
            },
        )


def gen_v9_audit_v4_cases(out_dir: Path) -> None:
    """Polynomials from the fourth round of the same external audit
    (datasets-v9), in five shards.

    quartic_audit_v4_cases: 2^-65 x^4 + x^3 - x^2 + 512 x + 2^-100 (S4: two
    negative real roots and a complex pair, where l3 of the LDLT step
    cancels below its rounding) and a sample of its family
    2^-k x^4 + x^3 - 2^j x^2 + 2^h x + 2^-l; reciprocal quartics
    t x^4 + b x^3 + c x^2 + b x + t, t = m 2^-k (R52 and R53 among them);
    sparse x^4 + 2^m x^3 + 2^-n; dyadic quartics with random signs and
    exponents in [-115, 115], some middle coefficients zero.

    quartic_cmplx_audit_v4_cases: C4 = x^4 + 2^-26 x^3 - 9/8 x^2 +
    (2^-85 + 2^-p i) x + 2^-5 (p = 128 and 200), i times C4 with a real x
    coefficient, a sample of the grid x^4 + s 2^-k x^3 - b x^2 +
    (s' 2^-p + 2^-128 i) x + 2^-j, i times the LDLT grid of the same kit
    (real after division by i), and i times S4.

    gfx_audit_v4_fp32_d08: (4x - 1)(3x - 1)(8x - 3)(2x - 1)(8x - 5)(3x - 2)
    (4x - 3)(8x - 9), eight simple roots, coefficients exact in binary32.

    poly_audit_v4_cluster_d08 and _d10: x^2 (x - 1/2)^m, m = 6 and 8, and
    the same plus 2^-128 or minus 2^-128 (no exact multiple root)."""
    F = Fraction
    # -- real quartics (ascending coefficients) --
    sq4: List[Tuple[str, Sequence[float]]] = [("S4", [2.0 ** -100, 512.0, -1.0, 1.0, 2.0 ** -65])]
    for k in (35, 50, 65, 80, 95, 110, 125, 140, 152):
        for l_ in (10, 53, 90, 133):
            for j in (-2, 0, 1):
                for h in (0, 4, 10):
                    if h + 2 <= 2 * j:
                        continue
                    sq4.append((f"S4_k{k}_l{l_}_j{j}_h{h}",
                                [2.0 ** -l_, 2.0 ** h, -(2.0 ** j), 1.0, 2.0 ** -k]))
    sq4.append(("R52", [2.0 ** -52, 1.0, -0.25, 1.0, 2.0 ** -52]))
    sq4.append(("R53", [15.0 * 2.0 ** -54, 7.0, -1.75, 7.0, 15.0 * 2.0 ** -54]))
    sq4.append(("R", [1.125 * 2.0 ** -53, 1.25, -1.5, 1.25, 1.125 * 2.0 ** -53]))
    for k in (40, 52, 53, 60, 77):
        for m in (1.0, 1.125, 1.875, 13.0):
            t = m * 2.0 ** -k
            for b in (1.0, 1.75, 7.0):
                for c in (-1.75, -0.25, 1.0):
                    sq4.append((f"recip_m{m}_k{k}_b{b}_c{c}", [t, b, c, b, t]))
    for e3 in (20, 40, 60):
        for e0 in (10, 35, 60):
            sq4.append((f"sparse_x3_2p{e3}_2m{e0}", [2.0 ** -e0, 0.0, 0.0, 2.0 ** e3, 1.0]))
    rng = np.random.default_rng(20261221)
    a = np.ldexp(rng.choice([-1.0, 1.0], size=(32768, 5)), rng.integers(-115, 116, (32768, 5)))
    a[::3, 2] = 0.0
    a[::5, 1] = 0.0
    a[::7, 3] = 0.0
    for i in range(128):
        sq4.append((f"dyadic_{i:03d}", [float(x) for x in a[i, ::-1]]))
    _write_shard_audit(
        out_dir,
        "quartic_audit_v4_cases",
        sqfree=sq4,
        closed=[],
        meta={
            "summary": f"{len(sq4)} quartics from the fourth round of an external audit: S4 = 2^-65 x^4 + x^3 - x^2 + 512 x + 2^-100 and 287 of its family, 183 reciprocal quartics t x^4 + b x^3 + c x^2 + b x + t, 9 sparse x^4 + 2^m x^3 + 2^-n and 128 dyadic quartics with exponents in [-115, 115]; 320-bit mpmath oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["real_root_count", "factor_refinement", "extreme_scaling", "vieta_reconstruction"],
            "domain_tags": ["scaling"],
            "tags": ["quartic", "real", "curated", "regression"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0},
        },
    )
    # -- complex quartics --
    c4 = [2.0 ** -5, 2.0 ** -85, -1.125, 2.0 ** -26, 1.0]
    sqc: List[Tuple[str, Sequence[complex]]] = []
    for p_ in (128, 200):
        sqc.append((f"C4i{p_}", [complex(c4[0]), complex(c4[1], 2.0 ** -p_), complex(c4[2]), complex(c4[3]), complex(c4[4])]))
    sqc.append(("C4rot", [1j * x for x in c4]))
    sqc.append(("S4_times_i", [1j * x for x in (2.0 ** -100, 512.0, -1.0, 1.0, 2.0 ** -65)]))
    for k in (22, 26, 30):
        for p_ in (59, 90, 128, 140):
            for j in (5, 20):
                for b in (0.75, 1.125, 2.0):
                    for sg in (1.0, -1.0):
                        sqc.append((f"imag128_k{k}_p{p_}_j{j}_b{b}_s{int(sg)}",
                                    [complex(2.0 ** -j), complex(sg * 2.0 ** -p_, 2.0 ** -128), complex(-b),
                                     complex(2.0 ** -k), complex(1.0)]))
    for k in (22, 30):
        for p_ in (59, 102, 140):
            for j in (5, 25):
                for b in (0.75, 1.5, 3.0):
                    for sg, sg2 in ((1.0, 1.0), (-1.0, -1.0)):
                        sqc.append((f"ldlt_times_i_k{k}_p{p_}_j{j}_b{b}_s{int(sg)}",
                                    [1j * x for x in (2.0 ** -j, sg2 * 2.0 ** -p_, -b, sg * 2.0 ** -k, 1.0)]))
    _write_shard_audit(
        out_dir,
        "quartic_cmplx_audit_v4_cases",
        sqfree=sqc,
        closed=[],
        meta={
            "summary": f"{len(sqc)} complex quartics from the fourth round of an external audit: C4 = x^4 + 2^-26 x^3 - 9/8 x^2 + (2^-85 + 2^-p i) x + 2^-5 (p = 128, 200), i C4, i S4, 144 of the grid x^4 + s 2^-k x^3 - b x^2 + (s' 2^-p + 2^-128 i) x + 2^-j and 72 real LDLT-step quartics times i; 320-bit mpmath oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["complex_near_biquadratic", "factor_refinement", "extreme_scaling"],
            "domain_tags": ["complex_quartic", "scaling"],
            "tags": ["quartic", "complex", "curated", "regression"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15},
        },
    )
    # -- FP32 graphics: eight simple roots, seven in [0, 1] --
    f8 = [((F(-1), F(4)), 1), ((F(-1), F(3)), 1), ((F(-3), F(8)), 1), ((F(-1), F(2)), 1),
          ((F(-5), F(8)), 1), ((F(-2), F(3)), 1), ((F(-3), F(4)), 1), ((F(-9), F(8)), 1)]
    _write_shard_audit(
        out_dir,
        "gfx_audit_v4_fp32_d08",
        sqfree=[],
        closed=[("F8_eight_simple_roots", f8)],
        meta={
            "summary": "1 degree-8 polynomial from the fourth round of an external audit, for [0, 1] interval solvers: (4x - 1)(3x - 1)(8x - 3)(2x - 1)(8x - 5)(3x - 2)(4x - 3)(8x - 9), coefficients exact in binary32, seven simple roots in [0, 1] within the binary32 rounding of P; 320-bit closed-form oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["real_root_count", "fp32_precision_parity", "contact_detection"],
            "domain_tags": ["contact_detection"],
            "tags": ["graphics", "general_poly", "real", "curated", "regression", "fp32"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15},
        },
    )
    # -- clusters at 1/2 next to a double root at 0 --
    for m in (6, 8):
        deg = m + 2
        fac = [((F(0), F(1)), 2), ((F(-1, 2), F(1)), m)]
        cq = [F(1)]
        for f, mult in fac:
            for _ in range(mult):
                nxt = [F(0)] * (len(cq) + len(f) - 1)
                for i, u in enumerate(cq):
                    for j, v in enumerate(f):
                        nxt[i + j] += u * v
                cq = nxt
        sqp = []
        for sg, sname in ((1, "plus"), (-1, "minus")):
            cp = [float(x) for x in cq]
            cp[0] = sg * 2.0 ** -128
            sqp.append((f"x2_half{m}_{sname}_2m128", cp))
        _write_shard_audit(
            out_dir,
            f"poly_audit_v4_cluster_d{deg:02d}",
            sqfree=sqp,
            closed=[(f"x2_half{m}_exact", fac)],
            meta={
                "summary": f"3 degree-{deg} polynomials from the fourth round of an external audit: x^2 (x - 1/2)^{m} (a double root at 0 and a root of multiplicity {m} at 1/2) and the same plus or minus 2^-128, which has no multiple root; 320-bit oracle roots.",
                "math_family": "audit_reported_cases",
                "failure_modes_targeted": ["multiple_roots", "real_root_count"],
                "domain_tags": ["multiplicity"],
                "tags": ["general_poly", "real", "curated", "regression", "multiplicity"],
                "multiplicity_max": m,
                "recommended_for": ["targeted_debug"],
                "sampling_policy": "always_full",
                "default_gates": {"max_bwd_err": 5e-15},
            },
        )


def gen_v9_audit_v4_lost_roots(out_dir: Path) -> None:
    """Real polynomials on which an Ehrlich-Aberth solver with a residual
    stopping test returned one simple root twice and lost another
    (datasets-v9).  All returned values were roots, so the backward error was
    at rounding level: only the forward error shows the loss.

    x^12 - 2x - 1 (the root 1.1019 was missing) and other trinomials
    x^n + a x^k + b of degree 12 to 40, dense polynomials with integer
    coefficients in [-3, 3] and (x^2 + 3)(x^2 - 1)(x^2 - 4), on which the
    iteration cycles from the starting points 0, -3, 1, -1, 2, -2."""
    trinomials = [  # (n, k, a, b)
        (12, 1, -2, -1), (12, 1, -3, -2), (12, 1, -2, 1), (12, 7, 2, 1), (13, 2, -3, -1),
        (14, 1, -3, -1), (14, 1, -2, 1), (14, 3, -3, -1), (14, 3, -2, -1), (14, 5, -2, 1),
        (15, 2, -3, -1), (15, 2, -3, 1), (15, 4, -2, 1), (15, 7, -2, -2), (15, 8, -3, 2),
        (16, 1, -2, 1), (16, 3, -3, -2), (16, 3, -3, -1), (16, 5, -3, 1), (16, 5, -3, 2),
        (17, 4, -3, 2), (17, 4, -2, 1), (17, 6, -3, 1), (17, 8, 2, -2), (17, 9, -3, -1),
        (18, 1, -3, 2), (18, 1, -2, 1), (18, 5, -2, 1), (18, 9, -2, -2), (18, 9, -2, -1),
        (19, 4, -3, 1), (19, 4, -2, 1), (19, 6, -2, 1), (19, 7, -3, -2), (19, 10, 2, -2),
        (20, 1, -3, -1), (20, 2, -2, -2), (20, 7, -3, 1), (20, 7, -3, 2), (20, 9, -2, -1),
        (21, 6, -3, 1), (21, 6, -2, 1), (21, 6, 2, -2), (21, 8, -2, -1), (21, 12, -2, -1),
        (22, 3, -3, -1), (22, 3, -2, -1), (22, 3, -2, 1), (22, 9, -2, -1), (22, 13, -2, -2),
        (23, 2, -3, -1), (23, 6, -3, 1), (23, 10, -3, -2), (23, 10, -2, 1), (23, 12, -3, -2),
        (24, 3, -3, -2), (24, 3, -3, -1), (24, 7, -2, 1), (24, 15, 3, 1), (24, 23, -2, 1),
        (25, 4, -3, -1), (25, 4, -3, 1), (25, 8, -2, 1), (25, 12, -3, -2), (25, 14, -3, -2),
        (26, 3, -3, -1), (26, 3, 2, 1), (26, 5, -3, -1), (26, 5, -3, 1), (26, 11, 2, -2),
        (27, 2, -2, -2), (27, 8, -2, -1), (27, 8, -2, 1), (27, 12, -3, 2), (27, 12, 2, -2),
        (28, 1, -3, 1), (28, 3, -3, 2), (28, 7, -3, -1), (28, 13, -2, 1), (28, 17, -3, 2),
        (29, 2, -2, -2), (29, 6, -3, -2), (29, 10, -2, 1), (29, 12, 2, -2), (29, 18, -2, 1),
        (30, 1, -2, 1), (30, 5, -2, -1), (30, 19, 3, 1), (30, 21, -3, -1), (30, 27, 2, -1),
        (31, 4, -2, -1), (31, 6, -3, 1), (31, 6, -2, 1), (31, 8, 3, -2), (31, 20, -3, 2),
        (32, 1, -2, -1), (32, 5, 2, 2), (32, 19, -3, 2), (32, 21, -3, 1), (32, 26, -3, 2),
        (33, 8, -3, -2), (33, 8, -3, 1), (33, 10, -2, 1), (33, 18, -3, 1), (33, 20, -3, -1),
        (34, 1, -2, -1), (34, 3, -3, -2), (34, 3, -3, -1), (34, 3, -3, 2), (34, 23, -3, 1),
        (35, 6, -2, 1), (35, 8, 2, -2), (35, 10, -3, -2), (35, 10, -3, -1), (35, 12, -3, -1),
        (36, 1, -3, -1), (36, 1, -3, 1), (36, 21, 2, 1), (36, 23, 3, -2), (36, 27, 2, 1),
        (37, 2, -2, -1), (37, 4, -3, 1), (37, 8, -3, -1), (37, 10, 3, -2), (37, 16, -2, -2),
        (38, 5, 3, 2), (38, 11, -2, -2), (38, 13, -2, 1), (38, 27, -3, -1), (38, 27, -3, 1),
        (39, 6, 2, -2), (39, 14, -2, -2), (39, 16, -3, -2), (39, 22, -3, -2), (39, 26, 3, -2),
        (40, 1, -3, -2), (40, 9, -3, 1), (40, 15, -3, 2), (40, 19, -3, -1), (40, 37, -2, 1),
    ]
    dense = [  # ascending coefficients
        "2 -1 3 0 3 1 3 0 -3 0 -3 3 -1", "2 -3 -2 -1 -1 -3 3 3 3 0 1 3 3", "3 0 -1 3 3 1 3 3 -3 1 -3 3 -2", "-2 2 3 -3 2 2 -1 3 -3 -1 -2 -3 2", "2 3 2 -2 -2 -1 0 2 0 2 -3 2 2",
        "2 3 -2 2 1 1 -2 -3 1 -3 2 -3 -3", "3 1 -3 -2 -2 -2 3 -2 -3 3 2 3 1", "1 0 -1 0 -1 -3 -1 1 3 2 -2 1 -2", "1 -2 -2 2 2 1 3 -2 -1 -3 3 -1 1", "-1 -3 -2 -3 -2 3 3 1 0 -2 0 2 3",
        "-3 -3 3 -2 2 -1 3 0 2 3 1 0 -3 2", "1 3 3 -2 0 -2 2 3 2 1 -3 1 0 -2", "1 3 -1 2 -1 3 -3 -1 -3 0 -3 1 0 1", "1 3 0 3 0 2 -2 2 -1 0 3 -3 -2 -1", "2 1 -3 -3 3 3 -2 0 -2 -2 2 0 1 -2",
        "-2 2 3 3 1 0 1 -1 0 -3 -3 0 2 -1", "1 -3 -3 -1 3 -1 -3 0 1 1 3 0 1 1", "1 0 -3 3 -2 -3 2 2 -1 3 -2 3 -1 1", "2 3 -1 2 3 1 -3 -3 -3 -2 0 1 1 2", "3 -2 -1 -2 2 -3 -1 3 0 1 1 2 -3 1",
        "-1 -3 1 -1 1 3 2 1 3 -3 -2 2 3 0 -3 2 -1", "1 3 1 2 2 -1 3 1 3 2 3 -3 2 -1 2 2 1", "1 -3 0 -3 1 0 0 0 -3 3 0 2 2 1 -1 2 1", "-3 -1 3 3 -3 0 0 -1 2 -1 3 3 1 1 -1 -3 -2",
        "1 3 3 -2 3 2 -1 0 0 1 3 2 1 -3 3 -3 -3", "3 -1 -1 -1 2 2 1 -2 -3 -2 1 -1 0 3 -1 0 1", "1 -2 2 3 -1 1 -3 0 0 -3 2 -3 -3 3 -1 3 -2", "1 -3 1 3 0 3 -1 -2 -3 1 -2 1 -3 3 0 2 -3",
        "-2 0 -2 -3 -2 2 3 -2 2 -2 2 -2 3 0 2 -1 3", "-1 -2 0 3 2 -2 -2 3 3 -3 1 -2 2 1 2 -3 2", "-1 -2 2 3 -2 -3 3 -3 -3 2 -1 0 -1 0 3 -3 -2 1 -1 0 3",
        "1 -1 2 -2 -2 3 -1 3 -1 0 1 -1 -1 -3 3 -2 3 3 2 1 1", "1 -3 0 2 -3 3 -2 0 3 2 1 2 0 1 2 -2 1 3 -1 -2 1", "1 -1 1 -2 2 -2 -3 -3 3 -3 3 -3 -3 0 2 1 2 1 0 -2 3",
        "3 2 0 -1 0 -1 0 -3 -2 -1 1 0 0 1 -1 1 -3 -3 0 1 -1", "-2 0 -3 -1 -1 -1 -1 -2 3 1 3 1 3 2 1 0 -1 0 0 1 1", "1 0 1 3 -1 1 -1 2 2 0 2 1 -3 1 -2 3 1 1 0 -3 1",
        "-1 2 -2 -1 0 1 3 -3 -3 0 3 -1 2 1 -3 -2 -1 3 -2 -2 1", "3 1 -3 1 2 0 2 3 -3 3 0 0 2 -2 -3 -1 -3 3 0 0 -1", "1 -2 2 2 2 3 -1 -2 3 0 -2 2 2 3 0 3 0 1 1 1 2",
        "1 3 2 -3 3 -3 2 1 2 -1 -2 0 -1 3 3 3 3 1 -3 -2 2 3 2 -1 1", "1 1 2 -1 -1 0 2 -2 -2 1 0 2 0 -3 2 -2 3 -2 -2 -2 -2 -2 -1 -3 1",
        "2 -1 -2 -2 -2 1 2 1 -2 -2 -2 2 -2 1 -2 -1 0 -1 -2 -2 3 -3 -2 -1 2", "-3 1 -1 3 -2 1 -2 1 3 -3 -1 3 -2 -3 2 0 -2 3 2 3 0 -1 -2 0 2", "2 -3 -3 0 1 3 -3 -1 2 1 3 0 0 3 0 1 3 -2 2 -3 0 3 1 3 3",
        "1 3 -3 3 2 -2 -3 0 3 2 3 -2 3 -3 -3 -3 -2 0 -2 2 -1 3 -1 -2 -3", "2 2 -3 -1 3 -1 2 -2 0 -1 2 2 -2 -1 0 -1 -1 1 0 2 -2 -1 -2 3 1",
        "-1 -2 -1 2 -3 -1 -3 1 2 2 3 -1 1 1 2 0 2 -2 1 0 1 -1 -1 0 -1", "-1 -3 -2 -2 1 -3 -3 2 -3 0 1 2 2 -2 -2 -3 1 0 2 1 2 1 -2 -2 3",
        "-2 3 -2 -1 1 -3 -2 -3 3 -1 -1 -1 2 -1 -3 3 2 0 0 0 0 1 2 -3 1", "-2 -3 1 -3 0 1 -2 -2 1 -3 2 3 -1 -3 3 -3 -2 2 1 -2 -1 -3 -3 2 1 0 0 2 3 1 1 -2 1",
        "-3 1 -2 -1 3 -3 -3 -3 0 1 3 2 -2 0 2 -1 3 0 -3 1 2 2 3 0 -1 0 3 1 2 -3 1 -2 2", "-3 -3 1 3 2 1 1 -3 2 -2 1 3 3 -2 0 -3 1 -3 -1 -3 2 -2 3 -1 -3 3 -2 0 -2 1 -2 -1 -1",
        "1 3 1 -2 1 -2 -1 0 -1 0 1 1 2 1 1 -3 -3 2 3 0 2 0 0 2 1 0 -1 -2 0 3 -1 -3 1", "3 1 -3 3 -1 1 0 0 2 -3 2 2 3 1 -3 1 -2 -1 -2 3 -1 1 -1 1 -2 2 1 -2 -2 -3 1 3 2",
        "-3 2 -2 2 3 3 -1 -3 -2 3 -2 -3 2 3 2 3 -3 -2 -1 -3 -3 0 0 1 0 -2 -2 -2 -2 2 -2 -3 -1", "3 3 -2 1 2 0 3 1 2 0 2 -3 -1 2 2 2 3 1 -3 3 0 0 -3 -2 1 0 -1 1 -1 2 -3 -3 -1",
        "2 -3 -2 -3 -2 -2 0 2 -2 2 3 -2 -3 0 2 -3 3 2 -1 -2 3 3 3 0 0 -1 1 0 0 1 -1 -1 -1", "3 0 0 1 0 -1 -2 1 1 -2 -3 -3 -3 -1 0 -2 3 0 -2 1 0 1 -3 2 3 3 0 2 -1 1 0 3 -2",
        "-3 2 -2 3 1 -2 -3 3 -3 0 1 -2 -3 -1 -3 2 -2 -2 0 1 0 0 3 0 0 -2 3 2 0 1 0 2 3",
    ]
    sq: List[Tuple[str, Sequence[float]]] = [("cycle_d06", [12.0, 0.0, -11.0, 0.0, -2.0, 0.0, 1.0])]
    for n, k, a, b in trinomials:
        c = [0.0] * (n + 1)
        c[0], c[k], c[n] = float(b), float(a), 1.0
        sq.append((f"trinomial_n{n}_k{k}_a{a}_b{b}", c))
    for i, line in enumerate(dense):
        c = [float(x) for x in line.split()]
        sq.append((f"dense_int_d{len(c) - 1:02d}_{i:02d}", c))
    _write_shard_audit(
        out_dir,
        "poly_audit_v4_lost_roots",
        sqfree=sq,
        closed=[],
        meta={
            "summary": f"{len(sq)} real polynomials of degree 6 to 40 on which an Ehrlich-Aberth solver returned one simple root twice and lost another: x^12 - 2x - 1 and {len(trinomials) - 1} other trinomials x^n + a x^k + b, {len(dense)} dense polynomials with integer coefficients in [-3, 3], and (x^2 + 3)(x^2 - 1)(x^2 - 4); 320-bit mpmath oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["lost_roots", "ehrlich_aberth_convergence", "real_root_count"],
            "domain_tags": [],
            "tags": ["general_poly", "real", "curated", "regression"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "max_fwd_err": 1e-6},
        },
    )


def gen_v9_audit_v5_cases(out_dir: Path) -> None:
    """Exact multiple roots on which a solver lost another root (datasets-v9).

    poly_audit_v5_multiplicity: prod (x - a / 4)^m with two or three rational
    roots, m up to 8, and coefficients exact in binary64.  From automatic
    starting points an Ehrlich-Aberth solver put m + 1 approximations about a
    root of multiplicity m and missed another root: about a root of
    multiplicity m the mean pull on q approximations is m - (q - 1) / 2, so one
    in excess does not leave.  The residual of every value was small.

    quartic_audit_v5_zero_root: l x (x - r) (x - q)^2, l = 1 and 3, and
    x^2 (p x - q)^2.  With a zero root the solver deflated a cubic, and the
    rounded discriminant of the remaining quadratic made the double root a
    conjugate pair.

    poly_audit_v5_double_d03: (x - s) (p x - q)^2 with |s| up to 2^20.  The
    vector cubic decided the double root on its imaginary part, whose rounding
    error grows with |s|.

    poly_audit_v5_beside_cluster: (x - a / 4)^m prod (x - k / 500), m up to 12,
    with coefficients rounded to binary64, so that the multiple root becomes a
    cluster.  One approximation too many settled in the cluster, and a simple,
    well-conditioned root at a distance above 0.3 was missing."""
    products = [  # numerators a over 4 and multiplicities m
        "1^2 -4^8 3^3", "1^2 -2^8 3^3", "1^2 -1^8 3^3", "1^3 -4^8 3^3", "1^3 -3^8 3^3", "1^3 -2^8 -6^1",
        "1^3 -1^8 3^3", "1^3 -1^8 6^1", "1^4 -1^8", "1^4 -1^8 -6^1", "1^4 3^8 -6^1", "1^5 -3^8 6^1", "1^5 -1^8 -3^3",
        "1^5 4^8 -3^1", "1^6 -4^6 3^1", "1^6 -3^8 6^1", "1^7 -4^8 6^1", "1^7 -1^6 -3^1", "1^7 -1^8 3^1",
        "1^7 4^4 -3^1", "1^8 -2^6 3^1", "1^8 -2^8 3^1", "1^8 -1^6 -6^3", "1^8 5^8 -3^1", "2^2 -4^8 6^3",
        "2^2 -2^8 3^3", "2^2 -2^8 6^3", "2^3 -3^8 3^1", "2^3 -2^8 6^3", "2^3 -1^6 6^3", "2^3 -1^8 3^3",
        "2^3 3^8 -3^1", "2^4 -2^6 -3^3", "2^4 -2^8", "2^4 -1^8 3^3", "2^4 4^8 -6^1", "2^4 5^8 -3^1", "2^5 -1^8",
        "2^5 5^8 -6^3", "2^6 -4^6", "2^6 -3^8", "2^6 -2^8 -3^3", "2^6 -1^8 -6^3", "2^6 -1^8 3^1", "2^6 -1^8 3^3",
        "2^6 -1^8 6^1", "2^6 -1^8 6^3", "2^7 -4^8 -3^3", "2^7 -4^8 3^1", "2^7 -3^6 -6^3", "2^7 -2^6 -6^1",
        "2^7 -2^6 -3^1", "2^7 -2^8 -3^1", "2^7 -2^8 6^1", "2^7 4^8 -3^1", "2^7 5^8 -3^1", "2^8 -4^2 -3^3",
        "2^8 -4^6 6^1", "2^8 -3^4 -6^3", "2^8 -3^6 -6^3", "2^8 -3^6 6^1", "2^8 -2^6 -6^3", "2^8 -2^6 -3^1",
        "2^8 -2^8 -6^1", "2^8 -2^8 -3^1", "2^8 -1^4 -3^3", "2^8 -1^6 -3^3", "2^8 -1^8 3^1", "2^8 -1^8 6^1",
        "3^2 -2^8 6^3", "3^4 -4^8", "3^4 -1^6 6^3", "3^4 4^8 -3^1", "3^5 -4^8 -6^1", "3^5 -1^6 6^1", "3^5 4^6 -3^1",
        "3^5 5^8 -6^1", "3^6 -4^6 -3^1", "3^6 -2^8 6^3", "3^6 -1^6 6^1", "3^6 4^6 -6^3", "3^6 4^6 -3^1",
        "3^6 4^8 -3^3", "3^6 5^6 -3^1", "3^7 -4^4 -3^3", "3^7 -3^6 -6^1", "3^7 -3^8", "3^7 1^6 -3^1", "3^7 2^6 -6^3",
        "3^7 4^4 -6^1", "3^7 4^6 -3^3", "3^7 5^4 -3^1", "3^7 5^6 -6^3", "3^7 5^8 -6^1", "3^8 -4^4 -3^3",
        "3^8 -4^6 -3^1", "3^8 -4^6 6^3", "3^8 -4^8 -6^1", "3^8 -4^8 -3^1", "3^8 -4^8 6^1", "3^8 -2^6 -3^1",
        "3^8 -2^8", "3^8 -1^6", "3^8 -1^8 -6^1", "3^8 1^4 -6^1", "3^8 4^6 -3^3",
    ]
    closed: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    for line in products:
        fac = []
        for term in line.split():
            a, m = (int(t) for t in term.split("^"))
            fac.append(((Fraction(-a, 4), Fraction(1)), m))
        deg = sum(m for _, m in fac)
        name = "_".join(t.replace("^", "e") for t in line.split())
        closed.append((f"d{deg}_{name}", fac))
    _write_shard_audit(
        out_dir,
        "poly_audit_v5_multiplicity",
        sqfree=[],
        closed=closed,
        meta={
            "summary": f"{len(closed)} real polynomials of degree 12 to 18 with two or three rational roots of multiplicity up to 8 and exact binary64 coefficients, such as (x - 3/4)^8 (x + 1/2)^8, on which an Ehrlich-Aberth solver put m + 1 approximations about a root of multiplicity m and missed another root; 320-bit closed-form oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["lost_roots", "ehrlich_aberth_convergence", "multiple_roots"],
            "domain_tags": ["multiplicity"],
            "tags": ["general_poly", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 8,
            "recommended_for": ["targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-13, "max_fwd_err": 0.2},
        },
    )

    F = Fraction
    quartics: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    for lead in (1, 3):
        for r in range(-9, 10):
            for q in range(-9, 10):
                if r == 0 or q == 0 or r == q:
                    continue
                fac = [((F(0), F(lead)), 1), ((F(-r, 4), F(1)), 1), ((F(-q, 4), F(1)), 2)]
                quartics.append((f"l{lead}_r{r}_q{q}", fac))
    for p in range(1, 10):
        for q in range(-9, 10):
            if q != 0:
                quartics.append((f"x2_p{p}_q{q}", [((F(0), F(1)), 2), ((F(-q), F(p)), 2)]))
    _write_shard_audit(
        out_dir,
        "quartic_audit_v5_zero_root",
        sqfree=[],
        closed=quartics,
        meta={
            "summary": f"{len(quartics)} quartics l x (x - r/4) (x - q/4)^2, l = 1 and 3, r and q from -9 to 9, and x^2 (p x - q)^2, p up to 9: real roots, one or two of them zero and one double, such as x (x + 1) (x - 1)^2 and x^2 (3x - 1)^2; solvers returned the double root as a conjugate pair; 320-bit closed-form oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["zero_roots", "multiple_roots", "real_root_count"],
            "domain_tags": ["multiplicity"],
            "tags": ["quartic", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 2,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0},
        },
    )

    cubics: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    for s in (7, 8, 9, 2**6, 2**10, 2**14, 2**20):
        for sign in (1, -1):
            for p in (3, 5, 6, 7, 9):
                for q in (-2, -1, 1, 2):
                    fac = [((F(-sign * s), F(1)), 1), ((F(-q), F(p)), 2)]
                    cubics.append((f"s{sign * s}_p{p}_q{q}", fac))
    _write_shard_audit(
        out_dir,
        "poly_audit_v5_double_d03",
        sqfree=[],
        closed=cubics,
        meta={
            "summary": f"{len(cubics)} cubics (x - s) (p x - q)^2, |s| from 7 to 2^20, p up to 9, with exact binary64 coefficients, such as (x + 9) (9x + 1)^2, whose double root a vector real-root solver lost; 320-bit closed-form oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["multiple_roots", "real_root_count", "root_separation"],
            "domain_tags": ["multiplicity"],
            "tags": ["general_poly", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 2,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0},
        },
    )

    clusters = [  # a^m, then the numerators k over 500 of the simple roots
        "-7^6 955 -647 -519 389 635 696", "-5^6 593 289 6 960 -273 390", "-2^6 529 980 339 144 -737 -629", "-7^7 69 698 -417 -576 300",
        "-6^7 444 -936 859 201 718", "-6^7 739 325 910 469 3", "-4^7 854 513 298 658 101", "1^7 472 911 -310 332 -754", "-7^8 542 -533 -706 304",
        "-6^8 801 -569 999 -184", "-4^8 482 877 556 750", "-3^8 360 647 389 968", "-3^8 885 612 690 406", "2^8 51 -888 -62 772",
        "5^8 -330 -785 775 951", "-6^9 391 -477 -8", "2^9 -650 502 847", "4^9 -788 -27 129", "6^9 390 -965 44", "6^9 973 73 -843",
        "-4^6 195 -886 324 -54 27 776 457 386", "-4^6 551 -289 168 105 389 266 868 -785", "-6^7 -93 124 883 541 780 396 -54",
        "5^7 -140 -656 793 -972 -427 -67 -385", "6^7 -911 183 38 510 413 -454 -547", "-7^8 103 888 525 -230 -540 124", "-7^8 546 897 742 328 -77 423",
        "-3^8 544 -648 -784 -626 951 889", "-1^8 350 -902 462 -782 -625 577", "3^8 626 -94 -638 -356 -542 856", "6^8 98 557 70 -367 499 -5",
        "-2^9 440 -530 -86 290 542", "-2^9 88 843 588 369 128", "2^9 -153 -460 438 546 832", "2^9 -247 -433 -153 -838 -930",
        "4^9 192 -31 -713 928 -314", "5^9 -2 -685 913 -112 -750", "7^9 -653 -958 -577 -308 -795", "7^9 -691 314 193 -773 -943",
        "-6^10 364 84 626 806", "-5^10 350 309 -306 453", "-4^10 900 248 439 -152", "-3^10 399 859 -824 743", "-2^10 -637 714 561 503",
        "2^10 -155 -444 -496 696", "2^10 708 -75 -676 -186", "4^10 188 782 -441 6", "5^10 -458 -754 -844 975", "5^10 -726 -311 178 -873",
        "-3^11 216 342 573", "-3^11 3 -33 806", "2^11 430 -244 728", "2^11 859 -340 533", "3^11 -615 -831 -88", "5^11 -588 -910 -468",
        "-3^6 -688 515 385 764 -973 8 695 -850 256 79", "6^6 368 955 554 -790 68 -889 -557 196 -45 -647",
        "-3^7 -105 171 -650 15 342 985 860 -682 635", "-2^7 -605 -489 -839 872 681 -63 -537 326 586", "-2^7 -730 955 -556 798 595 -51 -528 283 -791",
        "6^7 -484 -973 49 -228 372 -448 -668 -999 -689", "-7^8 -101 930 620 703 145 -78 813 -620", "-5^8 614 306 102 724 48 -389 481 -254",
        "-3^8 888 273 -595 -150 -879 981 827 -980", "-2^8 -485 -931 290 976 -634 630 -568 784", "-2^8 230 735 287 601 509 919 -881 -559",
        "-6^9 -345 -269 215 977 -941 944 58", "-3^9 768 -604 545 -554 -755 888 -901", "-1^9 -856 -772 -372 333 377 723 523",
        "2^9 -462 -921 662 -105 -989 -949 -132", "2^9 -827 75 -244 508 -673 463 737", "2^9 731 -149 67 -695 -864 917 513",
        "3^9 -323 -661 -49 -185 180 737 -352", "3^9 216 861 -195 -360 598 639 -970", "-6^10 -560 757 282 369 994 148",
        "-2^10 188 -937 -625 -795 727 -563", "-1^10 75 -329 -304 -867 -960 551", "-1^10 947 289 -948 129 471 641", "2^10 -373 688 915 -559 835 -633",
        "4^10 -926 -351 176 738 -216 773", "-3^11 -108 421 -979 751 240", "-2^11 -513 -624 550 -590 -998", "2^11 -47 681 846 765 981",
        "2^11 -717 836 -271 944 -901", "3^11 -413 -327 -882 945 -8", "-2^12 309 488 818 949", "-2^12 414 -437 -476 -81", "2^12 -384 525 -568 -447",
        "2^12 -515 -38 470 -577", "2^12 974 -473 14 -194", "-4^6 239 -980 -855 -192 780 31 903 821 -318 448 -773 -834",
        "-4^7 52 209 19 618 169 975 738 -942 -886 419 89", "-3^7 481 609 918 -198 -629 -1000 370 122 205 -919 -743",
        "-2^7 938 850 995 -576 -544 -923 240 -700 548 94 374", "-7^8 198 298 -679 -135 610 965 76 -578 -394 939",
        "-4^8 -872 882 159 -700 426 790 986 -210 320 600", "-4^8 991 655 120 -888 562 92 -724 833 610 292",
        "2^8 43 -676 -472 -304 -183 -936 543 -145 827 -635", "3^8 -429 838 913 -36 194 -908 -325 -255 1000 -496",
        "-6^9 792 254 517 386 -417 299 46 -305 677", "-2^9 -28 -704 -810 246 709 -459 -591 574 391", "-2^9 -909 -646 -869 -521 -964 373 72 666 568",
        "-2^9 -923 -956 541 97 950 27 229 315 774", "-2^9 799 976 179 91 -969 -32 543 254 -751", "2^9 632 -619 -440 693 -50 -747 -255 555 466",
        "-6^10 327 -422 -87 785 436 231 849 982", "-6^10 870 -256 344 -215 383 553 -45 692", "-2^10 -505 66 586 -473 -548 -716 366 780",
        "-1^10 -854 545 -378 -909 -434 977 -647 -570", "-1^10 813 -869 -493 993 -326 630 -767 727", "-1^10 946 532 284 402 873 -291 -470 984",
        "-4^11 -826 228 63 416 840 637 686", "-3^11 90 -196 -975 471 538 -913 -46", "-2^11 -764 511 662 -975 235 -842 955",
        "-1^11 -669 262 -519 -849 806 -361 -988", "3^11 -36 952 -542 536 75 -674 -752", "-1^12 -566 332 477 693 -416 885",
        "-1^12 562 -395 -811 946 786 -693", "-1^12 976 479 -895 80 752 941", "2^12 -242 -37 -577 -826 -697 84", "2^12 469 709 -748 -321 791 602",
        "2^12 557 -794 -297 487 987 -267", "-7^6 -104 436 -660 922 842 220 194 381 40 572 -517 -285 -438 10",
        "-6^6 796 -926 318 -506 -75 441 204 881 851 667 -221 546 5 -949", "7^6 -952 475 -341 -418 -455 210 -177 170 19 -1000 -666 -68 89 556",
        "-2^7 155 324 -942 806 -915 -815 -998 917 679 -53 520 938 591", "2^7 -316 -851 712 765 -940 -788 -73 -621 -274 927 -482 604 -177",
        "6^7 425 -607 388 -885 -962 -427 113 -787 -695 -21 478 -911 -45", "7^7 -871 270 32 -544 -833 -725 647 467 -441 -213 357 -189 -921",
        "-5^8 267 474 994 -267 52 -93 -113 87 3 205 695 301", "-1^8 362 285 94 802 453 -777 162 -998 483 894 781 203",
        "2^8 -234 -836 -696 767 -211 -24 887 638 463 685 907 928", "4^8 -27 -110 234 -506 -854 912 -228 -162 -344 -201 -4 121",
        "-6^9 -7 -556 768 -264 856 162 991 -287 138 233 356", "-3^9 954 404 863 156 -786 619 -610 345 -3 62 209",
        "1^9 -515 304 -349 -311 -682 787 -653 -198 -469 -116 343", "2^9 703 -127 886 -222 723 481 591 804 -454 -74 14",
        "5^9 -557 -949 -104 -695 -776 314 973 208 -846 -744 -158", "-4^10 -131 466 316 495 855 -657 956 -701 -873 685",
        "-4^10 575 950 -786 -195 354 39 986 -894 331 844", "-1^10 -888 641 239 -535 608 765 -681 891 936 -631",
        "2^10 938 -783 446 -523 -452 -643 -701 -856 -993 707", "3^10 -362 -700 -165 -859 29 -753 -382 -775 187 712",
        "4^10 -417 -983 -139 27 -374 660 227 -16 -85 799", "-4^11 629 369 929 -326 88 821 567 -165 975",
        "-2^11 944 206 -505 804 643 430 494 136 -953", "-1^11 -408 -646 437 963 57 -566 -339 691 832",
        "2^11 -614 -130 -283 818 -519 755 520 -378 731", "2^11 873 -244 -450 738 -582 -54 655 819 574", "2^12 -510 -987 -164 -368 -715 -668 -793 561",
    ]
    rounded: List[Tuple[str, Sequence[float]]] = []
    for i, line in enumerate(clusters):
        head, *ks = line.split()
        a, m = (int(t) for t in head.split("^"))
        c = [F(1)]
        for root in [F(a, 4)] * m + [F(int(k), 500) for k in ks]:
            c = [(c[j - 1] if j > 0 else F(0)) - (root * c[j] if j < len(c) else F(0)) for j in range(len(c) + 1)]
        rounded.append((f"d{len(c) - 1}_a{a}e{m}_{i:03d}", [float(x) for x in c]))
    _write_shard_audit(
        out_dir,
        "poly_audit_v5_beside_cluster",
        sqfree=rounded,
        closed=[],
        meta={
            "summary": f"{len(rounded)} real polynomials (x - a/4)^m prod (x - k/500) of degree 12 to 20, m from 6 to 12, with coefficients rounded to binary64: a cluster and simple, well-conditioned roots more than 0.3 away from it, one of which an Ehrlich-Aberth solver lost to an approximation in excess in the cluster; 320-bit mpmath oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["lost_roots", "ehrlich_aberth_convergence", "root_clusters"],
            "domain_tags": ["multiplicity"],
            "tags": ["general_poly", "real", "curated", "regression", "multiplicity"],
            "recommended_for": ["targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-13, "max_fwd_err": 0.2},
        },
    )


def gen_v9_audit_v6_cases(out_dir: Path) -> None:
    """Quartics of the sixth round of an external audit.

    quartic_audit_v6_scales: coefficients or roots of very different sizes.
    2^-206 x^4 + 2^206 x^3 + x^2 + 2^206 x + 2^-206 lost its two finite real
    roots to an overflow in the resolvent cubic, and
    2^-384 x^4 + 2^384 x^3 + x^2 + x + 1 gave NaN.  No single scale of x fits
    these quartics.

    quartic_cmplx_audit_v6_scales: the same with complex coefficients, and
    2^-k x^4 + x^3 - 2 x^2 + x + 2^-k i, k from 40 to 90, on which the factor
    refinement converged to a wrong point from k = 53.

    quartic_audit_v6_real_counts: triple and fourfold roots at points that are
    not binary64 numbers, and quartics with a double root, or 2^-k away from
    one, whose number of real roots is known exactly.  With x scaled by 2^250
    the low part of c_0 / c_4 underflows, and a double root was read as a
    pair.

    gfx_audit_v6_small_roots_d04: small roots on [0, 1] under a dominant x^4,
    which takes a Newton iterate only from x to 3 x / 4 per step.

    poly_audit_v6_beside_cluster_d16: the family of poly_audit_v5_beside_cluster
    at one degree, for batch solvers that take one degree per call."""
    F = Fraction

    def wide(seed: int, n: int, span: int, cpx: bool) -> List[Tuple[str, List[Any]]]:
        """Random mantissas, exponents uniform in [-span, span], some middle
        coefficients zero, monic quotients and roots inside binary64."""
        rng = np.random.default_rng(seed)
        out: List[Tuple[str, List[Any]]] = []
        while len(out) < n:
            e = rng.integers(-span, span + 1, 5)
            if e[0] - e[4] > 990 or e[4] - e[0] > 990 or max(e) - e[4] > 990:
                continue
            hull_ok = all(abs(int(e[i]) - int(e[j])) <= 990 * (j - i) for i in range(5) for j in range(i + 1, 5))
            m = rng.uniform(1.0, 2.0, 5) * rng.choice([-1.0, 1.0], 5)
            c: List[Any] = [float(m[k]) * 2.0 ** int(e[k]) for k in range(5)]
            for k in (1, 2, 3):
                if rng.random() < 0.15:
                    c[k] = 0.0
            if cpx:
                th = rng.integers(0, 4, 5)
                mi = rng.uniform(-1.0, 1.0, 5)
                c = [complex(x, float(mi[k]) * abs(x)) if th[k] < 2 else (complex(0.0, x) if th[k] == 2 else complex(x, 0.0))
                     for k, x in enumerate(c)]
            if hull_ok:
                out.append((f"w{span}_{len(out):03d}", c))
        return out

    sq: List[Tuple[str, Sequence[float]]] = [
        ("R206", [2.0 ** -206, 2.0 ** 206, 1.0, 2.0 ** 206, 2.0 ** -206]),
        ("R359", [2.0 ** -359, 1.0, 1.0, 1.0, 2.0 ** -359]),
        ("R384", [1.0, 1.0, 1.0, 2.0 ** 384, 2.0 ** -384]),
    ]
    for k in range(20, 241, 20):
        for mid in (1.0, -1.0, 0.0, 3.0):
            sq.append((f"recip_k{k}_m{int(mid)}", [2.0 ** -k, 2.0 ** k, mid, 2.0 ** k, 2.0 ** -k]))
    for k in range(40, 481, 40):
        for sg in (1.0, -1.0):
            sq.append((f"ends_k{k}_s{int(sg)}", [2.0 ** -k, 1.0, sg, 1.0, 2.0 ** -k]))
            sq.append((f"far_k{k}_s{int(sg)}", [1.0, sg, 1.0, 2.0 ** k, 2.0 ** -k]))
    sq += wide(601, 120, 60, False) + wide(602, 160, 400, False) + wide(603, 120, 900, False)
    _write_shard_audit(
        out_dir,
        "quartic_audit_v6_scales",
        sqfree=sq,
        closed=[],
        newton_polygon=True,
        meta={
            "summary": f"{len(sq)} real quartics whose coefficients or roots have very different sizes, such as 2^-206 x^4 + 2^206 x^3 + x^2 + 2^206 x + 2^-206 and 2^-384 x^4 + 2^384 x^3 + x^2 + x + 1, and 400 with random exponents up to +-900: no single scale of x fits them; 320-bit oracle roots with an exact Sturm count.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["extreme_scaling", "overflow_underflow", "real_root_count"],
            "domain_tags": ["scaling"],
            "tags": ["quartic", "real", "curated", "regression", "scaling"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-12},
        },
    )

    sqc: List[Tuple[str, Sequence[complex]]] = [
        ("Z47", [2.0 ** -94 * 1j, 2.0 ** -12, -(2.0 ** -5), 1.0, 2.0 ** -47 * 1j]),
    ]
    for k in range(40, 91):
        sqc.append((f"Z{k}", [2.0 ** -k * 1j, 1.0, -2.0, 1.0, 2.0 ** -k]))
    sqc += wide(611, 120, 60, True) + wide(612, 160, 400, True) + wide(613, 120, 900, True)
    _write_shard_audit(
        out_dir,
        "quartic_cmplx_audit_v6_scales",
        sqfree=[(nm, [complex(x) for x in c]) for nm, c in sqc],
        closed=[],
        newton_polygon=True,
        meta={
            "summary": f"{len(sqc)} complex quartics: 2^-k x^4 + x^3 - 2 x^2 + x + 2^-k i for k from 40 to 90, on which a factorization solver lost roots from k = 53, a case with coefficients down to 2^-94, and 400 with random exponents up to +-900; 320-bit oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["extreme_scaling", "overflow_underflow", "factor_refinement"],
            "domain_tags": ["complex_quartic", "scaling"],
            "tags": ["quartic", "complex", "curated", "regression", "scaling"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-12},
        },
    )

    closed: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    for a, b in ((3, 1), (3, 2), (3, -4), (5, 2), (5, -3), (7, 5), (9, -2)):
        for c_, d in ((4, 3), (1, 0), (1, -2), (6, 1), (5, 4)):
            if a * d != b * c_:
                closed.append((f"triple_{a}_{b}_{c_}_{d}", [((F(-b), F(a)), 3), ((F(-d), F(c_)), 1)]))
        closed.append((f"fourfold_{a}_{b}", [((F(-b), F(a)), 4)]))
        for c_, d, t in ((2, 1, 1), (3, 0, 2), (1, -1, 5)):
            f = (F(d * d + t * t), F(-2 * c_ * d), F(c_ * c_))
            closed.append((f"double_pair_{a}_{b}_{c_}_{d}_{t}", [((F(-b), F(a)), 2), (f, 1)]))
    for j in (100, 200, 240, 250):                                               # 3 (a y - b)^2 (c y^2 + d), y = 2^j x
        for a, b, c_, d in ((3, 4, 3, 2), (1, -6, 5, 1), (7, -2, 2, 3), (9, 4, 4, 3), (5, 3, 1, 7)):
            closed.append((f"scaled_double_j{j}_{a}_{b}_{c_}_{d}",
                           [((F(3),), 1), ((F(-b), F(a * 2 ** j)), 2), ((F(d), F(0), F(c_ * 4 ** j)), 1)]))
    near: List[Tuple[str, Sequence[float]]] = []
    for k in (40, 50, 60, 70, 80, 90, 100, 110, 120):
        for s_ in (1.0, -1.0):
            e = s_ * 2.0 ** -k
            tag = "p" if s_ > 0 else "m"
            near.append((f"P4_{tag}{k}", [e, 0.0, 1.0, -4.0, 4.0]))                # x^2 (2x - 1)^2 + e
            near.append((f"P4x3_{tag}{k}", [3.0 * e, 0.0, 3.0, -12.0, 12.0]))
            near.append((f"far_double_{tag}{k}", [e, 0.0, 6.0, -5.0, 1.0]))         # x^2 (x - 2)(x - 3) + e
            near.append((f"pair_double_{tag}{k}", [e, 0.0, 5.0, -4.0, 1.0]))        # x^2 (x^2 - 4x + 5) + e
    _write_shard_audit(
        out_dir,
        "quartic_audit_v6_real_counts",
        sqfree=near,
        closed=closed,
        bits=640,
        newton_polygon=True,
        meta={
            "summary": f"{len(near) + len(closed)} real quartics with an exactly known number of real roots: triple and fourfold rational roots such as (3x - 2)^3 (4x - 3), a double root beside a complex pair, also with x scaled by up to 2^250, and quartics 2^-k above or below one with a double root, such as the strictly positive 4x^4 - 4x^3 + x^2 + 2^-100; 640-bit oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["multiple_roots", "real_root_count", "root_separation"],
            "domain_tags": ["multiplicity"],
            "tags": ["quartic", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 4,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0},
        },
    )
    # -- [0, 1]: roots from 2^-36 to 2^-10 below a dominant x^4 --
    rng = np.random.default_rng(20261222)
    small: List[Tuple[str, List[float]]] = [(f"x4_m2k{k}", [-(2.0 ** -k), 0.0, 0.0, 0.0, 1.0]) for k in range(60, 141)]
    while len(small) < 81 + 200:
        e = [int(rng.integers(-60, 6)) for _ in range(4)] + [int(rng.integers(40, 61))]
        m = 1.0 + np.floor(rng.random(5) * 2.0 ** 20) * 2.0 ** -20                   # exact in binary32
        s = rng.choice([-1.0, 1.0], 5)
        if min((e[0] - e[k]) / k for k in range(1, 5)) < -36.0:                      # a root near 0, on the endpoint
            continue
        small.append((f"dominant_{len(small) - 81:03d}", [float(s[k] * m[k]) * 2.0 ** e[k] for k in range(5)]))
    _write_shard_audit(
        out_dir,
        "gfx_audit_v6_small_roots_d04",
        sqfree=small,
        closed=[],
        newton_polygon=True,
        meta={
            "summary": f"{len(small)} real quartics for [0, 1] interval and first-contact solvers: x^4 - 2^-k for k from 60 to 140, and random quartics whose leading coefficient is 2^35 to 2^120 times the others. A bracketed Newton iteration with a fixed step limit stopped up to 2e-8 away from their small, well-conditioned roots in FP64 and 2e-4 in FP32",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["contact_detection", "fp32_precision_parity", "scaling"],
            "domain_tags": ["contact_detection", "scaling"],
            "tags": ["graphics", "quartic", "real", "curated", "regression", "fp32"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-12},
        },
    )
    # -- degree 16: a cluster beside simple roots, on which a batch solver lost one --
    clusters = [  # a over 4, multiplicity m, numerators k over 500
        "-1^7 -657 -607 242 -526 531 -568 -379 47 -407", "-1^7 -440 -281 259 -369 -589 402 -541 91 321",
        "1^7 -390 -635 -775 -830 -366 -980 814 -204 -313", "2^7 -107 -346 -504 488 -830 -751 -381 -548 -858",
        "2^7 725 408 821 -278 -949 -464 -152 880 -186", "3^7 -958 -230 739 147 785 -136 -107 -435 -841",
        "4^7 -970 -485 -237 732 -622 344 -460 652 -355", "6^7 961 -198 -293 924 -130 -511 -789 902 -935", "-5^8 -343 -299 912 -322 -201 118 -420 78",
        "-1^8 485 -876 549 696 31 866 951 507", "-1^8 239 363 783 333 214 -893 913 490", "1^8 553 -319 736 -566 -848 -435 422 -732",
        "1^8 -297 325 390 -613 -588 -696 -557 -32", "1^8 -271 -30 375 333 973 847 472 549", "1^8 -201 -124 -296 501 -236 921 -518 -912",
        "2^8 706 834 -609 947 93 -67 927 480", "2^8 451 -640 -176 540 -902 -972 -995 22", "2^8 -918 -413 773 440 -137 419 719 793",
        "2^8 -23 929 823 -488 409 -235 957 706", "2^8 4 855 723 -68 811 -744 589 -949", "2^8 -262 -588 -929 -529 827 -157 970 -124",
        "3^8 -866 -417 149 -99 186 -206 -835 618", "3^8 -753 -399 -949 -901 -992 -600 -550 697", "3^8 830 -829 929 -511 -67 -296 -874 -119",
        "4^8 -779 836 924 -164 -424 271 106 763", "5^8 -836 -370 -410 28 -270 -518 253 -773", "5^8 354 -714 -617 866 -364 -817 -736 -285",
        "5^8 916 878 -524 -85 -696 -323 -853 -380", "5^8 19 116 -418 -716 -374 209 254 -932", "6^8 104 369 -378 973 288 28 -957 -141",
        "6^8 453 524 -751 136 -828 312 -782 -859", "-7^9 154 846 510 337 -376 -59 -493", "-2^9 795 309 18 650 -937 -586 -643",
        "-2^9 563 -624 -721 726 -574 338 -53", "-2^9 -491 -73 591 -642 826 -997 742", "-1^9 730 238 984 645 625 778 -768",
        "2^9 567 -697 -766 521 462 -480 73", "2^9 -506 478 -393 -61 -140 824 889", "2^9 -136 -898 -45 835 -191 510 924",
        "2^9 457 911 -142 -844 885 -451 -395", "2^9 853 777 -283 614 556 -991 -776", "2^9 -775 972 6 -509 -687 -238 -829",
        "2^9 -409 422 88 -109 -272 -218 -143", "2^9 -744 744 -111 533 -13 613 -811", "3^9 -453 -743 147 -608 -362 -156 -411",
        "3^9 -150 -486 -409 -292 840 566 -885", "4^9 935 220 891 -684 -768 -887 -633", "4^9 -54 286 -232 -903 657 752 -965",
        "4^9 -874 212 -690 853 -612 -40 -935", "4^9 -158 231 -385 211 -563 -623 -436", "4^9 -773 56 -470 -895 10 -622 -843",
        "4^9 -678 32 316 897 -594 -409 -994", "5^9 48 -446 -743 440 -862 193 -721", "6^9 421 -63 526 -178 391 320 -661",
        "-7^10 831 -260 516 -373 479 -676", "-7^10 528 -178 414 -587 53 97", "-3^10 -909 -111 520 575 191 -642", "-2^10 -746 -982 536 984 -503 395",
        "-1^10 -297 636 200 268 -424 -760", "1^10 -583 793 -174 -960 991 528", "1^10 551 986 -50 -939 388 -210", "2^10 -310 451 619 -524 -82 3",
        "2^10 -347 -57 636 -608 870 979", "2^10 548 568 -685 -879 424 780", "2^10 629 -924 -110 671 -200 -228", "2^10 -618 -507 469 -593 -376 -638",
        "2^10 -361 -636 599 633 -525 5", "3^10 -24 631 210 600 -814 740", "3^10 925 -139 615 871 802 -566", "4^10 -426 -669 -517 -255 -839 -607",
        "4^10 961 -6 341 201 -34 793", "4^10 -674 -319 -196 654 -944 -562", "5^10 51 223 -304 -248 -933 -72", "5^10 -590 -647 -996 939 -916 -181",
        "5^10 -918 -785 -364 -619 -439 -999", "7^10 -294 77 -32 -110 427 -616", "-5^11 -62 921 766 459 584", "-4^11 -333 422 456 -254 157",
        "-3^11 138 -755 466 952 -172", "-2^11 -656 491 175 -703 -550", "-1^11 -738 406 -843 -871 880", "1^11 572 -654 444 -136 908",
        "1^11 -359 -268 -167 -463 -217", "2^11 -72 -633 -3 451 -797", "2^11 759 601 -280 -521 928", "2^11 -796 402 -2 548 -193",
        "2^11 -632 -280 -965 -552 543", "2^11 515 620 -74 -23 -997", "2^11 -207 -285 -123 850 409", "3^11 -258 -910 1 -861 753",
        "3^11 -310 -952 -157 -652 -783", "3^11 -162 806 -99 -43 883", "4^11 -41 823 -127 212 890", "4^11 -433 -320 134 -57 -362",
        "4^11 206 -252 789 -349 -808", "5^11 -838 -568 453 -262 850", "5^11 -128 -606 958 -520 876", "6^11 78 -614 301 462 -159",
        "-1^12 -431 773 137 644", "1^12 -339 -889 -623 -688", "2^12 626 -636 -15 755", "2^12 435 -184 -832 4", "2^12 598 -854 -799 -314",
        "2^12 832 -19 -924 666", "2^12 -805 -732 -859 903", "3^12 -589 -896 -37 636", "3^12 -139 -886 -851 216", "4^12 892 -95 113 -1",
        "4^12 -760 254 -861 -250", "5^12 418 333 -170 -648", "5^12 -218 -899 -105 29", "5^12 25 -779 -284 -54", "5^12 857 -61 44 -638",
        "5^12 994 -480 -618 -133", "6^12 505 407 -629 -57", "6^12 -227 -516 -972 -24", "6^12 -857 292 -37 489", "7^12 -926 486 346 -61",
        "7^12 613 -220 -433 -78", "7^12 -750 521 -168 -672",
    ]
    rounded: List[Tuple[str, Sequence[float]]] = []
    for i, line in enumerate(clusters):
        head, *ks = line.split()
        a, m = (int(v) for v in head.split("^"))
        c = [F(1)]
        for root in [F(a, 4)] * m + [F(int(k), 500) for k in ks]:
            c = [(c[j - 1] if j > 0 else F(0)) - (root * c[j] if j < len(c) else F(0)) for j in range(len(c) + 1)]
        rounded.append((f"a{a}e{m}_{i:03d}", [float(x) for x in c]))
    _write_shard_audit(
        out_dir,
        "poly_audit_v6_beside_cluster_d16",
        sqfree=rounded,
        closed=[],
        meta={
            "summary": f"{len(rounded)} real polynomials (x - a/4)^m prod (x - k/500) of degree 16, m from 7 to 12, with coefficients rounded to binary64. One Ehrlich-Aberth approximation too many settled in the cluster, and a simple, well-conditioned root more than 0.3 away was missing from a batch result with rounding-level residuals",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["lost_roots", "ehrlich_aberth_convergence", "root_clusters"],
            "domain_tags": ["multiplicity"],
            "tags": ["general_poly", "real", "curated", "regression", "multiplicity"],
            "recommended_for": ["targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-13, "max_fwd_err": 0.2},
        },
    )


def gen_v9_audit_v7_cases(out_dir: Path) -> None:
    """Quartics and cubics of the seventh round of an external audit.

    quartic_audit_v7_real_counts: products of rational factors plus a constant
    2^-k that decides how many roots are real.  x (x - 1)^3 + 2^-60 has two real
    roots and came back with four, x^2 (3x - 1)^2 + 2^-k has none and came back
    with two.  k stops at 180 for a triple root and at 120 for a double one:
    the certification reads a pair with |Im| <= 1e-20 as real.

    quartic_audit_v7_zero_root: quartics with c_0 = 0.  The deflated cubic
    x^3 + 2^k x^2 + 2^-k x - 2^k lost its roots 1 and -1 from k = 54.

    quartic_audit_v7_extreme_scales: close roots with coefficients up to
    2^+-1000.  At 2^503 x^4 - ... + 2^-502 one root of a triple one was paired
    with the root next to 0.  The close roots here are large, so that their
    imaginary parts stay above the 1e-20 of the certification.

    poly_audit_v7_close_roots_d03: cubics with two or three close roots, on
    which a batch solver returned a wrong number of real roots."""
    F = Fraction

    near: List[Tuple[str, Sequence[float]]] = []
    shapes: List[Tuple[str, Sequence[Tuple[int, int, int]]]] = [                  # (p, q, m): (p x - q)^m
        ("T1", [(1, 0, 1), (1, 1, 3)]), ("T3", [(1, 0, 1), (3, 2, 3)]), ("T7", [(1, 0, 1), (7, -5, 3)]),
        ("U3", [(1, 0, 2), (3, 1, 2)]), ("U5", [(1, 0, 2), (5, -7, 2)]), ("V1", [(1, 0, 2), (1, 1, 1), (2, -3, 1)]),
        ("W7", [(1, 0, 1), (7, 5, 2), (3, 4, 1)]), ("W3", [(1, 0, 1), (3, -2, 2), (1, 5, 1)]),
    ]
    for nm, fac in shapes:
        c = [F(1)]
        for p, q, m in fac:
            for _ in range(m):
                c = [(p * c[j - 1] if j > 0 else F(0)) - (q * c[j] if j < len(c) else F(0)) for j in range(len(c) + 1)]
        for k in range(20, 181 if max(f[2] for f in fac) == 3 else 121, 10):
            for sg in (1.0, -1.0):
                near.append((f"{nm}_{'p' if sg > 0 else 'm'}{k}", [sg * 2.0 ** -k] + [float(x) for x in c[1:]]))
    _write_shard_audit(
        out_dir,
        "quartic_audit_v7_real_counts",
        sqfree=near,
        closed=[],
        bits=640,
        newton_polygon=True,
        meta={
            "summary": f"{len(near)} real quartics x^a prod (p x - q)^m + 2^-k and - 2^-k, k from 20 to 180, with exact coefficients: the constant term decides how many of the close roots are real. x (x - 1)^3 + 2^-60 has two real roots and x^2 (3x - 1)^2 + 2^-120 has none; 640-bit oracle roots with an exact Sturm count.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["multiple_roots", "real_root_count", "root_separation"],
            "domain_tags": ["multiplicity"],
            "tags": ["quartic", "real", "curated", "regression", "multiplicity"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0},
        },
    )

    zero: List[Tuple[str, Sequence[float]]] = []
    for k in list(range(50, 70, 2)) + list(range(80, 501, 60)):
        B = 2.0 ** k
        for lead in (1.0, 3.0, -(2.0 ** -40)):
            for sg in (1.0, -1.0):
                zero.append((f"X{k}_{lead:g}_{'p' if sg > 0 else 'm'}", [0.0, -lead * sg * B, lead / B, lead * sg * B, lead]))
    rng = np.random.default_rng(20261223)
    while len(zero) < 108 + 200:                                                 # x times a random wide cubic
        e = rng.integers(-300, 301, 4)
        m = rng.uniform(1.0, 2.0, 4) * rng.choice([-1.0, 1.0], 4)
        zero.append((f"wide_{len(zero) - 108:03d}", [0.0] + [float(m[j]) * 2.0 ** int(e[j]) for j in range(4)]))
    _write_shard_audit(
        out_dir,
        "quartic_audit_v7_zero_root",
        sqfree=zero,
        closed=[],
        newton_polygon=True,
        meta={
            "summary": f"{len(zero)} real quartics with an exact root 0: x (x^3 + 2^k x^2 + 2^-k x - 2^k) and multiples, whose roots 1 and -1 a deflation solver lost from k = 54, and x times 200 cubics with random exponents up to +-300; 320-bit oracle roots with an exact Sturm count.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["lost_roots", "extreme_scaling", "real_root_count"],
            "domain_tags": ["scaling"],
            "tags": ["quartic", "real", "curated", "regression", "scaling"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-12, "min_nreal_match_rate": 1.0},
        },
    )

    lost = [  # ascending coefficients on which a wrong number of real roots came out
        "0x0p+0 -0x1p+919 -0x1p+857 -0x1.c000000000000p+660 -0x1.8800000000000p+462",
        "0x0p+0 0x1p+670 0x1.8800000000000p+473 0x1.5000000000000p+161 0x1.2000000000000p-153",
        "-0x1p+430 0x0p+0 0x1p+452 -0x1.c000000000000p-1 0x1.8800000000000p-455",
        "0x0p+0 0x1p+72 0x1.2000000000000p+298 0x1.5000000000000p+100 0x1.8800000000000p-100",
        "-0x1p+958 0x0p+0 0x1.9000000000000p+1003 0x1.1800000000000p+550 0x1.8800000000000p+94",
        "0x0p+0 -0x1p-190 0x1.4400000000000p-14 -0x1.f800000000000p-384 0x1.8800000000000p-755",
        "0x0p+0 0x1p+257 0x1.8800000000000p+31 0x1.f800000000000p-345 0x1.4400000000000p-722",
        "0x0p+0 0x1p+721 0x1.8800000000000p+540 0x1.5000000000000p+233 0x1.2000000000000p-76",
        "0x0p+0 -0x1p+213 0x1.4400000000000p+164 -0x1.6800000000000p-25 0x1.9000000000000p-216",
        "0x0p+0 0x1p+735 -0x1p+659 0x1.8000000000000p+410 -0x1.2000000000000p+160",
        "0x0p+0 0x1p+841 0x1.2000000000000p+672 0x1.5000000000000p+434 0x1.8800000000000p+194",
        "0x0p+0 -0x1p-318 -0x1p-317 -0x1.8000000000000p-522 -0x1.2000000000000p-728",
        "-0x1p+454 0x0p+0 0x1p+467 0x1.2000000000000p+0 0x1.4400000000000p-469",
        "-0x1p+446 0x0p+0 0x1p+402 0x1.c000000000000p-43 0x1.8800000000000p-489",
        "0x0p+0 0x1.b000000000001p+366 0x1.4400000000000p+124 0x1.6800000000000p-121 0x1.c000000000000p-368",
        "0x0p+0 0x1p+268 0x1.4400000000000p+160 0x1.f800000000000p-55 0x1.8800000000000p-271",
        "0x0p+0 -0x1p+203 0x1.8800000000000p+42 -0x1.5000000000000p-178 0x1.2000000000000p-400",
        "0x0p+0 0x1p+228 0x1.2000000000000p+92 0x1.b000000000000p-141 0x1.4400000000000p-375",
        "-0x1p+732 0x0p+0 0x1p+846 -0x1.2000000000000p+401 0x1.4400000000000p-46",
        "0x0p+0 -0x1p+355 0x1.4400000000000p+205 -0x1.f800000000000p-17 0x1.8800000000000p-240",
        "-0x1p+480 0x0p+0 0x1p+433 -0x1.8000000000000p-24 0x1.2000000000000p-482",
        "-0x1p+466 0x0p+0 0x1.8800000000000p+452 -0x1.f800000000000p-15 0x1.4400000000000p-483",
        "0x0p+0 0x1p+282 0x1.2000000000000p+127 0x1.e000000000000p-122 0x1.9000000000000p-372",
        "0x0p+0 0x1p+429 0x1.8800000000000p+282 0x1.f800000000000p-74 0x1.4400000000000p-431",
        "-0x1p+979 0x0p+0 0x1p+949 0x1.8000000000000p+479 0x1.2000000000000p+8",
        "0x0p+0 0x1.9500000000000p+775 -0x1.1940000000000p+487 0x1.0400000000000p+197 -0x1.3ffffffffffffp-95",
        "0x0p+0 -0x1p+456 -0x1.8800000000000p+223 -0x1.5000000000000p-163 -0x1.2000000000000p-551",
        "0x0p+0 -0x1p+204 -0x1.2000000000000p+205 -0x1.5000000000000p+0 -0x1.8800000000000p-207",
        "-0x1p+454 0x0p+0 0x1.9000000000000p+482 0x1.e000000000000p-1 0x1.2000000000000p-485",
        "0x0p+0 0x1p+116 0x1.2000000000000p-37 0x1.e000000000000p-273 0x1.9000000000000p-510",
        "0x0p+0 -0x1p+210 0x1.9000000000000p+374 -0x1.e000000000000p-65 0x1.2000000000000p-505",
        "0x0p+0 0x1p-38 -0x1.8800000000000p-73 0x1.5000000000000p-303 -0x1.2000000000000p-535",
        "0x0p+0 0x1p-341 0x1.8800000000000p-471 0x1.5000000000000p-704 0x1.2000000000000p-939",
        "0x0p+0 -0x1p+241 -0x1.4400000000000p+204 -0x1.f800000000000p-19 -0x1.8800000000000p-243",
        "0x0p+0 0x1p+56 0x1p-38 0x1.8000000000000p-251 0x1.2000000000000p-465",
        "0x0p+0 -0x1p+202 0x1.8800000000000p+210 -0x1.5000000000000p+0 0x1.2000000000000p-212",
        "0x0p+0 -0x1p+523 0x1p+533 -0x1.2000000000000p+320 0x1.4400000000000p+105",
        "-0x1p+533 0x0p+0 0x1.8800000000000p+525 -0x1.f800000000000p+69 0x1.4400000000000p-388",
        "-0x1p+440 0x0p+0 0x1.9000000000000p+478 0x1.e000000000000p-1 0x1.2000000000000p-481",
        "0x0p+0 0x1p+374 0x1.8800000000000p+236 0x1.8800000000000p-69 0x1.8800000000000p-376",
        "0x0p+0 -0x1p+319 0x1.9000000000000p+201 -0x1.1800000000000p-14 0x1.8800000000000p-232",
    ]
    far: List[Tuple[str, Sequence[float]]] = [(f"count_{i:03d}", [float.fromhex(t) for t in line.split()]) for i, line in enumerate(lost)]
    for nm, fac in shapes[:7]:                                                   # 2^g P(2^-h x), the largest coefficient near 2^1000 or the smallest near 2^-1000
        c = [F(1)]
        for p, q, m in fac:
            for _ in range(m):
                c = [(p * c[j - 1] if j > 0 else F(0)) - (q * c[j] if j < len(c) else F(0)) for j in range(len(c) + 1)]
        for h, k in ((60, 98), (100, 98), (140, 110), (180, 120), (200, 90), (226, 98)):
            for sg in (1.0, -1.0):
                e = [-k] + [math.frexp(float(c[j]))[1] - h * j for j in range(1, 5) if c[j] != 0]
                g = 1000 - max(e) if sg > 0 else -1000 - min(e)
                far.append((f"{nm}_h{h}_{'p' if sg > 0 else 'm'}{k}", [math.ldexp(sg, g - k)] + [math.ldexp(float(c[j]), g - h * j) for j in range(1, 5)]))
    _write_shard_audit(
        out_dir,
        "quartic_audit_v7_extreme_scales",
        sqfree=far,
        closed=[],
        bits=1280,
        newton_polygon=True,
        meta={
            "summary": f"{len(far)} real quartics with close roots and exponents up to +-1000: {len(lost)} on which a solver returned a wrong number of real roots, and {len(far) - len(lost)} of the form 2^g P(2^-h x) with P = x^a prod (p x - q)^m +- 2^-k; 1280-bit oracle roots with an exact Sturm count.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["extreme_scaling", "multiple_roots", "real_root_count"],
            "domain_tags": ["scaling", "multiplicity"],
            "tags": ["quartic", "real", "curated", "regression", "scaling", "multiplicity"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-12, "min_nreal_match_rate": 1.0},
        },
    )

    reported = [  # ascending coefficients on which the real-root count was wrong
        "-0x1.eb03a281237e8p+2 0x1.756f1fee5bc87p+3 -0x1.7aae21003ab23p+2 0x1.0000000000000p+0",
        "-0x1.fd72a15db7983p+2 0x1.7eb90b0c35d1bp+3 -0x1.7f5c62aae142ep+2 0x1.0000000000000p+0",
        "0x1.acadb80adebbcp+0 0x1.0ebf0a1f51617p+2 0x1.c7ff30f1c734dp+1 0x1.0000000000000p+0",
        "-0x1.15fa367ca111ap-5 0x1.41fbe4af731c3p-2 -0x1.f146b90d152ccp-1 0x1.0000000000000p+0",
        "-0x1.291dce241ca18p+7 0x1.50994084c559bp+6 -0x1.fc6fc3b8375f1p+3 0x1.0000000000000p+0",
        "-0x1.fffa76b7ca0d3p-1 0x1.affce2c61a5ebp+4 -0x1.e5fe3f8eb6bc1p+7 0x1.6c80000000000p+9",
        "-0x1.6953c1caa972dp-2 0x1.7f7f29c8526c5p+0 -0x1.0f59dc01bfd0dp+1 0x1.0000000000000p+0",
        "-0x1.7e2564700a864p+3 0x1.f58fbd1ab05f4p+3 -0x1.b6dc9996bf70ap+2 0x1.0000000000000p+0",
        "-0x1.f3ff1fccb1e29p+6 0x1.517f9b1c2a6edp+9 -0x1.2fbfd2997f9bap+10 0x1.6c80000000000p+9",
        "-0x1.bab2e8830b141p+1 0x1.b71a7bd92b712p+2 -0x1.225bb0927e857p+2 0x1.0000000000000p+0",
        "0x1.ffff52ccc0af8p-1 0x1.7fffa96664734p+1 0x1.7fffd4b334476p+1 0x1.0000000000000p+0",
        "0x1.18bfb423dac84p+15 0x1.985dc5f3bd967p+14 0x1.8bfeeb9cbb3c6p+12 0x1.0000000000000p+9",
        "0x1.6c9b77667405cp+8 0x1.32388c5313b32p+7 0x1.56e98a44c406dp+4 0x1.0000000000000p+0",
        "-0x1.b1bfd2367b60dp-6 0x1.10e08a702922dp-2 -0x1.c9c9a9dc6d571p-1 0x1.0000000000000p+0",
        "-0x1.000090d7ae4edp+9 0x1.800090d7afa7bp+7 -0x1.8000486bd8804p+4 0x1.0000000000000p+0",
        "-0x1.b002b0914356ep+7 0x1.b001cb0b6cfeap+6 -0x1.20009903c7ebap+4 0x1.0000000000000p+0",
        "-0x1.e840e34b0ec08p+1 0x1.d4bb72bcaf53ep+2 -0x1.2bfe8b1cca932p+2 0x1.0000000000000p+0",
        "0x1.9212af1d658ddp-6 0x1.036cb391f4d5ap-2 0x1.be5c67b5280ecp-1 0x1.0000000000000p+0",
        "0x1.0001751fe7f0cp+3 0x1.e001d2826b558p+5 0x1.2c0091d10c9dep+7 0x1.f400000000000p+6",
        "0x1.6330466760f62p+7 0x1.7b240e6964d26p+6 0x1.0dce396cccb96p+4 0x1.0000000000000p+0",
        "0x1.f400712bbca25p+6 0x1.0680279c721bep+9 0x1.6f801bba8c6afp+9 0x1.5700000000000p+8",
        "-0x1.82c6bced765fep+2 0x1.3e82d415a6145p+3 -0x1.5db9d819df33cp+2 0x1.0000000000000p+0",
        "0x1.61699aee86ebcp+1 0x1.79e03b777af52p+2 0x1.0d5ae85c11836p+2 0x1.0000000000000p+0",
        "-0x1.6c8140c377169p+9 0x1.e6011d1f76c49p+7 -0x1.b0007eb89fa8fp+4 0x1.0000000000000p+0",
        "0x1.e855ff2d84136p+1 0x1.d4c8f53283228p+2 0x1.2c02ddcfbc5e6p+2 0x1.0000000000000p+0",
        "0x1.18ce837ddbc6cp+5 0x1.014a3cb3ad7eep+5 0x1.3a52da98019b2p+3 0x1.0000000000000p+0",
        "-0x1.a697916f18075p-6 0x1.0c2d68bae5e87p-2 -0x1.c5d412cac6a2ep-1 0x1.0000000000000p+0",
        "0x1.fffe460693e20p+8 0x1.1fff5a426256fp+9 0x1.afff83b1b9eadp+7 0x1.b000000000000p+4",
    ]
    cub: List[Tuple[str, Sequence[float]]] = [(f"count_{i:03d}", [float.fromhex(t) for t in line.split()]) for i, line in enumerate(reported)]
    triple: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    for q in (1, 2, 4, 16, 3, 5, 7, 9):
        for p in (1, -2, 5, 13, 35, -67):
            if math.gcd(p, q) == 1:
                triple.append((f"triple_{p}_{q}", [((F(-p), F(q)), 3)]))
                triple.append((f"double_{p}_{q}", [((F(-p), F(q)), 2), ((F(-p - q), F(q)), 1)]))
    _write_shard_audit(
        out_dir,
        "poly_audit_v7_close_roots_d03",
        sqfree=cub,
        closed=triple,
        bits=640,
        newton_polygon=True,
        meta={
            "summary": f"{len(cub) + len(triple)} real cubics: {len(cub)} with close roots, on which a batch solver returned a wrong number of real roots, and {len(triple)} with an exact triple or double rational root; 640-bit oracle roots with an exact Sturm count.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["multiple_roots", "real_root_count", "root_separation"],
            "domain_tags": ["multiplicity"],
            "tags": ["general_poly", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 3,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-12, "min_nreal_match_rate": 1.0},
        },
    )


def _poly_trim(a: List[Fraction]) -> List[Fraction]:
    while len(a) > 1 and a[-1] == 0:
        a = a[:-1]
    return a


def _poly_divmod(a: List[Fraction], b: List[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    """Quotient and remainder of ascending rational polynomials."""
    a, b = _poly_trim(list(a)), _poly_trim(list(b))
    q = [Fraction(0)] * max(1, len(a) - len(b) + 1)
    while len(a) >= len(b) and any(x != 0 for x in a):
        t, s = a[-1] / b[-1], len(a) - len(b)
        q[s] = t
        for j, v in enumerate(b):
            a[s + j] -= t * v
        a = _poly_trim(a[:-1]) if len(a) > 1 else [Fraction(0)]
    return _poly_trim(q), a


def _poly_gcd(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
    a, b = _poly_trim(list(a)), _poly_trim(list(b))
    while any(x != 0 for x in b):
        a, b = b, _poly_divmod(a, b)[1]
    return [x / a[-1] for x in a]


def _square_free_factors(c: Sequence[Fraction]) -> List[Tuple[List[Fraction], int]]:
    """Yun's square-free factors of the ascending rational polynomial c, as
    (factor, multiplicity) with monic factors, and the leading coefficient
    as a constant factor.  Their product is c exactly."""
    c = _poly_trim([Fraction(x) for x in c])
    lc = c[-1]
    f = [x / lc for x in c]
    d = lambda p: _poly_trim([k * p[k] for k in range(1, len(p))] or [Fraction(0)])
    sub = lambda p, q: _poly_trim([(p[k] if k < len(p) else 0) - (q[k] if k < len(q) else 0) for k in range(max(len(p), len(q)))])
    g = _poly_gcd(f, d(f))
    b, cc = _poly_divmod(f, g)[0], _poly_divmod(d(f), g)[0]
    dd, i, out = sub(cc, d(b)), 1, [([lc], 1)]
    while len(b) > 1:
        a = _poly_gcd(b, dd)
        if len(a) > 1:
            out.append((a, i))
        b, cc = _poly_divmod(b, a)[0], _poly_divmod(dd, a)[0]
        dd, i = sub(cc, d(b)), i + 1
    return out


def gen_v9_audit_v8_cases(out_dir: Path) -> None:
    """Polynomials of the eighth round of an external audit.

    quartic_audit_v8_multiple_roots: quartics whose stored coefficients have
    an exact multiple root.  (3x - 1)^2 (128x - 43)^2 gave no root from a
    real-only path, (x - 1)^2 ((x - 1)^2 - 2^-42) gave 1 four times, and
    x (x - 1) (x - 1 - 2^-20)^2 gave three equal roots.

    poly_audit_v8_large_cubics_d03: x^3 + 2^k x^2 + 2^k x + 1 and its mirror.
    From k = 168 the closed form of a batch solver overflowed and lost -1.

    poly_audit_v8_close_roots_dNN, one shard per degree 5, 6, 8, 10, 15 and
    16, with the families of the audit's grid that have that degree:
    - a cluster (bx - 1)^m split by +-2^-k, x (bx - 1)^m + s 2^-k or
      (bx - 1)^m (x^(m+2) + 2) + s 2^-k x^(m+1), with k < 50 m.  The sign
      decides how many of the close roots are real;
    - an exact double root 1/b beside the simple root (1 + 2^-k)/b, times
      x^l + 2, and (bx - 1)^n, each exact and with the constant term moved
      by one ulp either way.
    The batch real-only solvers take one degree per shard.  On this grid a
    real-only solver returned a wrong number of real roots for 449 of 1,923
    polynomials of degree 5 to 32."""
    F = Fraction

    def lin(p: int, q: int, sh: int) -> Tuple[Fraction, Fraction]:              # p x - q 2^sh, ascending
        return (-F(q) * F(2) ** sh, F(p))

    quart: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    patterns: List[Tuple[str, List[Tuple[int, int, int]], Tuple[int, int] | None]] = [
        ("Q384", [(3, 1, 2), (128, 43, 2)], None), ("t3_2_4_3", [(3, 2, 3), (4, 3, 1)], None),
        ("t4_3_3_m2", [(4, 3, 3), (3, -2, 1)], None), ("q2_1", [(2, 1, 4)], None),
        ("d1_d3", [(1, 1, 2), (1, 3, 2)], None), ("d1_dm3", [(1, 1, 2), (1, -3, 2)], None),
        ("d1_x2p1", [(1, 1, 2)], (0, 1)), ("d3_2_x2m2xp5", [(3, 2, 2)], (-2, 5)),
        ("d5_3_s4_s7m2", [(5, 3, 2), (1, 4, 1), (7, -2, 1)], None), ("d7_5_s0_s3_4", [(7, 5, 2), (1, 0, 1), (3, 4, 1)], None),
        ("d0_d3_1", [(1, 0, 2), (3, 1, 2)], None), ("t1_s0", [(1, 1, 3), (1, 0, 1)], None),
    ]
    for sh in (0, -250, -40, 40, 250):
        for nm, fac, quad in patterns:
            fs: List[Tuple[Sequence[Fraction], int]] = [(lin(p, q, sh), m) for p, q, m in fac]
            if quad:
                fs.append(((F(quad[1]) * F(2) ** (2 * sh), F(quad[0]) * F(2) ** sh, F(1)), 1))
            quart.append((f"{nm}_sh{sh}", fs))
    for k in range(6, 26):
        h = F(1, 2 ** k)
        for s in (1, -1):
            sg = "p" if s > 0 else "m"
            quart.append((f"Q{k}{sg}", [((F(-s), F(1)), 2), ((F(-s) - h, F(1)), 1), ((F(-s) + h, F(1)), 1)]))
            quart.append((f"C{k}{sg}", [((F(0), F(1)), 1), ((F(-s), F(1)), 1), ((-s * (1 + h), F(1)), 2)]))
    reported = [  # descending coefficients with an exact multiple root and a wrong real-root count
        "0x1.0000000000000p+0 -0x1.0000005000000p+2 0x1.800000f000002p+2 -0x1.000000f000004p+2 0x1.0000014000008p+0",
        "0x1.2c20000000000p+11 -0x1.56fffffaa4000p+10 0x1.25fffff6d0000p+8 -0x1.bfffffeb00000p+4 0x1.ffffffe000000p-1",
        "0x1.2c20000000000p+11 -0x1.5700000000000p+10 0x1.25ff3c0000000p+8 -0x1.bffc800000000p+4 0x1.fff8000000000p-1",
        "0x1.2c20000000000p+11 -0x1.5700000000000p+10 0x1.25fff3c000000p+8 -0x1.bfffc80000000p+4 0x1.ffff800000000p-1",
        "0x1.2c20000000000p+11 -0x1.570000055c000p+10 0x1.2600000930000p+8 -0x1.c000001500000p+4 0x1.0000001000000p+0",
        "0x1.2c20000000000p+11 -0x1.570002ae00000p+10 0x1.2600049800031p+8 -0x1.c0000a80000e0p+4 0x1.0000080000100p+0",
        "0x1.2c20000000000p+11 -0x1.570006b300000p+10 0x1.26000b7c00188p+8 -0x1.c0001a4000700p+4 0x1.0000140000800p+0",
        "0x1.2c20000000000p+11 -0x1.5700080a00000p+10 0x1.26000dc80021bp+8 -0x1.c0001f80009a0p+4 0x1.0000180000b00p+0",
        "0x1.2c20000000000p+11 -0x1.57000ab800000p+10 0x1.2600126000310p+8 -0x1.c0002a0000e00p+4 0x1.0000200001000p+0",
        "0x1.2c20000000000p+11 -0x1.57000ab800000p+10 0x1.26001260003d4p+8 -0x1.c0002a0001180p+4 0x1.0000200001400p+0",
        "0x1.2c20000000000p+11 -0x1.57000d6600000p+10 0x1.260016f800620p+8 -0x1.c000348001c00p+4 0x1.0000280002000p+0",
        "0x1.2c20000000000p+11 -0x1.5700101400000p+10 0x1.26001b900086cp+8 -0x1.c0003f0002680p+4 0x1.0000300002c00p+0",
        "0x1.2c20000000000p+11 -0x1.5700202800000p+10 0x1.26003720021b0p+8 -0x1.c0007e0009a00p+4 0x1.000060000b000p+0",
        "0x1.2c20000000000p+11 -0x1.57002ae000000p+10 0x1.2600498003100p+8 -0x1.c000a8000e000p+4 0x1.0000800010000p+0",
        "0x1.2c20000000000p+11 -0x1.5700405000000p+10 0x1.26006e40086c0p+8 -0x1.c000fc0026800p+4 0x1.0000c0002c000p+0",
        "0x1.2c20000000000p+11 -0x1.570055c000000p+10 0x1.260093000c400p+8 -0x1.c001500038000p+4 0x1.0001000040000p+0",
        "0x1.2c20000000000p+11 -0x1.570055c000000p+10 0x1.260093000f500p+8 -0x1.c001500046000p+4 0x1.0001000050000p+0",
        "0x1.2c20000000000p+11 -0x1.5702ae0000000p+10 0x1.2604980310000p+8 -0x1.c00a800e00000p+4 0x1.0008001000000p+0",
        "0x1.2c20000000000p+11 -0x1.57055c0000000p+10 0x1.2609300c40000p+8 -0x1.c015003800000p+4 0x1.0010004000000p+0",
        "0x1.2c20000000000p+11 -0x1.5710140000000p+10 0x1.261b9086c0000p+8 -0x1.c03f026805400p+4 0x1.003002c00c001p+0",
        "0x1.2c20000000000p+11 -0x1.5715700000000p+10 0x1.2624c0c400000p+8 -0x1.c054038000000p+4 0x1.0040040000000p+0",
        "0x1.2c20000000000p+11 -0x1.5857000000000p+10 0x1.284cf50000000p+8 -0x1.c54460e000000p+4 0x1.0405020000000p+0",
        "0x1.2c20000000000p+11 -0x1.59ae000000000p+10 0x1.2a9bd40000000p+8 -0x1.ca91870000000p+4 0x1.0814100000000p+0",
        "0x1.4400000000000p+6 -0x1.afca000000000p+6 0x1.af93ee0000000p+5 -0x1.7f6fd00c00000p+3 0x1.feff804000000p-1",
        "0x1.4400000000000p+6 -0x1.afe5000000000p+6 0x1.afc9fb8000000p+5 -0x1.7fb7f40180000p+3 0x1.ff7fe00800000p-1",
        "0x1.4400000000000p+6 -0x1.affffff280000p+6 0x1.afffffe500000p+5 -0x1.7fffffdc00000p+3 0x1.ffffffc000000p-1",
        "0x1.4400000000000p+6 -0x1.b000000000000p+6 0x1.affee00000000p+5 -0x1.7ffd000000000p+3 0x1.fff8000000000p-1",
        "0x1.4400000000000p+6 -0x1.b000000000000p+6 0x1.afffb80000000p+5 -0x1.7fff400000000p+3 0x1.fffe000000000p-1",
        "0x1.4400000000000p+6 -0x1.b00001b000000p+6 0x1.b000036000012p+5 -0x1.8000048000030p+3 0x1.0000040000040p+0",
        "0x1.4400000000000p+6 -0x1.b000036000000p+6 0x1.b00006c000048p+5 -0x1.80000900000c0p+3 0x1.0000080000100p+0",
        "0x1.4400000000000p+6 -0x1.b000036000000p+6 0x1.b00006c00005ap+5 -0x1.80000900000f0p+3 0x1.0000080000140p+0",
        "0x1.4400000000000p+6 -0x1.b000043800000p+6 0x1.b000087000090p+5 -0x1.80000b4000180p+3 0x1.00000a0000200p+0",
        "0x1.4400000000000p+6 -0x1.b000051000000p+6 0x1.b0000a20000c6p+5 -0x1.80000d8000210p+3 0x1.00000c00002c0p+0",
        "0x1.4400000000000p+6 -0x1.b00006c000000p+6 0x1.b0000d8000120p+5 -0x1.8000120000300p+3 0x1.0000100000400p+0",
        "0x1.4400000000000p+6 -0x1.b000087000000p+6 0x1.b00010e000240p+5 -0x1.8000168000600p+3 0x1.0000140000800p+0",
        "0x1.4400000000000p+6 -0x1.b0000a2000000p+6 0x1.b000144000318p+5 -0x1.80001b0000840p+3 0x1.0000180000b00p+0",
        "0x1.4400000000000p+6 -0x1.b0000d8000000p+6 0x1.b0001b0000480p+5 -0x1.8000240000c00p+3 0x1.0000200001000p+0",
        "0x1.4400000000000p+6 -0x1.b0001b0000000p+6 0x1.b000360001680p+5 -0x1.8000480003c00p+3 0x1.0000400005000p+0",
        "0x1.4400000000000p+6 -0x1.b000288000000p+6 0x1.b000510003180p+5 -0x1.80006c0008400p+3 0x1.000060000b000p+0",
        "0x1.4400000000000p+6 -0x1.b000438000000p+6 0x1.b000870009000p+5 -0x1.8000b40018000p+3 0x1.0000a00020000p+0",
        "0x1.4400000000000p+6 -0x1.b000510000000p+6 0x1.b000a2000c600p+5 -0x1.8000d80021000p+3 0x1.0000c0002c000p+0",
        "0x1.4400000000000p+6 -0x1.b0006c0000000p+6 0x1.b000d80012000p+5 -0x1.8001200030000p+3 0x1.0001000040000p+0",
        "0x1.4400000000000p+6 -0x1.b0006c0000000p+6 0x1.b000d80016800p+5 -0x1.800120003c000p+3 0x1.0001000050000p+0",
        "0x1.4400000000000p+6 -0x1.b000870000000p+6 0x1.b0010e0024000p+5 -0x1.8001680060000p+3 0x1.0001400080000p+0",
        "0x1.4400000000000p+6 -0x1.b000d80000000p+6 0x1.b001b00048000p+5 -0x1.80024000c0000p+3 0x1.0002000100000p+0",
        "0x1.4400000000000p+6 -0x1.b001b00000000p+6 0x1.b003600120000p+5 -0x1.8004800300000p+3 0x1.0004000400000p+0",
        "0x1.4400000000000p+6 -0x1.b003600000000p+6 0x1.b006c00480000p+5 -0x1.8009000c00000p+3 0x1.0008001000000p+0",
        "0x1.4400000000000p+6 -0x1.b006c00000000p+6 0x1.b00d801200000p+5 -0x1.8012003000000p+3 0x1.0010004000000p+0",
        "0x1.4400000000000p+6 -0x1.b014400000000p+6 0x1.b02880c600000p+5 -0x1.8036021004800p+3 0x1.003002c00c001p+0",
        "0x1.4400000000000p+6 -0x1.b01b000000000p+6 0x1.b036012000000p+5 -0x1.8048030000000p+3 0x1.0040040000000p+0",
        "0x1.4400000000000p+6 -0x1.b036000000000p+6 0x1.b06c048000000p+5 -0x1.80900c0000000p+3 0x1.0080100000000p+0",
        "0x1.4400000000000p+6 -0x1.b06c000000000p+6 0x1.b0d8120000000p+5 -0x1.8120300000000p+3 0x1.0100400000000p+0",
        "0x1.4400000000000p+6 -0x1.b0d8000000000p+6 0x1.b1b05a0000000p+5 -0x1.8240f01800000p+3 0x1.0201404000000p+0",
        "0x1.4400000000000p+6 -0x1.b10e000000000p+6 0x1.b21c900000000p+5 -0x1.82d1803000000p+3 0x1.0282008000000p+0",
        "0x1.4400000000000p+6 -0x1.b1b0000000000p+6 0x1.b361200000000p+5 -0x1.8483000000000p+3 0x1.0404000000000p+0",
        "0x1.8cf57c4000000p+26 -0x1.f6d4bd8c00000p+21 0x1.ddb4611380000p+15 -0x1.93684d8ca0000p+8 0x1.feff804000000p-1",
        "0x1.8cf57c4000000p+26 -0x1.f7139ff823b18p+21 0x1.de2bfff10ea00p+15 -0x1.93ffffed10000p+8 0x1.ffffffe000000p-1",
        "0x1.8cf57c4000000p+26 -0x1.f713a00000000p+21 0x1.de2bb04e00000p+15 -0x1.93ff360000000p+8 0x1.fffe000000000p-1",
        "0x1.8cf57c4000000p+26 -0x1.f713c74d88800p+21 0x1.de2c4ab6e27d9p+15 -0x1.94005eb006500p+8 0x1.0000500008000p+0",
        "0x1.8cf57c4000000p+26 -0x1.f7149b89d0000p+21 0x1.de2dde2c4fb20p+15 -0x1.94025e00ca000p+8 0x1.0002000100000p+0",
        "0x1.8cf57c4000000p+26 -0x1.f7178e2740000p+21 0x1.de3378b4fb200p+15 -0x1.9409780ca0000p+8 0x1.0008001000000p+0",
        "0x1.8cf57c4000000p+26 -0x1.f71b7c4e80000p+21 0x1.de3af173ec800p+15 -0x1.9412f03280000p+8 0x1.0010004000000p+0",
        "0x1.8cf57c4000000p+26 -0x1.f723589d00000p+21 0x1.de49e30fb2000p+15 -0x1.9425e0ca00000p+8 0x1.0020010000000p+0",
        "0x1.8cf57c4000000p+26 -0x1.f72b34eb80000p+21 0x1.de58d4fb29800p+15 -0x1.9438d22b84bc0p+8 0x1.003002c00c001p+0",
        "0x1.8cf57c4000000p+26 -0x1.f752827400000p+21 0x1.dea38ffb20000p+15 -0x1.94978ca000000p+8 0x1.0080100000000p+0",
        "0x1.8cf57c4000000p+26 -0x1.f80f29d000000p+21 0x1.e00a7bb200000p+15 -0x1.965eca0000000p+8 0x1.0201000000000p+0",
        "0x1.8cf57c4000000p+26 -0x1.f90ab3a000000p+21 0x1.e1e9e67a00000p+15 -0x1.98bff2ca00000p+8 0x1.0405020000000p+0",
        "0x1.c988000000000p+13 -0x1.4c6cd00000000p+12 0x1.6a4a438000000p+9 -0x1.5ef7505800000p+5 0x1.fdfe020000000p-1",
        "0x1.c988000000000p+13 -0x1.4cbffff59a000p+12 0x1.6affffe950000p+9 -0x1.5fffffdf00000p+5 0x1.ffffffc000000p-1",
        "0x1.c988000000000p+13 -0x1.4cc0000000000p+12 0x1.6affc38000000p+9 -0x1.5fff500000000p+5 0x1.fffe000000000p-1",
        "0x1.c988000000000p+13 -0x1.4cc0000000000p+12 0x1.6afff0e000000p+9 -0x1.5fffd40000000p+5 0x1.ffff800000000p-1",
        "0x1.c988000000000p+13 -0x1.4cc0000533000p+12 0x1.6b00000b58000p+9 -0x1.6000001080000p+5 0x1.0000001000000p+0",
        "0x1.c988000000000p+13 -0x1.4cc0000a66000p+12 0x1.6b000016b0000p+9 -0x1.6000002100000p+5 0x1.0000002000000p+0",
        "0x1.c988000000000p+13 -0x1.4cc0033fe0000p+12 0x1.6b00071700079p+9 -0x1.60000a5000160p+5 0x1.00000a0000200p+0",
        "0x1.c988000000000p+13 -0x1.4cc0053300000p+12 0x1.6b000b58000f2p+9 -0x1.60001080002c0p+5 0x1.0000100000400p+0",
        "0x1.c988000000000p+13 -0x1.4cc014cc00000p+12 0x1.6b002d6000f20p+9 -0x1.6000420002c00p+5 0x1.0000400004000p+0",
        "0x1.c988000000000p+13 -0x1.4cc014cc00000p+12 0x1.6b002d60012e8p+9 -0x1.6000420003700p+5 0x1.0000400005000p+0",
        "0x1.c988000000000p+13 -0x1.4cc019ff00000p+12 0x1.6b0038b801e40p+9 -0x1.6000528005800p+5 0x1.0000500008000p+0",
        "0x1.c988000000000p+13 -0x1.4cc01f3200000p+12 0x1.6b00441002998p+9 -0x1.6000630007900p+5 0x1.000060000b000p+0",
        "0x1.c988000000000p+13 -0x1.4cc0299800000p+12 0x1.6b005ac003c80p+9 -0x1.600084000b000p+5 0x1.0000800010000p+0",
        "0x1.c988000000000p+13 -0x1.4cc0299800000p+12 0x1.6b005ac004ba0p+9 -0x1.600084000dc00p+5 0x1.0000800014000p+0",
        "0x1.c988000000000p+13 -0x1.4cc03e6400000p+12 0x1.6b0088200a660p+9 -0x1.6000c6001e400p+5 0x1.0000c0002c000p+0",
        "0x1.c988000000000p+13 -0x1.4cc0533000000p+12 0x1.6b00b58012e80p+9 -0x1.6001080037000p+5 0x1.0001000050000p+0",
        "0x1.c988000000000p+13 -0x1.4cc14cc000000p+12 0x1.6b02d600f2000p+9 -0x1.60042002c0000p+5 0x1.0004000400000p+0",
        "0x1.c988000000000p+13 -0x1.4cc5330000000p+12 0x1.6b0b580f20000p+9 -0x1.6010802c00000p+5 0x1.0010004000000p+0",
        "0x1.c988000000000p+13 -0x1.4cca660000000p+12 0x1.6b16b03c80000p+9 -0x1.602100b000000p+5 0x1.0020010000000p+0",
        "0x1.c988000000000p+13 -0x1.4ccf990000000p+12 0x1.6b2208a660000p+9 -0x1.603181e404200p+5 0x1.003002c00c001p+0",
        "0x1.c988000000000p+13 -0x1.4cd4cc0000000p+12 0x1.6b2d60f200000p+9 -0x1.604202c000000p+5 0x1.0040040000000p+0",
        "0x1.c988000000000p+13 -0x1.4ce9980000000p+12 0x1.6b5ac3c800000p+9 -0x1.60840b0000000p+5 0x1.0080100000000p+0",
        "0x1.c988000000000p+13 -0x1.4d66600000000p+12 0x1.6c6b3c8000000p+9 -0x1.6210b00000000p+5 0x1.0201000000000p+0",
        "0x1.c988000000000p+13 -0x1.4d66600000000p+12 0x1.6c6b4ba000000p+9 -0x1.6210dc1600000p+5 0x1.0201404000000p+0",
        "0x1.c988000000000p+13 -0x1.4f59800000000p+12 0x1.70b0ba0000000p+9 -0x1.684dc58000000p+5 0x1.0814100000000p+0",
    ]
    for i, line in enumerate(reported):
        c = [F(float.fromhex(t)) for t in reversed(line.split())]
        fs = _square_free_factors(c)
        quart.append((f"reported_{i:03d}", [(tuple(f), m) for f, m in fs]))
    _write_shard_audit(
        out_dir,
        "quartic_audit_v8_multiple_roots",
        sqfree=[],
        closed=quart,
        meta={
            "summary": f"{len(quart)} real quartics with an exact multiple root in the stored coefficients: double, triple and quadruple roots, two double roots such as (3x - 1)^2 (128x - 43)^2, and a double root beside simple roots 2^-k away, scaled by 2^+-40 and 2^+-250; {len(reported)} of them returned a wrong number of real roots.  320-bit closed-form oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["multiple_roots", "real_root_count", "root_separation"],
            "domain_tags": ["multiplicity"],
            "tags": ["quartic", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 4,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-13, "max_fwd_err": 0.2, "min_nreal_match_rate": 1.0},
        },
    )

    cub: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    for k in range(150, 301):
        for s in (1, -1):                                                        # (x + s) (x^2 + s (2^k - 1) x + 1)
            cub.append((f"C{k}{'p' if s > 0 else 'm'}", [((F(s), F(1)), 1), ((F(1), F(s * (2 ** k - 1)), F(1)), 1)]))
    _write_shard_audit(
        out_dir,
        "poly_audit_v8_large_cubics_d03",
        sqfree=[],
        closed=cub,
        bits=1280,
        meta={
            "summary": f"{len(cub)} real cubics x^3 + 2^k x^2 + 2^k x + 1 and x^3 - 2^k x^2 + 2^k x - 1, k from 150 to 300: three real roots of sizes 2^k, 1 and 2^-k.  A batch solver lost the root -1 from k = 168.  1280-bit closed-form oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["lost_roots", "extreme_scaling", "real_root_count"],
            "domain_tags": ["scaling"],
            "tags": ["general_poly", "real", "curated", "regression", "scaling"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-13, "min_nreal_match_rate": 1.0},
        },
    )

    def mul(a: Sequence[int], b: Sequence[int]) -> List[int]:                   # ascending integer polynomials
        z = [0] * (len(a) + len(b) - 1)
        for i, u in enumerate(a):
            for j, v in enumerate(b):
                z[i + j] += u * v
        return z

    def power(a: Sequence[int], n: int) -> List[int]:
        z = [1]
        for _ in range(n):
            z = mul(z, a)
        return z

    near: Dict[int, List[Tuple[str, Sequence[float]]]] = {}
    exact: Dict[int, List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]]] = {}
    for m in range(2, 10):
        for b in (1, 3, 7):
            p = power([-1, b], m)
            for l in (1, m + 2):
                if l == 1 and m < 4:
                    continue
                q = mul(p, [0, 1] if l == 1 else [2] + [0] * (l - 1) + [1])
                j = 0 if l == 1 else m + 1                                       # the zero coefficient moved
                assert q[j] == 0 and max(map(abs, q)) < 2 ** 53
                for k in (32, 40, 52, 60, 74, 90, 100, 120, 150, 180, 200, 260, 350):
                    if k >= 50 * m:                                              # pairs with |Im| near 2^(-k/m):
                        continue                                                 # the certification reads <= 1e-20 as real
                    for s in (-1, 1):
                        z = [float(x) for x in q]
                        z[j] = s * 2.0 ** -k
                        near.setdefault(len(z) - 1, []).append((f"split_m{m}b{b}l{l}k{k}s{s}", z))
    for l in (2, 3, 5, 8, 12):
        for b in (1, 3, 5):
            for k in (6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 25, 28, 30, 34, 40):
                y = mul(mul(power([-1, b], 2), [-(2 ** k) - 1, b * 2 ** k]), [2] + [0] * (l - 1) + [1])
                assert max(map(abs, y)) < 2 ** 53
                exact.setdefault(l + 3, []).append((f"double_b{b}l{l}k{k}", [((F(-1), F(b)), 2), ((F(-(2 ** k) - 1), F(b * 2 ** k)), 1), (tuple([F(2)] + [F(0)] * (l - 1) + [F(1)]), 1)]))
                for s in (-1, 1):
                    z = [float(x) for x in y]
                    z[0] = float(np.nextafter(z[0], np.inf * s))
                    near.setdefault(l + 3, []).append((f"adjacent_b{b}l{l}k{k}s{s}", z))
    for n in (5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 32):
        for b in (1, 2):
            p = power([-1, b], n)
            assert max(map(abs, p)) < 2 ** 53
            exact.setdefault(n, []).append((f"binomial_n{n}b{b}", [((F(-1), F(b)), n)]))
            for s in (-1, 1):
                z = [float(x) for x in p]
                z[0] = float(np.nextafter(z[0], np.inf * s))
                near.setdefault(n, []).append((f"binomial_n{n}b{b}s{s}", z))
    for d in (5, 6, 8, 10, 15, 16):
        nd, ed = near.get(d, []), exact.get(d, [])
        fam = sorted({name.split("_")[0] for name, _ in nd} | {name.split("_")[0] for name, _ in ed})
        _write_shard_audit(
            out_dir,
            f"poly_audit_v8_close_roots_d{d:02d}",
            sqfree=nd,
            closed=ed,
            bits=640,
            newton_polygon=True,
            meta={
                "summary": f"{len(nd) + len(ed)} real polynomials of degree {d} with close roots ({', '.join(fam)}): a cluster (bx - 1)^m split by +-2^-k, an exact double root beside a simple root 2^-k/b away, or (bx - 1)^n, exact or with the constant term moved by one ulp.  The sign or the ulp decides how many close roots are real.  640-bit oracle roots: closed form, or with an exact Sturm count.",
                "math_family": "audit_reported_cases",
                "failure_modes_targeted": ["root_clusters", "multiple_roots", "real_root_count", "root_separation"],
                "domain_tags": ["multiplicity", "clusters"],
                "tags": ["general_poly", "real", "curated", "regression", "multiplicity", "clusters"],
                "multiplicity_max": d if ed and any(name.startswith("binomial") for name, _ in ed) else (2 if ed else 1),
                "recommended_for": ["pr_gate", "targeted_debug"],
                "sampling_policy": "always_full",
                "default_gates": {"max_bwd_err": 1e-13, "max_fwd_err": 0.2, "min_nreal_match_rate": 1.0},
            },
        )


def gen_v9_audit_v9_cases(out_dir: Path) -> None:
    """Polynomials of the ninth round of an external audit.

    poly_audit_v9_scales_dNN, degrees 5, 24 and 32: 2^k x^d + s x - 2^-j,
    with (d - 1) j > k + 60.  The root near s 2^-j and the roots of size
    2^(-k/(d-1)) span the binary64 range.  Scaled to a constant near
    2^-1051, a real-only solver lost the small root on 2^350 x^5 + x -
    2^-700, and gave 0 for -2^-850 on 2^350 x^24 - x - 2^-850.

    poly_audit_v9_group_d14: (bx + 1)^10 (x^4 + 1), exact and with the
    leading coefficient one ulp away.  A group of ten near-real roots was
    too large for a real-only solver, which gave no real root.

    gfx_audit_v9_fp32_double_d05: (px - q)^2 (rx - s) (x^2 + 1), exact in
    binary32.  A double root splits in FP32 into a pair whose imaginary
    part cannot be told from a complex pair's.

    quartic_audit_v9_triple_far: (vx - w)^3 (x - b 2^k), exact in binary64,
    and x (x - 1)^2 (x + 2^-52).  The sum that tells a triple root cancels
    beside the far root; the small root beside a double one was lost the
    same way.

    Left out: the audit's x^64 + (769x - 1)^2, x^128 + R(x) with R >= 0 of
    low degree, and s 2^-k x^d + (b 2^j x - 1)^2.  Their failing cases have a
    conjugate pair closer to the axis than 1e-20, relative to its modulus,
    and the certifier reads such a pair as real."""
    F = Fraction

    for d in (5, 24, 32):
        rows: List[Tuple[str, Sequence[float]]] = []
        for k in (350, 500, 700, 800, 900, 1000):
            for j in (20, 52, 100, 150, 200, 260, 300, 350, 400, 475, 500, 550, 600, 700, 850, 950, 1000):
                if (d - 1) * j <= k + 60:
                    continue
                for s in (-1, 1):
                    c = [0.0] * (d + 1)                                          # ascending
                    c[0], c[1], c[d] = -(2.0 ** -j), float(s), 2.0 ** k
                    rows.append((f"k{k}j{j}s{s}", c))
        _write_shard_audit(
            out_dir,
            f"poly_audit_v9_scales_d{d:02d}",
            sqfree=rows,
            closed=[],
            bits=640,
            newton_polygon=True,
            meta={
                "summary": f"{len(rows)} real polynomials 2^k x^{d} + s x - 2^-j, k from 350 to 1000 and j from 20 to 1000: a root near s 2^-j and roots of size 2^(-k/{d - 1}).  Scaled, the constant term nears 2^-1051, where rounding bounds must include gradual underflow.  640-bit oracle roots with an exact Sturm count.",
                "math_family": "audit_reported_cases",
                "failure_modes_targeted": ["extreme_scaling", "lost_roots", "real_root_count"],
                "domain_tags": ["scaling"],
                "tags": ["general_poly", "real", "curated", "regression", "scaling"],
                "recommended_for": ["pr_gate", "targeted_debug"],
                "sampling_policy": "always_full",
                "default_gates": {"max_bwd_err": 1e-13, "min_nreal_match_rate": 1.0},
            },
        )

    grp_exact: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    grp_near: List[Tuple[str, Sequence[float]]] = []
    for b in (2, -2, 3):
        fac = [((F(1), F(b)), 10), ((F(1), F(0), F(0), F(0), F(1)), 1)]
        grp_exact.append((f"b{b}_exact", fac))
        c = [F(1)]
        for f, m in fac:
            for _ in range(m):
                c = [sum(c[i] * f[n - i] for i in range(len(c)) if 0 <= n - i < len(f)) for n in range(len(c) + len(f) - 1)]
        for s in (-1, 1):
            z = [float(x) for x in c]
            z[-1] = float(np.nextafter(z[-1], np.inf * s))
            grp_near.append((f"b{b}_lead{'+' if s > 0 else '-'}", z))
    _write_shard_audit(
        out_dir,
        "poly_audit_v9_group_d14",
        sqfree=grp_near,
        closed=grp_exact,
        bits=640,
        newton_polygon=True,
        meta={
            "summary": f"{len(grp_exact) + len(grp_near)} real polynomials (bx + 1)^10 (x^4 + 1), b = 2, -2, 3, exact and with the leading coefficient one ulp away: a group of ten near-real roots, more than a cluster pass of eight takes.  640-bit oracle roots: closed form, or with an exact Sturm count.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["root_clusters", "multiple_roots", "real_root_count"],
            "domain_tags": ["multiplicity", "clusters"],
            "tags": ["general_poly", "real", "curated", "regression", "multiplicity", "clusters"],
            "multiplicity_max": 10,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-13, "max_fwd_err": 0.2, "min_nreal_match_rate": 1.0},
        },
    )

    fp32: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    for p, q in ((1, 1), (2, 1), (3, 2), (4, 3)):
        for r, s in ((4, 5), (3, -1), (5, 2)):
            fp32.append((f"d{p}_{q}_s{r}_{s}", [((F(-q), F(p)), 2), ((F(-s), F(r)), 1), ((F(1), F(0), F(1)), 1)]))
    _write_shard_audit(
        out_dir,
        "gfx_audit_v9_fp32_double_d05",
        sqfree=[],
        closed=fp32,
        meta={
            "summary": f"{len(fp32)} degree-5 polynomials (px - q)^2 (rx - s) (x^2 + 1) with coefficients exact in binary32: a double root beside a simple one and a conjugate pair.  In FP32 the double root splits into a pair whose imaginary part, near 2^-12, cannot be told from that of a complex pair.  320-bit closed-form oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["multiple_roots", "real_root_count", "fp32_precision_parity"],
            "domain_tags": ["multiplicity"],
            "tags": ["graphics", "general_poly", "real", "curated", "regression", "fp32", "multiplicity"],
            "multiplicity_max": 2,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 5e-15, "max_fwd_err": 0.2, "min_nreal_match_rate": 1.0},
        },
    )

    tri: List[Tuple[str, Sequence[Tuple[Sequence[Fraction], int]]]] = []
    for v in (1, 2, 3, 5, 7, 9, 11, 13, 31):
        for w in (1, 3, 5, 7, 11, 21):
            if math.gcd(v, w) > 1:
                continue
            for k in (32, 40, 44, 48, 52, 56):
                for b in (-7, -1, 1, 7):
                    fac = [((F(-w), F(v)), 3), ((F(-b * 2 ** k), F(1)), 1)]
                    c = [F(1)]
                    for f, m in fac:
                        for _ in range(m):
                            c = [sum(c[i] * f[n - i] for i in range(len(c)) if 0 <= n - i < len(f)) for n in range(len(c) + len(f) - 1)]
                    if all(F(float(x)) == x for x in c):
                        tri.append((f"v{v}w{w}k{k}b{b}", fac))
    h = F(1, 2 ** 52)
    for s in (1, -1):
        tri.append((f"Q52{'p' if s > 0 else 'm'}", [((F(0), F(1)), 1), ((F(-s), F(1)), 2), ((F(s) * h, F(1)), 1)]))
    _write_shard_audit(
        out_dir,
        "quartic_audit_v9_triple_far",
        sqfree=[],
        closed=tri,
        bits=640,
        meta={
            "summary": f"{len(tri)} real quartics with exact coefficients: (vx - w)^3 (x - b 2^k), k from 32 to 56, a triple root beside a far root, and x (x - 1)^2 (x + 2^-52) with its mirror, a small root beside a double root.  The sums that tell these roots apart cancel in floating point.  640-bit closed-form oracle roots.",
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": ["multiple_roots", "real_root_count", "root_separation"],
            "domain_tags": ["multiplicity"],
            "tags": ["quartic", "real", "curated", "regression", "multiplicity"],
            "multiplicity_max": 3,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-13, "max_fwd_err": 0.2, "min_nreal_match_rate": 1.0},
        },
    )


def gen_v9_audit_v10_cases(out_dir: Path) -> None:
    """Polynomials of the tenth round: an internal audit of the C API.

    poly_audit_v10_quadratic_d02: squares (ax - b)^2; (ax - b)(cx - d) with
    ad - bc = 1 and a, c near 2^13; and (r 2^s, q, 2^-s), whose roots are of
    size 2^s.  c0 / c2 and (c1 / 2 c2)^2 leave the binary64 range although
    the coefficients and the roots do not.

    quartic_audit_v10_settle: roots 1 + h a, 1 + h b, 1 + h (p +- i q),
    h = 2^-12 or 2^-13, with small integers.  A last correction moved four
    right roots off the axis.

    gfx_audit_v10_fp32_cubic_d03: exact in binary32.  Two roots of size 1
    beside one 30 to 1000 times larger, and three roots near 2^-22 to 2^-30,
    where products of the normalised coefficients underflow.

    poly_cmplx_audit_v10_cubic_d03: (z - a)^2 (z - b) with Gaussian
    integers, also with roots scaled by 2^-400 and 2^-450, and Gaussian
    integer coefficients with the leading one divided by 2^20 to 2^27.

    poly_audit_v10_scales_dNN, degrees 5, 6 and 8: sparse coefficients
    +-2^u, u in [-900, 900].

    poly_audit_v10_fp32_disc_dNN, degrees 32 and 64: conjugate pairs uniform
    in the unit disc, coefficients rounded to binary32.

    gfx_audit_v10_interval_dNN, degrees 3 to 8: a multiple root of order 2
    to 7 inside (0, 1) beside simple ones, and a root at exactly 1."""
    F = Fraction
    rs = np.random.RandomState(1001)                                             # one seed per family

    def ri(lo: int, hi: int) -> int:
        return int(rs.randint(lo, hi + 1))

    def expand(factors: Sequence[Tuple[Sequence[Fraction], int]]) -> List[Fraction]:
        c = [F(1)]
        for f, m in factors:
            for _ in range(m):
                c = [sum((c[i] * f[n - i] for i in range(len(c)) if 0 <= n - i < len(f)), F(0)) for n in range(len(c) + len(f) - 1)]
        return c

    def lin(b: int, a: int) -> Tuple[Fraction, Fraction]:
        return (F(-b), F(a))

    def meta(summary: str, modes: List[str], tags: List[str], domain: List[str], gates: Dict[str, float], mult: int = 1) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "summary": summary,
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": modes,
            "domain_tags": domain,
            "tags": tags + ["curated", "regression"] + domain,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": gates,
        }
        if mult > 1:
            out["multiplicity_max"] = mult
        return out

    quad: List[Tuple[str, Any]] = [(f"sq{b}_{a}", [(lin(b, a), 2)]) for a in range(1, 24) for b in range(1, 24) if math.gcd(a, b) == 1]
    k = 0
    while k < 60:
        a, c = ri(2 ** 13, 2 ** 14 - 1), ri(2 ** 13, 2 ** 14 - 1)
        if math.gcd(a, c) > 1:
            continue
        b = pow(c, -1, a)
        quad.append((f"adj{k}", [(lin(b, a), 1), (lin((b * c - 1) // a, c), 1)]))
        k += 1
    for s in list(range(-900, -99, 100)) + list(range(100, 901, 100)):
        for i, (r, q) in enumerate(((F(1, 2), F(-3, 2)), (F(-3), F(-2)), (F(1), F(1)), (F(5), F(2)))):
            quad.append((f"s{s}_{i}", [((r * F(2) ** s, q, F(2) ** -s), 1)]))
    _write_shard_audit(
        out_dir, "poly_audit_v10_quadratic_d02", sqfree=[], closed=quad, bits=640,
        meta=meta(f"{len(quad)} real quadratics with exact coefficients: squares (ax - b)^2, two roots with ad - bc = 1 and a, c near 2^13, and roots of size 2^s, s from -900 to 900, where c0/c2 leaves the binary64 range.  640-bit closed-form oracle roots.",
                  ["multiple_roots", "real_root_count", "extreme_scaling"], ["general_poly", "real"], ["multiplicity", "scaling"],
                  {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0}, 2),
    )

    settle = [(9, -8, -4, -4, 3), (9, -3, 2, 2, 4), (9, 0, 5, 0, 4), (9, 1, 6, 1, 4), (9, 3, 8, 8, 4), (10, -8, 1, 1, 7), (10, -8, 2, -8, 7),
              (10, -8, 2, 2, 7), (10, -7, 3, 3, 7), (10, -7, 3, 3, 8), (10, -6, 3, 3, 7), (10, -5, 4, -6, 7), (10, -5, 4, -5, 7),
              (10, -5, 4, 4, 7), (10, -5, 5, 5, 8), (10, -5, 6, 6, 8), (10, -4, 5, -5, 7), (10, -4, 5, -4, 7), (10, -4, 5, 5, 7),
              (10, -4, 7, 7, 8), (10, -3, 7, -3, 7), (10, -3, 7, 6, 7), (10, -3, 7, 7, 7), (10, -2, 7, -3, 7), (10, -2, 7, 8, 7), (10, -1, 8, -2, 7)]
    st: List[Tuple[str, Any]] = []
    for e, a, b, p, q in settle:
        for dq in (0, -1, 1):
            h = F(1, 2 ** (e + 3))
            x = 1 + h * p
            fac = [((-(1 + h * a), F(1)), 1), ((-(1 + h * b), F(1)), 1), ((x * x + h * h * (q + dq) ** 2, -2 * x, F(1)), 1)]
            if all(F(float(v)) == v for v in expand(fac)):
                st.append((f"e{e}a{a}b{b}p{p}q{q + dq}", fac))
    _write_shard_audit(
        out_dir, "quartic_audit_v10_settle", sqfree=[], closed=st, bits=640,
        meta=meta(f"{len(st)} real quartics with exact coefficients and roots 1 + h a, 1 + h b, 1 + h (p +- i q), h = 2^-12 or 2^-13: two real roots and a conjugate pair in one cluster.  640-bit closed-form oracle roots.",
                  ["root_clusters", "real_root_count"], ["quartic", "real"], ["clusters"], {"max_bwd_err": 5e-15, "min_nreal_match_rate": 1.0}),
    )

    rs = np.random.RandomState(1002)
    cub: List[Tuple[str, Any]] = []
    while len(cub) < 240:
        a, c = ri(20, 40), ri(9, 40)
        b, d, g = ri(-a, a), ri(-c, c), (1 if ri(0, 1) else -1) * ri(30, 1000)
        if b == 0 or d == 0 or math.gcd(a, b) > 1 or math.gcd(c, d) > 1 or b * c == a * d:
            continue
        fac = [(lin(b, a), 1), (lin(d, c), 1), (lin(g, 1), 1)]
        if max(abs(v) for v in expand(fac)) < 2 ** 24:
            cub.append((f"far{len(cub)}", fac))
    k = 0
    while k < 160:
        s = 22 + 2 * (k % 5)
        r = [(ri(-15, 15), ri(8, 16)) for _ in range(3)]
        if any(x == 0 or math.gcd(x, y) > 1 for x, y in r) or len({F(*t) for t in r}) < 3:
            continue
        fac = [((F(-x) / 2 ** s, F(y)), 1) for x, y in r]
        if all(v == 0 or (abs(v) >= F(1, 2 ** 126) and F(float(np.float32(float(v)))) == v) for v in expand(fac)):
            cub.append((f"small{s}_{k}", fac))
            k += 1
    _write_shard_audit(
        out_dir, "gfx_audit_v10_fp32_cubic_d03", sqfree=[], closed=cub, exact_bits=24,
        meta=meta(f"{len(cub)} real cubics exact in binary32: two roots of size 1 beside one 30 to 1000 times larger, and three roots of size 2^-22 to 2^-30, where products of the normalised coefficients underflow in FP32.  320-bit closed-form oracle roots.",
                  ["extreme_scaling", "real_root_count", "fp32_precision_parity"], ["graphics", "general_poly", "real", "fp32"], ["scaling"],
                  {"min_nreal_match_rate": 1.0}),
    )

    rs = np.random.RandomState(1003)
    gi = [(x, y) for x in range(-3, 4) for y in range(-3, 4) if (x, y) != (0, 0)]
    pairs = [(a, b) for a in gi for b in gi if a != b]
    rs.shuffle(pairs)
    dbl = [(f"g{i}", 0, 0, [a, a, b]) for i, (a, b) in enumerate(pairs[:400])]
    dbl += [(f"s{-s}_{i}", s, 600, [a, a, b]) for s in (-400, -450) for i, (a, b) in enumerate(pairs[:40])]
    lead: List[Tuple[str, Sequence[complex]]] = []
    for e in (20, 24, 27):
        for i in range(80):
            lead.append((f"l{e}_{i}", [complex(ri(-9, 9), ri(-9, 9)) for _ in range(3)] + [complex(math.ldexp(ri(1, 9), -e), math.ldexp(ri(-9, 9), -e))]))
    _write_shard_audit(
        out_dir, "poly_cmplx_audit_v10_cubic_d03", sqfree=lead, closed=[], closed_cmplx=dbl, bits=640,
        meta=meta(f"{len(dbl) + len(lead)} complex cubics: (z - a)^2 (z - b) with Gaussian integers, the same with roots scaled by 2^-400 and 2^-450, and Gaussian-integer coefficients with the leading one divided by 2^20 to 2^27.  640-bit oracle roots, closed form for the double roots.",
                  ["multiple_roots", "extreme_scaling", "lost_roots"], ["general_poly", "complex"], ["multiplicity", "scaling"],
                  {"max_bwd_err": 1e-13, "max_fwd_err": 0.2}, 2),
    )

    def slopes(c: Sequence[float]) -> List[float]:
        h: List[Tuple[int, int]] = []
        for pt in [(j, math.frexp(abs(x))[1]) for j, x in enumerate(c) if x]:
            while len(h) > 1 and (h[-1][1] - h[-2][1]) * (pt[0] - h[-2][0]) <= (pt[1] - h[-2][1]) * (h[-1][0] - h[-2][0]):
                h.pop()
            h.append(pt)
        return [(u[1] - v[1]) / (v[0] - u[0]) for u, v in zip(h, h[1:])]

    for deg in (5, 6, 8):
        rs = np.random.RandomState(1010 + deg)
        rows: List[Tuple[str, Sequence[float]]] = []
        while len(rows) < 200:
            c = [0.0] * (deg + 1)
            for j in range(deg + 1):
                if j in (0, deg) or ri(0, 1):
                    c[j] = (1 if ri(0, 1) else -1) * 2.0 ** ri(-900, 900)
            sl = slopes(c)
            if all(-900 < x < 1000 for x in sl) and all(abs(x - y) > 4 for i, x in enumerate(sl) for y in sl[:i]):
                rows.append((f"r{len(rows)}", c))
        _write_shard_audit(
            out_dir, f"poly_audit_v10_scales_d{deg:02d}", sqfree=rows, closed=[], bits=640, newton_polygon=True,
            meta=meta(f"{len(rows)} real polynomials of degree {deg} with coefficients 0 or +-2^u, u from -900 to 900, and roots inside the binary64 range: many need a scale of the variable before any product.  640-bit oracle roots with an exact Sturm count.",
                      ["extreme_scaling", "lost_roots", "real_root_count"], ["general_poly", "real"], ["scaling"],
                      {"max_bwd_err": 1e-13, "min_nreal_match_rate": 1.0}),
        )

    for deg, cnt in ((32, 96), (64, 24)):
        rs = np.random.RandomState(1100 + deg)
        rows = []
        for i in range(cnt):
            z = np.sqrt(rs.random_sample(deg // 2)) * np.exp(1j * np.pi * rs.random_sample(deg // 2))
            cc = np.array([1.0])
            for w in z:
                cc = np.convolve(cc, [abs(w) ** 2, -2 * w.real, 1.0])
            rows.append((f"r{i}", [float(x) for x in cc.astype(np.float32)]))
        _write_shard_audit(
            out_dir, f"poly_audit_v10_fp32_disc_d{deg}", sqfree=rows, closed=[], bits=640, newton_polygon=True, exact_bits=24,
            meta=meta(f"{len(rows)} real polynomials of degree {deg} exact in binary32, from conjugate pairs uniform in the unit disc: an isolated root can be lost in FP32 without a large residual.  640-bit oracle roots with an exact Sturm count.",
                      ["lost_roots", "fp32_precision_parity"], ["general_poly", "real", "fp32"], [], {}),
        )

    # Simple roots in the set of bits, then the multiplicities of the roots in "near".
    miss = [
        (2, 5, 9, 4, 0, 0), (2, 2, 7, 0, 9, 0), (2, 4, 2, 0, 12, 0), (2, 7, 8, 0, 3, 0), (2, 5, 5, 0, 0, 8), (2, 8, 3, 0, 0, 7), (2, 2, 0, 10, 6, 0),
        (2, 3, 0, 7, 8, 0), (2, 4, 0, 4, 10, 0), (2, 3, 0, 3, 0, 12), (2, 2, 0, 0, 5, 11), (2, 6, 0, 0, 3, 9), (2, 12, 0, 0, 0, 6),
        (2, 0, 4, 10, 4, 0), (2, 0, 5, 8, 5, 0), (2, 0, 8, 4, 6, 0), (2, 0, 4, 6, 0, 8), (2, 0, 6, 0, 11, 1), (2, 0, 0, 4, 12, 2),
        (2, 0, 0, 9, 8, 1), (3, 2, 6, 9, 0, 0), (3, 3, 2, 12, 0, 0), (3, 2, 6, 0, 9, 0), (3, 5, 6, 0, 6, 0), (3, 6, 0, 6, 5, 0), (3, 8, 0, 0, 9, 0),
        (3, 6, 0, 0, 0, 11), (3, 0, 0, 9, 7, 1), (4, 0, 5, 0, 9, 4), (5, 4, 9, 4, 0, 0), (5, 8, 8, 1, 0, 0), (5, 9, 6, 2, 0, 0), (5, 2, 11, 0, 4, 0),
        (5, 4, 6, 0, 7, 0), (5, 3, 5, 0, 0, 9), (5, 5, 11, 0, 0, 1), (5, 3, 0, 6, 8, 0), (5, 5, 0, 6, 6, 0), (5, 7, 0, 2, 8, 0), (5, 4, 0, 12, 0, 1),
        (5, 8, 0, 4, 0, 5), (5, 11, 0, 2, 0, 4), (5, 4, 0, 0, 3, 10), (5, 0, 0, 6, 8, 3), (5, 0, 0, 11, 4, 2), (7, 0, 0, 9, 4, 2),
        (8, 5, 7, 7, 0, 0), (8, 2, 7, 0, 10, 0), (8, 4, 5, 0, 10, 0), (8, 7, 4, 0, 8, 0), (8, 4, 6, 0, 0, 9), (8, 8, 5, 0, 0, 6),
        (8, 12, 2, 0, 0, 5), (8, 3, 0, 9, 7, 0), (8, 5, 0, 3, 11, 0), (8, 10, 0, 5, 4, 0), (8, 5, 0, 3, 0, 11), (8, 10, 0, 2, 0, 7),
        (8, 2, 0, 0, 6, 11), (8, 7, 0, 0, 4, 8), (8, 0, 2, 0, 5, 12), (8, 0, 7, 0, 10, 2), (8, 0, 0, 5, 2, 12), (8, 0, 0, 7, 10, 2),
        (9, 4, 8, 6, 0, 0), (9, 6, 8, 0, 0, 4), (9, 11, 4, 0, 0, 3), (9, 4, 0, 8, 0, 6), (9, 11, 0, 5, 0, 2), (9, 9, 0, 0, 4, 5),
        (10, 3, 6, 8, 0, 0), (10, 4, 5, 0, 8, 0), (10, 11, 2, 0, 0, 4), (10, 5, 0, 3, 9, 0), (10, 10, 0, 3, 0, 4), (10, 5, 0, 0, 11, 1),
        (10, 0, 4, 11, 2, 0), (10, 0, 8, 6, 3, 0), (10, 0, 11, 0, 6, 0), (10, 0, 0, 4, 10, 3), (11, 2, 3, 0, 0, 11), (11, 6, 0, 7, 3, 0),
        (11, 2, 0, 11, 0, 3), (11, 12, 0, 0, 3, 1), (11, 11, 0, 0, 0, 5), (12, 2, 4, 0, 0, 11), (12, 4, 3, 0, 0, 10), (12, 9, 6, 0, 0, 2),
        (12, 3, 0, 3, 0, 11), (12, 2, 0, 0, 3, 12), (12, 11, 0, 0, 3, 3), (12, 0, 2, 0, 10, 5), (12, 0, 0, 3, 9, 5), (12, 0, 0, 5, 0, 12),
        (13, 11, 0, 0, 0, 5), (14, 4, 10, 0, 0, 1)
    ]
    simple = [(F(1), F(3)), (F(1), F(0), F(1)), (F(1), F(0), F(4)), (F(-1), F(3))]
    near = [(F(2), F(1)), (F(7), F(4)), (F(5), F(3)), (F(3), F(2)), (F(5), F(2))]
    ms: List[Tuple[str, Any]] = []
    for w, *mm in miss:
        fac = [(f, 1) for j, f in enumerate(simple) if w >> j & 1] + [(f, m) for f, m in zip(near, mm) if m]
        if max(abs(v) for v in expand(fac)) >= 2 ** 53:
            raise ValueError("poly_audit_v10_missing_d20: coefficient above 2^53")
        ms.append((f"s{w}m" + "_".join(map(str, mm)), fac))
    _write_shard_audit(
        out_dir, "poly_audit_v10_missing_d20", sqfree=[], closed=ms, bits=640,
        meta=meta(f"{len(ms)} real polynomials of degree 20 with integer coefficients: two or three roots of order up to 12 among -2, -7/4, -5/3, -3/2 and -5/2, beside simple roots +-1/3, +-i and +-i/2.  A solver can return one value too many for the multiple roots and none for a well-conditioned simple root.  640-bit closed-form oracle roots.",
                  ["lost_roots", "multiple_roots"], ["general_poly", "real"], ["multiplicity"], {"max_bwd_err": 1e-13}, 12),
    )

    # (q x + 1)(x - 1)^19: FP64 spreads the 19 roots by up to 0.46.
    wide: List[Tuple[str, Any]] = [(f"q{q}", [((F(1), F(q)), 1), ((F(-1), F(1)), 19)]) for q in range(2, 98)]
    _write_shard_audit(
        out_dir, "poly_audit_v10_missing_one_d20", sqfree=[], closed=wide, bits=640,
        meta=meta(f"{len(wide)} real polynomials (q x + 1)(x - 1)^19 with q from 2 to 97 and exact integer coefficients.  A solver can return 20 values about 1 and none for the well-conditioned simple root -1/q.  640-bit closed-form oracle roots.",
                  ["lost_roots", "multiple_roots"], ["general_poly", "real"], ["multiplicity"], {"max_bwd_err": 1e-13}, 19),
    )

    for deg in (3, 4, 5, 6, 7, 8):
        rs = np.random.RandomState(1200 + deg)
        iv: List[Tuple[str, Any]] = []
        for i in range(60):
            m = 1 if i % 3 == 2 else 2 + (i // 3) % (deg - 2)
            while True:
                a = ri(2, 7)
                b = 1 if m > 1 and deg > 6 else ri(1, a - 1)
                if math.gcd(a, b) == 1:
                    break
            fac = [((F(-1), F(1)), 1)] if m == 1 else [(lin(b, a), m)]
            used = {F(1)} if m == 1 else {F(b, a)}
            while sum(mm for _, mm in fac) < deg:
                q = ri(1, 5)
                p_ = ri(-6, 6)
                if p_ == 0 or math.gcd(p_, q) > 1 or F(p_, q) in used or F(p_, q) == 1:
                    continue
                used.add(F(p_, q))
                fac.append((lin(p_, q), 1))
            if max(abs(v) for v in expand(fac)) < 2 ** 24:
                iv.append((f"m{m}_{i}", fac))
        _write_shard_audit(
            out_dir, f"gfx_audit_v10_interval_d{deg:02d}", sqfree=[], closed=iv, exact_bits=24,
            meta=meta(f"{len(iv)} degree-{deg} polynomials with small integer coefficients, exact in binary32, for [0, 1] interval solvers: a root of order 2 to {deg - 1} inside (0, 1) beside simple roots, or a simple root at exactly 1.  320-bit closed-form oracle roots.",
                      ["multiple_roots", "real_root_count", "endpoint_roots"], ["graphics", "general_poly", "real", "fp32"], ["multiplicity"], {}, deg - 1),
        )


def gen_v9_audit_v11_cases(out_dir: Path) -> None:
    """Polynomials of the final audit round: real roots at extreme scales.

    poly_audit_v11_scales_d03: (x - 1)^2 with one coefficient moved by 1 to
    4000 ulps, beside a root of size 2^k, k from 60 to 700, and the reversed
    coefficients.  A discriminant that underflows shows a double root.

    quartic_audit_v11_scales: the same pair beside a root 3 and a root of
    size 2^k; x (x - a h)(x^2 - b h x + c h^2) with h = 2^s; a pair of size
    2^-k beside a pair of size 2^j; and (x + h)^2 (3 x - n)(x - h / 2).

    poly_audit_v11_fp32_d03: exact in binary32.  A root near 2^-20 beside
    (x - m)^2 with the coefficient m^2 moved by a few ulps, m near 2^12."""
    F = Fraction
    rs = np.random.RandomState(1111)

    def ri(lo: int, hi: int) -> int:
        return int(rs.randint(lo, hi + 1))

    def sign() -> int:
        return 1 if ri(0, 1) else -1

    def meta(summary: str, modes: List[str], tags: List[str], gates: Dict[str, float], mult: int = 1) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "summary": summary,
            "math_family": "audit_reported_cases",
            "failure_modes_targeted": modes,
            "domain_tags": ["scaling"],
            "tags": tags + ["curated", "regression", "scaling"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": gates,
        }
        if mult > 1:
            out["multiplicity_max"] = mult
        return out

    def square_free(c: Sequence[float]) -> bool:
        p = [F(x) for x in c]
        return len(_poly_gcd(p, [k * x for k, x in enumerate(p)][1:])) == 1

    gates = {"max_bwd_err": 1e-13, "min_nreal_match_rate": 1.0}
    cubic: List[Tuple[str, Sequence[float]]] = []
    while len(cubic) < 160:
        far = sign() * (1.0 + rs.random_sample()) * 2.0 ** -ri(60, 700)
        c = [1.0 + sign() * ri(1, 4000) * 2.0 ** -52, -2.0, 1.0, far]
        if len(cubic) % 2:
            c.reverse()
        if square_free(c):
            cubic.append((f"r{len(cubic)}", c))
    _write_shard_audit(
        out_dir, "poly_audit_v11_scales_d03", sqfree=cubic, closed=[], bits=640, newton_polygon=True,
        meta=meta(f"{len(cubic)} real cubics with a close pair or a complex pair near 1, 2^-25 to 2^-19 apart, beside a root of size 2^k or 2^-k, k from 60 to 700.  640-bit oracle roots with an exact Sturm count.",
                  ["real_root_count", "extreme_scaling", "lost_roots"], ["general_poly", "real"], gates),
    )

    rows: List[Tuple[str, Sequence[float]]] = []
    while len(rows) < 80:
        far = sign() * (1.0 + rs.random_sample()) * 2.0 ** -ri(60, 700)
        c = [3.0 + sign() * ri(1, 4000) * 2.0 ** -51, -7.0, 5.0, -1.0, far]
        if len(rows) % 2:
            c.reverse()
        if square_free(c):
            rows.append((f"pair{len(rows)}", c))
    while len(rows) < 160:
        k, j = ri(100, 280), ri(100, 280)
        m = [float(sign() * ri(1, 15)) for _ in range(5)]
        c = [m[0] * 2.0 ** (-2 * k), m[1] * 2.0 ** -k, m[2], m[3] * 2.0 ** -j, m[4] * 2.0 ** (-2 * j)]
        if square_free(c) and m[1] * m[1] != 4 * m[0] * m[2] and m[3] * m[3] != 4 * m[2] * m[4]:
            rows.append((f"pairs{len(rows)}", c))
    closed: List[Tuple[str, Any]] = []
    for s in list(range(-330, -219, 10)) + list(range(220, 331, 10)):
        h = F(2) ** s
        for a, b, d in ((1, 1, F(1, 2)), (3, 4, F(5)), (-1, 3, F(1)), (2, 5, F(6))):
            closed.append((f"group{s}_{a}", [((F(0), F(1)), 1), ((-a * h, F(1)), 1), ((d * h * h, -b * h, F(1)), 1)]))
    for s in range(20, 50):
        h = F(2) ** s
        for n in (1, 2, 4, 5):
            closed.append((f"double{s}_{n}", [((h, F(1)), 2), ((F(-n), F(3)), 1), ((-h / 2, F(1)), 1)]))
    _write_shard_audit(
        out_dir, "quartic_audit_v11_scales", sqfree=rows, closed=closed, bits=640, newton_polygon=True,
        meta=meta(f"{len(rows) + len(closed)} real quartics: a close pair beside a root of size 2^k or 2^-k, a pair of size 2^-k beside one of size 2^j, k and j from 100 to 280, a group of size 2^s beside the root 0, and an exact double root -2^s beside a root of size 1.  640-bit oracle roots, closed form for the last two families.",
                  ["real_root_count", "extreme_scaling", "multiple_roots"], ["quartic", "real"], gates, 2),
    )

    small: List[Tuple[str, Sequence[float]]] = []
    while len(small) < 120:
        m = ri(2049, 4095)
        ulp = 2 if m * m >= 2 ** 23 else 1
        c = [float(sign() * ri(1, 15)), float(m * m + sign() * ri(0, 6) * ulp), float(-2 * sign() * m), 1.0]
        if c[1] == float(np.float32(c[1])) and square_free(c):
            small.append((f"r{len(small)}", c))
    _write_shard_audit(
        out_dir, "poly_audit_v11_fp32_d03", sqfree=small, closed=[], bits=640, newton_polygon=True, exact_bits=24,
        meta=meta(f"{len(small)} real cubics exact in binary32: a root near 2^-20 beside a close pair, a complex pair or a near-double root of size 2^11 to 2^12.  640-bit oracle roots with an exact Sturm count.",
                  ["real_root_count", "fp32_precision_parity"], ["general_poly", "real", "fp32"], {"min_nreal_match_rate": 1.0}),
    )


def gen_v9_quartic_toms_statistics(out_dir: Path, n_per_sample: int = 2000, only: str = "abcdef") -> None:
    """Samples A to F of the statistical test of ACM TOMS Algorithm 1010 with
    the article's distributions: every random number is uniform in
    [-0.5, 0.5], times 1 or 1e6.  The quartic_sample_* shards carry the same
    letters but draw from other distributions (log-uniform roots, wider
    ranges); they are kept unchanged."""
    specs = {
        "a": "four real roots uniform in [-0.5, 0.5]",
        "b": "a conjugate pair and two real roots, all parts uniform in [-0.5, 0.5]",
        "c": "two conjugate pairs, all parts uniform in [-0.5, 0.5]",
        "d": "a conjugate pair with parts uniform in [-5e5, 5e5] and two real roots uniform in [-0.5, 0.5]",
        "e": "two conjugate pairs, all parts uniform in [-5e5, 5e5]",
        "f": "monic, the other four coefficients uniform in [-0.5, 0.5]",
    }
    for idx, (key, desc) in enumerate(specs.items()):
        if key not in only:
            continue
        rng = np.random.default_rng([20261224, idx])
        cases: List[Tuple[str, Sequence[float]]] = []
        planted: List[np.ndarray] = []
        for i in range(n_per_sample):
            u = [float(x) for x in rng.random(4) - 0.5]
            if key == "f":
                cases.append((f"toms_stat_f_{i:04d}", u + [1.0]))
                continue
            far = 1e6 if key in "de" else 1.0
            u[0] *= far
            u[1] *= far
            if key == "e":
                u[2] *= far
                u[3] *= far
            x = [Fraction(v) for v in u]

            def pair(p: Fraction, q: Fraction) -> Tuple[Fraction, Fraction]:        # x^2 + s x + t
                return -2 * p, p * p + q * q

            def two_real(p: Fraction, q: Fraction) -> Tuple[Fraction, Fraction]:
                return -(p + q), p * q

            s1, t1 = two_real(x[0], x[1]) if key == "a" else pair(x[0], x[1])
            s2, t2 = pair(x[2], x[3]) if key in "ce" else two_real(x[2], x[3])
            c = [t1 * t2, s1 * t2 + s2 * t1, t1 + t2 + s1 * s2, s1 + s2, Fraction(1)]
            cases.append((f"toms_stat_{key}_{i:04d}", [float(v) for v in c]))       # exact products, one rounding
            zs: List[complex] = [complex(u[0]), complex(u[1])] if key == "a" else [complex(u[0], u[1]), complex(u[0], -u[1])]
            zs += [complex(u[2], u[3]), complex(u[2], -u[3])] if key in "ce" else [complex(u[2]), complex(u[3])]
            planted.append(_roots_to_dd(zs))
        _write_shard_audit(
            out_dir, f"quartic_toms1010_stat_{key}", cases, [],
            {
                "summary": f"{n_per_sample} real quartics of sample {key.upper()} of the statistical test of ACM TOMS Algorithm 1010, with the article's distribution: {desc}.  "
                + ("The planted roots are stored beside the 320-bit oracle roots of the rounded coefficients." if planted else "320-bit oracle roots."),
                "math_family": f"toms1010_statistics_{key}",
                "failure_modes_targeted": ["statistical_tail", "vieta_cancellation"],
                "domain_tags": ["toms1010"],
                "tags": ["quartic", f"sample_{key}", "real", "statistical", "toms1010"],
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": min(1000, n_per_sample),
                "default_gates": {"max_bwd_err": 1e-13},
                "prng_seed": 20261224,
            },
            bits=320, planted_roots_dd=planted or None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "datasets_out"))
    ap.add_argument("--n-sample", type=int, default=2000)
    ap.add_argument("--n-complex", type=int, default=2000)
    ap.add_argument("--rebuild-aurentz", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen_toms_table1_26(out)
    gen_quartic_samples_a_to_f(out, args.n_sample)
    gen_quartic_cmplx_c1_c3(out, args.n_complex)
    gen_general_degree_and_certified(out)
    gen_warm_sequences(out)
    gen_aurentz_1_20(out, force=args.rebuild_aurentz)
    gen_v3_gap_and_industry_shards(out)
    gen_v4_soak_shards(out)
    gen_v5_graphics_shards(out)
    gen_v8_domain_showcase_shards(out)
    gen_v9_quartic_double_real_curated(out)
    gen_v9_quartic_near_biquad_reported(out)
    gen_v9_quartic_multiplicity_ulp_perturbed(out)
    gen_v9_audit_reported_cases(out)
    gen_v9_audit_kit_cases(out)
    gen_v9_audit_v3_cases(out)
    gen_v9_audit_v3_pairs(out)
    gen_v9_audit_v4_cases(out)
    gen_v9_audit_v4_lost_roots(out)
    gen_v9_audit_v5_cases(out)
    gen_v9_audit_v6_cases(out)
    gen_v9_audit_v7_cases(out)
    gen_v9_audit_v8_cases(out)
    gen_v9_audit_v9_cases(out)
    gen_v9_audit_v10_cases(out)
    gen_v9_audit_v11_cases(out)
    gen_v9_quartic_toms_statistics(out, args.n_sample)
    print(f"\nAll {len(list(out.glob('*.pbench*')))} public benchmark shards generated successfully in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
