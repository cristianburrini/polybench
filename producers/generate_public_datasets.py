# SPDX-License-Identifier: MIT
"""Deterministic offline generator for polybench public datasets-v1 shards.

Uses bit-exact IEEE-754 binary dyadic / exact rational input into MPSolve 3.2 (libmps)
at 256-bit (Tier A/B) and 512-bit (Tier C Aurentz 1-20) precision.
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
    """Ascending coefficients c_0 .. c_D from roots."""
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


def _poly_from_int_roots_exact(roots: Sequence[int]) -> List[Fraction]:
    c = [Fraction(1)]
    for r in roots:
        nxt = [Fraction(0)] * (len(c) + 1)
        for i, v in enumerate(c):
            nxt[i] -= v * r
            nxt[i + 1] += v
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
) -> Path:
    out_path = out_dir / f"{dataset_id}.pbench"
    if out_path.exists() and out_path.stat().st_size > 128:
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

    out_path = out_dir / f"{dataset_id}.pbench"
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

    # Exact monic (a, b, c, d) for x^4 + a x^3 + b x^2 + c x + d -> ascending [d, c, b, a, 1.0]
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
            "summary": "All 26 canonical ACM TOMS Algorithm 1010 Table 1 + Remark 2022/2024 cases (plus accuracytest variants 115, 118) with both 256-bit MPSolve roots and exact planted Vieta roots.",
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

    # Samples A-F matching ACM TOMS 2020 Sec 3.2 & Remark 2022
    specs = {
        "a": ("4 real roots, log-uniform in [-1e6, 1e6]", ["quartic", "sample_a", "real", "statistical"]),
        "b": ("4 real roots, 2 orders-of-magnitude spread", ["quartic", "sample_b", "real", "statistical"]),
        "c": ("2 real + 1 complex conjugate pair", ["quartic", "sample_c", "real", "statistical"]),
        "d": ("2 complex conjugate pairs", ["quartic", "sample_d", "real", "statistical"]),
        "e": ("Random coefficients in [-1e4, 1e4]", ["quartic", "sample_e", "real", "statistical"]),
        "f": ("Remark 2022 Sample F: random monic coeffs in [-10, 10] with d=1", ["quartic", "sample_f", "real", "statistical"]),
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


def gen_near_biquad_and_complex(out_dir: Path, n_nb: int, n_cpx: int) -> None:
    rng = np.random.default_rng(20261215)

    # Near-biquadratic real families (Remark 2024 + d2~0 negative-d FMA cancellation)
    coeffs_nb = []
    for i in range(n_nb):
        fam = i % 4
        if fam == 0:
            # Fam 3 negative-d near-biquadratic: x^4 + c3*x^3 + b*x^2 + c1*x + d
            d = float(rng.uniform(-20.0, -0.05))
            b = float(rng.choice([-1.0, 1.0]) * (10.0 ** rng.uniform(-20.0, -8.0))) if (i % 8 != 0) else 0.0
            c1 = float(rng.choice([-1.0, 1.0]) * (10.0 ** rng.uniform(-18.0, -8.0)))
            c3 = float(rng.choice([-1.0, 1.0]) * (10.0 ** rng.uniform(-18.0, -8.0)))
        elif fam == 1:
            d = float(rng.uniform(0.05, 20.0))
            b = float(rng.uniform(-20.0, 20.0))
            c1 = float(rng.choice([-1.0, 1.0]) * (10.0 ** rng.uniform(-16.0, -7.0)))
            c3 = float(rng.choice([-1.0, 1.0]) * (10.0 ** rng.uniform(-16.0, -7.0)))
        elif fam == 2:
            # Near-exact biquadratic around Remark 2024 Case 26 (x^4 - 11x^2 - 46)
            d = -46.0 + float(rng.uniform(-1.0, 1.0))
            b = -11.0 + float(rng.uniform(-1.0, 1.0))
            c1 = float(rng.normal(0.0, 1e-10))
            c3 = float(rng.normal(0.0, 1e-10))
        else:
            # Depressed near-d2=0 (Case 23 neighborhood)
            a = 1.0
            b = 1.0 + float(rng.normal(0.0, 1e-9))
            c1 = 3.0 / 8.0 + float(rng.normal(0.0, 1e-9))
            d = float(10.0 ** rng.uniform(-10.0, -2.0))
            c3 = a
        coeffs_nb.append([d, c1, b, c3, 1.0])

    _write_shard_via_libmps(
        out_dir,
        dataset_id="quartic_near_biquad_stress",
        coeffs_list=coeffs_nb,
        kind="R64",
        bits=256,
        meta={
            "summary": f"{n_nb} real near-biquadratic & d2~0 quartics targeting scale collapse, FMA cancellation, and exact-zero biquadratic gate blind spots.",
            "math_family": "near-biquadratic",
            "failure_modes_targeted": ["d2_near_zero_scale_collapse", "fma_cancellation", "always_d20_inversion"],
            "domain_tags": ["toms1010_remark2024", "ellipsoid_md"],
            "tags": ["quartic", "near-biquad", "real", "statistical"],
            "recommended_for": ["pr_gate", "targeted_debug", "pareto_bench"],
            "sampling_policy": "stratified",
            "default_sample_count": min(1500, n_nb),
            "default_gates": {"max_bwd_err": 1e-10},
        },
    )

    # Complex quartics (C1 well-separated, C2 wide-scale, C3 near-biquadratic complex)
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

    # 1. Well-conditioned degrees 5, 8, 12, 16, 20 (separate uniform-degree shards for zero-copy flat_view!)
    for deg in (5, 8, 12, 16):
        n = 512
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
                "failure_modes_targeted": ["general_degree_throughput", "ehrlich_aberth_convergence"],
                "tags": ["general_poly", f"deg{deg}", "real", "statistical"],
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": 256,
            },
        )

    # 2. Wilkinson, Mignotte, Orthogonal (always_full, variable degree)
    wmo_coeffs = []
    wmo_names = []
    for d in (10, 12, 14, 15):
        c = [float(x) for x in _poly_from_int_roots_exact(range(1, d + 1))]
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
    # Chebyshev T_12 & T_16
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

    # 3. Exact multiplicities (always_full)
    mult_specs = [
        ("z3_zm2_3_zp3", [0, 0, 0, 2, 2, 2, -3]),
        ("zm1_4_zp2_2_z2p1", None),
        ("zm2_5_zp3_4_z2p1", None),
        ("double_triple_mix", [-1, -1, 2, 2, 2, 5]),
    ]
    m_coeffs = []
    m_names = []
    for nm, roots in mult_specs:
        if roots is not None:
            c = [float(x) for x in _poly_from_int_roots_exact(roots)]
        elif nm == "zm1_4_zp2_2_z2p1":
            # (z-1)^4 (z+2)^2 (z^2+1)
            c = np.polymul(np.polymul(np.poly([1]*4), np.poly([-2]*2)), [1.0, 0.0, 1.0])[::-1]
            c = [float(round(x)) for x in c]
        else:
            # (z-2)^5 (z+3)^4 (z^2+1)
            c = np.polymul(np.polymul(np.poly([2]*5), np.poly([-3]*4)), [1.0, 0.0, 1.0])[::-1]
            c = [float(round(x)) for x in c]
        m_coeffs.append(c)
        m_names.append(nm)

    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_exact_multiplicity",
        coeffs_list=m_coeffs,
        kind="R64",
        bits=256,
        case_names=m_names,
        meta={
            "summary": "Exact high-multiplicity polynomials (up to 5-fold roots) for Bini-Fiorentino cluster certification & Rouché soundness.",
            "math_family": "exact_multiplicity",
            "failure_modes_targeted": ["multiple_roots", "cluster_detection", "rouche_soundness"],
            "tags": ["general_poly", "multiplicity", "certified", "mandatory"],
            "multiplicity_max": 5,
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
        },
    )

    # 4. Tier A (<= 24-bit FP32 exact) shared across FP32, FP64, DD106, MPFR!
    for deg in (4, 8):
        n = 512
        coeffs_f32 = []
        for _ in range(n):
            # Exact small integer/half-integer coefficients representable in 24-bit float with 0 rounding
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
    for deg, delta, lanes, steps in [(4, 1e-6, 256, 10), (4, 1e-4, 256, 10), (8, 1e-4, 128, 10)]:
        coeffs = []
        deltas = []
        lane_offsets = [0]
        for _ in range(lanes):
            # Start from well-conditioned base poly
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
                "summary": f"{lanes} independent warm-start continuation trajectories x {steps} steps (deg={deg}, delta={d_tag}).",
                "math_family": "warm_start_continuation",
                "failure_modes_targeted": ["warm_drift", "warm_miss_fallback", "trajectory_tracking"],
                "tags": ["sequence", "warm_start", f"deg{deg}", "real"],
                "recommended_for": ["pr_gate", "pareto_bench"],
                "sampling_policy": "stratified",
                "default_sample_count": lanes // 2,
                "default_gates": {"max_bwd_err": 1e-11},
            },
        )


def gen_aurentz_1_20(out_dir: Path) -> None:
    """Tier-C MP_RATIONAL shard containing Aurentz et al. (2015) representative high-precision suite + W_20/W_30."""
    cases: List[Tuple[str, List[str]]] = []

    # Wilkinson W_10, W_15, W_20, W_30 (exact integer rationals!)
    for d in (10, 15, 20, 30):
        c = _poly_from_int_roots_exact(range(1, d + 1))
        cases.append((f"wilkinson_W{d}", [f"{x.numerator}/{x.denominator}" for x in c]))

    # Reciprocal Wilkinson W_20 (reversed coeffs)
    w20 = _poly_from_int_roots_exact(range(1, 21))
    cases.append(("reciprocal_wilkinson_W20", [f"{x.numerator}/{x.denominator}" for x in reversed(w20)]))

    # Powers of 2: prod_{k=1..20} (x - 2^(-k))
    c_p2 = [Fraction(1)]
    for k in range(1, 21):
        r = Fraction(1, 1 << k)
        nxt = [Fraction(0)] * (len(c_p2) + 1)
        for i, v in enumerate(c_p2):
            nxt[i] -= v * r
            nxt[i + 1] += v
        c_p2 = nxt
    cases.append(("powers_of_two_d20", [f"{x.numerator}/{x.denominator}" for x in c_p2]))

    # Ultra-tight Mignotte-14: x^14 - (1000x - 1)^2 (gap ~ 2e-24!)
    mig14 = ["0/1"] * 15
    mig14[0] = "-1/1"
    mig14[1] = "2000/1"
    mig14[2] = "-1000000/1"
    mig14[14] = "1/1"
    cases.append(("mignotte_14_gap2e-24", mig14))

    # 19-fold root at 1000 + simple root at 10^-15: (x - 1000)^19 * (x - 10^-15)
    c19 = _poly_from_int_roots_exact([1000] * 19)
    r_tiny = Fraction(1, 10**15)
    nxt = [Fraction(0)] * (len(c19) + 1)
    for i, v in enumerate(c19):
        nxt[i] -= v * r_tiny
        nxt[i + 1] += v
    cases.append(("aurentz_19fold_1000_plus_1e-15", [f"{x.numerator}/{x.denominator}" for x in nxt]))

    # Shifted triple cluster: ((x - 1000)^3 - 10^-18)(x + 5)(x - 2)
    # (x-1000)^3 - 10^-18 = x^3 - 3000 x^2 + 3e6 x - (1e9 + 1e-18)
    p3 = [Fraction(-10**9) - Fraction(1, 10**18), Fraction(3 * 10**6), Fraction(-3000), Fraction(1)]
    p2 = [Fraction(-10), Fraction(3), Fraction(1)]  # (x+5)(x-2) = x^2 + 3x - 10
    p5 = [Fraction(0)] * 6
    for i, a in enumerate(p3):
        for j, b in enumerate(p2):
            p5[i + j] += a * b
    cases.append(("shifted_triple_cluster_1000", [f"{x.numerator}/{x.denominator}" for x in p5]))

    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_aurentz_mp",
        coeffs_list=[c for _, c in cases],
        kind="RAT",
        bits=512,
        emit_mp_hex=True,
        case_names=[nm for nm, _ in cases],
        meta={
            "summary": "Tier-C exact rational high-precision suite (W10-W30, reciprocal W20, powers of 2, Mignotte-14 gap 2e-24, 19-fold+1e-15, shifted triple cluster) solved at 512-bit MPSolve precision.",
            "math_family": "aurentz_multiprecision",
            "failure_modes_targeted": ["multiprecision_escalation", "extreme_multiplicity", "ultra_tight_cluster"],
            "domain_tags": ["aurentz2015", "mpfr_tier3"],
            "tags": ["general_poly", "multiprecision", "tier_c", "mandatory"],
            "multiplicity_max": 19,
            "recommended_for": ["pr_gate", "nightly"],
            "sampling_policy": "always_full",
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "datasets_out"))
    ap.add_argument("--n-sample", type=int, default=2000, help="Polys per Samples A-F shard")
    ap.add_argument("--n-near-biquad", type=int, default=4000, help="Polys in near-biquadratic shard")
    ap.add_argument("--n-complex", type=int, default=2000, help="Polys in complex quartic shard")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gen_toms_table1_26(out)
    gen_quartic_samples_a_to_f(out, args.n_sample)
    gen_near_biquad_and_complex(out, args.n_near_biquad, args.n_complex)
    gen_general_degree_and_certified(out)
    gen_warm_sequences(out)
    gen_aurentz_1_20(out)
    print(f"\nAll public shards generated successfully in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
