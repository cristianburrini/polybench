# SPDX-License-Identifier: MIT
"""Deterministic offline generator for polybench public datasets-v2 shards (34 shards).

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


def gen_quartic_extreme_and_regressions(out_dir: Path) -> None:
    """Extreme-scale B1-B5 quartics (1e+-100..1e+-150) + known O5/B6/d20=1 near-biquadratic regressions."""
    cases: List[Tuple[str, List[float]]] = [
        # 5 known O5/B6/d20=1 regressions from Cristiano review & Remark 2024
        ("reg_o5_b6_negd_1", [-0.19522980651497368, -9.4239331806097014e-10, -8.4907325984459432e-20, -9.7603012810298893e-09, 1.0]),
        ("reg_o5_b6_negd_2", [-0.063335989860856562, 2.6884460196284228e-09, -8.7414258640237905e-20, -1.3324022505311031e-10, 1.0]),
        ("reg_fam2_b_1e-17_negd", [-18.412, 0.0, 8.0541e-17, 0.0, 1.0]),
        ("reg_fam2_b_neg3e-18", [-4.5, 0.0, -3.2e-18, 0.0, 1.0]),
        ("reg_d20_posd_exact_b0", [0.23149061763877604, 1.9886274364613226e-17, 0.0, 1.0194702039994916e-18, 1.0]),
        # Extreme-scale B1-B5 (all coeffs strictly finite FP64, triggering rescaling & overflow guards)
        ("scale_huge_1e70_real", list(_poly_from_roots_f64([1e70, -2e70, 3e69, -5e69], True))),
        ("scale_tiny_1e-70_real", list(_poly_from_roots_f64([1e-70, -2e-70, 3e-69, -5e-69], True))),
        ("scale_mixed_1e70_1e-70", list(_poly_from_roots_f64([1e70, -1e70, 1e-70, -1e-70], True))),
        ("scale_b3_huge_cmplx_pair", list(_poly_from_roots_f64([1e140 + 2e140j, 1e140 - 2e140j, 1.0, -2.0], True))),
        ("scale_b3_tiny_cmplx_pair", list(_poly_from_roots_f64([1e-140 + 2e-140j, 1e-140 - 2e-140j, 1.0, -2.0], True))),
        ("scale_mixed_1e150_1e148_10_1", list(_poly_from_roots_f64([1e150, 1e148, 10.0, 1.0], True))),
        ("scale_c4_subnormal_lead", [1e-290, -3e-290, 2e-290, -1e-290, 1e-290]),
        ("scale_c4_huge_lead", [1e290, -3e290, 2e290, -1e290, 1e290]),
        ("biquad_pos_d_d3_pos", [2.0, 0.0, 2.0, 0.0, 1.0]),
        ("biquad_zero_d", [0.0, 0.0, -1.0, 0.0, 1.0]),
    ]
    _write_shard_via_libmps(
        out_dir,
        dataset_id="quartic_extreme_scales",
        coeffs_list=[c for _, c in cases],
        kind="R64",
        bits=256,
        case_names=[nm for nm, _ in cases],
        meta={
            "summary": "Extreme-scale B1-B5 quartics (1e+-100..1e+-120, tiny/huge leading coeff) plus the 5 canonical O5/B6/d20=1 near-biquadratic regressions.",
            "math_family": "extreme_scales_and_regressions",
            "failure_modes_targeted": ["overflow_rescaling", "underflow_rescaling", "d2_near_zero_scale_collapse", "fma_cancellation", "always_d20_inversion"],
            "domain_tags": ["toms1010_remark2024", "b1_b5_edges"],
            "tags": ["quartic", "extreme_scale", "regression", "real", "mandatory"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
            "default_gates": {"max_bwd_err": 1e-12},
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


def gen_near_biquad_and_complex(out_dir: Path, n_nb: int, n_cpx: int) -> None:
    rng = np.random.default_rng(20261215)

    coeffs_nb = []
    for i in range(n_nb):
        fam = i % 4
        if fam == 0:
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
            d = -46.0 + float(rng.uniform(-1.0, 1.0))
            b = -11.0 + float(rng.uniform(-1.0, 1.0))
            c1 = float(rng.normal(0.0, 1e-10))
            c3 = float(rng.normal(0.0, 1e-10))
        else:
            c3 = 1.0
            b = 1.0 + float(rng.normal(0.0, 1e-9))
            c1 = 3.0 / 8.0 + float(rng.normal(0.0, 1e-9))
            d = float(10.0 ** rng.uniform(-10.0, -2.0))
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

    # 4. Exact multiplicities (always_full)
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
            c = [float(x) for x in _poly_from_frac_roots_exact([Fraction(r) for r in roots])]
        elif nm == "zm1_4_zp2_2_z2p1":
            c = np.polymul(np.polymul(np.poly([1]*4), np.poly([-2]*2)), [1.0, 0.0, 1.0])[::-1]
            c = [float(round(x)) for x in c]
        else:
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

    # 5. Tight off-origin near-multiple clusters (1e-3, 1e-5, 1e-7 separation) for DD-106 Taylor-shift zoom!
    tc_cases: List[Tuple[str, List[float]]] = [
        ("real_triple_sep_1e-3_at_10", list(_poly_from_roots_f64([10.0, 10.0 + 1e-3, 10.0 - 1e-3, -3.0, 1.0], True))),
        ("real_triple_sep_1e-5_at_10", list(_poly_from_roots_f64([10.0, 10.0 + 1e-5, 10.0 - 1e-5, -3.0, 1.0], True))),
        ("real_pair_sep_1e-7_at_100", list(_poly_from_roots_f64([100.0, 100.0 + 1e-7, -5.0, 2.0, -1.0], True))),
        ("cmplx_pair_sep_1e-4_at_5p3i", list(_poly_from_roots_f64([5+3j, 5-3j, 5+3.0001j, 5-3.0001j, -2.0, 1.0], True))),
        ("cmplx_pair_sep_1e-6_at_2p4i", list(_poly_from_roots_f64([2+4j, 2-4j, 2.000001+4j, 2.000001-4j, -3.0], True))),
        ("dual_clusters_real_sep_1e-4", list(_poly_from_roots_f64([-5.0, -5.0 + 1e-4, -5.0 - 1e-4, 7.0, 7.0 + 1e-4, 7.0 - 1e-4], True))),
    ]
    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_tight_clusters",
        coeffs_list=[c for _, c in tc_cases],
        kind="R64",
        bits=256,
        case_names=[nm for nm, _ in tc_cases],
        meta={
            "summary": "Off-origin real and complex tight root clusters (separation 1e-3 to 1e-7) targeting DD-106 Taylor-shift cluster zooming.",
            "math_family": "tight_clusters",
            "failure_modes_targeted": ["taylor_shift_zoom", "cluster_separation", "dd_escalation"],
            "tags": ["general_poly", "clusters", "certified", "real", "mandatory"],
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


def gen_vp_clusters_mp(out_dir: Path, force: bool = False) -> None:
    """Tier-C exact rational multiprecision cluster parity shard:
      - Cristiano De Michele examples/accuracytest_vp.cpp CASO 20, 21, 22
      - Cristiano De Michele examples/statanalysis.cpp Sample F generalized to D in {6, 8, 10, 12}
    """
    cases: List[Tuple[str, List[str]]] = []

    def add_fracs(name: str, fracs: List[Fraction]) -> None:
        cases.append((name, [f"{f.numerator}/{f.denominator}" for f in fracs]))

    # CASO 20 (deg 21): 1e-15 + ten exact double real roots at 1000*(2k+1), k=0..9
    c20_roots = [Fraction(1, 10**15)]
    for k in range(10):
        r = Fraction(1000 * (2 * k + 1))
        c20_roots.extend([r, r])
    add_fracs("vp_c20_ten_double_roots_d21", _poly_from_frac_roots_exact(c20_roots))

    # CASO 21 (deg 20): 1e-15 + 19-fold cluster at 1000 + O(1e-18)
    c21_roots = [Fraction(1, 10**15)] + [
        Fraction(1000) + Fraction(i, 19 * 10**18) for i in range(19)
    ]
    add_fracs("vp_c21_19fold_pert1e18_d20", _poly_from_frac_roots_exact(c21_roots))

    # CASO 22 (deg 51): 1e-15 + 25-fold cluster at 1000 + O(1e-32) + 25-fold cluster at 100000 + O(1e-32)
    c22_roots = [Fraction(1, 10**15)]
    c22_roots.extend(Fraction(1000) + Fraction(i, 25 * 10**32) for i in range(25))
    c22_roots.extend(Fraction(100000) + Fraction(i, 25 * 10**32) for i in range(25))
    add_fracs("vp_c22_dual_25fold_pert1e32_d51", _poly_from_frac_roots_exact(c22_roots))

    # statanalysis.cpp Sample F (higher degrees D=6, 8, 10, 12):
    # (D-1) roots clustered in [1000 - 5e-4, 1000 + 5e-4] + one tiny root 2^-48
    rng = np.random.default_rng(20261216)
    tiny_2m48 = Fraction(1, 2**48)
    for deg in (6, 8, 10, 12):
        for s_idx in range(4):
            roots_f: List[Fraction] = [tiny_2m48]
            for _ in range(deg - 1):
                off_num = int(rng.integers(-500_000, 500_001))
                roots_f.append(Fraction(1000) + Fraction(off_num, 10**9))
            add_fracs(f"statanalysis_sample_f_d{deg:02d}_{s_idx}", _poly_from_frac_roots_exact(roots_f))

    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_vp_clusters_mp",
        coeffs_list=[c for _, c in cases],
        kind="RAT",
        bits=512,
        emit_mp_hex=True,
        case_names=[nm for nm, _ in cases],
        force=force,
        meta={
            "summary": "Tier-C exact rational multiprecision cluster parity suite: accuracytest_vp.cpp Cases 20-22 (deg-21 ten double roots, deg-20 19-fold +-1e-18, deg-51 dual 25-fold +-1e-32) + statanalysis.cpp Sample F high-degree clusters (D=6, 8, 10, 12) solved at 512-bit MPSolve precision.",
            "math_family": "vp_extreme_clusters",
            "failure_modes_targeted": ["multiprecision_escalation", "extreme_multiplicity", "ultra_tight_cluster", "dual_25fold_cluster"],
            "domain_tags": ["accuracytest_vp", "statanalysis_sample_f", "mpfr_tier3"],
            "tags": ["general_poly", "multiprecision", "tier_c", "clusters", "mandatory"],
            "multiplicity_max": 25,
            "recommended_for": ["pr_gate", "nightly"],
            "sampling_policy": "always_full",
        },
    )


def gen_v3_gap_and_industry_shards(out_dir: Path, n_cmplx_nb: int = 2000) -> None:
    rng = np.random.default_rng(20261214)

    # 1. Complex near-biquadratic stress (Remark 2024 complex always_d20 monotonicity)
    cnb_coeffs: List[np.ndarray] = []
    for i in range(n_cmplx_nb):
        fam = i % 3
        a_mag = 10.0 ** float(rng.uniform(-18.0, -8.0))
        c_mag = 10.0 ** float(rng.uniform(-18.0, -8.0))
        a = a_mag * np.exp(1j * float(rng.uniform(0.0, 2.0 * math.pi)))
        c = c_mag * np.exp(1j * float(rng.uniform(0.0, 2.0 * math.pi)))
        if fam == 0:
            b = complex(float(rng.normal(0.0, 2.0)), float(rng.normal(0.0, 2.0)))
            d = complex(float(rng.normal(0.0, 2.0)), float(rng.normal(0.0, 2.0)))
        elif fam == 1:
            b_mag = 10.0 ** float(rng.uniform(-18.0, -10.0))
            b = b_mag * np.exp(1j * float(rng.uniform(0.0, 2.0 * math.pi)))
            d = complex(float(rng.uniform(-20.0, 20.0)), float(rng.uniform(-20.0, 20.0)))
        else:
            b = 0.0j if (i % 2 == 0) else (10.0 ** float(rng.uniform(-18.0, -12.0))) * np.exp(1j * float(rng.uniform(0.0, 2.0 * math.pi)))
            d = complex(float(rng.uniform(0.1, 10.0)), float(rng.uniform(-10.0, 10.0)))
        if abs(d) < 1e-6:
            d = 1.0 + 0.5j
        cnb_coeffs.append(np.array([d, c, b, a, 1.0 + 0.0j], dtype=np.complex128))
    _write_shard_via_libmps(
        out_dir,
        dataset_id="quartic_cmplx_near_biquad",
        coeffs_list=cnb_coeffs,
        kind="C64",
        bits=256,
        meta={
            "summary": f"{n_cmplx_nb} complex near-biquadratic stress quartics (Families 1-3, |c1|,|c3| in [1e-18,1e-8]) guarding Remark 2024 complex always_d20 monotonicity and O6b-free stability.",
            "math_family": "near_biquadratic_complex",
            "failure_modes_targeted": ["d20_cancellation", "complex_biquadratic", "always_d20_monotonicity"],
            "domain_tags": ["toms1010", "remark2024", "complex"],
            "tags": ["quartic", "complex", "near_biquad", "remark2024", "mandatory"],
            "recommended_for": ["pr_gate", "targeted_debug", "pareto_bench"],
            "sampling_policy": "stratified",
            "default_sample_count": 500,
        },
    )

    # 2. Complex extreme scales (B3 handle_inf_cmplx |Q|>5.64e102, B4 rmax.imag(), tiny/huge complex 1e+-70)
    def poly_from_cpx_roots(rs: Sequence[complex]) -> np.ndarray:
        p = np.array([1.0 + 0.0j], dtype=np.complex128)
        for r in rs:
            p = np.convolve(p, np.array([-complex(r), 1.0 + 0.0j], dtype=np.complex128))
        return p

    cex_cases: List[Tuple[str, np.ndarray]] = [
        ("cmplx_tiny_1e-70", poly_from_cpx_roots([1e-70 + 2e-70j, -3e-70 + 1e-70j, 2e-69 - 4e-69j, -5e-69 - 2e-69j])),
        ("cmplx_huge_1e70", poly_from_cpx_roots([1e70 + 2e70j, -3e70 + 1e70j, 2e69 - 4e69j, -5e69 - 2e69j])),
        ("cmplx_b3_huge_q_1e140", poly_from_cpx_roots([1e140 + 2e140j, -1.5e140 - 0.5e140j, 1.0 + 0.5j, -2.0 + 0.25j])),
        ("cmplx_b3_tiny_1e-140", poly_from_cpx_roots([1e-140 + 2e-140j, -1.5e-140 - 0.5e-140j, 1.0 + 0.5j, -2.0 + 0.25j])),
        ("cmplx_b4_large_imag", poly_from_cpx_roots([1.0 + 1e145j, -2.0 + 1e143j, 3.0 - 1.0j, -1.0 + 2.0j])),
        ("cmplx_b4_tiny_imag", poly_from_cpx_roots([1.0 + 1e-145j, 1.0 - 1e-145j, -2.0 + 3.0j, 4.0 - 5.0j])),
        ("cmplx_nonmonic_huge_c4", poly_from_cpx_roots([1.0 + 2.0j, -3.0 + 1.0j, 2.0 - 4.0j, -0.5 - 1.5j]) * (1e280 * (1.0 + 0.5j))),
        ("cmplx_nonmonic_tiny_c4", poly_from_cpx_roots([1.0 + 2.0j, -3.0 + 1.0j, 2.0 - 4.0j, -0.5 - 1.5j]) * (1e-280 * (1.0 - 0.5j))),
        ("cmplx_wide_4decade", poly_from_cpx_roots([1e40 + 1e39j, 1e20 - 2e19j, 1.0 + 1.0j, 1e-20 + 2e-20j])),
        ("cmplx_near_biquad_tiny_odd", np.array([2.5 - 1.5j, 1e-15 + 2e-16j, -1e-16 + 3e-17j, -2e-16 + 1e-15j, 1.0 + 0.0j], dtype=np.complex128)),
        ("cmplx_near_double_pair", poly_from_cpx_roots([10.0 + 5.0j, 10.0 + 5.0001j, -3.0 - 2.0j, -3.0 - 2.0001j])),
        ("cmplx_pure_imag_cluster", poly_from_cpx_roots([1.0j, 1.001j, -2.0j, -2.002j])),
    ]
    _write_shard_via_libmps(
        out_dir,
        dataset_id="quartic_extreme_scales_cmplx",
        coeffs_list=[c for _, c in cex_cases],
        kind="C64",
        bits=256,
        case_names=[nm for nm, _ in cex_cases],
        meta={
            "summary": "12 complex extreme-scale quartics testing B3 handle_inf_cmplx (|Q|>5.64e102), B4 rmax.imag() overflow/underflow, tiny 1e-70 / huge 1e70 complex roots, and 1e+-280 non-monic scaling.",
            "math_family": "extreme_scales_complex",
            "failure_modes_targeted": ["overflow", "underflow", "b3_handle_inf_cmplx", "b4_rmax_imag"],
            "domain_tags": ["toms1010", "feedback_b3_b4", "complex"],
            "tags": ["quartic", "complex", "extreme_scale", "mandatory"],
            "recommended_for": ["pr_gate", "targeted_debug"],
            "sampling_policy": "always_full",
        },
    )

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
    - gfx_grazing_tangent_d04     (512 grazing / near-tangent / exact-tangent quartics)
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

    # 3. gfx_grazing_tangent_d04 (512 grazing / near-tangent / exact-tangent silhouettes)
    rng3 = np.random.default_rng(50503)
    grazing: List[np.ndarray] = []
    grazing_names: List[str] = []
    gaps = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    # 128 exact double-root tangent hits (exact dyadic t0 so FP64 coeff is exact)
    for i in range(128):
        t0 = round(float(rng3.uniform(0.125, 0.875)) * 128.0) / 128.0
        t1 = round(float(rng3.uniform(1.25, 2.5)) * 16.0) / 16.0
        b1 = round(float(rng3.uniform(0.25, 1.0)) * 16.0) / 16.0
        # ((t - t0)^2) * ((t - t1)^2 + b1^2)
        q1 = np.array([t0 * t0, -2.0 * t0, 1.0], dtype=np.float64)
        q2 = np.array([t1 * t1 + b1 * b1, -2.0 * t1, 1.0], dtype=np.float64)
        grazing.append(np.convolve(q1, q2))
        grazing_names.append(f"exact_tangent_{i:03d}")
    # 128 near-tangent interior hits: ((t - t0)^2 - gap^2) * ((t - t1)^2 + b1^2)
    for i in range(128):
        gap = gaps[i % len(gaps)]
        t0 = float(rng3.uniform(0.12, 0.88))
        t1 = float(rng3.uniform(1.2, 2.5))
        b1 = float(rng3.uniform(0.2, 1.0))
        q1 = np.array([t0 * t0 - gap * gap, -2.0 * t0, 1.0], dtype=np.float64)
        q2 = np.array([t1 * t1 + b1 * b1, -2.0 * t1, 1.0], dtype=np.float64)
        grazing.append(np.convolve(q1, q2))
        grazing_names.append(f"near_hit_gap{gap:.0e}_{i:03d}")
    # 128 near-tangent exterior misses: ((t - t0)^2 + gap^2) * ((t - t1)^2 + b1^2)
    for i in range(128):
        gap = gaps[i % len(gaps)]
        t0 = float(rng3.uniform(0.12, 0.88))
        t1 = float(rng3.uniform(1.2, 2.5))
        b1 = float(rng3.uniform(0.2, 1.0))
        q1 = np.array([t0 * t0 + gap * gap, -2.0 * t0, 1.0], dtype=np.float64)
        q2 = np.array([t1 * t1 + b1 * b1, -2.0 * t1, 1.0], dtype=np.float64)
        grazing.append(np.convolve(q1, q2))
        grazing_names.append(f"near_miss_gap{gap:.0e}_{i:03d}")
    # 128 double-grazing silhouettes: one hit at t0 and one second feature at t2 in (0, 1)
    for i in range(128):
        gap = gaps[i % len(gaps)]
        t0 = float(rng3.uniform(0.12, 0.42))
        t2 = float(rng3.uniform(0.58, 0.88))
        q1 = np.array([t0 * t0 - gap * gap, -2.0 * t0, 1.0], dtype=np.float64)
        q2 = np.array([t2 * t2 + 0.04, -2.0 * t2, 1.0], dtype=np.float64)
        grazing.append(np.convolve(q1, q2))
        grazing_names.append(f"silhouette_pair_{i:03d}")
    _write_shard_via_libmps(
        out_dir,
        dataset_id="gfx_grazing_tangent_d04",
        coeffs_list=grazing,
        kind="R64",
        bits=256,
        case_names=grazing_names,
        meta={
            "summary": "512 grazing-angle silhouette quartics on [0, 1]: exact double-root tangents, near-tangent hits (gap 1e-2..1e-6), and near-tangent misses.",
            "math_family": "grazing_silhouette_quartic",
            "failure_modes_targeted": ["grazing_double_root", "near_tangent_miss", "silhouette_noise"],
            "domain_tags": ["graphics", "ray_tracing", "grazing", "interval_01"],
            "tags": ["graphics", "ray_tracing", "quartic", "real", "mandatory"],
            "multiplicity_max": 2,
            "recommended_for": ["pr_gate", "graphics_bench", "targeted_debug"],
            "sampling_policy": "always_full",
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


def gen_v7_qd_shards(out_dir: Path, force: bool = False) -> None:
    """4 certified 512-bit exact-FP64 Quad-Double (Tier 2.5, kappa in [1e16, 1e44]) shards (datasets-v7)."""

    def mignotte_real(deg: int, a: int, k: int = 2, sign: int = -1) -> np.ndarray:
        """x^deg + sign * (a*x - 1)^k in ascending order (exact integer FP64 coeffs)."""
        # (a*x - 1)^k via binomial expansion
        c = np.zeros(deg + 1, dtype=np.float64)
        c[deg] = 1.0
        for j in range(k + 1):
            term = math.comb(k, j) * (a ** j) * ((-1) ** (k - j))
            c[j] += float(sign * term)
        return c

    def mignotte_cmplx(deg: int, ar: int, ai: int, k: int = 2) -> np.ndarray:
        """z^deg - ((ar + i*ai)*z - 1)^k in ascending order (exact integer C64 coeffs)."""
        c = np.zeros(deg + 1, dtype=np.complex128)
        c[deg] = 1.0 + 0.0j
        a = complex(ar, ai)
        for j in range(k + 1):
            term = math.comb(k, j) * (a ** j) * ((-1) ** (k - j))
            c[j] -= term
        return c

    def exact_frac_to_f64(c_frac: Sequence[Fraction], label: str) -> np.ndarray:
        arr = np.empty(len(c_frac), dtype=np.float64)
        for i, v in enumerate(c_frac):
            fv = float(v)
            if not math.isfinite(fv) or Fraction.from_float(fv) != v:
                raise ValueError(f"{label}: coeff[{i}]={v} is not bit-exact in float64")
            arr[i] = fv
        return arr

    def poly_from_cpx_dyadic(roots: Sequence[Tuple[Fraction, Fraction]], label: str) -> np.ndarray:
        """Exact Gaussian-rational expansion verified bit-exact in complex128."""
        c: List[Tuple[Fraction, Fraction]] = [(Fraction(1), Fraction(0))]
        for rr, ri in roots:
            nxt: List[Tuple[Fraction, Fraction]] = [(Fraction(0), Fraction(0))] * (len(c) + 1)
            for i, (vr, vi) in enumerate(c):
                # -r * v
                pr = -(vr * rr - vi * ri)
                pi = -(vr * ri + vi * rr)
                nxt[i] = (nxt[i][0] + pr, nxt[i][1] + pi)
                nxt[i + 1] = (nxt[i + 1][0] + vr, nxt[i + 1][1] + vi)
            c = nxt
        arr = np.empty(len(c), dtype=np.complex128)
        for i, (vr, vi) in enumerate(c):
            fr, fi = float(vr), float(vi)
            if not (math.isfinite(fr) and math.isfinite(fi)):
                raise ValueError(f"{label}: non-finite coeff[{i}]")
            if Fraction.from_float(fr) != vr or Fraction.from_float(fi) != vi:
                raise ValueError(f"{label}: coeff[{i}]=({vr}, {vi}) not bit-exact in complex128")
            arr[i] = complex(fr, fi)
        return arr

    # 1. poly_qd_high_cond_fp64 (48 real exact-FP64 polys, kappa in [1e16, 1e44])
    hc_cases: List[Tuple[str, np.ndarray]] = []
    for d in (16, 18, 20, 22, 24, 26, 28, 30, 32):
        hc_cases.append((f"mignotte_k2_d{d}_a100", mignotte_real(d, 100, k=2, sign=-1)))
    for d in (14, 16, 18, 20, 22):
        hc_cases.append((f"mignotte_k2_d{d}_a500", mignotte_real(d, 500, k=2, sign=-1)))
    for d in (14, 16, 18, 20):
        hc_cases.append((f"mignotte_k2_d{d}_a1000", mignotte_real(d, 1000, k=2, sign=-1)))
    for d in (16, 20, 24, 28, 32):
        hc_cases.append((f"mignotte_cmplxpair_d{d}_a100", mignotte_real(d, 100, k=2, sign=+1)))
    for d in (14, 16, 18, 20, 22):
        hc_cases.append((f"mignotte_cmplxpair_d{d}_a1000", mignotte_real(d, 1000, k=2, sign=+1)))
    for d in (12, 15, 18, 21, 24):
        hc_cases.append((f"mignotte_k3_d{d}_a50", mignotte_real(d, 50, k=3, sign=-1)))
    for d in (12, 15, 18, 21, 24):
        hc_cases.append((f"mignotte_k3_d{d}_a100", mignotte_real(d, 100, k=3, sign=-1)))
    for d in (12, 16, 20):
        hc_cases.append((f"mignotte_k4_d{d}_a20", mignotte_real(d, 20, k=4, sign=-1)))
    for d in (12, 16, 20):
        hc_cases.append((f"mignotte_k4_d{d}_a50", mignotte_real(d, 50, k=4, sign=-1)))
    for w_deg in (18, 19, 20):
        c_w = _poly_from_frac_roots_exact([Fraction(k) for k in range(1, w_deg + 1)])
        hc_cases.append((f"wilkinson_fp64_w{w_deg}", np.array([float(v) for v in c_w], dtype=np.float64)))
    c_ws = _poly_from_frac_roots_exact([Fraction(30 + k) for k in range(1, 13)])
    hc_cases.append(("wilkinson_shifted_w12_p30", np.array([float(v) for v in c_ws], dtype=np.float64)))
    assert len(hc_cases) == 48

    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_qd_high_cond_fp64",
        coeffs_list=[c for _, c in hc_cases],
        kind="R64",
        bits=512,
        case_names=[nm for nm, _ in hc_cases],
        emit_mp_hex=True,
        force=force,
        meta={
            "summary": "48 real exact-FP64 ill-conditioned polynomials (kappa in [1e16, 1e44]): Mignotte k=2/3/4 real & conjugate pairs, Wilkinson W18-W20, and shifted Wilkinson — defeating DD-106 and certifying in QD-212.",
            "math_family": "qd212_high_condition_real",
            "failure_modes_targeted": ["dd106_floor_exceeded", "ultra_tight_pair", "ultra_tight_triple_quad", "high_condition_fp64"],
            "domain_tags": ["tier_qd", "high_cond", "mignotte", "wilkinson"],
            "tags": ["tier_qd", "general_poly", "certified", "real", "high_cond", "mandatory"],
            "multiplicity_max": 1,
            "recommended_for": ["pr_gate", "targeted_debug", "pareto_bench"],
            "sampling_policy": "always_full",
        },
    )

    # 2. poly_qd_exact_multiplicity_fp64 (24 real exact-FP64 polys, exact m=4..8)
    F = Fraction
    em_specs: List[Tuple[str, List[Fraction]]] = [
        ("mult4_pure_1p5", _poly_from_frac_roots_exact([F(3, 2)] * 4)),
        ("mult4_pure_m2p5", _poly_from_frac_roots_exact([F(-5, 2)] * 4)),
        ("mult5_pure_1p25", _poly_from_frac_roots_exact([F(5, 4)] * 5)),
        ("mult5_pure_m0p75", _poly_from_frac_roots_exact([F(-3, 4)] * 5)),
        ("mult6_pure_1p25", _poly_from_frac_roots_exact([F(5, 4)] * 6)),
        ("mult6_pure_m1p5", _poly_from_frac_roots_exact([F(-3, 2)] * 6)),
        ("mult7_pure_0p5", _poly_from_frac_roots_exact([F(1, 2)] * 7)),
        ("mult7_pure_1p0", _poly_from_frac_roots_exact([F(1)] * 7)),
        ("mult8_pure_0p5", _poly_from_frac_roots_exact([F(1, 2)] * 8)),
        ("mult8_pure_1p0", _poly_from_frac_roots_exact([F(1)] * 8)),
        ("mult4_mixed_simple", _poly_from_frac_roots_exact([F(3, 2)] * 4 + [F(-2), F(3)])),
        ("mult5_mixed_cmplx", _poly_from_complex_frac_pairs_exact([F(5, 4)] * 5, [(F(0), F(1))])),
        ("mult6_mixed_simple", _poly_from_frac_roots_exact([F(1)] * 6 + [F(-2), F(4)])),
        ("mult7_mixed_cmplx", _poly_from_complex_frac_pairs_exact([F(1, 2)] * 7, [(F(0), F(2))])),
        ("mult8_mixed_simple", _poly_from_frac_roots_exact([F(1)] * 8 + [F(-3), F(2)])),
        ("mult4_4_twin", _poly_from_frac_roots_exact([F(2)] * 4 + [F(-3, 2)] * 4)),
        ("mult5_5_twin", _poly_from_frac_roots_exact([F(1)] * 5 + [F(-1)] * 5)),
        ("mult6_4_twin", _poly_from_frac_roots_exact([F(1)] * 6 + [F(-2)] * 4)),
        ("mult4_conj_1pi", _poly_from_complex_frac_pairs_exact([], [(F(1), F(1))] * 4)),
        ("mult4_conj_m0p5_0p5i", _poly_from_complex_frac_pairs_exact([], [(F(-1, 2), F(1, 2))] * 4)),
        ("mult5_conj_1_0p5i", _poly_from_complex_frac_pairs_exact([], [(F(1), F(1, 2))] * 5)),
        ("mult6_conj_0_1i", _poly_from_complex_frac_pairs_exact([], [(F(0), F(1))] * 6)),
        ("mult4_conj_plus_mult4_real", _poly_from_complex_frac_pairs_exact([F(-2)] * 4, [(F(1), F(1))] * 4)),
        ("mult4_conj_plus_mult2_real", _poly_from_complex_frac_pairs_exact([F(1)] * 2, [(F(-1), F(2))] * 4)),
    ]
    assert len(em_specs) == 24
    em_coeffs = [exact_frac_to_f64(cf, nm) for nm, cf in em_specs]
    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_qd_exact_multiplicity_fp64",
        coeffs_list=em_coeffs,
        kind="R64",
        bits=512,
        case_names=[nm for nm, _ in em_specs],
        emit_mp_hex=True,
        force=force,
        meta={
            "summary": "24 real bit-exact FP64 polynomials with exact algebraic multiplicities m=4..8 (pure, mixed with simple roots, twin high-multiplicity, and complex-conjugate high-multiplicity).",
            "math_family": "qd212_exact_multiplicity_real",
            "failure_modes_targeted": ["exact_multiplicity_m4_to_m8", "puiseux_radius_tightening", "no_false_isolation"],
            "domain_tags": ["tier_qd", "multiplicity", "cluster"],
            "tags": ["tier_qd", "general_poly", "certified", "real", "multiplicity", "mandatory"],
            "multiplicity_max": 8,
            "recommended_for": ["pr_gate", "targeted_debug", "pareto_bench"],
            "sampling_policy": "always_full",
        },
    )

    # 3. poly_qd_cmplx_clusters_fp64 (24 complex exact-FP64 polys, off-origin clusters + 2^+/-120..160 scaling)
    cc_cases: List[Tuple[str, np.ndarray]] = []
    for (ar, ai, tag) in ((80, 60, "80_60i"), (100, 100, "100_100i"), (600, 800, "600_800i")):
        for d in (16, 20, 24):
            cc_cases.append((f"cmplx_mignotte_k2_d{d}_{tag}", mignotte_cmplx(d, ar, ai, k=2)))
    for d in (12, 15, 18):
        cc_cases.append((f"cmplx_mignotte_k3_d{d}_60_80i", mignotte_cmplx(d, 60, 80, k=3)))
    # 6 exact dyadic off-origin complex multiplicities
    cc_dyadic_specs: List[Tuple[str, List[Tuple[Fraction, Fraction]]]] = [
        ("cmplx_mult4_1_2i", [(F(1), F(2))] * 4),
        ("cmplx_mult5_m1p5_0p5i", [(F(-3, 2), F(1, 2))] * 5),
        ("cmplx_mult6_0p5_m1p25i", [(F(1, 2), F(-5, 4))] * 6),
        ("cmplx_mult4_mixed", [(F(1), F(1))] * 4 + [(F(-2), F(3)), (F(3), F(-1))]),
        ("cmplx_mult5_mixed", [(F(2), F(-1))] * 5 + [(F(-1), F(-2)), (F(0), F(1, 2))]),
        ("cmplx_mult4_4_twin", [(F(1), F(1, 2))] * 4 + [(F(-1), F(-1, 2))] * 4),
    ]
    for nm, rts in cc_dyadic_specs:
        cc_cases.append((nm, poly_from_cpx_dyadic(rts, nm)))
    # 6 extreme power-of-2 scaled complex polynomials (testing bit-exact ldexp rescaling)
    for exp_s, tag in ((120, "p120"), (-120, "m120"), (160, "p160"), (-160, "m160")):
        sf = F(1 << exp_s) if exp_s >= 0 else F(1, 1 << (-exp_s))
        cc_cases.append((f"cmplx_scale_{tag}_mult4", poly_from_cpx_dyadic([(sf, sf)] * 4, f"scale_{tag}")))
    for exp_s, tag in ((30, "p30"), (-30, "m30")):
        # z^16 - s^16 * ((100 + 100i)*(z/s) - 1)^2 = z^16 - s^14*(20000i)*z^2 + s^15*(200+200i)*z - s^16
        c = np.zeros(17, dtype=np.complex128)
        c[16] = 1.0 + 0.0j
        c[2] = complex(0.0, -math.ldexp(20000.0, 14 * exp_s))
        c[1] = complex(math.ldexp(200.0, 15 * exp_s), math.ldexp(200.0, 15 * exp_s))
        c[0] = complex(-math.ldexp(1.0, 16 * exp_s), 0.0)
        cc_cases.append((f"cmplx_scale_{tag}_mignotte_d16", c))
    assert len(cc_cases) == 24

    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_qd_cmplx_clusters_fp64",
        coeffs_list=[c for _, c in cc_cases],
        kind="C64",
        bits=512,
        case_names=[nm for nm, _ in cc_cases],
        emit_mp_hex=True,
        force=force,
        meta={
            "summary": "24 complex exact-FP64 ill-conditioned & clustered polynomials: complex Mignotte k=2/3, off-origin exact multiplicities m=4..6, and extreme power-of-2 scaled clusters (2^+/-120..160).",
            "math_family": "qd212_complex_clusters",
            "failure_modes_targeted": ["complex_high_cond", "off_origin_cmplx_multiplicity", "qd_subnormal_rescaling"],
            "domain_tags": ["tier_qd", "complex", "high_cond", "extreme_scale"],
            "tags": ["tier_qd", "general_poly", "certified", "complex", "high_cond", "mandatory"],
            "multiplicity_max": 6,
            "recommended_for": ["pr_gate", "targeted_debug", "pareto_bench"],
            "sampling_policy": "always_full",
        },
    )

    # 4. poly_qd_mixed_batch_stress.pbench.gz (2,048 deg-16 real polys: 98% easy / 1.5% DD-106 / 0.5% QD-212)
    rng = np.random.default_rng(70704)
    n_total = 2048
    n_qd = 10
    n_dd = 31
    n_easy = n_total - n_dd - n_qd
    mix_polys: List[np.ndarray] = []

    # 2,007 easy well-conditioned degree-16 real polynomials (8 conjugate pairs on separated radii)
    for _ in range(n_easy):
        radii = rng.uniform(0.4, 2.5, size=8)
        angles = np.linspace(0.15, math.pi - 0.15, 8) + rng.uniform(-0.08, 0.08, size=8)
        rts: List[complex] = []
        for r, ang in zip(radii, angles):
            z = complex(float(r * math.cos(ang)), float(r * math.sin(ang)))
            rts.append(z)
            rts.append(z.conjugate())
        mix_polys.append(_poly_from_roots_f64(rts, real_coeffs=True))

    # 31 DD-106 tier degree-16 polynomials (Mignotte a=10..30 + W16)
    dd_as = [10, 12, 14, 15, 16, 18, 20, 22, 24, 25, 28, 30]
    for i in range(n_dd):
        if i % 5 == 0:
            c_w16 = _poly_from_frac_roots_exact([Fraction(k) for k in range(1, 17)])
            arr = np.array([float(v) for v in c_w16], dtype=np.float64)
            arr[0] *= 1.0 + 1e-6 * (i + 1)
            mix_polys.append(arr)
        else:
            a_val = dd_as[i % len(dd_as)]
            sgn = -1 if (i % 2 == 0) else +1
            mix_polys.append(mignotte_real(16, a_val, k=2, sign=sgn))

    # 10 QD-212 tier degree-16 polynomials (kappa in [1e22, 1e34], failing DD-106 and certifying in QD-212)
    qd_specs = [
        (1000, 2, -1), (1500, 2, -1), (2000, 2, -1), (3000, 2, -1),
        (1000, 2, +1), (1500, 2, +1), (2000, 2, +1), (3000, 2, +1),
        (100, 3, -1), (200, 3, -1),
    ]
    for a_val, k_val, sgn in qd_specs:
        mix_polys.append(mignotte_real(16, a_val, k=k_val, sign=sgn))

    assert len(mix_polys) == n_total
    perm = rng.permutation(n_total)
    mix_polys = [mix_polys[int(k)] for k in perm]

    _write_shard_via_libmps(
        out_dir,
        dataset_id="poly_qd_mixed_batch_stress",
        coeffs_list=mix_polys,
        kind="R64",
        bits=512,
        emit_mp_hex=True,
        compress=True,
        force=force,
        meta={
            "summary": "2,048 degree-16 real exact-FP64 mixed-batch stress shard (98.0% easy FP64 / 1.5% DD-106 / 0.5% QD-212) verifying selective escalation and low amortized batch latency.",
            "math_family": "qd212_mixed_batch_stress",
            "failure_modes_targeted": ["selective_escalation", "amortized_throughput", "mixed_tier_certification"],
            "domain_tags": ["tier_qd", "mixed_batch", "throughput"],
            "tags": ["tier_qd", "general_poly", "certified", "real", "mixed_batch"],
            "multiplicity_max": 1,
            "recommended_for": ["pr_gate", "pareto_bench"],
            "sampling_policy": "always_full",
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "datasets_out"))
    ap.add_argument("--n-sample", type=int, default=2000)
    ap.add_argument("--n-near-biquad", type=int, default=4000)
    ap.add_argument("--n-complex", type=int, default=2000)
    ap.add_argument("--rebuild-aurentz", action="store_true")
    ap.add_argument("--only-vp-clusters", action="store_true")
    ap.add_argument("--only-v7-qd", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.only_vp_clusters:
        gen_vp_clusters_mp(out, force=True)
        print(f"\nGenerated poly_vp_clusters_mp.pbench in {out}")
        return 0
    if args.only_v7_qd:
        gen_v7_qd_shards(out, force=True)
        print(f"\nGenerated 4 datasets-v7 QD-212 shards in {out}")
        return 0
    gen_toms_table1_26(out)
    gen_quartic_extreme_and_regressions(out)
    gen_quartic_samples_a_to_f(out, args.n_sample)
    gen_near_biquad_and_complex(out, args.n_near_biquad, args.n_complex)
    gen_general_degree_and_certified(out)
    gen_warm_sequences(out)
    gen_aurentz_1_20(out, force=args.rebuild_aurentz)
    gen_vp_clusters_mp(out, force=args.rebuild_aurentz)
    gen_v3_gap_and_industry_shards(out, n_cmplx_nb=args.n_complex)
    gen_v4_soak_shards(out)
    gen_v5_graphics_shards(out)
    gen_v7_qd_shards(out, force=args.rebuild_aurentz)
    print(f"\nAll 56 public shards generated successfully in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
