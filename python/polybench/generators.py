# SPDX-License-Identifier: MIT
"""Deterministic SplitMix64 procedural polynomial soak generators (bit-identical mirror of C++ generators.hpp)."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

from .format import (
    DatasetKind,
    HeaderFlags,
    LoadedDataset,
    NumericType,
    PbenchHeader,
    PolyRecord,
    compute_coeff_hash,
    fnv1a_64,
)
from .runner import SplitMix64


PROCEDURAL_RECIPES: List[str] = [
    "near_biquad_fam123_real",
    "near_biquad_cmplx",
    "toms_sample_f",
    "toms_sample_a",
    "toms_sample_b",
    "quartic_balanced_real",
    "quartic_cmplx",
    "gfx_ray_torus_01",
    "gfx_ray_bezier_d06_01",
    "poly_gaussian_dense",
    "statanalysis_general_d",
    "fp32_tier_a_24b",
    "warm_continuation",
]


@dataclass
class ProceduralSpec:
    recipe: str
    count: int = 65536
    degree: int = 4
    steps: int = 1
    seed: int = 0x20261216
    is_complex: bool = False
    delta: float = 1e-4
    grazing_fraction: float = 0.05
    miss_injection: float = 0.02
    lane_offset: int = 0


def _u01(rng: SplitMix64) -> float:
    return float(rng.next() >> 11) * (1.0 / 9007199254740992.0)


def _uniform(rng: SplitMix64, lo: float, hi: float) -> float:
    return lo + (hi - lo) * _u01(rng)


def _sign(rng: SplitMix64) -> float:
    return 1.0 if (rng.next() & 1) else -1.0


def _log_uniform_signed(rng: SplitMix64, log10_lo: float, log10_hi: float) -> float:
    e = _uniform(rng, log10_lo, log10_hi)
    return _sign(rng) * (10.0 ** e)


def _normal(rng: SplitMix64) -> float:
    while True:
        u = 2.0 * _u01(rng) - 1.0
        v = 2.0 * _u01(rng) - 1.0
        s = u * u + v * v
        if 0.0 < s < 1.0:
            return u * math.sqrt(-2.0 * math.log(s) / s)


def _expand_real_vieta(roots: Sequence[float]) -> List[float]:
    deg = len(roots)
    c = [0.0] * (deg + 1)
    c[0] = 1.0
    for i, r in enumerate(roots):
        for k in range(i + 1, 0, -1):
            c[k] = c[k - 1] - r * c[k]
        c[0] = -r * c[0]
    return c


def _expand_cmplx_pair_quartic(r1: float, r2: float, a: float, b: float) -> List[float]:
    p0, p1 = r1 * r2, -(r1 + r2)
    q0, q1 = a * a + b * b, -2.0 * a
    return [p0 * q0, p0 * q1 + p1 * q0, p0 + p1 * q1 + q0, p1 + q1, 1.0]


def _expand_two_cmplx_pairs_quartic(a1: float, b1: float, a2: float, b2: float) -> List[float]:
    p0, p1 = a1 * a1 + b1 * b1, -2.0 * a1
    q0, q1 = a2 * a2 + b2 * b2, -2.0 * a2
    return [p0 * q0, p0 * q1 + p1 * q0, p0 + p1 * q1 + q0, p1 + q1, 1.0]


def _ray_torus_poly(rng: SplitMix64, want_hit: bool, want_grazing: bool) -> List[float]:
    R, r = 1.0, 0.35
    k_base = R * R - r * r
    if want_grazing:
        phi = _uniform(rng, 0.0, 6.283185307179586)
        eps = _sign(rng) * (10.0 ** _uniform(rng, -9.0, -3.0))
        t0 = _uniform(rng, 0.15, 0.85)
        rim = R + r + eps
        dx, dy, dz = -math.sin(phi), math.cos(phi), _uniform(rng, -0.05, 0.05)
        scale = _uniform(rng, 1.5, 4.0)
        dx, dy, dz = dx * scale, dy * scale, dz * scale
        px, py, pz = rim * math.cos(phi), rim * math.sin(phi), 0.0
        ox, oy, oz = px - t0 * dx, py - t0 * dy, pz - t0 * dz
    elif want_hit:
        u = _uniform(rng, 0.0, 6.283185307179586)
        v = _uniform(rng, 0.0, 6.283185307179586)
        rr = r * math.sqrt(_uniform(rng, 0.0, 0.85))
        px = (R + rr * math.cos(v)) * math.cos(u)
        py = (R + rr * math.cos(v)) * math.sin(u)
        pz = rr * math.sin(v)
        dx, dy, dz = _normal(rng), _normal(rng), _normal(rng)
        nrm = math.sqrt(dx * dx + dy * dy + dz * dz)
        length = _uniform(rng, 2.5, 6.0)
        dx, dy, dz = dx / nrm * length, dy / nrm * length, dz / nrm * length
        t_hit = _uniform(rng, 0.15, 0.85)
        ox, oy, oz = px - t_hit * dx, py - t_hit * dy, pz - t_hit * dz
    else:
        angle = _uniform(rng, 0.0, 6.283185307179586)
        rad = _uniform(rng, 1.8, 4.0)
        ox, oy = rad * math.cos(angle), rad * math.sin(angle)
        oz = _sign(rng) * _uniform(rng, 0.55, 2.5)
        dx = -0.3 * math.sin(angle) + _uniform(rng, -0.4, 0.4)
        dy = 0.3 * math.cos(angle) + _uniform(rng, -0.4, 0.4)
        dz = _uniform(rng, -0.1, 0.1)

    dd = dx * dx + dy * dy + dz * dz
    od = ox * dx + oy * dy + oz * dz
    oo = ox * ox + oy * oy + oz * oz
    s = oo + k_base
    return [
        s * s - 4.0 * R * R * (ox * ox + oy * oy),
        4.0 * od * s - 8.0 * R * R * (ox * dx + oy * dy),
        4.0 * od * od + 2.0 * dd * s - 4.0 * R * R * (dx * dx + dy * dy),
        4.0 * dd * od,
        dd * dd,
    ]


def generate_procedural_dataset(spec: ProceduralSpec) -> LoadedDataset:
    rec = spec.recipe
    L = int(spec.count)
    deg = int(spec.degree)
    T = 1
    is_cmplx = bool(spec.is_complex)
    is_fp32 = False
    has_planted = False

    if rec in (
        "near_biquad_fam123_real",
        "toms_sample_f",
        "toms_sample_a",
        "toms_sample_b",
        "quartic_balanced_real",
        "gfx_ray_torus_01",
    ):
        deg, is_cmplx = 4, False
        has_planted = rec in ("toms_sample_a", "toms_sample_b")
    elif rec in ("near_biquad_cmplx", "quartic_cmplx"):
        deg, is_cmplx = 4, True
    elif rec == "gfx_ray_bezier_d06_01":
        deg, is_cmplx = 6, False
    elif rec == "poly_gaussian_dense":
        if deg < 1:
            raise ValueError("poly_gaussian_dense requires degree >= 1")
    elif rec == "statanalysis_general_d":
        if deg < 2:
            deg = 6
        is_cmplx = False
    elif rec == "fp32_tier_a_24b":
        if deg < 1:
            raise ValueError("fp32_tier_a_24b requires degree >= 1")
        is_fp32 = True
    elif rec == "warm_continuation":
        deg = max(1, deg)
        T = max(2, int(spec.steps))
    else:
        raise ValueError(f"Unknown procedural soak recipe: {rec!r}")

    N = L * T
    coeff_enc = NumericType.FP32 if is_fp32 else NumericType.FP64
    flags = int(HeaderFlags.UNIFORM_STEPS) | (int(HeaderFlags.HAS_PLANTED) if has_planted else 0)

    header = PbenchHeader(
        dataset_kind=DatasetKind.SEQUENCE if T > 1 else DatasetKind.INDEPENDENT,
        coeff_encoding=coeff_enc,
        root_encoding=NumericType.DD106,
        is_complex_coeffs=is_cmplx,
        coeff_exact_bits=24 if is_fp32 else 53,
        oracle_bits=0,
        flags=flags,
        num_polys=N,
        num_lanes=L,
        uniform_steps=T,
        degree_min=deg,
        degree_max=deg,
        total_coeffs=N * (deg + 1),
        total_roots=N * deg,
    )

    ds_id = f"proc_{rec}_d{deg}"
    tags = ["procedural", "soak", "complex" if is_cmplx else "real"]
    if deg == 4:
        tags.append("quartic")
    if rec.startswith("gfx_"):
        tags.append("graphics")
    if "near_biquad" in rec:
        tags.append("near-biquad")
    if T > 1:
        tags.extend(["sequence", "warm_start"])
    if is_fp32:
        tags.extend(["fp32", "tier_a"])

    meta: Dict[str, Any] = {
        "dataset_id": ds_id,
        "summary": f"Deterministic procedural soak batch ({rec}, N={N})",
        "math_family": rec,
        "sampling_policy": "always_full",
        "tags": tags,
        "seed": spec.seed,
        "lane_offset": spec.lane_offset,
    }

    coeffs_list: List[np.ndarray] = []
    records: List[PolyRecord] = []
    local_ids: List[str] = []
    case_ids: List[str] = []
    lane_offsets = np.arange(0, N + 1, T, dtype=np.uint32)
    step_deltas = np.zeros(N, dtype=np.float64) if T > 1 else None
    planted_dd = np.zeros((N * deg, 4), dtype=np.float64) if has_planted else None

    recipe_hash = fnv1a_64(rec.encode("utf-8"))
    MASK64 = 0xFFFFFFFFFFFFFFFF

    for m in range(L):
        global_lane = spec.lane_offset + m
        lane_seed = (spec.seed ^ recipe_hash ^ ((global_lane * 0x9E3779B97F4A7C15 + 1) & MASK64)) & MASK64
        rng = SplitMix64(lane_seed)
        prev_r: List[float] = []
        prev_c: List[complex] = []

        for t in range(T):
            idx = m * T + t
            if rec == "near_biquad_fam123_real":
                fam = global_lane % 3
                d = -_uniform(rng, 0.05, 20.0) if ((global_lane // 3) % 2 == 0) else _uniform(rng, 0.05, 20.0)
                b, c1, c3 = 0.0, 0.0, 0.0
                if fam == 1:
                    b = _log_uniform_signed(rng, -20.0, -8.0)
                elif fam == 2:
                    b = 0.0 if _u01(rng) < 0.5 else _log_uniform_signed(rng, -20.0, -8.0)
                    c1 = _log_uniform_signed(rng, -18.0, -8.0)
                    c3 = _log_uniform_signed(rng, -18.0, -8.0)
                arr = np.array([d, c1, b, c3, 1.0], dtype=np.float64)
            elif rec == "near_biquad_cmplx":
                d_re, d_im = _uniform(rng, -20.0, 20.0), _uniform(rng, -20.0, 20.0)
                if math.hypot(d_re, d_im) < 0.05:
                    d_re = 1.0
                b = complex(_log_uniform_signed(rng, -20.0, -8.0), _log_uniform_signed(rng, -20.0, -8.0))
                c1 = complex(_log_uniform_signed(rng, -18.0, -8.0), _log_uniform_signed(rng, -18.0, -8.0))
                c3 = complex(_log_uniform_signed(rng, -18.0, -8.0), _log_uniform_signed(rng, -18.0, -8.0))
                arr = np.array([complex(d_re, d_im), c1, b, c3, 1.0 + 0.0j], dtype=np.complex128)
            elif rec == "toms_sample_f":
                arr = np.array(
                    [1.0, _uniform(rng, -10.0, 10.0), _uniform(rng, -10.0, 10.0), _uniform(rng, -10.0, 10.0), 1.0],
                    dtype=np.float64,
                )
            elif rec in ("toms_sample_a", "toms_sample_b"):
                if rec == "toms_sample_a":
                    roots = [_log_uniform_signed(rng, -6.0, 6.0) for _ in range(4)]
                else:
                    base = 10.0 ** _uniform(rng, -3.0, 3.0)
                    roots = [base * _log_uniform_signed(rng, -1.0, 1.0) for _ in range(4)]
                arr = np.array(_expand_real_vieta(roots), dtype=np.float64)
                assert planted_dd is not None
                for k, rv in enumerate(roots):
                    planted_dd[idx * 4 + k, 0] = rv
            elif rec == "quartic_balanced_real":
                kind_sel = global_lane % 3
                if kind_sel == 0:
                    arr = np.array(_expand_real_vieta([_uniform(rng, -5.0, 5.0) for _ in range(4)]), dtype=np.float64)
                elif kind_sel == 1:
                    arr = np.array(
                        _expand_cmplx_pair_quartic(
                            _uniform(rng, -5.0, 5.0), _uniform(rng, -5.0, 5.0),
                            _uniform(rng, -3.0, 3.0), _uniform(rng, 0.2, 4.0),
                        ),
                        dtype=np.float64,
                    )
                else:
                    arr = np.array(
                        _expand_two_cmplx_pairs_quartic(
                            _uniform(rng, -3.0, 3.0), _uniform(rng, 0.2, 4.0),
                            _uniform(rng, -3.0, 3.0), _uniform(rng, 0.2, 4.0),
                        ),
                        dtype=np.float64,
                    )
            elif rec == "quartic_cmplx":
                arr = np.array(
                    [complex(_normal(rng), _normal(rng)) for _ in range(4)] + [1.0 + 0.0j],
                    dtype=np.complex128,
                )
            elif rec == "gfx_ray_torus_01":
                u = _u01(rng)
                grazing = u < spec.grazing_fraction
                hit = (not grazing) and (u < spec.grazing_fraction + 0.20)
                arr = np.array(_ray_torus_poly(rng, hit, grazing), dtype=np.float64)
            elif rec == "gfx_ray_bezier_d06_01":
                if _u01(rng) < 0.20:
                    r0, r1 = _uniform(rng, 0.05, 0.95), _uniform(rng, 0.05, 0.95)
                    c_rem = _expand_two_cmplx_pairs_quartic(
                        _uniform(rng, -1.0, 2.0), _uniform(rng, 0.25, 2.0),
                        _uniform(rng, -1.0, 2.0), _uniform(rng, 0.25, 2.0),
                    )
                    q0, q1 = r0 * r1, -(r0 + r1)
                    rb = [0.0] * 7
                    for k in range(5):
                        rb[k] += c_rem[k] * q0
                        rb[k + 1] += c_rem[k] * q1
                        rb[k + 2] += c_rem[k]
                    arr = np.array(rb, dtype=np.float64)
                else:
                    arr = np.array([_uniform(rng, 0.05, 2.0) for _ in range(7)], dtype=np.float64)
            elif rec == "statanalysis_general_d":
                fam = global_lane % 5
                sig = 1e6 if fam == 4 else 1.0
                sig2 = 1e6 if fam in (3, 4) else 1.0
                rb = [0.0] * (deg + 1)
                rb[0] = 1.0
                cur_deg = 0

                def _mul_linear(r: float) -> None:
                    nonlocal cur_deg
                    for k in range(cur_deg, -1, -1):
                        rb[k + 1] += rb[k]
                        rb[k] *= -r
                    cur_deg += 1

                def _mul_quad(re: float, im: float) -> None:
                    nonlocal cur_deg
                    a1 = -2.0 * re
                    a0 = re * re + im * im
                    for k in range(cur_deg, -1, -1):
                        v = rb[k]
                        rb[k + 2] += v
                        rb[k + 1] += a1 * v
                        rb[k] = a0 * v
                    cur_deg += 2

                if fam == 0:
                    for _ in range(deg):
                        _mul_linear(sig * (_u01(rng) - 0.5))
                elif fam in (1, 3):
                    n_pairs = max(1, deg // 4)
                    for _ in range(n_pairs):
                        _mul_quad(sig2 * (_u01(rng) - 0.5), sig2 * (_u01(rng) - 0.5))
                    while cur_deg < deg:
                        _mul_linear(sig * (_u01(rng) - 0.5))
                else:
                    n_pairs = deg // 2
                    for _ in range(n_pairs):
                        _mul_quad(sig * (_u01(rng) - 0.5), sig * (_u01(rng) - 0.5))
                    if cur_deg < deg:
                        _mul_linear(sig2 * (_u01(rng) - 0.5))
                arr = np.array(rb, dtype=np.float64)
            elif rec in ("poly_gaussian_dense", "fp32_tier_a_24b"):
                if is_cmplx:
                    vals = [complex(_normal(rng), _normal(rng)) for _ in range(deg)] + [1.0 + 0.0j]
                    if is_fp32:
                        vals = [complex(float(np.float32(z.real)), float(np.float32(z.imag))) for z in vals]
                    arr = np.array(vals, dtype=np.complex128)
                else:
                    vals = [_normal(rng) for _ in range(deg)] + [1.0]
                    if is_fp32:
                        vals = [float(np.float32(v)) for v in vals]
                    arr = np.array(vals, dtype=np.float64)
            else:  # warm_continuation
                assert step_deltas is not None
                if t == 0:
                    if is_cmplx:
                        prev_c = [complex(_normal(rng), _normal(rng)) for _ in range(deg)] + [1.0 + 0.0j]
                        arr = np.array(prev_c, dtype=np.complex128)
                    else:
                        prev_r = [_normal(rng) for _ in range(deg)] + [1.0]
                        arr = np.array(prev_r, dtype=np.float64)
                    step_deltas[idx] = 0.0
                else:
                    inject_miss = _u01(rng) < spec.miss_injection
                    step_d = 0.5 if inject_miss else spec.delta
                    step_deltas[idx] = step_d
                    if is_cmplx:
                        prev_c = [
                            prev_c[k] + complex(step_d * _normal(rng), step_d * _normal(rng))
                            for k in range(deg)
                        ] + [1.0 + 0.0j]
                        arr = np.array(prev_c, dtype=np.complex128)
                    else:
                        prev_r = [prev_r[k] + step_d * _normal(rng) for k in range(deg)] + [1.0]
                        arr = np.array(prev_r, dtype=np.float64)

            raw_bytes = arr.tobytes()
            chash = compute_coeff_hash(deg, is_cmplx, coeff_enc, raw_bytes)
            coeffs_list.append(arr)
            records.append(PolyRecord(degree=deg, exact_nreal=-1, coeff_byte_offset=0, root_byte_offset=0, coeff_hash=chash))
            lid = f"seq{global_lane}_step{t}" if T > 1 else str(global_lane)
            local_ids.append(lid)
            case_ids.append(f"{ds_id}/{lid}")

    poly_root_index = np.arange(0, N * deg + 1, deg, dtype=np.int64)
    return LoadedDataset(
        header=header,
        meta=meta,
        records=records,
        local_ids=local_ids,
        case_ids=case_ids,
        lane_offsets=lane_offsets,
        raw_coeffs=b"",
        raw_roots=b"",
        step_deltas=step_deltas,
        coeffs_f64=coeffs_list,
        oracle_roots_dd=np.zeros((0, 4), dtype=np.float64),
        poly_root_index=poly_root_index,
        planted_roots_dd=planted_dd,
    )
