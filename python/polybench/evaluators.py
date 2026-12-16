# SPDX-License-Identifier: MIT
"""Composable Python evaluator pipeline (IEvaluator + 7 built-in standard evaluators)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .adapter import EvalMode, MultiLaneResponse, RootStatus, SolverMetadata
from .format import DatasetKind, HeaderFlags, LoadedDataset


@dataclass
class FailureRecord:
    case_id: str
    coeff_hash: str
    lane: int
    step: int
    poly_index: int
    evaluator: str
    reason: str
    repro_path: str = ""


@dataclass
class TimingStats:
    ns_per_poly_median: float = 0.0
    ns_per_poly_p90: float = 0.0
    ns_per_poly_p99: float = 0.0
    ns_per_poly_iqr: float = 0.0
    ns_per_poly_min: float = 0.0
    mpolys_per_sec: float = 0.0
    timed_window_ms: float = 0.0
    working_set_bytes: int = 0
    inner_iters: int = 1
    repeats: int = 0


@dataclass
class CaseResult:
    """Per-polynomial diagnostic record captured when `capture_cases=True` for interactive drilldown."""

    case_id: str
    local_id: str
    coeff_hash: str
    degree: int
    is_complex: bool
    coeffs_asc: List[Any]
    oracle_roots: List[complex]
    oracle_real_roots: List[float]
    exact_nreal: int
    solver_roots: List[complex]
    solver_nreal: Optional[int] = None
    fwd_err: Optional[float] = None
    bwd_err: Optional[float] = None
    timed_out: bool = False
    status: str = "PASS"  # "PASS", "HANG", "NREAL_MISMATCH", "ACCURACY_FAIL"
    reasons: List[str] = field(default_factory=list)
    latency_ns: Optional[float] = None  # None for batched/vectorized solvers; finite ns for scalar/CLI solvers


@dataclass
class DatasetMetrics:
    dataset_id: str
    tags: List[str] = field(default_factory=list)
    count: int = 0
    lanes: int = 0
    skipped: bool = False
    skip_reason: str = ""
    coeff_downcast_mode: bool = False
    passed: bool = True
    scalars: Dict[str, float] = field(default_factory=dict)
    timing: TimingStats = field(default_factory=TimingStats)
    case_results: List[CaseResult] = field(default_factory=list)


def _dd_dist(ref_row: np.ndarray, z: complex) -> float:
    re_hi, re_lo, im_hi, im_lo = float(ref_row[0]), float(ref_row[1]), float(ref_row[2]), float(ref_row[3])
    # Error-free two-sum subtraction
    s_r = re_hi - z.real
    v_r = s_r - re_hi
    e_r = (re_hi - (s_r - v_r)) + (-z.real - v_r)
    dr = s_r + (e_r + re_lo)

    s_i = im_hi - z.imag
    v_i = s_i - im_hi
    e_i = (im_hi - (s_i - v_i)) + (-z.imag - v_i)
    di = s_i + (e_i + im_lo)
    return math.hypot(dr, di)


def _max_bipartite_matching(n_left: int, n_right: int, adj: List[List[int]]) -> Tuple[int, List[int]]:
    match_r = [-1] * n_right
    vis = [0] * n_right

    def dfs(u: int, stamp: int) -> bool:
        for v in adj[u]:
            if vis[v] == stamp:
                continue
            vis[v] = stamp
            if match_r[v] < 0 or dfs(match_r[v], stamp):
                match_r[v] = u
                return True
        return False

    matched = 0
    for u in range(n_left):
        if dfs(u, u + 1):
            matched += 1
    return matched, match_r


def exact_min_bottleneck_match(
    roots: np.ndarray, ref_dd: np.ndarray, pure_relative: bool = False
) -> Tuple[float, List[int]]:
    d = len(roots)
    if d == 0:
        return 0.0, []
    if not np.all(np.isfinite(roots)):
        return float("inf"), [-1] * d

    cost = np.empty((d, d), dtype=np.float64)
    for i in range(d):
        zi = complex(roots[i])
        for j in range(d):
            abs_r = math.hypot(float(ref_dd[j, 0] + ref_dd[j, 1]), float(ref_dd[j, 2] + ref_dd[j, 3]))
            denom = (abs_r if abs_r > 0.0 else 1.0) if pure_relative else max(1.0, abs_r)
            cost[i, j] = _dd_dist(ref_dd[j], zi) / denom

    edges = np.unique(cost)
    lo, hi = 0, len(edges) - 1
    best_mr = [-1] * d

    def feasible(thresh: float) -> Tuple[bool, List[int]]:
        adj = [[j for j in range(d) if cost[i, j] <= thresh] for i in range(d)]
        m, mr = _max_bipartite_matching(d, d, adj)
        return m == d, mr

    while lo < hi:
        mid = (lo + hi) // 2
        ok, mr = feasible(float(edges[mid]))
        if ok:
            hi = mid
            best_mr = mr
        else:
            lo = mid + 1
    if best_mr[0] < 0:
        _, best_mr = feasible(float(edges[lo]))
    match_l = [-1] * d
    for j, u in enumerate(best_mr):
        if u >= 0:
            match_l[u] = j
    return float(edges[lo]), match_l


def normwise_bwd_err(coeffs_asc: np.ndarray, z: complex) -> float:
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        return float("inf")
    d = len(coeffs_asc) - 1
    az = abs(z)
    if az <= 1.0:
        p = complex(coeffs_asc[d])
        s = abs(coeffs_asc[d])
        for k in range(d - 1, -1, -1):
            ck = coeffs_asc[k]
            p = p * z + complex(ck)
            s = s * az + abs(ck)
    else:
        w = 1.0 / z
        aw = abs(w)
        p = complex(coeffs_asc[0])
        s = abs(coeffs_asc[0])
        for k in range(1, d + 1):
            ck = coeffs_asc[k]
            p = p * w + complex(ck)
            s = s * aw + abs(ck)
    return (abs(p) / s) if s > 0.0 else (0.0 if abs(p) == 0.0 else float("inf"))


def poly_bwd_err_max(coeffs_asc: np.ndarray, roots: np.ndarray) -> float:
    if len(roots) == 0:
        return 0.0
    return max(normwise_bwd_err(coeffs_asc, complex(z)) for z in roots)


class IEvaluator:
    name: str = "IEvaluator"

    def supports(
        self,
        ds: LoadedDataset,
        solver: SolverMetadata,
        resp: MultiLaneResponse,
        coeff_downcast: bool,
    ) -> bool:
        return True

    def evaluate_dataset(
        self,
        ds: LoadedDataset,
        resp: MultiLaneResponse,
        timing: TimingStats,
        out_metrics: DatasetMetrics,
        failures: List[FailureRecord],
    ) -> None:
        raise NotImplementedError

    def aggregate(self, per_dataset: List[DatasetMetrics], out_agg: Dict[str, float]) -> None:
        pass


def _add_failure(
    failures: List[FailureRecord], ds: LoadedDataset, poly_idx: int, evaluator: str, reason: str, max_stored: int = 200
) -> None:
    if len(failures) >= max_stored:
        return
    lane, step = ds.lane_step_of(poly_idx)
    failures.append(FailureRecord(
        case_id=ds.case_ids[poly_idx],
        coeff_hash=f"{ds.records[poly_idx].coeff_hash:016x}",
        lane=lane,
        step=step,
        poly_index=poly_idx,
        evaluator=evaluator,
        reason=reason,
    ))


class ForwardAccuracyEvaluator(IEvaluator):
    name = "ForwardAccuracyEvaluator"

    def __init__(self, fail_thresh: float = 1e-4) -> None:
        self.fail_thresh = fail_thresh

    def supports(self, ds: LoadedDataset, solver: SolverMetadata, resp: MultiLaneResponse, coeff_downcast: bool) -> bool:
        return (
            len(ds.oracle_roots_dd) > 0
            and resp.eval_mode not in (EvalMode.REAL_INTERVAL, EvalMode.FIRST_ROOT)
            and not resp.has_interval_roots
            and resp.first_root is None
        )

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        n = ds.num_polys
        errs = np.empty(n, dtype=np.float64)
        non_finite = 0
        cond_norm_max = 0.0
        planted_fwd_max = 0.0
        eps_m = np.finfo(np.float64).eps

        for i in range(n):
            r0, r1 = int(ds.poly_root_index[i]), int(ds.poly_root_index[i + 1])
            ref = ds.oracle_roots_dd[r0:r1]
            z = resp.roots[i]
            e, match_l = exact_min_bottleneck_match(z, ref, pure_relative=False)
            errs[i] = e
            if not math.isfinite(e):
                non_finite += 1
                _add_failure(failures, ds, i, self.name, "Non-finite root produced")
                continue
            if not out.coeff_downcast_mode and e > self.fail_thresh:
                _add_failure(failures, ds, i, self.name, f"fwd_err={e:.3e} > {self.fail_thresh:.3e}")
            if ds.oracle_kappa is not None:
                for k_idx, j in enumerate(match_l):
                    if j >= 0:
                        kap = max(1.0, float(ds.oracle_kappa[r0 + j]))
                        abs_r = math.hypot(float(ref[j, 0] + ref[j, 1]), float(ref[j, 2] + ref[j, 3]))
                        re = _dd_dist(ref[j], complex(z[k_idx])) / max(1.0, abs_r)
                        cond_norm_max = max(cond_norm_max, re / (kap * eps_m))
            if ds.planted_roots_dd is not None:
                pe, _ = exact_min_bottleneck_match(z, ds.planted_roots_dd[r0:r1], pure_relative=True)
                planted_fwd_max = max(planted_fwd_max, pe)

        s = np.sort(errs)
        out.scalars["fwd_median"] = float(np.quantile(s, 0.50)) if n else 0.0
        out.scalars["fwd_p50"] = out.scalars["fwd_median"]
        out.scalars["fwd_p90"] = float(np.quantile(s, 0.90)) if n else 0.0
        out.scalars["fwd_p95"] = float(np.quantile(s, 0.95)) if n else 0.0
        out.scalars["fwd_p99"] = float(np.quantile(s, 0.99)) if n else 0.0
        out.scalars["fwd_p999"] = float(np.quantile(s, 0.999)) if n else 0.0
        out.scalars["fwd_max"] = float(s[-1]) if n else 0.0
        for exp_k in (14, 12, 10, 8, 6, 4):
            out.scalars[f"survival_gt_1e-{exp_k}"] = float(np.mean(errs > 10.0 ** (-exp_k))) if n else 0.0
        out.scalars["non_finite_count"] = float(non_finite)
        if ds.oracle_kappa is not None:
            out.scalars["cond_norm_max"] = cond_norm_max
        if ds.planted_roots_dd is not None:
            out.scalars["planted_fwd_max"] = planted_fwd_max

    def aggregate(self, per_dataset: List[DatasetMetrics], out_agg: Dict[str, float]) -> None:
        active = [d for d in per_dataset if not d.skipped]
        out_agg["fwd_max"] = max((d.scalars.get("fwd_max", 0.0) for d in active), default=0.0)
        out_agg["non_finite_count"] = sum(d.scalars.get("non_finite_count", 0.0) for d in active)


class BackwardStabilityEvaluator(IEvaluator):
    name = "BackwardStabilityEvaluator"

    def __init__(self, fail_thresh: float = 1e-10) -> None:
        self.fail_thresh = fail_thresh

    def supports(self, ds: LoadedDataset, solver: SolverMetadata, resp: MultiLaneResponse, coeff_downcast: bool) -> bool:
        return (
            resp.eval_mode not in (EvalMode.REAL_INTERVAL, EvalMode.FIRST_ROOT)
            and not resp.has_interval_roots
            and resp.first_root is None
        )

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        n = ds.num_polys
        bwds = np.empty(n, dtype=np.float64)
        vieta_max = 0.0
        conj_max = 0.0
        fail_cnt = 0
        for i in range(n):
            c = ds.coeffs_f64[i]
            z = resp.roots[i]
            b = poly_bwd_err_max(c, z)
            bwds[i] = b
            if not math.isfinite(b) or b > self.fail_thresh:
                fail_cnt += 1
                _add_failure(failures, ds, i, self.name, f"bwd_err={b:.3e} > {self.fail_thresh:.3e}")
            if len(z) > 0 and abs(c[-1]) > 0:
                target = -c[-2] / c[-1]
                vieta_max = max(vieta_max, float(abs(np.sum(z) - target) / max(1.0, abs(target))))
            if not ds.header.is_complex_coeffs:
                for zi in z:
                    if abs(zi.imag) > 1e-14 * max(1.0, abs(zi)):
                        d_conj = float(np.min(np.abs(z - np.conj(zi)))) / max(1.0, abs(zi))
                        conj_max = max(conj_max, d_conj)
        s = np.sort(bwds)
        out.scalars["bwd_median"] = float(np.quantile(s, 0.50)) if n else 0.0
        out.scalars["bwd_p50"] = out.scalars["bwd_median"]
        out.scalars["bwd_p90"] = float(np.quantile(s, 0.90)) if n else 0.0
        out.scalars["bwd_p99"] = float(np.quantile(s, 0.99)) if n else 0.0
        out.scalars["bwd_p999"] = float(np.quantile(s, 0.999)) if n else 0.0
        out.scalars["bwd_max"] = float(s[-1]) if n else 0.0
        out.scalars["vieta_max"] = vieta_max
        out.scalars["conj_sym_max"] = conj_max
        out.scalars["bwd_fail_count"] = float(fail_cnt)

    def aggregate(self, per_dataset: List[DatasetMetrics], out_agg: Dict[str, float]) -> None:
        active = [d for d in per_dataset if not d.skipped]
        out_agg["bwd_max"] = max((d.scalars.get("bwd_max", 0.0) for d in active), default=0.0)
        out_agg["bwd_fail_count"] = sum(d.scalars.get("bwd_fail_count", 0.0) for d in active)


class RealRootEvaluator(IEvaluator):
    name = "RealRootEvaluator"

    def supports(self, ds: LoadedDataset, solver: SolverMetadata, resp: MultiLaneResponse, coeff_downcast: bool) -> bool:
        return (
            len(ds.oracle_roots_dd) > 0
            and (not ds.header.is_complex_coeffs)
            and (resp.nreal is not None)
            and not resp.has_interval_roots
            and resp.first_root is None
            and resp.eval_mode not in (EvalMode.REAL_INTERVAL, EvalMode.FIRST_ROOT)
            and bool(ds.header.flags & HeaderFlags.HAS_EXACT_NREAL)
        )

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        assert resp.nreal is not None
        checked, matches, mismatches, well_cond_mismatches = 0, 0, 0, 0
        real_fwd_max = 0.0
        real_errs: List[float] = []
        for i in range(ds.num_polys):
            exp = ds.records[i].exact_nreal
            got = int(resp.nreal[i])
            if exp < 0 or got < 0:
                continue
            checked += 1
            r0, r1 = int(ds.poly_root_index[i]), int(ds.poly_root_index[i + 1])
            if got == exp:
                matches += 1
                got_r = sorted(float(resp.roots[i][k].real) for k in range(got))
                ref = ds.oracle_roots_dd[r0:r1]
                ref_r = sorted(
                    float(ref[k, 0] + ref[k, 1])
                    for k in range(r1 - r0)
                    if abs(float(ref[k, 2] + ref[k, 3])) <= 1e-12 * max(1.0, math.hypot(float(ref[k, 0] + ref[k, 1]), float(ref[k, 2] + ref[k, 3])))
                )
                if len(got_r) == len(ref_r):
                    poly_e = 0.0
                    for g, rf in zip(got_r, ref_r):
                        e = abs(g - rf) / max(1.0, abs(rf))
                        poly_e = max(poly_e, e)
                        real_fwd_max = max(real_fwd_max, e)
                    real_errs.append(poly_e)
            else:
                mismatches += 1
                singular_bifurcation = False
                eps_f64 = 2.220446049250313e-16
                ref = ds.oracle_roots_dd[r0:r1]
                for k_idx in range(r1 - r0):
                    kap = max(1.0, float(ds.oracle_kappa[r0 + k_idx])) if ds.oracle_kappa is not None else 1.0
                    if kap > 1e8:
                        singular_bifurcation = True
                        break
                    re = float(ref[k_idx, 0] + ref[k_idx, 1])
                    im = abs(float(ref[k_idx, 2] + ref[k_idx, 3]))
                    mag = max(1.0, math.hypot(re, im))
                    if im > 0.0 and im <= 100.0 * kap * eps_f64 * mag:
                        singular_bifurcation = True
                        break
                if not singular_bifurcation:
                    well_cond_mismatches += 1
                    _add_failure(failures, ds, i, self.name, f"nreal mismatch: got {got}, expected {exp}")
        rs = np.sort(real_errs) if real_errs else np.array([], dtype=np.float64)
        out.scalars["nreal_exact_match_rate"] = (matches / checked) if checked else 1.0
        out.scalars["nreal_mismatch_count"] = float(mismatches)
        out.scalars["nreal_well_cond_mismatches"] = float(well_cond_mismatches)
        out.scalars["real_fwd_p50"] = float(np.quantile(rs, 0.50)) if len(rs) else 0.0
        out.scalars["real_fwd_p90"] = float(np.quantile(rs, 0.90)) if len(rs) else 0.0
        out.scalars["real_fwd_p99"] = float(np.quantile(rs, 0.99)) if len(rs) else 0.0
        out.scalars["real_fwd_max"] = real_fwd_max

    def aggregate(self, per_dataset: List[DatasetMetrics], out_agg: Dict[str, float]) -> None:
        active = [d for d in per_dataset if not d.skipped]
        out_agg["nreal_mismatch_count"] = sum(d.scalars.get("nreal_mismatch_count", 0.0) for d in active)
        out_agg["nreal_well_cond_mismatches"] = sum(d.scalars.get("nreal_well_cond_mismatches", 0.0) for d in active)


class IntervalRealRootEvaluator(IEvaluator):
    name = "IntervalRealRootEvaluator"

    def supports(self, ds: LoadedDataset, solver: SolverMetadata, resp: MultiLaneResponse, coeff_downcast: bool) -> bool:
        return (
            len(ds.oracle_roots_dd) > 0
            and (not ds.header.is_complex_coeffs)
            and (resp.nreal is not None)
            and (resp.has_interval_roots or resp.eval_mode == EvalMode.REAL_INTERVAL)
        )

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        assert resp.nreal is not None
        tmin, tmax = resp.interval_min, resp.interval_max
        eps_bnd = 1e-12 * max(1.0, abs(tmin), abs(tmax))
        matches, mismatches, wc_mismatches, non_finite = 0, 0, 0, 0
        fwd_errs: List[float] = []
        bwd_errs: List[float] = []

        for i in range(ds.num_polys):
            r0, r1 = int(ds.poly_root_index[i]), int(ds.poly_root_index[i + 1])
            ref = ds.oracle_roots_dd[r0:r1]
            ref_r: List[float] = []
            singular_or_boundary = False
            for k in range(r1 - r0):
                re = float(ref[k, 0] + ref[k, 1])
                im = float(ref[k, 2] + ref[k, 3])
                mag = max(1.0, math.hypot(re, im))
                if abs(im) <= 1e-12 * mag:
                    if tmin - eps_bnd <= re <= tmax + eps_bnd:
                        ref_r.append(re)
                        if abs(re - tmin) < 1e-5 or abs(re - tmax) < 1e-5:
                            singular_or_boundary = True
                        if ds.oracle_kappa is not None and float(ds.oracle_kappa[r0 + k]) > 1e8:
                            singular_or_boundary = True
                elif abs(im) < 1e-3 * mag and tmin - 1e-3 <= re <= tmax + 1e-3:
                    singular_or_boundary = True
            ref_r.sort()

            got_n = max(0, min(int(resp.nreal[i]), len(resp.roots[i])))
            got_r: List[float] = []
            any_nf = False
            poly_bwd = 0.0
            for k in range(got_n):
                x = float(resp.roots[i][k].real)
                if not math.isfinite(x):
                    any_nf = True
                else:
                    got_r.append(x)
                    poly_bwd = max(poly_bwd, normwise_bwd_err(ds.coeffs_f64[i], complex(x, 0.0)))
            if any_nf:
                non_finite += 1
                _add_failure(failures, ds, i, self.name, "Non-finite interval root produced")
                continue
            if got_r:
                bwd_errs.append(poly_bwd)
            got_r.sort()

            if len(got_r) == len(ref_r):
                matches += 1
                if got_r:
                    fwd_errs.append(max(abs(g - rf) / max(1.0, abs(rf)) for g, rf in zip(got_r, ref_r)))
            else:
                mismatches += 1
                if not singular_or_boundary:
                    wc_mismatches += 1
                    _add_failure(failures, ds, i, self.name, f"interval nreal mismatch: got {len(got_r)}, expected {len(ref_r)}")

        fs = np.sort(fwd_errs) if fwd_errs else np.array([], dtype=np.float64)
        bs = np.sort(bwd_errs) if bwd_errs else np.array([], dtype=np.float64)
        out.scalars["interval_nreal_exact_match_rate"] = (matches / ds.num_polys) if ds.num_polys else 1.0
        out.scalars["interval_nreal_mismatch_count"] = float(mismatches)
        out.scalars["interval_nreal_well_cond_mismatches"] = float(wc_mismatches)
        out.scalars["nreal_well_cond_mismatches"] = float(wc_mismatches)
        out.scalars["interval_fwd_p50"] = float(np.quantile(fs, 0.50)) if len(fs) else 0.0
        out.scalars["interval_fwd_p90"] = float(np.quantile(fs, 0.90)) if len(fs) else 0.0
        out.scalars["interval_fwd_p99"] = float(np.quantile(fs, 0.99)) if len(fs) else 0.0
        out.scalars["interval_fwd_max"] = float(fs[-1]) if len(fs) else 0.0
        out.scalars["interval_bwd_p50"] = float(np.quantile(bs, 0.50)) if len(bs) else 0.0
        out.scalars["interval_bwd_p90"] = float(np.quantile(bs, 0.90)) if len(bs) else 0.0
        out.scalars["interval_bwd_p99"] = float(np.quantile(bs, 0.99)) if len(bs) else 0.0
        out.scalars["interval_bwd_max"] = float(bs[-1]) if len(bs) else 0.0
        out.scalars["non_finite_count"] = float(non_finite)

    def aggregate(self, per_dataset: List[DatasetMetrics], out_agg: Dict[str, float]) -> None:
        active = [d for d in per_dataset if not d.skipped]
        out_agg["interval_nreal_mismatch_count"] = sum(d.scalars.get("interval_nreal_mismatch_count", 0.0) for d in active)
        out_agg["interval_nreal_well_cond_mismatches"] = sum(d.scalars.get("interval_nreal_well_cond_mismatches", 0.0) for d in active)
        out_agg["interval_fwd_max"] = max((d.scalars.get("interval_fwd_max", 0.0) for d in active), default=0.0)
        out_agg["non_finite_count"] = sum(d.scalars.get("non_finite_count", 0.0) for d in active)


class FirstRootEvaluator(IEvaluator):
    name = "FirstRootEvaluator"

    def supports(self, ds: LoadedDataset, solver: SolverMetadata, resp: MultiLaneResponse, coeff_downcast: bool) -> bool:
        return len(ds.oracle_roots_dd) > 0 and (not ds.header.is_complex_coeffs) and (resp.first_root is not None) and (resp.hit_mask is not None)

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        assert resp.first_root is not None and resp.hit_mask is not None
        tmin, tmax = resp.interval_min, resp.interval_max
        eps_bnd = 1e-12 * max(1.0, abs(tmin), abs(tmax))
        exp_hits, got_hits = 0, 0
        fm, fm_wc, fh, fh_wc, non_finite = 0, 0, 0, 0, 0
        fwd_errs: List[float] = []
        bwd_errs: List[float] = []

        for i in range(ds.num_polys):
            r0, r1 = int(ds.poly_root_index[i]), int(ds.poly_root_index[i + 1])
            ref = ds.oracle_roots_dd[r0:r1]
            t_ref: Optional[float] = None
            singular_or_boundary = False
            for k in range(r1 - r0):
                re = float(ref[k, 0] + ref[k, 1])
                im = float(ref[k, 2] + ref[k, 3])
                mag = max(1.0, math.hypot(re, im))
                if abs(im) <= 1e-12 * mag:
                    if tmin - eps_bnd <= re <= tmax + eps_bnd:
                        if t_ref is None or re < t_ref:
                            t_ref = re
                        if abs(re - tmin) < 1e-5 or abs(re - tmax) < 1e-5:
                            singular_or_boundary = True
                        if ds.oracle_kappa is not None and float(ds.oracle_kappa[r0 + k]) > 1e8:
                            singular_or_boundary = True
                elif abs(im) < 1e-3 * mag and tmin - 1e-3 <= re <= tmax + 1e-3:
                    singular_or_boundary = True

            if t_ref is not None:
                exp_hits += 1
            hit = bool(resp.hit_mask[i])
            if hit:
                got_hits += 1
                t_got = float(resp.first_root[i])
                if not math.isfinite(t_got):
                    non_finite += 1
                    _add_failure(failures, ds, i, self.name, "Non-finite first_root produced on hit")
                    continue
                bwd_errs.append(normwise_bwd_err(ds.coeffs_f64[i], complex(t_got, 0.0)))
                if t_ref is not None:
                    fwd_errs.append(abs(t_got - t_ref) / max(1.0, abs(t_ref)))
                else:
                    fh += 1
                    if not singular_or_boundary:
                        fh_wc += 1
                        _add_failure(failures, ds, i, self.name, f"False hit at t={t_got:.3e}")
            elif t_ref is not None:
                fm += 1
                if not singular_or_boundary:
                    fm_wc += 1
                    _add_failure(failures, ds, i, self.name, f"False miss (expected t={t_ref:.3e})")

        fs = np.sort(fwd_errs) if fwd_errs else np.array([], dtype=np.float64)
        bs = np.sort(bwd_errs) if bwd_errs else np.array([], dtype=np.float64)
        n = ds.num_polys
        out.scalars["hit_rate"] = (got_hits / n) if n else 0.0
        out.scalars["expected_hit_rate"] = (exp_hits / n) if n else 0.0
        out.scalars["false_miss_count"] = float(fm)
        out.scalars["false_miss_well_cond_count"] = float(fm_wc)
        out.scalars["false_hit_count"] = float(fh)
        out.scalars["false_hit_well_cond_count"] = float(fh_wc)
        out.scalars["first_root_fwd_p50"] = float(np.quantile(fs, 0.50)) if len(fs) else 0.0
        out.scalars["first_root_fwd_p90"] = float(np.quantile(fs, 0.90)) if len(fs) else 0.0
        out.scalars["first_root_fwd_p99"] = float(np.quantile(fs, 0.99)) if len(fs) else 0.0
        out.scalars["first_root_fwd_max"] = float(fs[-1]) if len(fs) else 0.0
        out.scalars["first_root_bwd_p50"] = float(np.quantile(bs, 0.50)) if len(bs) else 0.0
        out.scalars["first_root_bwd_p90"] = float(np.quantile(bs, 0.90)) if len(bs) else 0.0
        out.scalars["first_root_bwd_p99"] = float(np.quantile(bs, 0.99)) if len(bs) else 0.0
        out.scalars["first_root_bwd_max"] = float(bs[-1]) if len(bs) else 0.0
        out.scalars["non_finite_count"] = float(non_finite)

    def aggregate(self, per_dataset: List[DatasetMetrics], out_agg: Dict[str, float]) -> None:
        active = [d for d in per_dataset if not d.skipped]
        for k in ("false_miss_count", "false_miss_well_cond_count", "false_hit_count", "false_hit_well_cond_count", "non_finite_count"):
            out_agg[k] = sum(d.scalars.get(k, 0.0) for d in active)
        out_agg["first_root_fwd_max"] = max((d.scalars.get("first_root_fwd_max", 0.0) for d in active), default=0.0)


class CertificationSoundnessEvaluator(IEvaluator):
    name = "CertificationSoundnessEvaluator"

    def supports(self, ds: LoadedDataset, solver: SolverMetadata, resp: MultiLaneResponse, coeff_downcast: bool) -> bool:
        return len(ds.oracle_roots_dd) > 0 and (resp.radii is not None) and (resp.root_status is not None) and (not coeff_downcast)

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        assert resp.radii is not None and resp.root_status is not None
        false_certs = 0
        rouche_fails = 0
        total_roots = 0
        cert_roots = 0
        escalated = 0
        tightness: List[float] = []

        for i in range(ds.num_polys):
            r0, r1 = int(ds.poly_root_index[i]), int(ds.poly_root_index[i + 1])
            ref = ds.oracle_roots_dd[r0:r1]
            z = resp.roots[i]
            rad = resp.radii[i]
            st = resp.root_status[i]
            d = len(z)
            cert_idx = [k for k in range(d) if int(st[k]) in (int(RootStatus.ISOLATED), int(RootStatus.CLUSTER))]
            total_roots += d
            cert_roots += len(cert_idx)
            if len(cert_idx) < d:
                escalated += 1
            if not cert_idx:
                continue
            adj: List[List[int]] = []
            cluster_members: Dict[int, List[int]] = {}
            cids = resp.cluster_ids[i] if resp.cluster_ids is not None else None
            for u, k in enumerate(cert_idx):
                rk = float(rad[k])
                if not math.isfinite(rk) or rk < 0.0:
                    false_certs += 1
                    _add_failure(failures, ds, i, self.name, "Certified root has invalid radius")
                    adj.append([])
                    continue
                row: List[int] = []
                best_d = float("inf")
                dd106_quant_eps = 4.0 * 2.465190328815662e-32  # 4 * 2^-105 (DD106 oracle projection bound)
                for j in range(d):
                    orad = float(ds.oracle_radii[r0 + j]) if ds.oracle_radii is not None else 0.0
                    ref_abs = math.hypot(float(ref[j, 0] + ref[j, 1]), float(ref[j, 2] + ref[j, 3]))
                    dd_quant_pad = dd106_quant_eps * ref_abs
                    dist = _dd_dist(ref[j], complex(z[k]))
                    if dist < best_d:
                        best_d = dist
                    if dist <= rk + orad + dd_quant_pad:
                        row.append(j)
                if int(st[k]) == int(RootStatus.CLUSTER) and cids is not None and int(cids[k]) >= 0:
                    cluster_members.setdefault(int(cids[k]), []).append(u)
                else:
                    if not row:
                        false_certs += 1
                        _add_failure(failures, ds, i, self.name, f"False cert: r={rk:.3e} < dist={best_d:.3e}")
                    elif best_d > 0.0:
                        tightness.append(rk / best_d)
                adj.append(row)
            for members in cluster_members.values():
                union_targets = sorted({j for u in members for j in adj[u]})
                if len(union_targets) < len(members):
                    false_certs += 1
                    _add_failure(failures, ds, i, self.name, f"Cluster union contains {len(union_targets)} < {len(members)}")
                for u in members:
                    adj[u] = union_targets
            matched, _ = _max_bipartite_matching(len(cert_idx), d, adj)
            if matched < len(cert_idx):
                rouche_fails += 1
                _add_failure(failures, ds, i, self.name, f"Rouche bijection failure: {matched}/{len(cert_idx)}")

        out.scalars["false_certifications"] = float(false_certs)
        out.scalars["rouche_bijection_failures"] = float(rouche_fails)
        out.scalars["certification_rate"] = (cert_roots / total_roots) if total_roots else 1.0
        out.scalars["radius_tightness_median"] = float(np.median(tightness)) if tightness else 0.0
        uncert_rate = (escalated / ds.num_polys) if ds.num_polys else 0.0
        out.scalars["uncertified_poly_rate"] = uncert_rate
        if resp.dd_escalated_polys is not None:
            dd_rate = (resp.dd_escalated_polys / ds.num_polys) if ds.num_polys else 0.0
            out.scalars["dd_escalation_rate"] = dd_rate
            out.scalars["escalation_rate"] = dd_rate
        else:
            out.scalars["escalation_rate"] = uncert_rate

    def aggregate(self, per_dataset: List[DatasetMetrics], out_agg: Dict[str, float]) -> None:
        active = [d for d in per_dataset if not d.skipped]
        out_agg["false_certifications"] = sum(d.scalars.get("false_certifications", 0.0) for d in active)
        out_agg["rouche_bijection_failures"] = sum(d.scalars.get("rouche_bijection_failures", 0.0) for d in active)


class DiagnosticsCalibrationEvaluator(IEvaluator):
    name = "DiagnosticsCalibrationEvaluator"

    def supports(self, ds: LoadedDataset, solver: SolverMetadata, resp: MultiLaneResponse, coeff_downcast: bool) -> bool:
        return len(ds.oracle_roots_dd) > 0 and ((resp.cond is not None) or (resp.berr is not None))

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        kappa_errs: List[float] = []
        eta_rel_max = 0.0
        bound_ok, bound_tot = 0, 0
        eps_m = np.finfo(np.float64).eps
        for i in range(ds.num_polys):
            r0, r1 = int(ds.poly_root_index[i]), int(ds.poly_root_index[i + 1])
            ref = ds.oracle_roots_dd[r0:r1]
            z = resp.roots[i]
            _, match_l = exact_min_bottleneck_match(z, ref)
            for k in range(len(z)):
                if resp.berr is not None:
                    rb = float(resp.berr[i][k])
                    tb = normwise_bwd_err(ds.coeffs_f64[i], complex(z[k]))
                    if math.isfinite(rb):
                        eta_rel_max = max(eta_rel_max, abs(rb - tb) / max(1e-16, tb))
                if resp.cond is not None and match_l[k] >= 0:
                    j = match_l[k]
                    rk = float(resp.cond[i][k])
                    if math.isfinite(rk):
                        if ds.oracle_kappa is not None:
                            ok = max(1.0, float(ds.oracle_kappa[r0 + j]))
                            kappa_errs.append(abs(rk - ok) / ok)
                        abs_r = math.hypot(float(ref[j, 0] + ref[j, 1]), float(ref[j, 2] + ref[j, 3]))
                        fe = _dd_dist(ref[j], complex(z[k])) / max(1.0, abs_r)
                        b_use = float(resp.berr[i][k]) if resp.berr is not None else eps_m
                        bound_tot += 1
                        if fe <= 100.0 * max(1.0, rk) * max(b_use, eps_m) + 1e-14:
                            bound_ok += 1
        out.scalars["kappa_rel_err_median"] = float(np.median(kappa_errs)) if kappa_errs else 0.0
        out.scalars["eta_rel_err_max"] = eta_rel_max
        out.scalars["bound_consistency_rate"] = (bound_ok / bound_tot) if bound_tot else 1.0


class WarmStartEvaluator(IEvaluator):
    name = "WarmStartEvaluator"

    def supports(self, ds: LoadedDataset, solver: SolverMetadata, resp: MultiLaneResponse, coeff_downcast: bool) -> bool:
        return ds.header.dataset_kind == DatasetKind.SEQUENCE or ds.header.uniform_steps > 1

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        max_drift = 0.0
        miss_violations = 0
        for m in range(ds.num_lanes):
            beg, end = int(ds.lane_offsets[m]), int(ds.lane_offsets[m + 1])
            if end <= beg:
                continue
            b0 = poly_bwd_err_max(ds.coeffs_f64[beg], resp.roots[beg])
            for i in range(beg + 1, end):
                bt = poly_bwd_err_max(ds.coeffs_f64[i], resp.roots[i])
                max_drift = max(max_drift, bt - b0)
                if resp.warm_hit_mask is not None and resp.warm_hit_mask[i] == 0 and bt > 1e-10:
                    miss_violations += 1
                    _add_failure(failures, ds, i, self.name, f"Warm miss fallback bwd_err={bt:.3e}")
        out.scalars["warm_hit_rate_pct"] = resp.warm_stats.hit_rate_pct
        out.scalars["step_drift_max"] = max_drift
        out.scalars["miss_safety_violations"] = float(miss_violations)


class PerformanceEvaluator(IEvaluator):
    name = "PerformanceEvaluator"

    def __init__(self, warmup: int = 1, repeats: int = 5, min_bench_ms: float = 0.0) -> None:
        self.warmup = warmup
        self.repeats = repeats
        self.min_bench_ms = min_bench_ms

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        out.timing = timing
        out.scalars["ns_per_poly_median"] = timing.ns_per_poly_median
        out.scalars["ns_per_poly_p50"] = timing.ns_per_poly_median
        out.scalars["ns_per_poly_p90"] = timing.ns_per_poly_p90
        out.scalars["ns_per_poly_p99"] = timing.ns_per_poly_p99
        out.scalars["ns_per_poly_iqr"] = timing.ns_per_poly_iqr
        out.scalars["ns_per_poly_min"] = timing.ns_per_poly_min
        out.scalars["mpolys_per_sec"] = timing.mpolys_per_sec
        out.scalars["timed_window_ms"] = timing.timed_window_ms
        out.scalars["inner_iters"] = float(timing.inner_iters)
        out.scalars["working_set_bytes"] = float(timing.working_set_bytes)
        total_iters = float(max(1, timing.repeats) * max(1, timing.inner_iters))
        out.scalars["soak_iterations"] = total_iters
        out.scalars["soak_total_polys"] = total_iters * float(ds.num_polys)
        out.scalars["soak_elapsed_ms"] = timing.timed_window_ms


class ProceduralGraphicsSanityEvaluator(IEvaluator):
    name = "ProceduralGraphicsSanityEvaluator"

    def supports(self, ds: LoadedDataset, solver: SolverMetadata, resp: MultiLaneResponse, coeff_downcast: bool) -> bool:
        return (
            len(ds.oracle_roots_dd) == 0
            and (not ds.header.is_complex_coeffs)
            and (
                resp.first_root is not None
                or resp.has_interval_roots
                or resp.eval_mode in (EvalMode.FIRST_ROOT, EvalMode.REAL_INTERVAL)
            )
        )

    def evaluate_dataset(
        self, ds: LoadedDataset, resp: MultiLaneResponse, timing: TimingStats,
        out: DatasetMetrics, failures: List[FailureRecord]
    ) -> None:
        tmin, tmax = resp.interval_min, resp.interval_max
        tol_bnd = 1e-6 * max(1.0, abs(tmin), abs(tmax))
        non_finite, out_of_bounds, hits = 0, 0, 0
        bwd_errs: List[float] = []

        for i in range(ds.num_polys):
            if resp.first_root is not None and resp.hit_mask is not None:
                if resp.hit_mask[i]:
                    hits += 1
                    t = float(resp.first_root[i])
                    if not math.isfinite(t):
                        non_finite += 1
                        _add_failure(failures, ds, i, self.name, "Non-finite procedural first_root")
                    elif t < tmin - tol_bnd or t > tmax + tol_bnd:
                        out_of_bounds += 1
                        _add_failure(failures, ds, i, self.name, f"Out-of-bounds procedural first_root={t:.3e}")
                    else:
                        bwd_errs.append(normwise_bwd_err(ds.coeffs_f64[i], complex(t, 0.0)))
            elif resp.nreal is not None:
                nr = int(resp.nreal[i])
                if nr < 0 or nr > int(ds.records[i].degree):
                    non_finite += 1
                    _add_failure(failures, ds, i, self.name, f"Invalid nreal={nr}")
                    continue
                if nr > 0:
                    hits += 1
                z = np.asarray(resp.roots[i])
                for r in range(nr):
                    x = float(np.real(z[r]))
                    if not math.isfinite(x):
                        non_finite += 1
                        _add_failure(failures, ds, i, self.name, "Non-finite procedural interval root")
                    elif x < tmin - tol_bnd or x > tmax + tol_bnd:
                        out_of_bounds += 1
                        _add_failure(failures, ds, i, self.name, f"Out-of-bounds procedural interval root={x:.3e}")
                    else:
                        bwd_errs.append(normwise_bwd_err(ds.coeffs_f64[i], complex(x, 0.0)))

        bs = np.sort(bwd_errs) if bwd_errs else np.array([], dtype=np.float64)
        out.scalars["non_finite_count"] = float(non_finite)
        out.scalars["out_of_bounds_count"] = float(out_of_bounds)
        out.scalars["procedural_hit_rate"] = (hits / ds.num_polys) if ds.num_polys else 0.0
        out.scalars["bwd_median"] = float(np.quantile(bs, 0.50)) if len(bs) else 0.0
        out.scalars["bwd_p99"] = float(np.quantile(bs, 0.99)) if len(bs) else 0.0
        out.scalars["bwd_p999"] = float(np.quantile(bs, 0.999)) if len(bs) else 0.0
        out.scalars["bwd_max"] = float(bs[-1]) if len(bs) else 0.0
