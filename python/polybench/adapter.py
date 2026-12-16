# SPDX-License-Identifier: MIT
"""Unified multi-lane SolverAdapter contract and two lean scalar helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
import time
from typing import Any, List, Optional, Tuple

import numpy as np

from .format import LoadedDataset, NumericType


class CapabilityBits(IntFlag):
    NONE = 0
    COMPLEX_COEFFS = 1 << 0
    REAL_ONLY = 1 << 1
    WARM_STATE = 1 << 2
    CERTIFIED = 1 << 3
    DIAGNOSED = 1 << 4
    INTERVAL = 1 << 5
    FIRST_ROOT = 1 << 6


CAP_NONE = CapabilityBits.NONE
CAP_COMPLEX_COEFFS = CapabilityBits.COMPLEX_COEFFS
CAP_REAL_ONLY = CapabilityBits.REAL_ONLY
CAP_WARM_STATE = CapabilityBits.WARM_STATE
CAP_CERTIFIED = CapabilityBits.CERTIFIED
CAP_DIAGNOSED = CapabilityBits.DIAGNOSED
CAP_INTERVAL = CapabilityBits.INTERVAL
CAP_FIRST_ROOT = CapabilityBits.FIRST_ROOT


class EvalMode(IntEnum):
    STANDARD = 0
    REAL_ONLY = 1
    CERTIFIED = 2
    DIAGNOSED = 3
    REAL_INTERVAL = 4
    FIRST_ROOT = 5


class SolveStatus(IntEnum):
    OK = 0
    UNSUPPORTED = 1
    ERROR = 2


class RootStatus(IntEnum):
    UNCERTIFIED = 0
    ISOLATED = 1
    CLUSTER = 2


@dataclass
class EvalOptions:
    rel_tol: float = 1e-12
    abs_tol: float = 0.0
    target_digits: int = 25
    polish_level: int = 1
    interval_min: float = 0.0
    interval_max: float = 1.0


@dataclass
class SolverMetadata:
    name: str
    version: str = "0.0.0"
    isa: str = "scalar"
    threads: int = 1
    coeff_type: NumericType = NumericType.FP64
    precision_bits: int = 53
    caps: CapabilityBits = CAP_NONE
    ascending: bool = True


class MultiLaneRequest:
    """Pre-timed view container presenting L independent lanes x T ordered steps."""

    def __init__(
        self,
        ds: LoadedDataset,
        coeff_type: NumericType = NumericType.FP64,
        ascending: bool = True,
        mode: EvalMode = EvalMode.STANDARD,
        options: Optional[EvalOptions] = None,
    ) -> None:
        self.degree = int(ds.header.degree_min) if ds.is_uniform_degree else -1
        self.num_lanes = ds.num_lanes
        self.uniform_steps = int(ds.header.uniform_steps) if ds.is_uniform_steps else 0
        self.num_polys = ds.num_polys
        self.is_complex = ds.header.is_complex_coeffs
        self.ascending = ascending
        self.coeff_type = coeff_type
        self.mode = mode
        self.options = options or EvalOptions()
        self.lane_offsets = ds.lane_offsets
        self.degrees = np.asarray([r.degree for r in ds.records], dtype=np.int32)
        self.mp_coeffs_str = ds.mp_coeffs_str
        self.dataset_id: str = ds.dataset_id
        self.case_ids: List[str] = list(ds.case_ids)

        dtype = (
            np.complex64 if (self.is_complex and coeff_type == NumericType.FP32) else
            np.float32 if (not self.is_complex and coeff_type == NumericType.FP32) else
            np.complex128 if self.is_complex else
            np.float64
        )
        self._aos_list: List[np.ndarray] = [
            np.asarray(c if ascending else c[::-1], dtype=dtype) for c in ds.coeffs_f64
        ]
        self._flat_soa: Optional[np.ndarray] = None
        self._step_soa: Optional[np.ndarray] = None

        if self.degree >= 0 and self.num_polys > 0:
            # Shape (D+1, N) contiguous
            mat = np.ascontiguousarray(np.stack(self._aos_list, axis=1))
            self._flat_soa = mat
            if self.uniform_steps >= 1:
                # Shape (T, D+1, L) contiguous so step_view(t) is zero-copy (D+1, L)
                L, T, nc = self.num_lanes, self.uniform_steps, self.degree + 1
                step_arr = np.empty((T, nc, L), dtype=dtype)
                for m in range(L):
                    b = int(self.lane_offsets[m])
                    for t in range(T):
                        step_arr[t, :, m] = self._aos_list[b + t]
                self._step_soa = step_arr

    def flat_view(self) -> np.ndarray:
        if self._flat_soa is None:
            raise ValueError("flat_view() requires uniform-degree non-empty dataset")
        return self._flat_soa

    def step_view(self, t: int) -> np.ndarray:
        if self._step_soa is None:
            raise ValueError("step_view() requires uniform-degree UNIFORM_STEPS dataset")
        return self._step_soa[t]

    def lane(self, m: int) -> List[np.ndarray]:
        b, e = int(self.lane_offsets[m]), int(self.lane_offsets[m + 1])
        return self._aos_list[b:e]


@dataclass
class WarmStats:
    total_warm_attempts: int = 0
    warm_hits: int = 0
    warm_misses: int = 0

    @property
    def hit_rate_pct(self) -> float:
        return 100.0 * self.warm_hits / self.total_warm_attempts if self.total_warm_attempts > 0 else 0.0


class MultiLaneResponse:
    def __init__(self, req: MultiLaneRequest) -> None:
        self.num_polys = req.num_polys
        self.num_lanes = req.num_lanes
        self.uniform_steps = req.uniform_steps
        self.uniform_degree = req.degree
        self.lane_offsets = req.lane_offsets
        self.degrees = req.degrees
        self.roots: List[np.ndarray] = [np.zeros(int(d), dtype=np.complex128) for d in req.degrees]
        self.nreal: Optional[np.ndarray] = None
        self.radii: Optional[List[np.ndarray]] = None
        self.cluster_ids: Optional[List[np.ndarray]] = None
        self.root_status: Optional[List[np.ndarray]] = None
        self.cond: Optional[List[np.ndarray]] = None
        self.berr: Optional[List[np.ndarray]] = None
        self.warm_hit_mask: Optional[np.ndarray] = None
        self.dd_escalated_polys: Optional[int] = None
        self.warm_stats = WarmStats()
        self.interval_min: float = float(req.options.interval_min)
        self.interval_max: float = float(req.options.interval_max)
        self.eval_mode: EvalMode = req.mode
        self.has_interval_roots: bool = False
        self.first_root: Optional[np.ndarray] = None
        self.hit_mask: Optional[np.ndarray] = None
        self.case_latency_ns: Optional[np.ndarray] = None

    def poly_index(self, m: int, t: int) -> int:
        return int(self.lane_offsets[m]) + t

    def set_flat_roots(self, roots_arr: np.ndarray) -> None:
        """Accepts either (N, D) or (D, N) complex array."""
        arr = np.asarray(roots_arr, dtype=np.complex128)
        if arr.shape == (self.num_polys, self.uniform_degree):
            for i in range(self.num_polys):
                self.roots[i] = arr[i]
        elif arr.shape == (self.uniform_degree, self.num_polys):
            arr_t = arr.T
            for i in range(self.num_polys):
                self.roots[i] = arr_t[i]
        else:
            raise ValueError(f"Unexpected flat roots shape {arr.shape} for N={self.num_polys}, D={self.uniform_degree}")

    def set_step_roots(self, t: int, roots_arr: np.ndarray, warm_hits: Optional[np.ndarray] = None) -> None:
        arr = np.asarray(roots_arr, dtype=np.complex128)
        if arr.shape != (self.num_lanes, self.uniform_degree) and arr.shape == (self.uniform_degree, self.num_lanes):
            arr = arr.T
        if arr.shape != (self.num_lanes, self.uniform_degree):
            raise ValueError(f"Unexpected step roots shape {arr.shape}")
        if warm_hits is not None and self.warm_hit_mask is None:
            self.warm_hit_mask = np.zeros(self.num_polys, dtype=np.uint8)
        for m in range(self.num_lanes):
            idx = self.poly_index(m, t)
            self.roots[idx] = arr[m]
            if warm_hits is not None:
                h = 1 if bool(warm_hits[m]) else 0
                assert self.warm_hit_mask is not None
                self.warm_hit_mask[idx] = h
                if t >= 1:
                    self.warm_stats.total_warm_attempts += 1
                    if h:
                        self.warm_stats.warm_hits += 1
                    else:
                        self.warm_stats.warm_misses += 1

    def set_flat_certified(
        self,
        roots_arr: np.ndarray,
        radii_arr: np.ndarray,
        cluster_ids_arr: np.ndarray,
        status_arr: np.ndarray,
    ) -> None:
        self.set_flat_roots(roots_arr)
        rad = np.asarray(radii_arr, dtype=np.float64)
        cid = np.asarray(cluster_ids_arr, dtype=np.int32)
        st = np.asarray(status_arr, dtype=np.uint8)
        if rad.shape != (self.num_polys, self.uniform_degree) and rad.shape == (self.uniform_degree, self.num_polys):
            rad = rad.T
        if cid.shape != (self.num_polys, self.uniform_degree) and cid.shape == (self.uniform_degree, self.num_polys):
            cid = cid.T
        if st.shape != (self.num_polys, self.uniform_degree) and st.shape == (self.uniform_degree, self.num_polys):
            st = st.T
        self.radii = [rad[i] for i in range(self.num_polys)]
        self.cluster_ids = [cid[i] for i in range(self.num_polys)]
        self.root_status = [st[i] for i in range(self.num_polys)]


class SolverAdapter:
    """Unified multi-lane solver contract (strict Inversion of Control)."""

    def metadata(self) -> SolverMetadata:
        raise NotImplementedError

    def prepare(self, req: MultiLaneRequest) -> None:
        pass

    def solve(self, req: MultiLaneRequest, resp: MultiLaneResponse) -> SolveStatus:
        raise NotImplementedError


class ScalarLaneAdapter(SolverAdapter):
    """Lean helper 1: adapts single-polynomial solve_one(coeffs) -> roots."""

    def solve_one(self, coeffs: np.ndarray, req: MultiLaneRequest) -> np.ndarray:
        raise NotImplementedError

    def solve(self, req: MultiLaneRequest, resp: MultiLaneResponse) -> SolveStatus:
        lat = np.full(req.num_polys, np.nan, dtype=np.float64)
        for m in range(req.num_lanes):
            lane_polys = req.lane(m)
            for t, c in enumerate(lane_polys):
                idx = resp.poly_index(m, t)
                t0 = time.perf_counter_ns()
                r = self.solve_one(c, req)
                t1 = time.perf_counter_ns()
                resp.roots[idx] = np.asarray(r, dtype=np.complex128)
                lat[idx] = float(t1 - t0)
        resp.case_latency_ns = lat
        return SolveStatus.OK


class ScalarWarmLaneAdapter(SolverAdapter):
    """Lean helper 2: adapts single-polynomial continuation solve_step(coeffs, hint, step) -> (roots, hit)."""

    def init_hint(self, first_degree: int, req: MultiLaneRequest) -> Any:
        return None

    def solve_step(self, coeffs: np.ndarray, hint: Any, step: int, req: MultiLaneRequest) -> Tuple[np.ndarray, bool]:
        raise NotImplementedError

    def solve(self, req: MultiLaneRequest, resp: MultiLaneResponse) -> SolveStatus:
        resp.warm_hit_mask = np.zeros(req.num_polys, dtype=np.uint8)
        resp.warm_stats = WarmStats()
        for m in range(req.num_lanes):
            lane_polys = req.lane(m)
            if not lane_polys:
                continue
            hint = self.init_hint(len(lane_polys[0]) - 1, req)
            for t, c in enumerate(lane_polys):
                roots_t, hit = self.solve_step(c, hint, t, req)
                idx = resp.poly_index(m, t)
                resp.roots[idx] = np.asarray(roots_t, dtype=np.complex128)
                if t >= 1:
                    resp.warm_hit_mask[idx] = 1 if hit else 0
                    resp.warm_stats.total_warm_attempts += 1
                    if hit:
                        resp.warm_stats.warm_hits += 1
                    else:
                        resp.warm_stats.warm_misses += 1
        return SolveStatus.OK
