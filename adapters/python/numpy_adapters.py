# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""Standard Python competitor adapters (NumPy, SciPy, vectorized Ferrari) for polybench."""

from __future__ import annotations

import time

import numpy as np
import polybench as pb


class NumpyBatchedEigvalsAdapter(pb.SolverAdapter):
    """Primary defensible NumPy baseline: vectorized companion matrix eigenvalues `(N, D, D)`."""

    def metadata(self) -> pb.SolverMetadata:
        return pb.SolverMetadata(
            name="numpy-batched-eigvals",
            version=np.__version__,
            isa="lapack",
            coeff_type=pb.NumericType.FP64,
            precision_bits=53,
            caps=pb.CAP_COMPLEX_COEFFS,
            ascending=True,
        )

    def solve(self, req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus:
        if req.degree <= 0:
            for m in range(req.num_lanes):
                for t, c in enumerate(req.lane(m)):
                    resp.roots[resp.poly_index(m, t)] = np.roots(c[::-1])
            return pb.SolveStatus.OK

        coeffs_asc_soa = req.flat_view()
        d_plus_1, n = coeffs_asc_soa.shape
        deg = d_plus_1 - 1
        c_desc = coeffs_asc_soa[::-1].T  # (N, D+1)
        dtype = np.complex128 if req.is_complex else np.float64
        comp = np.zeros((n, deg, deg), dtype=dtype)
        if deg > 1:
            idx = np.arange(deg - 1)
            comp[:, idx + 1, idx] = 1.0
        comp[:, 0, :] = -c_desc[:, 1:] / c_desc[:, 0:1]
        resp.set_flat_roots(np.linalg.eigvals(comp))
        return pb.SolveStatus.OK


class NumpyRootsLoopAdapter(pb.ScalarLaneAdapter):
    """Reference appendix baseline: single-call `np.roots` loop."""

    def metadata(self) -> pb.SolverMetadata:
        return pb.SolverMetadata(
            name="numpy-roots-loop",
            version=np.__version__,
            isa="lapack",
            coeff_type=pb.NumericType.FP64,
            precision_bits=53,
            caps=pb.CAP_COMPLEX_COEFFS,
            ascending=True,
        )

    def solve_one(self, coeffs: np.ndarray, req: pb.MultiLaneRequest) -> np.ndarray:
        return np.roots(coeffs[::-1])


class ScipyCompanionAdapter(pb.SolverAdapter):
    """SciPy baseline: `scipy.linalg.eigvals` on companion matrix (with optional balancing)."""

    def metadata(self) -> pb.SolverMetadata:
        import scipy

        return pb.SolverMetadata(
            name="scipy-companion-eigvals",
            version=scipy.__version__,
            isa="scipy-lapack",
            coeff_type=pb.NumericType.FP64,
            precision_bits=53,
            caps=pb.CAP_COMPLEX_COEFFS,
            ascending=True,
        )

    @staticmethod
    def _solve_one(c_asc: np.ndarray, is_complex: bool) -> np.ndarray:
        from scipy.linalg import eigvals

        deg = len(c_asc) - 1
        if deg <= 0:
            return np.empty(0, dtype=np.complex128)
        lead = c_asc[-1]
        if lead == 0:
            return np.full(deg, np.nan + 0j, dtype=np.complex128)
        if deg == 1:
            return np.array([-c_asc[0] / lead], dtype=np.complex128)
        dtype = np.complex128 if is_complex else np.float64
        comp = np.zeros((deg, deg), dtype=dtype)
        comp[1:, :-1] = np.eye(deg - 1, dtype=dtype)
        comp[0, :] = -c_asc[:-1][::-1] / lead
        return np.asarray(eigvals(comp, check_finite=False), dtype=np.complex128)

    def solve(self, req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus:
        lat = np.full(req.num_polys, np.nan, dtype=np.float64)
        if req.degree <= 0:
            for m in range(req.num_lanes):
                for t, c in enumerate(req.lane(m)):
                    idx = resp.poly_index(m, t)
                    t0 = time.perf_counter_ns()
                    resp.roots[idx] = self._solve_one(c, req.is_complex)
                    lat[idx] = float(time.perf_counter_ns() - t0)
            resp.case_latency_ns = lat
            return pb.SolveStatus.OK

        fv = req.flat_view()  # (D+1, N)
        n = fv.shape[1]
        out = np.empty((n, req.degree), dtype=np.complex128)
        for j in range(n):
            t0 = time.perf_counter_ns()
            out[j] = self._solve_one(fv[:, j], req.is_complex)
            lat[j] = float(time.perf_counter_ns() - t0)
        resp.set_flat_roots(out)
        resp.case_latency_ns = lat
        return pb.SolveStatus.OK


class FerrariNumpyAdapter(pb.SolverAdapter):
    """Vectorized closed-form Ferrari quartic formula in NumPy (degree 4 real only).

    Demonstrates the classic speed-without-numerical-stability trade-off on
    ACM TOMS Table 1, near-biquadratic stress, and extreme-scale quartics.
    """

    def metadata(self) -> pb.SolverMetadata:
        return pb.SolverMetadata(
            name="ferrari-closed-form-numpy",
            version=np.__version__,
            isa="numpy-vec",
            coeff_type=pb.NumericType.FP64,
            precision_bits=53,
            caps=0,
            ascending=True,
        )

    def solve(self, req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus:
        if req.degree != 4 or req.is_complex:
            return pb.SolveStatus.UNSUPPORTED

        fv = req.flat_view()  # ascending: c0, c1, c2, c3, c4
        c4 = fv[4].astype(np.complex128)
        a = fv[3].astype(np.complex128) / c4
        b = fv[2].astype(np.complex128) / c4
        c = fv[1].astype(np.complex128) / c4
        d = fv[0].astype(np.complex128) / c4

        # Depressed quartic y^4 + p*y^2 + q*y + r = 0 with x = y - a/4
        a2 = a * a
        p = b - 0.375 * a2
        q = 0.125 * a2 * a - 0.5 * a * b + c
        r = -0.01171875 * a2 * a2 + 0.0625 * a2 * b - 0.25 * a * c + d

        # Depressed Ferrari resolvent: s^3 + p*s^2 + (p^2/4 - r)*s - q^2/8 = 0
        # Substitute s = t - p/3 -> t^3 + P*t + Q = 0
        P = -(p * p) / 12.0 - r
        Q = -(p * p * p) / 108.0 + (p * r) / 3.0 - (q * q) / 8.0
        disc = np.sqrt(Q * Q * 0.25 + (P * P * P) / 27.0)
        u = np.power(-Q * 0.5 + disc, 1.0 / 3.0)
        t = np.where(np.abs(u) > 0, u - P / (3.0 * np.where(np.abs(u) > 0, u, 1.0)), -np.power(Q, 1.0 / 3.0))
        s = t - p / 3.0
        w = np.sqrt(2.0 * s)
        # Avoid divide by zero when w == 0 (pure biquadratic q == 0)
        w_safe = np.where(np.abs(w) > 1e-30, w, 1.0)
        q_over_w = np.where(np.abs(w) > 1e-30, q / w_safe, 0.0)
        d1 = np.sqrt(-(2.0 * p + 2.0 * s + 2.0 * q_over_w))
        d2 = np.sqrt(-(2.0 * p + 2.0 * s - 2.0 * q_over_w))

        shift = -0.25 * a
        r0 = shift + 0.5 * (w + d1)
        r1 = shift + 0.5 * (w - d1)
        r2 = shift + 0.5 * (-w + d2)
        r3 = shift + 0.5 * (-w - d2)
        roots = np.stack([r0, r1, r2, r3], axis=1)
        resp.set_flat_roots(roots)
        return pb.SolveStatus.OK
