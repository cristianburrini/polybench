# SPDX-License-Identifier: MIT
# Copyright (c) 2026 polypp contributors
"""polybench SolverAdapter wrapping the public `polypp` Python/NumPy wheel."""

from __future__ import annotations

import numpy as np
import polybench as pb
import polypp


def _resolve_num_threads(num_threads: int, omp: bool | None) -> int:
    if omp is not None:
        return 0 if omp else 1
    return int(num_threads)


def _reported_threads(num_threads: int) -> int:
    if num_threads == 0:
        fn = getattr(polypp, "get_num_threads", None)
        if callable(fn):
            return int(fn())
        return int(polypp.capabilities().get("max_threads", 1))
    return max(1, int(num_threads))


class PolyppBatchAdapter(pb.SolverAdapter):
    """Unified multi-lane adapter wrapping released `polypp`
    (cold real/complex, warm real/complex, certified DD-106, diagnosed DD-106, FP32)."""

    def __init__(
        self,
        *,
        precision_bits: int = 53,
        num_threads: int = 0,
        omp: bool | None = None,
        certified: bool = False,
        diagnosed: bool = False,
    ) -> None:
        self._precision_bits = precision_bits
        self._num_threads = _resolve_num_threads(num_threads, omp)
        self._certified = certified
        self._diagnosed = diagnosed

    def metadata(self) -> pb.SolverMetadata:
        caps_info = polypp.capabilities()
        is_f32 = self._precision_bits <= 24
        name = (
            "polypp-diagnosed-f64" if self._diagnosed else
            "polypp-certified-f64" if self._certified else
            ("polypp-batch-f32" if is_f32 else "polypp-batch-f64")
        )
        cap_mask = pb.CAP_COMPLEX_COEFFS | pb.CAP_WARM_STATE
        if self._certified or self._diagnosed:
            cap_mask |= pb.CAP_CERTIFIED
        if self._diagnosed:
            cap_mask |= pb.CAP_DIAGNOSED
        return pb.SolverMetadata(
            name=name,
            version=str(getattr(polypp, "__version__", "2.0.0")),
            isa=str(caps_info.get("active_isa", "auto")),
            threads=_reported_threads(self._num_threads),
            coeff_type=pb.NumericType.FP32 if is_f32 else pb.NumericType.FP64,
            precision_bits=24 if is_f32 else 53,
            caps=cap_mask,
            ascending=True,
        )

    @staticmethod
    def _map_status_to_polybench(status_arr: np.ndarray) -> np.ndarray:
        # polypp C11/Python status: 0=CERTIFIED, 1=ISOLATED, 2=CLUSTERED, 3=UNRESOLVED, 4=INFINITE
        # polybench RootStatus:     0=UNCERTIFIED, 1=ISOLATED, 2=CLUSTER
        out = np.zeros_like(status_arr, dtype=np.uint8)
        out[(status_arr == 0) | (status_arr == 1)] = int(pb.RootStatus.ISOLATED)
        out[status_arr == 2] = int(pb.RootStatus.CLUSTER)
        return out

    def solve(self, req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus:
        if req.degree <= 0:
            # Variable-degree shard: solve per-lane sequentially via 1-poly batch call
            if (self._certified or self._diagnosed) and self._precision_bits >= 53:
                resp.radii = [None] * req.num_polys  # type: ignore[list-item]
                resp.cluster_ids = [None] * req.num_polys  # type: ignore[list-item]
                resp.root_status = [None] * req.num_polys  # type: ignore[list-item]
                if self._diagnosed:
                    resp.cond = [None] * req.num_polys  # type: ignore[list-item]
                    resp.berr = [None] * req.num_polys  # type: ignore[list-item]
                for m in range(req.num_lanes):
                    for t, c in enumerate(req.lane(m)):
                        idx = resp.poly_index(m, t)
                        c_col = np.ascontiguousarray(c[:, None])
                        if self._diagnosed:
                            if req.is_complex:
                                res = polypp.solve_batch_cmplx_diagnosed(
                                    c_col, order="ascending",
                                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, num_threads=1,
                                )
                            else:
                                res = polypp.solve_batch_diagnosed(
                                    c_col, order="ascending",
                                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, num_threads=1,
                                )
                            resp.roots[idx] = res.roots[0]
                            resp.radii[idx] = res.radii[0]
                            resp.cluster_ids[idx] = res.cluster_ids[0]
                            resp.root_status[idx] = self._map_status_to_polybench(res.status[0])
                            assert resp.cond is not None and resp.berr is not None
                            resp.cond[idx] = res.cond[0]
                            resp.berr[idx] = res.backward_error[0]
                        else:
                            if req.is_complex:
                                res = polypp.solve_batch_cmplx_certified(
                                    c_col, order="ascending",
                                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, num_threads=1,
                                )
                            else:
                                res = polypp.solve_batch_certified(
                                    c_col, order="ascending",
                                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, num_threads=1,
                                )
                            resp.roots[idx] = res.roots[0]
                            resp.radii[idx] = res.radii[0]
                            resp.cluster_ids[idx] = res.cluster_ids[0]
                            resp.root_status[idx] = self._map_status_to_polybench(res.status[0])
                return pb.SolveStatus.OK
            return pb.SolveStatus.UNSUPPORTED

        if self._diagnosed or req.mode == pb.EvalMode.DIAGNOSED:
            if self._precision_bits < 53:
                return pb.SolveStatus.UNSUPPORTED
            fv = req.flat_view()
            if req.is_complex:
                res = polypp.solve_batch_cmplx_diagnosed(
                    fv, order="ascending",
                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, num_threads=self._num_threads,
                )
            else:
                res = polypp.solve_batch_diagnosed(
                    fv, order="ascending",
                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, num_threads=self._num_threads,
                )
            resp.set_flat_certified(
                res.roots, res.radii, res.cluster_ids, self._map_status_to_polybench(res.status)
            )
            resp.cond = [res.cond[i] for i in range(req.num_polys)]
            resp.berr = [res.backward_error[i] for i in range(req.num_polys)]
            return pb.SolveStatus.OK

        if self._certified or req.mode == pb.EvalMode.CERTIFIED:
            if self._precision_bits < 53:
                return pb.SolveStatus.UNSUPPORTED
            fv = req.flat_view()
            if req.is_complex:
                res = polypp.solve_batch_cmplx_certified(
                    fv, order="ascending",
                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, num_threads=self._num_threads,
                )
            else:
                res = polypp.solve_batch_certified(
                    fv, order="ascending",
                    rel_tol=req.options.rel_tol, abs_tol=req.options.abs_tol, num_threads=self._num_threads,
                )
            resp.set_flat_certified(
                res.roots, res.radii, res.cluster_ids, self._map_status_to_polybench(res.status)
            )
            return pb.SolveStatus.OK

        if req.uniform_steps > 1 and self._precision_bits >= 53:
            hints = polypp.PolyWarmHints.empty(req.degree, req.num_lanes)
            for t in range(req.uniform_steps):
                sv = req.step_view(t)
                if t == 0:
                    if req.is_complex:
                        roots_t = polypp.solve_batch_cmplx(sv, order="ascending", num_threads=self._num_threads)
                    else:
                        roots_t = polypp.solve_batch(sv, order="ascending", num_threads=self._num_threads)
                    hints.re[...] = roots_t.real.T
                    hints.im[...] = roots_t.imag.T
                    hints.valid[...] = 1
                    resp.set_step_roots(t, roots_t, warm_hits=np.zeros(req.num_lanes, dtype=np.uint8))
                else:
                    roots_t, hit_mask_t, nhits = polypp.try_solve_batch_warm(
                        sv, hints, order="ascending", num_threads=self._num_threads
                    )
                    if nhits < req.num_lanes:
                        roots_t, _ = polypp.solve_batch_warm(
                            sv, hints, order="ascending", num_threads=self._num_threads
                        )
                    resp.set_step_roots(t, roots_t, warm_hits=hit_mask_t.astype(np.uint8))
            return pb.SolveStatus.OK

        fv = req.flat_view()
        if req.is_complex:
            roots = polypp.solve_batch_cmplx(fv, order="ascending", num_threads=self._num_threads)
        else:
            roots = polypp.solve_batch(fv, order="ascending", num_threads=self._num_threads)
        resp.set_flat_roots(roots)
        return pb.SolveStatus.OK


class PolyppRealOnlyAdapter(pb.SolverAdapter):
    """Real-roots-only adapter wrapping `polypp.solve_batch_real` (FP64)."""

    def __init__(self, *, num_threads: int = 0, omp: bool | None = None) -> None:
        self._num_threads = _resolve_num_threads(num_threads, omp)

    def metadata(self) -> pb.SolverMetadata:
        caps_info = polypp.capabilities()
        return pb.SolverMetadata(
            name="polypp-realonly-f64",
            version=str(getattr(polypp, "__version__", "2.0.0")),
            isa=str(caps_info.get("active_isa", "auto")),
            threads=_reported_threads(self._num_threads),
            coeff_type=pb.NumericType.FP64,
            precision_bits=53,
            caps=pb.CAP_REAL_ONLY,
            ascending=True,
        )

    def solve(self, req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus:
        if req.degree <= 0 or req.is_complex:
            return pb.SolveStatus.UNSUPPORTED
        fv = req.flat_view()
        real_roots, nreal = polypp.solve_batch_real(fv, order="ascending", num_threads=self._num_threads)
        real_roots = np.asarray(real_roots, dtype=np.float64)
        if real_roots.shape == (req.degree, req.num_polys):
            real_roots = real_roots.T
        resp.nreal = np.asarray(nreal, dtype=np.int32)
        for i in range(req.num_polys):
            nr = int(resp.nreal[i])
            z = np.zeros(req.degree, dtype=np.complex128)
            if nr > 0:
                z[:nr] = real_roots[i, :nr]
            resp.roots[i] = z
        return pb.SolveStatus.OK
