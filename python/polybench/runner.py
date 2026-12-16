# SPDX-License-Identifier: MIT
"""Runner, bit-exact SplitMix64 lane-safe sampler, GatePolicy, repro export, and reporting."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .adapter import (
    CAP_COMPLEX_COEFFS,
    EvalMode,
    EvalOptions,
    MultiLaneRequest,
    MultiLaneResponse,
    SolveStatus,
    SolverAdapter,
    SolverMetadata,
)
from .evaluators import (
    BackwardStabilityEvaluator,
    CaseResult,
    CertificationSoundnessEvaluator,
    DatasetMetrics,
    DiagnosticsCalibrationEvaluator,
    FailureRecord,
    FirstRootEvaluator,
    ForwardAccuracyEvaluator,
    IEvaluator,
    IntervalRealRootEvaluator,
    PerformanceEvaluator,
    ProceduralGraphicsSanityEvaluator,
    RealRootEvaluator,
    TimingStats,
    WarmStartEvaluator,
    exact_min_bottleneck_match,
    normwise_bwd_err,
    poly_bwd_err_max,
)
from .format import LoadedDataset, fnv1a_64, write_loaded_dataset


class SplitMix64:
    """Bit-exact match with C++ polybench::SplitMix64."""

    MASK = 0xFFFFFFFFFFFFFFFF

    def __init__(self, seed: int) -> None:
        self.state = seed & self.MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return (z ^ (z >> 31)) & self.MASK


def select_lanes_for_dataset(
    ds: LoadedDataset,
    *,
    mode: str = "full",
    seed: int = 0x20261213,
    fraction: float = 0.0,
    per_dataset: int = 0,
    case_ids: Optional[Sequence[str]] = None,
) -> List[int]:
    L = ds.num_lanes
    if L == 0:
        return []
    if case_ids:
        wanted = set(case_ids)
        selected = []
        for m in range(L):
            b, e = int(ds.lane_offsets[m]), int(ds.lane_offsets[m + 1])
            if any(ds.case_ids[i] in wanted or ds.local_ids[i] in wanted for i in range(b, e)):
                selected.append(m)
        return selected

    policy = str(ds.meta.get("sampling_policy", "always_full"))
    if mode == "full" or policy == "always_full":
        return list(range(L))

    k = L
    if per_dataset > 0:
        k = min(L, per_dataset)
    elif 0.0 < fraction < 1.0:
        k = max(1, int(math.ceil(fraction * L)))
    elif int(ds.meta.get("default_sample_count", 0)) > 0:
        k = min(L, int(ds.meta["default_sample_count"]))
    if k >= L:
        return list(range(L))

    ds_hash = fnv1a_64(ds.dataset_id.encode("utf-8"))
    rng = SplitMix64(seed ^ ds_hash)
    pool = list(range(L))
    for i in range(k):
        j = i + (rng.next() % (L - i))
        pool[i], pool[j] = pool[j], pool[i]
    return sorted(pool[:k])


@dataclass
class GatePolicy:
    max_bwd_err: Optional[float] = None
    max_bwd_p999: Optional[float] = None
    max_fwd_err: Optional[float] = None
    max_fwd_p999: Optional[float] = None
    max_non_finite: float = 0.0
    max_false_certifications: float = 0.0
    max_rouche_failures: float = 0.0
    min_nreal_match_rate: Optional[float] = None
    min_warm_hit_rate_pct: Optional[float] = None
    max_false_misses: Optional[float] = None
    max_false_hits: Optional[float] = None

    def evaluate(self, m: DatasetMetrics) -> Tuple[bool, str]:
        def chk_le(key: str, lim: Optional[float]) -> Optional[str]:
            if lim is None or key not in m.scalars:
                return None
            v = m.scalars[key]
            if not math.isfinite(v) or v > lim:
                return f"{key}={v:.3e} > {lim:.3e}"
            return None

        def chk_ge(key: str, lim: Optional[float]) -> Optional[str]:
            if lim is None or key not in m.scalars:
                return None
            v = m.scalars[key]
            if not math.isfinite(v) or v < lim:
                return f"{key}={v:.3e} < {lim:.3e}"
            return None

        checks = [
            chk_le("non_finite_count", self.max_non_finite),
            chk_le("false_certifications", self.max_false_certifications),
            chk_le("rouche_bijection_failures", self.max_rouche_failures),
            chk_le("bwd_max", self.max_bwd_err),
            chk_le("bwd_p999", self.max_bwd_p999),
            chk_ge("nreal_exact_match_rate", self.min_nreal_match_rate),
            chk_ge("warm_hit_rate_pct", self.min_warm_hit_rate_pct),
            chk_le("false_miss_well_cond_count", self.max_false_misses),
            chk_le("false_hit_well_cond_count", self.max_false_hits),
        ]
        if not m.coeff_downcast_mode:
            checks.extend([
                chk_le("fwd_max", self.max_fwd_err),
                chk_le("fwd_p999", self.max_fwd_p999),
            ])
        for err in checks:
            if err is not None:
                return False, err
        return True, ""


@dataclass
class SolverReport:
    metadata: SolverMetadata
    datasets: List[DatasetMetrics]
    by_tag: Dict[str, Dict[str, float]]
    global_metrics: Dict[str, float]
    failures: List[FailureRecord]
    passed: bool


@dataclass
class BenchmarkReport:
    seed: int
    mode: str
    solvers: List[SolverReport]

    @property
    def all_passed(self) -> bool:
        return all(s.passed for s in self.solvers)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "seed": self.seed,
            "mode": self.mode,
            "solvers": [
                {
                    "metadata": {
                        "name": s.metadata.name,
                        "version": s.metadata.version,
                        "isa": s.metadata.isa,
                        "threads": s.metadata.threads,
                        "coeff_type": s.metadata.coeff_type.name,
                        "precision_bits": s.metadata.precision_bits,
                    },
                    "datasets": [
                        {
                            "dataset_id": d.dataset_id,
                            "tags": d.tags,
                            "count": d.count,
                            "lanes": d.lanes,
                            "skipped": d.skipped,
                            "skip_reason": d.skip_reason,
                            "coeff_downcast_mode": d.coeff_downcast_mode,
                            "passed": d.passed,
                            "metrics": d.scalars,
                        }
                        for d in s.datasets
                    ],
                    "by_tag": s.by_tag,
                    "global": s.global_metrics,
                    "failures": [
                        {
                            "case_id": f.case_id,
                            "coeff_hash": f.coeff_hash,
                            "lane": f.lane,
                            "step": f.step,
                            "evaluator": f.evaluator,
                            "reason": f.reason,
                            "repro_path": f.repro_path,
                        }
                        for f in s.failures
                    ],
                    "passed": s.passed,
                }
                for s in self.solvers
            ],
        }

    def write_json(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    def to_markdown(self) -> str:
        lines = [f"## `polybench` Report (`mode={self.mode}`, `seed=0x{self.seed:016x}`)\n"]
        for s in self.solvers:
            lines.append(
                f"### Solver `{s.metadata.name}` ({s.metadata.coeff_type.name}, {s.metadata.precision_bits}-bit, "
                f"ISA=`{s.metadata.isa}`, status={'PASS' if s.passed else 'FAIL'})\n"
            )
            lines.append("| Dataset | Count | ns/poly (med) | bwd_p999 | bwd_max | fwd_p999 | fwd_max | Status |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
            for d in s.datasets:
                if d.skipped:
                    lines.append(f"| `{d.dataset_id}` | {d.count} | — | — | — | — | — | SKIP ({d.skip_reason}) |")
                    continue
                fmt = lambda k: f"{d.scalars[k]:.2e}" if k in d.scalars else "—"
                lines.append(
                    f"| `{d.dataset_id}` | {d.count} | {d.timing.ns_per_poly_median:.1f} | "
                    f"{fmt('bwd_p999')} | {fmt('bwd_max')} | {fmt('fwd_p999')} | {fmt('fwd_max')} | "
                    f"{'PASS' if d.passed else 'FAIL'} |"
                )
            lines.append("")
        return "\n".join(lines)

    def print_pareto_table(self) -> None:
        print(self.to_markdown())


def _capture_case_results(
    ds: LoadedDataset,
    resp: MultiLaneResponse,
    eval_mode: EvalMode,
    ds_failures: Sequence[FailureRecord],
    timeout_set: set[str],
    *,
    max_cases: int = 256,
) -> List[CaseResult]:
    """Build per-case diagnostic records for interactive notebook drilldown.

    Always retains all failing and hanging cases first, then fills up to `max_cases`
    in original dataset order.
    """
    n = ds.num_polys
    fail_map: Dict[str, List[str]] = {}
    for f in ds_failures:
        fail_map.setdefault(f.case_id, []).append(f"{f.evaluator}: {f.reason}")

    fail_indices: List[int] = []
    pass_indices: List[int] = []
    for i in range(n):
        cid = ds.case_ids[i]
        nr_i = int(resp.nreal[i]) if resp.nreal is not None else None
        is_bad = (
            (cid in timeout_set)
            or (cid in fail_map)
            or (nr_i is not None and nr_i != int(ds.records[i].exact_nreal))
        )
        if is_bad:
            fail_indices.append(i)
        else:
            pass_indices.append(i)

    if max_cases > 0 and n > max_cases:
        keep_pass = max(0, max_cases - len(fail_indices))
        selected = sorted(fail_indices + pass_indices[:keep_pass])
    else:
        selected = list(range(n))

    results: List[CaseResult] = []
    is_complex = bool(ds.header.is_complex_coeffs)
    for i in selected:
        cid = ds.case_ids[i]
        lid = ds.local_ids[i] if i < len(ds.local_ids) else cid
        rec = ds.records[i]
        coeffs = np.asarray(ds.coeffs_f64[i])
        r0, r1 = int(ds.poly_root_index[i]), int(ds.poly_root_index[i + 1])
        ref_dd = ds.oracle_roots_dd[r0:r1]
        ora_roots = [complex(float(row[0] + row[1]), float(row[2] + row[3])) for row in ref_dd]
        ora_real = sorted(z.real for z in ora_roots if abs(z.imag) <= 1e-12 * max(1.0, abs(z)))
        exact_nr = int(rec.exact_nreal)

        z_sol = np.asarray(resp.roots[i], dtype=np.complex128)
        sol_roots = [complex(z) for z in z_sol]
        sol_nr = int(resp.nreal[i]) if resp.nreal is not None else None
        timed_out = (cid in timeout_set) or (sol_nr is not None and sol_nr < 0)
        reasons = list(fail_map.get(cid, []))

        fwd_err: Optional[float] = None
        bwd_err: Optional[float] = None
        if not timed_out:
            if eval_mode == EvalMode.REAL_ONLY:
                nr_clamped = max(0, min(len(z_sol), sol_nr if sol_nr is not None else len(z_sol)))
                got_r = sorted(
                    float(z.real)
                    for z in z_sol[:nr_clamped]
                    if np.isfinite(z) and abs(z.imag) <= 1e-10 * max(1.0, abs(z))
                )
                if got_r:
                    bwd_err = float(max(normwise_bwd_err(coeffs, complex(xr, 0.0)) for xr in got_r))
                elif exact_nr == 0:
                    bwd_err = 0.0
                if len(got_r) == len(ora_real):
                    if got_r:
                        fwd_err = float(
                            max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(got_r, ora_real))
                        )
                    else:
                        fwd_err = 0.0
            else:
                if len(z_sol) == len(ora_roots) and np.all(np.isfinite(z_sol)):
                    fwd_v, _ = exact_min_bottleneck_match(z_sol, ref_dd, pure_relative=False)
                    bwd_v = poly_bwd_err_max(coeffs, z_sol)
                    fwd_err = float(fwd_v)
                    bwd_err = float(bwd_v)
                else:
                    fwd_err = float("inf")
                    bwd_err = float("inf")

        if timed_out:
            status = "HANG"
            if not reasons:
                reasons = ["Exceeded per-case timeout (killed cleanly by harness)"]
        elif (sol_nr is not None and sol_nr != exact_nr) or any("nreal" in r for r in reasons):
            status = "NREAL_MISMATCH"
            if not reasons:
                reasons = [f"nreal mismatch: got {sol_nr}, expected {exact_nr}"]
        elif reasons or (fwd_err is not None and not math.isfinite(fwd_err)):
            status = "ACCURACY_FAIL"
        else:
            status = "PASS"

        lat_ns: Optional[float] = None
        if not timed_out and resp.case_latency_ns is not None and i < len(resp.case_latency_ns):
            lv = float(resp.case_latency_ns[i])
            if math.isfinite(lv) and lv >= 0.0:
                lat_ns = lv

        results.append(
            CaseResult(
                case_id=cid,
                local_id=lid,
                coeff_hash=f"{rec.coeff_hash:016x}",
                degree=int(rec.degree),
                is_complex=is_complex,
                coeffs_asc=coeffs.tolist(),
                oracle_roots=ora_roots,
                oracle_real_roots=ora_real,
                exact_nreal=exact_nr,
                solver_roots=sol_roots,
                solver_nreal=sol_nr,
                fwd_err=fwd_err,
                bwd_err=bwd_err,
                timed_out=timed_out,
                status=status,
                reasons=reasons,
                latency_ns=lat_ns,
            )
        )
    return results


class Runner:
    def __init__(self, evaluators: Optional[Sequence[IEvaluator]] = None) -> None:
        if evaluators is None:
            self.evaluators: List[IEvaluator] = [
                ForwardAccuracyEvaluator(),
                BackwardStabilityEvaluator(),
                RealRootEvaluator(),
                IntervalRealRootEvaluator(),
                FirstRootEvaluator(),
                CertificationSoundnessEvaluator(),
                DiagnosticsCalibrationEvaluator(),
                WarmStartEvaluator(),
                ProceduralGraphicsSanityEvaluator(),
                PerformanceEvaluator(),
            ]
        else:
            self.evaluators = list(evaluators)

    def run_solver(
        self,
        adapter: SolverAdapter,
        datasets: Sequence[LoadedDataset],
        *,
        mode: str = "full",
        seed: int = 0x20261213,
        fraction: float = 0.0,
        per_dataset: int = 0,
        case_ids: Optional[Sequence[str]] = None,
        eval_mode: EvalMode = EvalMode.STANDARD,
        eval_options: Optional[EvalOptions] = None,
        allow_coeff_downcast: bool = False,
        bench_warmup: int = 1,
        bench_repeats: int = 3,
        min_bench_ms: float = 0.0,
        repro_dir: Optional[Union[str, Path]] = None,
        gate: Optional[GatePolicy] = None,
        capture_cases: bool = False,
        capture_max_cases: int = 256,
    ) -> SolverReport:
        meta = adapter.metadata()
        gate_pol = gate or GatePolicy()
        ds_metrics: List[DatasetMetrics] = []
        failures: List[FailureRecord] = []
        overall_passed = True

        # Respect warmup/repeats/min_bench_ms on PerformanceEvaluator if customized
        for ev in self.evaluators:
            if isinstance(ev, PerformanceEvaluator):
                bench_warmup = ev.warmup
                bench_repeats = ev.repeats
                if ev.min_bench_ms > 0.0:
                    min_bench_ms = ev.min_bench_ms

        for raw_ds in datasets:
            lanes = select_lanes_for_dataset(
                raw_ds, mode=mode, seed=seed, fraction=fraction, per_dataset=per_dataset, case_ids=case_ids
            )
            ds = raw_ds if (len(lanes) == raw_ds.num_lanes and not case_ids) else raw_ds.subset_lanes(lanes)
            dm = DatasetMetrics(
                dataset_id=ds.dataset_id,
                tags=list(ds.meta.get("tags", [])),
                count=ds.num_polys,
                lanes=ds.num_lanes,
            )
            if ds.num_polys == 0:
                dm.skipped = True
                dm.skip_reason = "No matching cases after filtering"
                ds_metrics.append(dm)
                continue

            if ds.header.is_complex_coeffs and not (meta.caps & CAP_COMPLEX_COEFFS):
                dm.skipped = True
                dm.skip_reason = "Solver does not support complex coefficients"
                ds_metrics.append(dm)
                continue

            coeff_downcast = False
            if meta.precision_bits > 0:
                needs_higher = (ds.header.coeff_exact_bits == 0) or (ds.header.coeff_exact_bits > meta.precision_bits)
                if needs_higher:
                    if not allow_coeff_downcast:
                        dm.skipped = True
                        dm.skip_reason = (
                            f"Precision mismatch: coeff_exact_bits={ds.header.coeff_exact_bits} > "
                            f"solver precision_bits={meta.precision_bits}"
                        )
                        ds_metrics.append(dm)
                        continue
                    coeff_downcast = True
            dm.coeff_downcast_mode = coeff_downcast

            req = MultiLaneRequest(
                ds, coeff_type=meta.coeff_type, ascending=meta.ascending, mode=eval_mode, options=eval_options
            )
            resp = MultiLaneResponse(req)
            adapter.prepare(req)

            st = SolveStatus.OK
            for _ in range(max(0, bench_warmup)):
                st = adapter.solve(req, resp)
                if st != SolveStatus.OK:
                    break
            if st != SolveStatus.OK:
                dm.skipped = st == SolveStatus.UNSUPPORTED
                dm.passed = st == SolveStatus.UNSUPPORTED
                dm.skip_reason = "Adapter returned UNSUPPORTED" if dm.skipped else "Adapter returned ERROR"
                if not dm.passed:
                    overall_passed = False
                ds_metrics.append(dm)
                continue

            reps = max(1, bench_repeats)
            inner_iters = 1
            if min_bench_ms > 0.0:
                target_per_rep_ms = min_bench_ms / reps
                cal_goal_ms = min(10.0, max(1.0, target_per_rep_ms * 0.25))
                cal_iters = 1
                cal_ms = 0.0
                while cal_iters < 5_000_000:
                    ct0 = time.perf_counter_ns()
                    for _ in range(cal_iters):
                        st = adapter.solve(req, resp)
                    ct1 = time.perf_counter_ns()
                    cal_ms = (ct1 - ct0) * 1e-6
                    if cal_ms >= cal_goal_ms:
                        break
                    cal_iters *= 2
                if cal_ms < target_per_rep_ms:
                    inner_iters = max(1, min(int(math.ceil(cal_iters * target_per_rep_ms / max(cal_ms, 1e-4))), 5_000_000))
                else:
                    inner_iters = cal_iters
            samples = []
            total_window_ms = 0.0
            for _ in range(reps):
                t0 = time.perf_counter_ns()
                for _ in range(inner_iters):
                    st = adapter.solve(req, resp)
                t1 = time.perf_counter_ns()
                dt_ns = t1 - t0
                total_window_ms += dt_ns * 1e-6
                samples.append(dt_ns / (ds.num_polys * inner_iters))
            samples.sort()
            med = float(np.median(samples))
            elem_b = 4 if meta.coeff_type.name == "FP32" else 8
            coeff_mult = 2 if ds.header.is_complex_coeffs else 1
            in_b = int(ds.header.total_coeffs) * elem_b * coeff_mult
            if eval_mode == EvalMode.FIRST_ROOT:
                out_b = ds.num_polys * (elem_b + 1)
            elif eval_mode in (EvalMode.REAL_ONLY, EvalMode.REAL_INTERVAL):
                out_b = int(ds.header.total_roots) * elem_b + ds.num_polys * 4
            else:
                out_b = int(ds.header.total_roots) * elem_b * 2
            timing = TimingStats(
                ns_per_poly_median=med,
                ns_per_poly_p90=float(np.quantile(samples, 0.90)),
                ns_per_poly_p99=float(np.quantile(samples, 0.99)),
                ns_per_poly_iqr=float(np.quantile(samples, 0.75) - np.quantile(samples, 0.25)),
                ns_per_poly_min=float(samples[0]),
                mpolys_per_sec=(1000.0 / med) if med > 0 else 0.0,
                timed_window_ms=total_window_ms,
                working_set_bytes=in_b + out_b,
                inner_iters=inner_iters,
                repeats=reps,
            )

            fails_before = len(failures)
            for ev in self.evaluators:
                if ev.supports(ds, meta, resp, coeff_downcast):
                    ev.evaluate_dataset(ds, resp, timing, dm, failures)

            ok, reason = gate_pol.evaluate(dm)
            if not ok:
                dm.passed = False
                overall_passed = False
                if len(failures) == fails_before:
                    lane, step = ds.lane_step_of(0)
                    failures.append(FailureRecord(
                        case_id=ds.case_ids[0],
                        coeff_hash=f"{ds.records[0].coeff_hash:016x}",
                        lane=lane,
                        step=step,
                        poly_index=0,
                        evaluator="GatePolicy",
                        reason=reason,
                    ))

            if repro_dir is not None:
                rdir = Path(repro_dir)
                rdir.mkdir(parents=True, exist_ok=True)
                for f in failures[fails_before:]:
                    safe = f.case_id.replace("/", "_").replace("\\", "_").replace(":", "_")
                    rpath = rdir / f"repro_{safe}.pbench"
                    write_loaded_dataset(rpath, ds.subset_lanes([f.lane]))
                    f.repro_path = str(rpath)

            if capture_cases:
                tset = set(getattr(adapter, "timeout_cases", ()) or ())
                dm.case_results = _capture_case_results(
                    ds,
                    resp,
                    eval_mode,
                    failures[fails_before:],
                    tset,
                    max_cases=capture_max_cases,
                )

            ds_metrics.append(dm)

        glob: Dict[str, float] = {}
        for ev in self.evaluators:
            ev.aggregate(ds_metrics, glob)

        by_tag: Dict[str, Dict[str, float]] = {}
        tag_buckets: Dict[str, List[DatasetMetrics]] = {}
        for dm in ds_metrics:
            if dm.skipped:
                continue
            for t in dm.tags:
                tag_buckets.setdefault(t, []).append(dm)
        for t, bucket in tag_buckets.items():
            agg: Dict[str, float] = {}
            for ev in self.evaluators:
                ev.aggregate(bucket, agg)
            by_tag[t] = agg

        return SolverReport(
            metadata=meta,
            datasets=ds_metrics,
            by_tag=by_tag,
            global_metrics=glob,
            failures=failures,
            passed=overall_passed,
        )

    def compare(
        self,
        adapters: Sequence[SolverAdapter],
        datasets: Sequence[LoadedDataset],
        **kwargs: Any,
    ) -> BenchmarkReport:
        seed = int(kwargs.get("seed", 0x20261213))
        mode = str(kwargs.get("mode", "full"))
        solvers = [self.run_solver(a, datasets, **kwargs) for a in adapters]
        return BenchmarkReport(seed=seed, mode=mode, solvers=solvers)

    def compare_streaming(
        self,
        store: Any,
        entries: Sequence[Any],
        adapters: Sequence[SolverAdapter],
        **kwargs: Any,
    ) -> BenchmarkReport:
        """Bounded-RAM streaming runner: loads one shard (.pbench/.pbench.gz) at a time."""
        from .format import read_pbench_file

        seed = int(kwargs.get("seed", 0x20261213))
        mode = str(kwargs.get("mode", "full"))
        solvers = [
            SolverReport(
                metadata=a.metadata(),
                datasets=[],
                by_tag={},
                global_metrics={},
                failures=[],
                passed=True,
            )
            for a in adapters
        ]
        for entry in entries:
            path = store.resolve_and_fetch(entry)
            ds = read_pbench_file(path)
            ds.meta.setdefault("sampling_policy", entry.sampling_policy)
            ds.meta.setdefault("default_sample_count", entry.default_sample_count)
            ds.meta.setdefault("tags", entry.tags)
            for si, adapter in enumerate(adapters):
                part = self.run_solver(adapter, [ds], **kwargs)
                dst = solvers[si]
                if not part.passed:
                    dst.passed = False
                dst.datasets.extend(part.datasets)
                dst.failures.extend(part.failures)
            del ds

        for rep in solvers:
            glob: Dict[str, float] = {}
            for ev in self.evaluators:
                ev.aggregate(rep.datasets, glob)
            rep.global_metrics = glob
            tag_buckets: Dict[str, List[DatasetMetrics]] = {}
            for dm in rep.datasets:
                if dm.skipped:
                    continue
                for t in dm.tags:
                    tag_buckets.setdefault(t, []).append(dm)
            by_tag: Dict[str, Dict[str, float]] = {}
            for t, bucket in tag_buckets.items():
                agg: Dict[str, float] = {}
                for ev in self.evaluators:
                    ev.aggregate(bucket, agg)
                by_tag[t] = agg
            rep.by_tag = by_tag
        return BenchmarkReport(seed=seed, mode=mode, solvers=solvers)

    def run_procedural_soak(
        self,
        adapters: Sequence[SolverAdapter],
        spec: Any,
        *,
        chunk_lanes: int = 65536,
        **kwargs: Any,
    ) -> BenchmarkReport:
        """Chunked deterministic procedural soak runner (zero disk footprint)."""
        from dataclasses import replace
        from .generators import generate_procedural_dataset

        step = max(1, int(chunk_lanes))
        solvers = [
            SolverReport(
                metadata=a.metadata(),
                datasets=[],
                by_tag={},
                global_metrics={},
                failures=[],
                passed=True,
            )
            for a in adapters
        ]
        for off in range(0, int(spec.count), step):
            chunk = replace(spec, lane_offset=int(spec.lane_offset) + off, count=min(step, int(spec.count) - off))
            ds = generate_procedural_dataset(chunk)
            if int(spec.count) > step:
                ds.meta["dataset_id"] = f"{ds.dataset_id}_chunk{off // step}"
            for si, adapter in enumerate(adapters):
                part = self.run_solver(adapter, [ds], **kwargs)
                dst = solvers[si]
                if not part.passed:
                    dst.passed = False
                dst.datasets.extend(part.datasets)
                dst.failures.extend(part.failures)
            del ds

        for rep in solvers:
            glob: Dict[str, float] = {}
            for ev in self.evaluators:
                ev.aggregate(rep.datasets, glob)
            rep.global_metrics = glob
            tag_buckets: Dict[str, List[DatasetMetrics]] = {}
            for dm in rep.datasets:
                if dm.skipped:
                    continue
                for t in dm.tags:
                    tag_buckets.setdefault(t, []).append(dm)
            by_tag: Dict[str, Dict[str, float]] = {}
            for t, bucket in tag_buckets.items():
                agg: Dict[str, float] = {}
                for ev in self.evaluators:
                    ev.aggregate(bucket, agg)
                by_tag[t] = agg
            rep.by_tag = by_tag
        return BenchmarkReport(seed=int(spec.seed), mode="procedural_soak", solvers=solvers)
