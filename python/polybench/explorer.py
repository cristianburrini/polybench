# SPDX-License-Identifier: MIT
"""Interactive Dataset & Solver Explorer for polybench.

Provides a 3-step visual workflow in Google Colab / Jupyter:
  1. Filterable Dataset Browser (metadata-only across all 51 public shards, no redundant oracle column)
  2. Built-In Registry Solver Selector (auto-detected availability + per-solver options)
  3. Comparative Performance & Accuracy Scorecard (Error Rate, Median/P90/P99 Latency, Throughput),
     Per-Dataset Test Case Drilldown (exact in-process per-case latency for scalar/C++ CLI solvers vs
     "batched (see aggregate)" for vectorized solvers), Markdown/HTML/PDF export, and a direct
     "Create Issue Bundle" bridge into `notebooks/issue_report.ipynb`.
"""

from __future__ import annotations

import html
import importlib.util
import json
import math
import os
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .adapter import EvalMode, SolverAdapter
from .adapters_generic import build_cpp_cli_adapter, load_registry
from .evaluators import CaseResult
from .issue_report import (
    IssueBundle,
    IssueItem,
    SolverSpec,
    _evaluators_for_mode,
    _gate_from_dict,
    _parse_eval_mode,
    resolve_solver_adapter,
)
from .manifest import DatasetStore, ManifestEntry
from .notebook import (
    _display_html,
    _export_script_snippet,
    _export_toolbar_html,
    _fmt_latency,
    _fmt_sci,
    _render_case_inspector_body,
    _status_pill,
    _to_js_literal,
)
from .runner import BenchmarkReport, DatasetMetrics, Runner, SolverReport


def _classify_category(entry: ManifestEntry) -> str:
    did = entry.id.lower()
    tags = {t.lower() for t in entry.tags}
    if "graphics" in tags or did.startswith("gfx_"):
        return "graphics"
    if "warm_start" in tags or did.startswith("warm_"):
        return "warm"
    if "soak" in tags or did.startswith("perf_"):
        return "soak"
    if "fp32" in tags or did.startswith("fp32_"):
        return "fp32"
    if "industry_classic" in tags or "multiplicity" in tags or "clusters" in tags or "multiprecision" in tags or "ill_conditioned" in tags:
        return "classics"
    if "quartic" in tags or did.startswith("quartic_"):
        return "quartic"
    return "sweep"


def list_dataset_catalog(store: DatasetStore) -> List[Dict[str, Any]]:
    """Return lightweight metadata rows for all shards in `store` without downloading binaries."""
    rows: List[Dict[str, Any]] = []
    for e in store.query():
        dmin, dmax = e.degree_range if len(e.degree_range) == 2 else [0, 0]
        deg_txt = str(dmin) if dmin == dmax else f"{dmin}..{dmax}"
        badge = ""
        if e.coeff_exact_bits == 24:
            badge = "FP32"
        elif e.oracle_bits >= 512 or e.coeff_exact_bits == 0:
            badge = "512b MP"
        rows.append({
            "id": e.id,
            "category": _classify_category(e),
            "count": int(e.cost_hint.get("count", 0) or 0),
            "degree": deg_txt,
            "degree_min": int(dmin),
            "degree_max": int(dmax),
            "domain": e.coeff_domain or "real",
            "precision_badge": badge,
            "tags": list(e.tags),
            "summary": e.summary or ", ".join(e.tags),
            "default_selected": e.id in ("quartic_toms_table1_26", "quartic_extreme_scales"),
        })
    return rows


def _has_cxx_compiler() -> bool:
    return bool(shutil.which("g++") or shutil.which("clang++") or shutil.which("c++"))


def _has_header(candidates: Sequence[str]) -> Optional[str]:
    for c in candidates:
        p = Path(c)
        if p.exists():
            return str(p.parent if p.is_file() else p)
    return None


def detect_registry_solvers(repo_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Inspect `adapters/registry.json` and detect which built-in solvers are runnable in this environment."""
    reg_path = (Path(repo_root) / "adapters" / "registry.json") if repo_root else None
    raw_entries = load_registry(reg_path)
    has_np = importlib.util.find_spec("numpy") is not None
    has_sp = importlib.util.find_spec("scipy") is not None
    has_pp = importlib.util.find_spec("polypp") is not None
    has_cxx = _has_cxx_compiler()
    eigen_inc = _has_header(["/usr/include/eigen3/Eigen/Dense", "/usr/local/include/eigen3/Eigen/Dense"]) if has_cxx else None
    gsl_inc = _has_header(["/usr/include/gsl/gsl_poly.h", "/usr/local/include/gsl/gsl_poly.h"]) if has_cxx else None
    mps_inc = _has_header(["/usr/include/mps/mps.h", "/usr/local/include/mps/mps.h"]) if has_cxx else None

    out: List[Dict[str, Any]] = []
    for e in raw_entries:
        sid = e["id"].lower()
        ready = False
        timing_note = "Batched (aggregate latency)"
        default_checked = False
        extra_opts: Dict[str, Any] = {}

        if sid == "numpy":
            ready = has_np
            timing_note = "Batched vectorized (aggregate latency)"
            default_checked = ready
        elif sid == "ferrari":
            ready = has_np
            timing_note = "Batched vectorized (aggregate latency)"
            default_checked = ready
        elif sid == "scipy":
            ready = has_sp
            timing_note = "Scalar (exact per-case latency)"
        elif sid == "yuksel":
            ready = has_cxx
            timing_note = "In-process C++ (exact per-case latency)"
            default_checked = ready
            extra_opts = {"commit": "62da186e0b2f2d3673d1f18386c66caf5798cd9b", "x_error": "1e-12"}
        elif sid == "polypp":
            ready = has_pp
            timing_note = "Batched SIMD/OMP (aggregate latency)"
        elif sid == "eigen3":
            ready = bool(eigen_inc)
            timing_note = "In-process C++ (exact per-case latency)"
        elif sid == "gsl":
            ready = bool(gsl_inc)
            timing_note = "In-process C++ (exact per-case latency)"
        elif sid == "mpsolve":
            ready = bool(mps_inc) and False  # libmps requires linking; keep explicit install/C++ guide
            timing_note = "C++ benchmark runner (adapters/cpp)"

        out.append({
            "id": sid,
            "name": e["name"],
            "language": e.get("language", ""),
            "license": e.get("license", ""),
            "install_cmd": e.get("install_cmd", ""),
            "capabilities": list(e.get("capabilities", [])),
            "timing_note": timing_note,
            "ready": ready,
            "default_checked": default_checked,
            "extra_opts": extra_opts,
        })

        # Add scalar numpy_roots right after numpy so users can compare scalar vs batched
        if sid == "numpy":
            out.append({
                "id": "numpy_roots",
                "name": "NumPy np.roots (Scalar loop)",
                "language": "Python / LAPACK",
                "license": "BSD-3-Clause",
                "install_cmd": "pip install numpy",
                "capabilities": ["real", "complex", "fp64"],
                "timing_note": "Scalar (exact per-case latency)",
                "ready": has_np,
                "default_checked": False,
                "extra_opts": {},
            })
    return out


def _resolve_explorer_adapter(
    cfg: Dict[str, Any],
    *,
    timeout_s: float = 2.0,
    eval_mode: str = "standard",
    repo_root: Optional[Path] = None,
) -> Tuple[SolverAdapter, str]:
    sid = str(cfg.get("id", "")).strip().lower()
    ref = str(cfg.get("ref", "") or cfg.get("commit", "")).strip()
    x_err = float(cfg.get("x_error", 1e-12) or 1e-12)

    if sid == "eigen3":
        inc = _has_header(["/usr/include/eigen3/Eigen/Dense", "/usr/local/include/eigen3/Eigen/Dense"])
        if not inc:
            raise RuntimeError("Eigen3 headers not found; install libeigen3-dev.")
        adp = build_cpp_cli_adapter(
            "eigen3-cli",
            includes_cpp="#include <Eigen/Dense>\n#include <unsupported/Eigen/Polynomials>",
            solve_body_cpp=(
                "if (!is_complex) {\n"
                "  Eigen::VectorXd p(degree + 1);\n"
                "  for (int i = 0; i <= degree; ++i) p[i] = c_real[i];\n"
                "  Eigen::PolynomialSolver<double, Eigen::Dynamic> solver(p);\n"
                "  const auto& r = solver.roots();\n"
                "  int nr = 0;\n"
                "  for (int i = 0; i < degree; ++i) {\n"
                "    out.roots[i] = r[i];\n"
                "    if (std::abs(r[i].imag()) <= 1e-12 * std::max(1.0, std::abs(r[i]))) ++nr;\n"
                "  }\n"
                "  out.nreal = nr;\n"
                "}"
            ),
            include_dirs=[inc],
            version="eigen3",
            isa="eigen-qr",
            supports_complex=False,
            real_only=False,
            timeout_s=timeout_s,
        )
        return adp, "eigen3"

    if sid == "gsl":
        inc = _has_header(["/usr/include/gsl/gsl_poly.h", "/usr/local/include/gsl/gsl_poly.h"])
        if not inc:
            raise RuntimeError("GSL headers not found; install libgsl-dev.")
        adp = build_cpp_cli_adapter(
            "gsl-cli",
            includes_cpp="#include <gsl/gsl_poly.h>",
            solve_body_cpp=(
                "gsl_poly_complex_workspace* w = gsl_poly_complex_workspace_alloc(degree + 1);\n"
                "std::vector<double> z(2 * degree, 0.0);\n"
                "gsl_poly_complex_solve(c_real.data(), degree + 1, w, z.data());\n"
                "gsl_poly_complex_workspace_free(w);\n"
                "int nr = 0;\n"
                "for (int i = 0; i < degree; ++i) {\n"
                "  out.roots[i] = {z[2*i], z[2*i + 1]};\n"
                "  if (std::abs(z[2*i + 1]) <= 1e-12 * std::max(1.0, std::hypot(z[2*i], z[2*i + 1]))) ++nr;\n"
                "}\n"
                "out.nreal = nr;\n"
            ),
            include_dirs=[inc],
            link_flags=["-lgsl", "-lgslcblas", "-lm"],
            version="gsl",
            isa="gsl-qr",
            supports_complex=False,
            real_only=False,
            timeout_s=timeout_s,
        )
        return adp, "gsl"

    spec = SolverSpec(id=sid, ref=ref, x_error=x_err, timeout_s=timeout_s, eval_mode=eval_mode)
    adp = resolve_solver_adapter(spec, repo_root=repo_root)
    return adp, (ref or adp.metadata().version)


@dataclass
class ExplorerRowStats:
    solver_id: str
    solver_name: str
    solver_ref: str
    dataset_id: str
    count: int
    passed: bool
    failed_cases: int
    hang_cases: int
    nreal_mismatches: int
    error_rate_pct: float
    worst_bwd: Optional[float]
    worst_fwd: Optional[float]
    median_ns: float
    p90_ns: float
    p99_ns: float
    throughput_polys_s: float
    timing_kind: str  # "per_case_in_process" or "batched_aggregate"


@dataclass
class ExplorerRunResult:
    dataset_ids: List[str]
    eval_mode: str
    sampling: str
    timeout_s: float
    repeats: int
    report: BenchmarkReport
    solver_specs: Dict[str, Dict[str, Any]]
    timeout_map: Dict[str, List[str]]
    rows: List[ExplorerRowStats] = field(default_factory=list)


def run_explorer_evaluation(
    store: DatasetStore,
    dataset_ids: Sequence[str],
    solver_configs: Sequence[Dict[str, Any]],
    *,
    sampling: str = "full",
    eval_mode: str = "standard",
    timeout_s: float = 2.0,
    repeats: int = 3,
    repo_root: Optional[Path] = None,
    capture_max_cases: int = 256,
) -> ExplorerRunResult:
    """Execute selected built-in registry solvers on selected datasets and compute performance + accuracy stats."""
    if not dataset_ids:
        raise ValueError("Please select at least one dataset.")
    if not solver_configs:
        raise ValueError("Please select at least one solver.")

    datasets = store.select(ids=list(dataset_ids))
    if not datasets:
        raise KeyError(f"No matching datasets found for {list(dataset_ids)}")

    em = _parse_eval_mode(eval_mode)
    mode_str = "full" if sampling == "full" else "sample"
    per_ds = 0 if sampling == "full" else int(sampling.replace("sample", ""))
    gate = _gate_from_dict({}, em)
    evals = _evaluators_for_mode(em)
    # Configure repeats on PerformanceEvaluator
    for ev in evals:
        if hasattr(ev, "repeats"):
            ev.repeats = max(1, int(repeats))  # type: ignore[attr-defined]
            ev.warmup = 1 if repeats >= 2 else 0  # type: ignore[attr-defined]
    runner = Runner(evaluators=evals)

    sol_reports: List[SolverReport] = []
    timeout_map: Dict[str, List[str]] = {}
    solver_specs: Dict[str, Dict[str, Any]] = {}
    rows: List[ExplorerRowStats] = []

    for scfg in solver_configs:
        adp, sref = _resolve_explorer_adapter(
            scfg, timeout_s=timeout_s, eval_mode=eval_mode, repo_root=repo_root
        )
        sname = adp.metadata().name
        if hasattr(adp, "timeout_cases") and isinstance(getattr(adp, "timeout_cases"), list):
            getattr(adp, "timeout_cases").clear()

        # SubprocessCliAdapter with fork() shouldn't repeat 3x if any case hangs; use 1 repeat for CLI hang-guarded solvers
        is_cli = hasattr(adp, "timeout_cases") and adp.metadata().isa in ("subprocess-jsonl", "cy-rolle-newton", "g++-cli")
        sr = runner.run_solver(
            adp,
            datasets,
            mode=mode_str,
            per_dataset=per_ds,
            eval_mode=em,
            gate=gate,
            bench_warmup=0 if is_cli else 1,
            bench_repeats=1 if is_cli else max(1, int(repeats)),
            capture_cases=True,
            capture_max_cases=capture_max_cases,
        )
        tcases = list(getattr(adp, "timeout_cases", ()) or ())
        timeout_map[sname] = tcases
        solver_specs[sname] = {
            "id": str(scfg.get("id", "")).lower(),
            "ref": sref,
            "x_error": float(scfg.get("x_error", 1e-12) or 1e-12),
            "timeout_s": float(timeout_s),
            "eval_mode": eval_mode,
        }
        sol_reports.append(sr)

        tset = set(tcases)
        for dm in sr.datasets:
            if dm.skipped:
                continue
            n_total = max(1, len(dm.case_results) if dm.case_results else dm.count)
            hang_cnt = sum(1 for c in dm.case_results if c.timed_out or c.case_id in tset)
            fail_cnt = sum(1 for c in dm.case_results if c.status != "PASS" or c.timed_out or c.case_id in tset)
            mis_cnt = int(dm.scalars.get("nreal_mismatch_count", 0))
            err_pct = 100.0 * fail_cnt / n_total

            case_lats = [
                float(c.latency_ns)
                for c in dm.case_results
                if (not c.timed_out) and (c.latency_ns is not None) and math.isfinite(c.latency_ns)
            ]
            if case_lats:
                arr = np.sort(np.asarray(case_lats, dtype=np.float64))
                med_ns = float(np.quantile(arr, 0.50))
                p90_ns = float(np.quantile(arr, 0.90))
                p99_ns = float(np.quantile(arr, 0.99))
                tkind = "per_case_in_process"
            else:
                med_ns = float(dm.timing.ns_per_poly_median)
                p90_ns = float(dm.timing.ns_per_poly_p90)
                p99_ns = float(dm.timing.ns_per_poly_p99)
                tkind = "batched_aggregate"

            thr = (1e9 / med_ns) if med_ns > 0.0 else 0.0
            fwd_key = "fwd_max" if "fwd_max" in dm.scalars else ("real_fwd_max" if "real_fwd_max" in dm.scalars else "")
            rows.append(
                ExplorerRowStats(
                    solver_id=str(scfg.get("id", "")).lower(),
                    solver_name=sname,
                    solver_ref=sref,
                    dataset_id=dm.dataset_id,
                    count=dm.count,
                    passed=dm.passed and (hang_cnt == 0) and (fail_cnt == 0),
                    failed_cases=fail_cnt,
                    hang_cases=hang_cnt,
                    nreal_mismatches=mis_cnt,
                    error_rate_pct=err_pct,
                    worst_bwd=dm.scalars.get("bwd_max"),
                    worst_fwd=dm.scalars.get(fwd_key) if fwd_key else None,
                    median_ns=med_ns,
                    p90_ns=p90_ns,
                    p99_ns=p99_ns,
                    throughput_polys_s=thr,
                    timing_kind=tkind,
                )
            )

    brep = BenchmarkReport(seed=0x20261213, mode=mode_str, solvers=sol_reports)
    return ExplorerRunResult(
        dataset_ids=list(dataset_ids),
        eval_mode=eval_mode,
        sampling=sampling,
        timeout_s=float(timeout_s),
        repeats=int(repeats),
        report=brep,
        solver_specs=solver_specs,
        timeout_map=timeout_map,
        rows=rows,
    )


def build_issue_bundle_from_explorer(
    run_res: ExplorerRunResult,
    *,
    solver_name: str,
    selected_case_ids: Optional[Sequence[str]] = None,
    report_title: str = "",
    recipient: str = "",
    intro_markdown: str = "",
) -> IssueBundle:
    """Group failing/timed-out cases for `solver_name` into an off-band `IssueBundle` for `issue_report.ipynb`."""
    sr = next((s for s in run_res.report.solvers if s.metadata.name == solver_name), None)
    if sr is None:
        raise KeyError(f"Solver {solver_name!r} not found in ExplorerRunResult")
    spec_dict = run_res.solver_specs.get(solver_name, {"id": solver_name})
    tset = set(run_res.timeout_map.get(solver_name, ()))
    wanted = set(selected_case_ids) if selected_case_ids else None

    buckets: Dict[str, Tuple[List[str], List[str]]] = {
        "HANG": ([], []),
        "NREAL_MISMATCH": ([], []),
        "ACCURACY_FAIL": ([], []),
    }
    for dm in sr.datasets:
        if dm.skipped:
            continue
        for c in dm.case_results:
            is_hang = c.timed_out or (c.case_id in tset)
            eff = "HANG" if is_hang else c.status
            if eff == "PASS":
                continue
            if wanted is not None and (c.case_id not in wanted) and (c.local_id not in wanted):
                continue
            ds_list, cid_list = buckets[eff]
            if dm.dataset_id not in ds_list:
                ds_list.append(dm.dataset_id)
            if c.local_id not in cid_list:
                cid_list.append(c.local_id)

    issues: List[IssueItem] = []
    idx = 1
    meta_map = {
        "HANG": ("P0-Critical", "HANG / INFINITE LOOP", "Non-terminating execution / per-case timeout"),
        "NREAL_MISMATCH": ("P2-Medium", "MISSED REAL ROOTS", "Real root count differs from 256-bit reference"),
        "ACCURACY_FAIL": ("P1-High", "ACCURACY", "Backward residual or root accuracy exceeded threshold"),
    }
    for key in ("HANG", "ACCURACY_FAIL", "NREAL_MISMATCH"):
        ds_list, cid_list = buckets[key]
        if not cid_list:
            continue
        prio, cat, title_txt = meta_map[key]
        issues.append(
            IssueItem(
                id=f"ISS-{idx:03d}",
                title=f"{title_txt} ({len(cid_list)} case{'s' if len(cid_list) != 1 else ''})",
                priority=prio,
                category=cat,
                description=f"Observed on datasets {', '.join(ds_list)}: {', '.join(cid_list[:8])}" + ("..." if len(cid_list) > 8 else ""),
                datasets=ds_list,
                case_ids=cid_list,
                eval_mode=run_res.eval_mode,
            )
        )
        idx += 1

    if not issues:
        raise ValueError(f"No failing or timed-out cases selected for {solver_name!r}.")

    return IssueBundle(
        report_title=report_title or f"{solver_name} — polybench Evaluation Findings",
        recipient=recipient,
        intro_markdown=intro_markdown or (
            f"Reproducible findings discovered using `polybench` Dataset & Solver Explorer on `{solver_name}`. "
            "Drop this bundle into `notebooks/issue_report.ipynb` to inspect coefficients, reference vs. solver roots, and plots."
        ),
        solver=SolverSpec.from_dict(spec_dict),
        issues=issues,
    )


def _fmt_throughput(polys_per_s: float) -> str:
    if polys_per_s <= 0.0 or not math.isfinite(polys_per_s):
        return "—"
    if polys_per_s >= 1e6:
        return f"{polys_per_s / 1e6:.2f}M /s"
    if polys_per_s >= 1e3:
        return f"{polys_per_s / 1e3:.1f}k /s"
    return f"{polys_per_s:.1f} /s"


def export_explorer_markdown(run_res: ExplorerRunResult) -> str:
    """Export the full Explorer comparative scorecard and per-case results as Markdown."""
    lines: List[str] = [
        "# polybench Dataset & Solver Explorer Report",
        "",
        f"- **Datasets:** {', '.join(f'`{d}`' for d in run_res.dataset_ids)}",
        f"- **Evaluation Mode:** `{run_res.eval_mode}` · **Sampling:** `{run_res.sampling}` · **Per-Case Timeout:** `{run_res.timeout_s} s`",
        "",
        "## Comparative Performance & Accuracy Scorecard",
        "",
        "| Solver | Dataset | Test Cases | Outcome | Error Rate | Timeouts | Real-Root Mismatches | Worst Backward Error | Worst Root Error | Median Latency | P90 / P99 Latency | Throughput |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in run_res.rows:
        p90_99 = f"{_fmt_latency(r.p90_ns)} / {_fmt_latency(r.p99_ns)}"
        lines.append(
            f"| `{r.solver_name}` | `{r.dataset_id}` | {r.count} | {'Passed' if r.passed else 'Failed'} | "
            f"{r.error_rate_pct:.1f}% | {r.hang_cases} | {r.nreal_mismatches} | "
            f"`{_fmt_sci(r.worst_bwd)}` | `{_fmt_sci(r.worst_fwd)}` | "
            f"`{_fmt_latency(r.median_ns)}` | `{p90_99}` | `{_fmt_throughput(r.throughput_polys_s)}` |"
        )
    lines.append("")
    for sr in run_res.report.solvers:
        sname = sr.metadata.name
        tset = set(run_res.timeout_map.get(sname, ()))
        for dm in sr.datasets:
            if dm.skipped or not dm.case_results:
                continue
            lines.append(f"## Test Cases: `{sname}` on `{dm.dataset_id}`")
            lines.append("")
            lines.append("| Test Case ID | Outcome | Case Latency | Real Roots (Solver / Expected) | Backward Error | Root Error |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
            for c in dm.case_results:
                is_h = c.timed_out or (c.case_id in tset)
                st = "Timeout / Hang" if is_h else (
                    "Real Root Count Mismatch" if c.status == "NREAL_MISMATCH" else (
                        "Accuracy Failure" if c.status == "ACCURACY_FAIL" else "Passed"
                    )
                )
                lat = _fmt_latency(c.latency_ns, is_h, run_res.timeout_s)
                nr = f"{-1 if is_h else c.solver_nreal} / {c.exact_nreal}" if (is_h or c.solver_nreal is not None) else f"— / {c.exact_nreal}"
                lines.append(
                    f"| `{c.local_id}` | {st} | `{lat}` | `{nr}` | `{_fmt_sci(None if is_h else c.bwd_err)}` | `{_fmt_sci(None if is_h else c.fwd_err)}` |"
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_explorer_results_html(
    run_res: ExplorerRunResult,
    *,
    max_inline_plots_per_dataset: int = 32,
) -> str:
    """Render Step 3: Comparative Scorecard, Aggregate Latency Bars, Per-Dataset Case Drilldown
    (with per-case vs batched latency + Issue Bundle checkboxes), Export toolbar, and Create Issue Bundle modal."""
    root_id = f"pb_exp_{uuid.uuid4().hex[:8]}"
    md_full = export_explorer_markdown(run_res)
    exp_bar = _export_toolbar_html(root_id, "polybench_explorer_report")
    exp_js = _export_script_snippet(root_id, "polybench Explorer Report", md_full)

    # Build Scorecard rows + Per-Dataset Drilldown panels
    panel_id_map: Dict[Tuple[str, str], str] = {}
    panel_blocks: List[str] = []
    panel_idx = 0
    first_panel_opened = False
    bundle_meta_by_solver: Dict[str, Dict[str, Any]] = {}

    for sr in run_res.report.solvers:
        sname = sr.metadata.name
        sref = run_res.solver_specs.get(sname, {}).get("ref", sr.metadata.version)
        tset = set(run_res.timeout_map.get(sname, ()))
        bundle_meta_by_solver[sname] = {
            "spec": run_res.solver_specs.get(sname, {"id": sname}),
            "eval_mode": run_res.eval_mode,
            "cases": [],
        }
        for dm in sr.datasets:
            if dm.skipped or not dm.case_results:
                continue
            pid = f"{root_id}_ds_{panel_idx}"
            panel_idx += 1
            panel_id_map[(sname, dm.dataset_id)] = pid

            n_total = len(dm.case_results)
            n_hang = sum(1 for c in dm.case_results if c.timed_out or c.case_id in tset)
            n_fail = sum(1 for c in dm.case_results if c.status != "PASS" or c.timed_out or c.case_id in tset)
            n_pass = n_total - n_fail
            pass_plot_budget = max(0, max_inline_plots_per_dataset - n_fail)
            case_blocks: List[str] = []

            for c_idx, c in enumerate(dm.case_results):
                is_hang = c.timed_out or (c.case_id in tset)
                eff_status = "HANG" if is_hang else c.status
                is_pass = eff_status == "PASS"

                if not is_pass:
                    bundle_meta_by_solver[sname]["cases"].append({
                        "dataset_id": dm.dataset_id,
                        "case_id": c.case_id,
                        "local_id": c.local_id,
                        "status": eff_status,
                    })
                    include_svg = True
                elif pass_plot_budget > 0:
                    include_svg = True
                    pass_plot_budget -= 1
                else:
                    include_svg = False

                lat_txt = _fmt_latency(c.latency_ns, is_hang, run_res.timeout_s)
                lat_style = "color:#64748b;font-style:italic;" if (c.latency_ns is None and not is_hang) else "color:#0f172a;"
                nr_disp = (
                    f"{-1 if is_hang else c.solver_nreal} / {c.exact_nreal}"
                    if (is_hang or c.solver_nreal is not None)
                    else f"— / {c.exact_nreal}"
                )
                row_bg = "#fef2f2" if eff_status == "HANG" else ("#fffbeb" if not is_pass else "#ffffff")
                pick_cell = (
                    f"<input type='checkbox' class='pb-pick-fail pb-no-print' checked "
                    f"data-solver='{html.escape(sname)}' data-ds='{html.escape(dm.dataset_id)}' "
                    f"data-cid='{html.escape(c.case_id)}' data-lid='{html.escape(c.local_id)}' "
                    f"data-eff='{eff_status}' title='Include in Issue Bundle'/>"
                    if not is_pass
                    else "<span style='color:#cbd5e1;'>—</span>"
                )
                inspector_body = _render_case_inspector_body(
                    c,
                    dataset_id=dm.dataset_id,
                    solver_name=sname,
                    solver_ref=str(sref),
                    include_svg=include_svg,
                )

                case_blocks.append(
                    f"<details class='pb-case' data-status='{'pass' if is_pass else 'fail'}' "
                    f"data-cid='{html.escape(c.case_id.lower())}' "
                    f"style='border-bottom:1px solid #e2e8f0;background:{row_bg};'>"
                    "<summary class='pb-case-sum' style='display:grid;"
                    "grid-template-columns:1.9fr 1.35fr 1.25fr 1.0fr 0.95fr 0.95fr 0.55fr;"
                    "gap:6px;align-items:center;padding:7px 10px;cursor:pointer;font-size:0.81rem;list-style:none;'>"
                    f"<span style='font-weight:600;color:#0f172a;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;' title='{html.escape(c.case_id)}'>"
                    f"<span class='pb-chev' style='display:inline-block;width:14px;color:#64748b;'>▸</span><code>{html.escape(c.local_id)}</code></span>"
                    f"<span>{_status_pill(eff_status)}</span>"
                    f"<span style='text-align:right;font-family:monospace;{lat_style}'>{html.escape(lat_txt)}</span>"
                    f"<span style='text-align:right;'><code>{html.escape(nr_disp)}</code></span>"
                    f"<span style='text-align:right;'><code>{_fmt_sci(None if is_hang else c.bwd_err)}</code></span>"
                    f"<span style='text-align:right;'><code>{_fmt_sci(None if is_hang else c.fwd_err)}</code></span>"
                    f"<span class='pb-pick-wrap' style='text-align:center;'>{pick_cell}</span>"
                    "</summary>"
                    f"{inspector_body}"
                    "</details>"
                )

            open_attr = ""
            if not first_panel_opened:
                open_attr = " open"
                first_panel_opened = True

            panel_pill = (
                "<span style='background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.75rem;'>Passed</span>"
                if (dm.passed and n_hang == 0 and n_fail == 0)
                else "<span style='background:#fee2e2;color:#991b1b;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.75rem;'>Failed</span>"
            )
            panel_blocks.append(
                f"<details id='{pid}' class='pb-ds-panel'{open_attr} "
                "style='background:#fff;border:1px solid #cbd5e1;border-radius:10px;margin-top:12px;overflow:hidden;'>"
                "<summary style='padding:10px 14px;background:#f8fafc;cursor:pointer;display:flex;flex-wrap:wrap;"
                "align-items:center;justify-content:space-between;gap:10px;border-bottom:1px solid #e2e8f0;font-size:0.86rem;color:#0f172a;'>"
                f"<span><strong>Test Case Drilldown:</strong> <code>{html.escape(sname)}</code> · <code>{html.escape(dm.dataset_id)}</code> "
                f"{panel_pill} <span style='color:#475569;font-size:0.79rem;margin-left:6px;'>{n_total} cases · {n_fail} failed · {n_hang} timed out</span></span>"
                "<span class='pb-no-print' style='color:#2563eb;font-size:0.78rem;font-weight:600;'>Click to toggle ▾</span>"
                "</summary>"
                "<div style='padding:10px 12px;background:#fff;'>"
                "<div class='pb-toolbar pb-no-print' style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px;'>"
                f"<button type='button' class='pb-flt pb-flt-active' data-panel='{pid}' data-mode='all'>All ({n_total})</button>"
                f"<button type='button' class='pb-flt' data-panel='{pid}' data-mode='fail'>Failures &amp; Timeouts ({n_fail})</button>"
                f"<button type='button' class='pb-flt' data-panel='{pid}' data-mode='pass'>Passed ({n_pass})</button>"
                f"<input type='search' class='pb-search' data-panel='{pid}' placeholder='Filter test case ID...' "
                "style='margin-left:auto;padding:4px 8px;border:1px solid #cbd5e1;border-radius:6px;font-size:0.79rem;min-width:180px;color:#0f172a;background:#fff;'/>"
                "</div>"
                "<div style='border:1px solid #e2e8f0;border-radius:8px;overflow:hidden;'>"
                "<div style='display:grid;grid-template-columns:1.9fr 1.35fr 1.25fr 1.0fr 0.95fr 0.95fr 0.55fr;"
                "gap:6px;padding:7px 10px;background:#f1f5f9;border-bottom:1px solid #cbd5e1;font-size:0.75rem;font-weight:700;color:#334155;'>"
                "<span>Test Case ID (click to inspect)</span>"
                "<span>Outcome</span>"
                "<span style='text-align:right;' title='Exact in-process execution latency for scalar/C++ CLI solvers; aggregate-only for vectorized/batched solvers'>Case Latency</span>"
                "<span style='text-align:right;'>Real Roots (S/E)</span>"
                "<span style='text-align:right;'>Backward Error</span>"
                "<span style='text-align:right;'>Root Error</span>"
                "<span class='pb-no-print' style='text-align:center;' title='Include case in Issue Bundle'>Bundle</span>"
                "</div>"
                f"<div class='pb-case-list'>{''.join(case_blocks)}</div>"
                "</div></div></details>"
            )

    # Scorecard table rows + latency bars
    sc_rows: List[str] = []
    lat_bars: List[str] = []
    valid_meds = [r.median_ns for r in run_res.rows if r.median_ns > 0.0 and math.isfinite(r.median_ns)]
    log_min = math.log10(min(valid_meds)) if valid_meds else 0.0
    log_max = math.log10(max(valid_meds)) if valid_meds else 1.0
    bar_colors = ["#2563eb", "#0891b2", "#7c3aed", "#d97706", "#059669", "#dc2626"]

    for i, r in enumerate(run_res.rows):
        pid = panel_id_map.get((r.solver_name, r.dataset_id), "")
        pill = (
            "<span style='background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;'>Passed</span>"
            if r.passed
            else "<span style='background:#fee2e2;color:#991b1b;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;'>Failed</span>"
        )
        p90_99 = f"{_fmt_latency(r.p90_ns)} / {_fmt_latency(r.p99_ns)}"
        t_badge = "in-process" if r.timing_kind == "per_case_in_process" else "batched"
        sc_rows.append(
            f"<tr class='pb-ds-row' data-panel='{pid}' style='cursor:pointer;border-bottom:1px solid #e2e8f0;'>"
            f"<td style='padding:6px 8px;'><code><strong>{html.escape(r.solver_name)}</strong></code> "
            f"<span style='font-size:0.72rem;color:#64748b;'>({t_badge})</span></td>"
            f"<td style='padding:6px 8px;'><code>{html.escape(r.dataset_id)}</code></td>"
            f"<td style='padding:6px 8px;text-align:right;'>{r.count}</td>"
            f"<td style='padding:6px 8px;text-align:center;'>{pill}</td>"
            f"<td style='padding:6px 8px;text-align:right;font-weight:700;'>{r.error_rate_pct:.1f}%</td>"
            f"<td style='padding:6px 8px;text-align:right;'>{r.hang_cases}</td>"
            f"<td style='padding:6px 8px;text-align:right;'>{r.nreal_mismatches}</td>"
            f"<td style='padding:6px 8px;text-align:right;'><code>{_fmt_sci(r.worst_bwd)}</code></td>"
            f"<td style='padding:6px 8px;text-align:right;'><code>{_fmt_sci(r.worst_fwd)}</code></td>"
            f"<td style='padding:6px 8px;text-align:right;font-weight:700;'><code>{_fmt_latency(r.median_ns)}</code></td>"
            f"<td style='padding:6px 8px;text-align:right;color:#475569;'><code>{html.escape(p90_99)}</code></td>"
            f"<td style='padding:6px 8px;text-align:right;'><code>{_fmt_throughput(r.throughput_polys_s)}</code></td>"
            f"<td class='pb-no-print' style='padding:6px 8px;text-align:right;'>"
            f"<button type='button' class='pb-open-ds' data-panel='{pid}' "
            "style='padding:3px 8px;border:1px solid #bfdbfe;background:#eff6ff;color:#1d4ed8;border-radius:6px;cursor:pointer;font-size:0.75rem;font-weight:600;'>Cases ▸</button></td>"
            "</tr>"
        )
        if r.median_ns > 0.0 and math.isfinite(r.median_ns):
            if log_max > log_min + 1e-9:
                pct = 15.0 + 82.0 * (math.log10(r.median_ns) - log_min) / (log_max - log_min)
            else:
                pct = 55.0
            col = bar_colors[i % len(bar_colors)]
            lat_bars.append(
                "<div style='display:grid;grid-template-columns:2.4fr 5fr 1.2fr;gap:8px;align-items:center;font-size:0.78rem;'>"
                f"<span style='font-family:monospace;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;' title='{html.escape(r.solver_name)} · {html.escape(r.dataset_id)}'>"
                f"{html.escape(r.solver_name)} · {html.escape(r.dataset_id)}</span>"
                "<div style='height:14px;background:#e2e8f0;border-radius:4px;overflow:hidden;'>"
                f"<div style='height:100%;width:{pct:.1f}%;background:{col};border-radius:4px;'></div></div>"
                f"<span style='text-align:right;font-family:monospace;font-weight:600;'>{_fmt_latency(r.median_ns)}</span>"
                "</div>"
            )

    total_fail_picked = sum(len(v["cases"]) for v in bundle_meta_by_solver.values())
    solver_opts_html = "".join(
        f"<option value='{html.escape(sn)}'>{html.escape(sn)} ({len(v['cases'])} failed/timed-out)</option>"
        for sn, v in bundle_meta_by_solver.items()
    )
    bundle_meta_js = _to_js_literal(bundle_meta_by_solver)

    scorecard_card = (
        "<div style='background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:14px 16px;'>"
        "<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px;'>"
        "<div><h3 style='margin:0;color:#0f172a;'>Comparative Performance &amp; Accuracy Scorecard</h3>"
        f"<div style='font-size:0.80rem;color:#475569;margin-top:2px;'>Evaluation Mode: <strong>{html.escape(run_res.eval_mode)}</strong> · "
        f"Sampling: <strong>{html.escape(run_res.sampling)}</strong> · Per-case timeout: <strong>{run_res.timeout_s} s</strong></div></div>"
        "<div style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;'>"
        f"{exp_bar}"
        "<button type='button' class='pb-open-bundle-modal pb-no-print' "
        "style='padding:5px 12px;background:#1d4ed8;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:0.78rem;font-weight:700;'>"
        f"Create Issue Bundle (<span class='pb-picked-cnt'>{total_fail_picked}</span>)</button>"
        "</div></div>"
        "<div style='overflow-x:auto;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.82rem;color:#0f172a;'>"
        "<thead><tr style='background:#f8fafc;border-bottom:2px solid #cbd5e1;text-align:left;'>"
        "<th style='padding:6px 8px;'>Solver</th><th style='padding:6px 8px;'>Dataset</th>"
        "<th style='padding:6px 8px;text-align:right;'>Test Cases</th><th style='padding:6px 8px;text-align:center;'>Outcome</th>"
        "<th style='padding:6px 8px;text-align:right;'>Error Rate</th><th style='padding:6px 8px;text-align:right;'>Timeouts</th>"
        "<th style='padding:6px 8px;text-align:right;'>Real-Root Mismatches</th>"
        "<th style='padding:6px 8px;text-align:right;'>Worst Backward Error</th><th style='padding:6px 8px;text-align:right;'>Worst Root Error</th>"
        "<th style='padding:6px 8px;text-align:right;'>Median Latency</th><th style='padding:6px 8px;text-align:right;'>P90 / P99 Latency</th>"
        "<th style='padding:6px 8px;text-align:right;'>Throughput</th>"
        "<th class='pb-no-print' style='padding:6px 8px;text-align:right;'>Drilldown</th>"
        "</tr></thead>"
        f"<tbody>{''.join(sc_rows)}</tbody></table></div>"
        + (
            "<div style='margin-top:12px;padding:10px 12px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;display:flex;flex-direction:column;gap:6px;'>"
            "<div style='font-size:0.80rem;font-weight:700;color:#0f172a;'>Aggregate Median Latency Comparison (lower is faster, log scale)</div>"
            f"{''.join(lat_bars)}</div>"
            if lat_bars
            else ""
        )
        + "</div>"
    )

    modal_block = (
        "<div class='pb-bundle-modal pb-no-print' style='display:none;margin-top:14px;background:#fff;border:2px solid #1d4ed8;border-radius:10px;padding:14px 16px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>"
        "<div><h3 style='margin:0;font-size:0.96rem;color:#0f172a;'>Create Off-Band Issue Bundle (for <code>issue_report.ipynb</code>)</h3>"
        "<div style='font-size:0.79rem;color:#475569;'>Auto-groups your checked failing &amp; timed-out cases by failure category into a portable JSON bundle.</div></div>"
        "<button type='button' class='pb-close-modal' style='padding:4px 10px;border:1px solid #cbd5e1;background:#f8fafc;border-radius:6px;cursor:pointer;font-size:0.78rem;'>Close</button>"
        "</div>"
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;font-size:0.80rem;'>"
        f"<label><strong>Target Solver</strong><select class='pb-bm-solver' style='width:100%;margin-top:3px;padding:6px;border:1px solid #cbd5e1;border-radius:6px;'>{solver_opts_html}</select></label>"
        "<label><strong>Report Title</strong><input type='text' class='pb-bm-title' value='polybench Solver Evaluation Findings' style='width:100%;box-sizing:border-box;margin-top:3px;padding:6px;border:1px solid #cbd5e1;border-radius:6px;'/></label>"
        "<label><strong>Recipient (optional)</strong><input type='text' class='pb-bm-recip' placeholder='Maintainer name' style='width:100%;box-sizing:border-box;margin-top:3px;padding:6px;border:1px solid #cbd5e1;border-radius:6px;'/></label>"
        "</div>"
        "<div style='margin-top:8px;font-size:0.80rem;'>"
        "<label><strong>Intro Context Message (Markdown)</strong>"
        "<textarea class='pb-bm-intro' rows='2' style='width:100%;box-sizing:border-box;margin-top:3px;padding:6px;border:1px solid #cbd5e1;border-radius:6px;font-family:inherit;'>Reproducible edge cases found with polybench. Drop this bundle into notebooks/issue_report.ipynb to inspect each case and verify fixes.</textarea></label>"
        "</div>"
        "<div class='pb-bm-preview' style='margin-top:8px;padding:8px 10px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;font-size:0.79rem;color:#334155;'></div>"
        "<div style='display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-end;margin-top:10px;'>"
        "<button type='button' class='pb-bm-copy-json' style='padding:6px 12px;border:1px solid #cbd5e1;background:#fff;border-radius:6px;cursor:pointer;font-size:0.79rem;font-weight:600;'>Copy JSON to Clipboard</button>"
        "<button type='button' class='pb-bm-dl-json' style='padding:6px 14px;background:#1d4ed8;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:0.79rem;font-weight:700;'>Download .json Bundle</button>"
        "</div>"
        "</div>"
    )

    style_block = (
        f"<style>"
        f"#{root_id} .pb-ds-row:hover {{ background:#f8fafc; }}"
        f"#{root_id} .pb-case-sum::-webkit-details-marker {{ display:none; }}"
        f"#{root_id} .pb-case[open] > .pb-case-sum .pb-chev {{ transform:rotate(90deg); }}"
        f"#{root_id} .pb-flt {{ padding:4px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#334155;cursor:pointer;font-size:0.78rem;font-weight:600; }}"
        f"#{root_id} .pb-flt-active {{ background:#1d4ed8;border-color:#1d4ed8;color:#fff; }}"
        f"#{root_id} .pb-tab-btn {{ padding:4px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#334155;cursor:pointer;font-size:0.76rem;font-weight:600; }}"
        f"#{root_id} .pb-tab-active {{ background:#0f172a;border-color:#0f172a;color:#fff; }}"
        f"@media print {{ #{root_id} .pb-no-print {{ display:none !important; }} }}"
        f"</style>"
    )

    script_block = (
        "<script>(function(){"
        f"var root=document.getElementById('{root_id}');if(!root)return;"
        "function applyFilter(pid){"
        "  var p=document.getElementById(pid);if(!p)return;"
        "  var active=p.querySelector('.pb-flt-active');"
        "  var mode=active?active.getAttribute('data-mode'):'all';"
        "  var inp=p.querySelector('.pb-search');"
        "  var q=(inp?inp.value:'').trim().toLowerCase();"
        "  p.querySelectorAll('.pb-case').forEach(function(el){"
        "    var st=el.getAttribute('data-status');var cid=el.getAttribute('data-cid')||'';"
        "    el.style.display=((mode==='all'||st===mode)&&(!q||cid.indexOf(q)>=0))?'':'none';"
        "  });"
        "}"
        "root.querySelectorAll('.pb-ds-row, .pb-open-ds').forEach(function(el){"
        "  el.addEventListener('click',function(ev){"
        "    ev.stopPropagation();var p=document.getElementById(el.getAttribute('data-panel'));"
        "    if(p){p.open=true;p.scrollIntoView({behavior:'smooth',block:'nearest'});}"
        "  });"
        "});"
        "root.querySelectorAll('.pb-flt').forEach(function(btn){"
        "  btn.addEventListener('click',function(){"
        "    var pid=btn.getAttribute('data-panel');var p=document.getElementById(pid);if(!p)return;"
        "    p.querySelectorAll('.pb-flt').forEach(function(b){b.classList.remove('pb-flt-active');});"
        "    btn.classList.add('pb-flt-active');applyFilter(pid);"
        "  });"
        "});"
        "root.querySelectorAll('.pb-search').forEach(function(inp){"
        "  inp.addEventListener('input',function(){applyFilter(inp.getAttribute('data-panel'));});"
        "});"
        "root.querySelectorAll('.pb-pick-wrap').forEach(function(w){"
        "  w.addEventListener('click',function(ev){ev.stopPropagation();});"
        "});"
        "root.querySelectorAll('.pb-tab-btn').forEach(function(btn){"
        "  btn.addEventListener('click',function(){"
        "    var g=btn.getAttribute('data-tabgroup');var t=btn.getAttribute('data-tab');"
        "    var card=root.querySelector('.pb-tab-card[data-tabgroup=\"'+g+'\"]');if(!card)return;"
        "    card.querySelectorAll('.pb-tab-btn').forEach(function(b){b.classList.remove('pb-tab-active');});"
        "    btn.classList.add('pb-tab-active');"
        "    card.querySelectorAll('.pb-tab-pane').forEach(function(pn){pn.style.display=(pn.getAttribute('data-tab')===t)?'block':'none';});"
        "  });"
        "});"
        "root.querySelectorAll('.pb-copy-tab').forEach(function(btn){"
        "  btn.addEventListener('click',function(){"
        "    var g=btn.getAttribute('data-tabgroup');var card=root.querySelector('.pb-tab-card[data-tabgroup=\"'+g+'\"]');if(!card)return;"
        "    var active=card.querySelector('.pb-tab-btn.pb-tab-active');var t=active?active.getAttribute('data-tab'):'alg';"
        "    var pane=card.querySelector('.pb-tab-pane[data-tab=\"'+t+'\"] .pb-tab-code');"
        "    if(pane&&navigator.clipboard){navigator.clipboard.writeText(pane.textContent||'');var old=btn.textContent;btn.textContent='Copied!';setTimeout(function(){btn.textContent=old;},1200);}"
        "  });"
        "});"
        "var modal=root.querySelector('.pb-bundle-modal');"
        f"var bmMeta={bundle_meta_js};"
        "function updatePickedCnt(){"
        "  var n=root.querySelectorAll('.pb-pick-fail:checked').length;"
        "  var sp=root.querySelector('.pb-picked-cnt');if(sp)sp.textContent=String(n);"
        "}"
        "root.querySelectorAll('.pb-pick-fail').forEach(function(cb){cb.addEventListener('change',function(){updatePickedCnt();if(modal&&modal.style.display!=='none')refreshModalPreview();});});"
        "function buildBundleObj(){"
        "  var sname=root.querySelector('.pb-bm-solver').value;"
        "  var info=bmMeta[sname]||{spec:{id:sname},eval_mode:'standard'};"
        "  var buckets={HANG:{ds:[],cids:[]},ACCURACY_FAIL:{ds:[],cids:[]},NREAL_MISMATCH:{ds:[],cids:[]}};"
        "  root.querySelectorAll('.pb-pick-fail:checked').forEach(function(cb){"
        "    if(cb.getAttribute('data-solver')!==sname)return;"
        "    var eff=cb.getAttribute('data-eff');var ds=cb.getAttribute('data-ds');var lid=cb.getAttribute('data-lid');"
        "    if(!buckets[eff])return;"
        "    if(buckets[eff].ds.indexOf(ds)<0)buckets[eff].ds.push(ds);"
        "    if(buckets[eff].cids.indexOf(lid)<0)buckets[eff].cids.push(lid);"
        "  });"
        "  var metaMap={HANG:['P0-Critical','HANG / INFINITE LOOP','Non-terminating execution / per-case timeout'],"
        "    ACCURACY_FAIL:['P1-High','ACCURACY','Backward residual or root accuracy exceeded threshold'],"
        "    NREAL_MISMATCH:['P2-Medium','MISSED REAL ROOTS','Real root count differs from 256-bit reference']};"
        "  var issues=[];var idx=1;"
        "  ['HANG','ACCURACY_FAIL','NREAL_MISMATCH'].forEach(function(k){"
        "    var b=buckets[k];if(!b.cids.length)return;var m=metaMap[k];"
        "    issues.push({id:'ISS-00'+idx,title:m[2]+' ('+b.cids.length+' cases)',priority:m[0],category:m[1],"
        "      description:'Observed on '+b.ds.join(', ')+': '+b.cids.slice(0,8).join(', '),"
        "      datasets:b.ds,case_ids:b.cids,eval_mode:info.eval_mode});idx+=1;"
        "  });"
        "  return {schema_version:1,report_title:root.querySelector('.pb-bm-title').value||'polybench Findings',"
        "    recipient:root.querySelector('.pb-bm-recip').value||'',intro_markdown:root.querySelector('.pb-bm-intro').value||'',"
        "    solver:info.spec,issues:issues};"
        "}"
        "function refreshModalPreview(){"
        "  var obj=buildBundleObj();var pv=root.querySelector('.pb-bm-preview');"
        "  if(!obj.issues.length){pv.textContent='No failing/timed-out cases checked for this solver.';return;}"
        "  pv.innerHTML='<strong>Auto-Grouped Issues ('+obj.issues.length+'):</strong><ul style=\"margin:4px 0 0 18px;padding:0;\">'"
        "    +obj.issues.map(function(i){return '<li><code>'+i.id+'</code> ['+i.priority+'] '+i.title+'</li>';}).join('')+'</ul>';"
        "}"
        "var openB=root.querySelector('.pb-open-bundle-modal');"
        "if(openB&&modal){openB.addEventListener('click',function(){modal.style.display='block';refreshModalPreview();modal.scrollIntoView({behavior:'smooth',block:'nearest'});});}"
        "var closeB=root.querySelector('.pb-close-modal');"
        "if(closeB&&modal){closeB.addEventListener('click',function(){modal.style.display='none';});}"
        "var solSel=root.querySelector('.pb-bm-solver');if(solSel){solSel.addEventListener('change',refreshModalPreview);}"
        "var cpBtn=root.querySelector('.pb-bm-copy-json');"
        "if(cpBtn){cpBtn.addEventListener('click',function(){"
        "  var obj=buildBundleObj();if(!obj.issues.length)return;"
        "  if(navigator.clipboard){navigator.clipboard.writeText(JSON.stringify(obj,null,2));var o=cpBtn.textContent;cpBtn.textContent='Copied!';setTimeout(function(){cpBtn.textContent=o;},1200);}"
        "});}"
        "var dlBtn=root.querySelector('.pb-bm-dl-json');"
        "if(dlBtn){dlBtn.addEventListener('click',function(){"
        "  var obj=buildBundleObj();if(!obj.issues.length)return;"
        "  var blob=new Blob([JSON.stringify(obj,null,2)+'\\n'],{type:'application/json;charset=utf-8'});"
        "  var u=URL.createObjectURL(blob);var a=document.createElement('a');a.href=u;a.download='polybench_issue_bundle.json';"
        "  document.body.appendChild(a);a.click();setTimeout(function(){document.body.removeChild(a);URL.revokeObjectURL(u);},300);"
        "});}"
        f"{exp_js}"
        "})();</script>"
    )

    return (
        f"<div id='{root_id}' style='font-family:system-ui,-apple-system,sans-serif;color:#0f172a;'>"
        f"{style_block}{scorecard_card}{modal_block}{''.join(panel_blocks)}{script_block}</div>"
    )


def render_explorer_launcher_html(
    catalog: Sequence[Dict[str, Any]],
    solvers: Sequence[Dict[str, Any]],
    *,
    callback_name: str = "polybench.run_explorer",
    has_colab_backend: bool = False,
    initial_results_html: str = "",
) -> str:
    """Render the interactive 3-step Dataset & Solver Explorer UI (Step 1 Datasets -> Step 2 Solvers -> Step 3 Results)."""
    eid = f"pb_exui_{uuid.uuid4().hex[:8]}"
    cat_js = _to_js_literal(list(catalog))
    sol_js = _to_js_literal(list(solvers))
    js_backend = "true" if has_colab_backend else "false"
    cb_js = _to_js_literal(callback_name)

    # Pre-render initial dataset rows in Python so static preview is populated even before JS runs
    init_ds_rows: List[str] = []
    for d in catalog:
        bdg = (
            f" <span style='background:#e0f2fe;color:#0369a1;padding:1px 5px;border-radius:4px;font-size:0.70rem;font-weight:700;'>{html.escape(str(d.get('precision_badge', '')))}</span>"
            if d.get("precision_badge")
            else ""
        )
        chk = " checked" if d.get("default_selected") else ""
        init_ds_rows.append(
            f"<tr style='border-bottom:1px solid #e2e8f0;'>"
            f"<td style='padding:6px 8px;'><input type='checkbox' class='pb-ds-cb' data-id='{html.escape(str(d['id']))}'{chk}/></td>"
            f"<td style='padding:6px 8px;font-family:monospace;font-weight:600;'>{html.escape(str(d['id']))}{bdg}</td>"
            f"<td style='padding:6px 8px;'><span style='background:#f1f5f9;padding:2px 6px;border-radius:4px;font-size:0.74rem;'>{html.escape(str(d['category']))}</span></td>"
            f"<td style='padding:6px 8px;text-align:right;font-family:monospace;'>{int(d.get('count', 0))}</td>"
            f"<td style='padding:6px 8px;text-align:center;font-family:monospace;'>{html.escape(str(d.get('degree', '')))}</td>"
            f"<td style='padding:6px 8px;text-align:center;'>{html.escape(str(d.get('domain', '')))}</td>"
            f"<td style='padding:6px 8px;color:#475569;'>{html.escape(str(d.get('summary', '')))}</td>"
            "</tr>"
        )
    init_ds_cnt = sum(1 for d in catalog if d.get("default_selected"))
    init_sol_cnt = sum(1 for s in solvers if s.get("default_checked") and s.get("ready"))

    return (
        f"<div id='{eid}' style='font-family:system-ui,-apple-system,sans-serif;color:#0f172a;'>"
        "<div class='pb-no-print' style='background:#fff;border:1px solid #cbd5e1;border-radius:12px;padding:16px 18px;margin-bottom:14px;'>"
        "<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;'>"
        "<div><h2 style='margin:0;font-size:1.12rem;color:#0f172a;'>polybench Dataset &amp; Solver Explorer</h2>"
        "<div style='font-size:0.81rem;color:#475569;margin-top:2px;'>Select datasets and built-in registry solvers, measure accuracy and latency, drill into any test case, and export findings as an Issue Bundle.</div></div>"
        "<div style='display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:0.79rem;'>"
        f"<button type='button' class='pb-step-btn pb-step-active' data-step='1'>1. Datasets (<span class='pb-ds-cnt'>{init_ds_cnt}</span>)</button>"
        "<span style='color:#94a3b8;'>→</span>"
        f"<button type='button' class='pb-step-btn' data-step='2'>2. Solvers (<span class='pb-sol-cnt'>{init_sol_cnt}</span>)</button>"
        "<span style='color:#94a3b8;'>→</span>"
        "<button type='button' class='pb-step-btn' data-step='3'>3. Results &amp; Drilldown</button>"
        "</div></div></div>"

        # Step 1: Dataset Browser (no redundant Precision/Oracle column!)
        "<div class='pb-step-pane pb-no-print' data-step='1' style='background:#fff;border:1px solid #cbd5e1;border-radius:12px;padding:16px 18px;margin-bottom:14px;'>"
        "<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:10px;'>"
        "<div><h3 style='margin:0;font-size:0.98rem;color:#0f172a;'>Step 1 — Browse &amp; Select Datasets</h3>"
        "<div style='font-size:0.79rem;color:#475569;margin-top:2px;'>Metadata-only catalog from <code>public_manifest.json</code> (shards download on demand). Reference roots use 256-bit dual-oracle precision (512-bit for <code>poly_aurentz_mp</code>; FP32 shards tagged inline).</div></div>"
        "<div style='display:flex;flex-wrap:wrap;gap:6px;'>"
        "<select class='pb-dom-flt' style='padding:5px 8px;border:1px solid #cbd5e1;border-radius:6px;font-size:0.79rem;color:#0f172a;background:#fff;'>"
        "<option value='all'>Domain: All</option><option value='real'>Real coefficients</option><option value='complex'>Complex coefficients</option></select>"
        "<input type='search' class='pb-ds-search' placeholder='Search dataset ID or tag...' style='padding:5px 9px;border:1px solid #cbd5e1;border-radius:6px;font-size:0.79rem;min-width:190px;color:#0f172a;background:#fff;'/>"
        "</div></div>"
        "<div class='pb-cat-bar' style='display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;'>"
        "<button type='button' class='pb-cat-chip pb-cat-active' data-cat='all'>All</button>"
        "<button type='button' class='pb-cat-chip' data-cat='quartic'>Quartic Stress</button>"
        "<button type='button' class='pb-cat-chip' data-cat='graphics'>Graphics / Ray-Tracing</button>"
        "<button type='button' class='pb-cat-chip' data-cat='classics'>Industry Classics</button>"
        "<button type='button' class='pb-cat-chip' data-cat='sweep'>Degree Sweep</button>"
        "<button type='button' class='pb-cat-chip' data-cat='fp32'>FP32 Tier-A</button>"
        "<button type='button' class='pb-cat-chip' data-cat='warm'>Warm-Start</button>"
        "<button type='button' class='pb-cat-chip' data-cat='soak'>Throughput Soak</button>"
        "</div>"
        "<div style='max-height:320px;overflow:auto;border:1px solid #e2e8f0;border-radius:8px;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.80rem;color:#0f172a;'>"
        "<thead><tr style='background:#f1f5f9;border-bottom:1px solid #cbd5e1;text-align:left;position:sticky;top:0;'>"
        "<th style='padding:6px 8px;width:28px;'></th><th style='padding:6px 8px;'>Dataset ID</th>"
        "<th style='padding:6px 8px;'>Category</th><th style='padding:6px 8px;text-align:right;'>Test Cases</th>"
        "<th style='padding:6px 8px;text-align:center;'>Degree</th><th style='padding:6px 8px;text-align:center;'>Domain</th>"
        "<th style='padding:6px 8px;'>Description</th></tr></thead>"
        f"<tbody class='pb-ds-tbody'>{''.join(init_ds_rows)}</tbody></table></div>"
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin-top:12px;padding-top:10px;border-top:1px solid #e2e8f0;font-size:0.79rem;'>"
        "<label><strong>Sampling Mode</strong><select class='pb-opt-sampling' style='width:100%;margin-top:3px;padding:6px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#0f172a;'>"
        "<option value='full'>Full dataset</option><option value='sample64'>Sample 64 cases / shard</option><option value='sample256'>Sample 256 cases / shard</option></select></label>"
        "<label><strong>Evaluation Mode</strong><select class='pb-opt-eval' style='width:100%;margin-top:3px;padding:6px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#0f172a;'>"
        "<option value='standard'>Standard (All Roots)</option><option value='real_only'>Real Roots Only</option><option value='real_interval'>Interval [0, 1]</option><option value='first_root'>First Root [0, 1]</option></select></label>"
        "<label><strong>Per-Case Timeout (seconds)</strong><input type='number' step='0.5' min='0.5' value='2.0' class='pb-opt-timeout' style='width:100%;box-sizing:border-box;margin-top:3px;padding:6px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#0f172a;'/></label>"
        "<label><strong>Timing Repeats (Aggregate)</strong><input type='number' min='1' max='30' value='3' class='pb-opt-repeats' style='width:100%;box-sizing:border-box;margin-top:3px;padding:6px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#0f172a;'/></label>"
        "</div>"
        "<div style='display:flex;justify-content:flex-end;margin-top:12px;'>"
        "<button type='button' class='pb-next-solvers' style='padding:8px 16px;background:#1d4ed8;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:0.81rem;font-weight:700;'>Next: Select Solvers →</button>"
        "</div></div>"

        # Step 2: Built-In Registry Solvers
        "<div class='pb-step-pane pb-no-print' data-step='2' style='display:none;background:#fff;border:1px solid #cbd5e1;border-radius:12px;padding:16px 18px;margin-bottom:14px;'>"
        "<h3 style='margin:0 0 4px 0;font-size:0.98rem;color:#0f172a;'>Step 2 — Select Built-In Registry Solvers</h3>"
        "<div style='font-size:0.79rem;color:#475569;margin-bottom:12px;'>Alphabetical registry from <code>adapters/registry.json</code>. Scalar &amp; C++ CLI solvers report exact in-process per-case latency; vectorized/batched solvers report aggregate batch latency.</div>"
        "<div class='pb-sol-grid' style='display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:10px;'></div>"
        "<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-top:14px;padding-top:12px;border-top:1px solid #e2e8f0;'>"
        "<button type='button' class='pb-back-ds' style='padding:8px 14px;background:#f8fafc;color:#0f172a;border:1px solid #cbd5e1;border-radius:6px;cursor:pointer;font-size:0.80rem;font-weight:600;'>← Back to Datasets</button>"
        "<button type='button' class='pb-run-eval' style='padding:9px 18px;background:#1d4ed8;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:0.83rem;font-weight:700;'>Run Evaluation ▶</button>"
        "</div>"
        "<div class='pb-eval-status' style='margin-top:8px;font-size:0.81rem;color:#334155;'></div>"
        "</div>"

        # Step 3: Results Container
        f"<div class='pb-step-pane' data-step='3' style='display:{'block' if initial_results_html else 'none'};'>"
        f"<div class='pb-exp-results'>{initial_results_html}</div>"
        "</div>"

        f"<style>"
        f"#{eid} .pb-step-btn {{ padding:5px 11px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;color:#0f172a;cursor:pointer;font-weight:600; }}"
        f"#{eid} .pb-step-active {{ background:#1d4ed8;border-color:#1d4ed8;color:#fff; }}"
        f"#{eid} .pb-cat-chip {{ padding:4px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#334155;cursor:pointer;font-size:0.77rem;font-weight:600; }}"
        f"#{eid} .pb-cat-active {{ background:#0f172a;border-color:#0f172a;color:#fff; }}"
        f"</style>"
        "<script>(function(){"
        f"var root=document.getElementById('{eid}');if(!root)return;"
        f"var catalog={cat_js};"
        f"var solvers={sol_js};"
        "var selDs={};catalog.forEach(function(d){if(d.default_selected)selDs[d.id]=true;});"
        "var selSol={};solvers.forEach(function(s){if(s.default_checked&&s.ready)selSol[s.id]=true;});"
        "var activeCat='all';"
        "function showStep(n){"
        "  root.querySelectorAll('.pb-step-pane').forEach(function(p){p.style.display=(p.getAttribute('data-step')===String(n))?'block':'none';});"
        "  root.querySelectorAll('.pb-step-btn').forEach(function(b){b.classList.toggle('pb-step-active',b.getAttribute('data-step')===String(n));});"
        "}"
        "function updCounts(){"
        "  root.querySelector('.pb-ds-cnt').textContent=String(Object.keys(selDs).filter(function(k){return selDs[k];}).length);"
        "  root.querySelector('.pb-sol-cnt').textContent=String(Object.keys(selSol).filter(function(k){return selSol[k];}).length);"
        "}"
        "function renderDsTable(){"
        "  var dom=root.querySelector('.pb-dom-flt').value;"
        "  var q=root.querySelector('.pb-ds-search').value.trim().toLowerCase();"
        "  var tb=root.querySelector('.pb-ds-tbody');tb.innerHTML='';"
        "  catalog.forEach(function(d){"
        "    if(activeCat!=='all'&&d.category!==activeCat)return;"
        "    if(dom!=='all'&&d.domain!==dom)return;"
        "    if(q&&(d.id.toLowerCase().indexOf(q)<0)&&(d.summary.toLowerCase().indexOf(q)<0)&&(d.tags.join(',').toLowerCase().indexOf(q)<0))return;"
        "    var tr=document.createElement('tr');tr.style.borderBottom='1px solid #e2e8f0';"
        "    var bdg=d.precision_badge?' <span style=\"background:#e0f2fe;color:#0369a1;padding:1px 5px;border-radius:4px;font-size:0.70rem;font-weight:700;\">'+d.precision_badge+'</span>':'';"
        "    tr.innerHTML='<td style=\"padding:6px 8px;\"><input type=\"checkbox\" class=\"pb-ds-cb\" data-id=\"'+d.id+'\"'+(selDs[d.id]?' checked':'')+'/></td>'"
        "      +'<td style=\"padding:6px 8px;font-family:monospace;font-weight:600;\">'+d.id+bdg+'</td>'"
        "      +'<td style=\"padding:6px 8px;\"><span style=\"background:#f1f5f9;padding:2px 6px;border-radius:4px;font-size:0.74rem;\">'+d.category+'</span></td>'"
        "      +'<td style=\"padding:6px 8px;text-align:right;font-family:monospace;\">'+d.count+'</td>'"
        "      +'<td style=\"padding:6px 8px;text-align:center;font-family:monospace;\">'+d.degree+'</td>'"
        "      +'<td style=\"padding:6px 8px;text-align:center;\">'+d.domain+'</td>'"
        "      +'<td style=\"padding:6px 8px;color:#475569;\">'+d.summary+'</td>';"
        "    tb.appendChild(tr);"
        "  });"
        "  tb.querySelectorAll('.pb-ds-cb').forEach(function(cb){cb.addEventListener('change',function(){selDs[cb.getAttribute('data-id')]=cb.checked;updCounts();});});"
        "  updCounts();"
        "}"
        "function renderSolGrid(){"
        "  var g=root.querySelector('.pb-sol-grid');g.innerHTML='';"
        "  solvers.forEach(function(s){"
        "    var card=document.createElement('div');"
        "    card.style.cssText='border:1px solid '+(selSol[s.id]?'#1d4ed8':'#cbd5e1')+';border-radius:8px;padding:10px 12px;background:'+(s.ready?'#fff':'#f8fafc')+';font-size:0.80rem;';"
        "    var badge=s.ready?'<span style=\"background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.72rem;\">Ready</span>'"
        "      :'<span style=\"background:#e2e8f0;color:#475569;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.72rem;\">Not installed</span>';"
        "    var opts='';"
        "    if(s.id==='yuksel'){"
        "      opts='<div style=\"display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:8px;padding-top:8px;border-top:1px solid #e2e8f0;font-size:0.75rem;\">'"
        "        +'<label>Commit / Branch<input type=\"text\" class=\"pb-yuk-ref\" value=\"'+(s.extra_opts.commit||'')+'\" style=\"width:100%;box-sizing:border-box;margin-top:2px;padding:4px 6px;border:1px solid #cbd5e1;border-radius:4px;font-family:monospace;\"/></label>'"
        "        +'<label>xError Tolerance<input type=\"text\" class=\"pb-yuk-err\" value=\"'+(s.extra_opts.x_error||'1e-12')+'\" style=\"width:100%;box-sizing:border-box;margin-top:2px;padding:4px 6px;border:1px solid #cbd5e1;border-radius:4px;font-family:monospace;\"/></label></div>';"
        "    }"
        "    var inst=(!s.ready&&s.install_cmd)?'<div style=\"margin-top:6px;font-size:0.74rem;color:#64748b;\">Install: <code>'+s.install_cmd+'</code></div>':'';"
        "    card.innerHTML='<div style=\"display:flex;justify-content:space-between;align-items:flex-start;gap:8px;\">'"
        "      +'<label style=\"display:flex;gap:8px;align-items:flex-start;cursor:'+(s.ready?'pointer':'not-allowed')+';\">'"
        "      +'<input type=\"checkbox\" class=\"pb-sol-cb\" data-id=\"'+s.id+'\"'+(selSol[s.id]?' checked':'')+(s.ready?'':' disabled')+' style=\"margin-top:3px;\"/>'"
        "      +'<div><div style=\"font-weight:700;color:#0f172a;\">'+s.name+'</div>'"
        "      +'<div style=\"color:#475569;font-size:0.75rem;\">'+s.language+' · '+s.license+'</div>'"
        "      +'<div style=\"color:#64748b;font-size:0.74rem;font-style:italic;\">'+s.timing_note+'</div></div></label>'+badge+'</div>'+inst+opts;"
        "    g.appendChild(card);"
        "  });"
        "  g.querySelectorAll('.pb-sol-cb').forEach(function(cb){cb.addEventListener('change',function(){selSol[cb.getAttribute('data-id')]=cb.checked;updCounts();});});"
        "  updCounts();"
        "}"
        "function activateScripts(container){"
        "  container.querySelectorAll('script').forEach(function(old){"
        "    if(old.type&&old.type!=='text/javascript')return;"
        "    var s=document.createElement('script');s.textContent=old.textContent;old.parentNode.replaceChild(s,old);"
        "  });"
        "}"
        "root.querySelectorAll('.pb-step-btn').forEach(function(b){b.addEventListener('click',function(){showStep(b.getAttribute('data-step'));});});"
        "root.querySelector('.pb-next-solvers').addEventListener('click',function(){showStep(2);});"
        "root.querySelector('.pb-back-ds').addEventListener('click',function(){showStep(1);});"
        "root.querySelectorAll('.pb-cat-chip').forEach(function(ch){ch.addEventListener('click',function(){"
        "  activeCat=ch.getAttribute('data-cat');"
        "  root.querySelectorAll('.pb-cat-chip').forEach(function(c){c.classList.remove('pb-cat-active');});"
        "  ch.classList.add('pb-cat-active');renderDsTable();"
        "});});"
        "root.querySelector('.pb-dom-flt').addEventListener('change',renderDsTable);"
        "root.querySelector('.pb-ds-search').addEventListener('input',renderDsTable);"
        "var runBtn=root.querySelector('.pb-run-eval');var st=root.querySelector('.pb-eval-status');var outBox=root.querySelector('.pb-exp-results');"
        "runBtn.addEventListener('click',async function(){"
        "  var dsIds=Object.keys(selDs).filter(function(k){return selDs[k];});"
        "  var sIds=Object.keys(selSol).filter(function(k){return selSol[k];});"
        "  if(!dsIds.length){st.style.color='#b45309';st.textContent='Select at least one dataset in Step 1.';return;}"
        "  if(!sIds.length){st.style.color='#b45309';st.textContent='Select at least one solver in Step 2.';return;}"
        f"  if(!{js_backend}||typeof google==='undefined'||!google.colab||!google.colab.kernel){{"
        "    st.style.color='#b45309';st.textContent='Live evaluation requires Google Colab (click Runtime -> Run all first).';return;"
        "  }"
        "  var scfgs=sIds.map(function(id){"
        "    var o={id:id};"
        "    if(id==='yuksel'){var yr=root.querySelector('.pb-yuk-ref');var ye=root.querySelector('.pb-yuk-err');"
        "      if(yr)o.ref=yr.value.trim();if(ye)o.x_error=parseFloat(ye.value)||1e-12;}"
        "    return o;"
        "  });"
        "  var req={dataset_ids:dsIds,solvers:scfgs,sampling:root.querySelector('.pb-opt-sampling').value,"
        "    eval_mode:root.querySelector('.pb-opt-eval').value,timeout_s:parseFloat(root.querySelector('.pb-opt-timeout').value)||2.0,"
        "    repeats:parseInt(root.querySelector('.pb-opt-repeats').value,10)||3};"
        "  st.style.color='#1d4ed8';st.textContent='Running evaluation on '+dsIds.length+' dataset(s) and '+sIds.length+' solver(s)...';"
        "  runBtn.disabled=true;"
        "  try{"
        f"    var res=await google.colab.kernel.invokeFunction({cb_js},[JSON.stringify(req)],{{}});"
        "    var raw=res&&res.data&&res.data['application/json']?res.data['application/json']:null;"
        "    var data=(typeof raw==='string')?JSON.parse(raw):raw;"
        "    if(data&&data.ok){"
        "      outBox.innerHTML=data.html;activateScripts(outBox);"
        "      st.style.color='#166534';st.textContent='Completed: '+data.summary;showStep(3);"
        "    }else{st.style.color='#dc2626';st.textContent='Error: '+(data&&data.error?data.error:'Unexpected response');}"
        "  }catch(err){st.style.color='#dc2626';st.textContent='Evaluation failed: '+err;}"
        "  finally{runBtn.disabled=false;}"
        "});"
        "renderDsTable();renderSolGrid();"
        "})();</script>"
        "</div>"
    )


def show_dataset_solver_explorer(
    store: DatasetStore,
    *,
    repo_root: Optional[Path] = None,
) -> None:
    """Display the interactive 3-step Dataset & Solver Explorer in Google Colab / Jupyter."""
    catalog = list_dataset_catalog(store)
    solvers = detect_registry_solvers(repo_root)

    try:
        from google.colab import output as colab_output  # type: ignore[import-not-found]
        from IPython.display import JSON  # type: ignore[import-not-found]

        cb_name = f"polybench.run_explorer_{uuid.uuid4().hex[:6]}"

        def _colab_cb(req_json: str) -> Any:
            try:
                req = json.loads(req_json)
                res = run_explorer_evaluation(
                    store,
                    req["dataset_ids"],
                    req["solvers"],
                    sampling=req.get("sampling", "full"),
                    eval_mode=req.get("eval_mode", "standard"),
                    timeout_s=float(req.get("timeout_s", 2.0)),
                    repeats=int(req.get("repeats", 3)),
                    repo_root=repo_root,
                )
                rep_html = render_explorer_results_html(res)
                summary = f"{len(res.rows)} solver-dataset runs completed"
                return JSON({"ok": True, "html": rep_html, "summary": summary})
            except Exception as exc:
                return JSON({"ok": False, "error": str(exc)})

        colab_output.register_callback(cb_name, _colab_cb)
        _display_html(
            render_explorer_launcher_html(
                catalog,
                solvers,
                callback_name=cb_name,
                has_colab_backend=True,
            )
        )
        return
    except Exception:
        pass

    _display_html(
        render_explorer_launcher_html(
            catalog,
            solvers,
            has_colab_backend=False,
        )
    )
