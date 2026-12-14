# SPDX-License-Identifier: MIT
"""Interactive Jupyter / Google Colab troubleshooting dashboard & diagnostic plotter for polybench.

Gracefully degrades when IPython or matplotlib are absent (usable both interactively in
Jupyter/Colab and headlessly in CI/nbconvert).
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .adapters_generic import load_registry
from .dashboard import RunEnvironment, render_html_dashboard, summarize_report_to_snapshot
from .evaluators import exact_min_bottleneck_match, poly_bwd_err_max
from .format import LoadedDataset
from .runner import BenchmarkReport, SolverReport


def _display_html(markup: str) -> str:
    """Display HTML inline when running inside IPython/Jupyter, and always return the HTML string."""
    try:
        from IPython.display import HTML, display  # type: ignore[import-not-found]

        display(HTML(markup))
    except Exception:
        pass
    return markup


def render_solver_registry_html(registry_path: Optional[Union[str, Path]] = None) -> str:
    """Render a neutral, alphabetical HTML table of all solvers in `adapters/registry.json`."""
    entries = load_registry(registry_path)
    rows = []
    for e in entries:
        caps = ", ".join(f"<code>{html.escape(c)}</code>" for c in e.get("capabilities", []))
        web = e.get("website", "")
        dl = e.get("download_url", "")
        name_cell = f'<a href="{html.escape(web)}" target="_blank" rel="noopener"><strong>{html.escape(e["name"])}</strong></a>' if web else f'<strong>{html.escape(e["name"])}</strong>'
        dl_cell = f'<a href="{html.escape(dl)}" target="_blank" rel="noopener">Download</a>' if dl else "—"
        inst = f'<code>{html.escape(e["install_cmd"])}</code>' if e.get("install_cmd") else "—"
        rows.append(
            f"<tr>"
            f"<td><code>{html.escape(e['id'])}</code></td>"
            f"<td>{name_cell}</td>"
            f"<td>{html.escape(e.get('language', ''))}</td>"
            f"<td>{html.escape(e.get('license', ''))}</td>"
            f"<td>{caps}</td>"
            f"<td>{dl_cell} / {inst}</td>"
            f"</tr>"
        )
    return (
        "<div style='font-family:system-ui,-apple-system,sans-serif;overflow-x:auto;'>"
        "<h3 style='margin:0 0 8px 0;'>polybench Solver Registry (Alphabetical, Solver-Neutral)</h3>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.88rem;'>"
        "<thead><tr style='background:#f8fafc;border-bottom:2px solid #cbd5e1;text-align:left;'>"
        "<th style='padding:6px 8px;'>ID</th><th style='padding:6px 8px;'>Solver</th>"
        "<th style='padding:6px 8px;'>Language</th><th style='padding:6px 8px;'>License</th>"
        "<th style='padding:6px 8px;'>Capabilities</th><th style='padding:6px 8px;'>Artifact / Install</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def show_solver_registry(registry_path: Optional[Union[str, Path]] = None) -> None:
    """Display the neutral Solver Registry table inline in Jupyter/Colab."""
    _display_html(render_solver_registry_html(registry_path))


def render_troubleshooting_html(
    report: Union[BenchmarkReport, SolverReport],
    *,
    title: str = "polybench Interactive Troubleshooting Dashboard",
    timeout_cases: Optional[Dict[str, Sequence[str]]] = None,
    env: Optional[RunEnvironment] = None,
) -> str:
    """Render an inline HTML troubleshooting dashboard highlighting HANGs, nreal mismatches,
    accuracy failures, and Scenario-Class metrics."""
    if isinstance(report, SolverReport):
        brep = BenchmarkReport(seed=0, mode="full", solvers=[report])
    else:
        brep = report

    env_obj = env or RunEnvironment(entry_point="jupyter-workbench", hw_tier="ci-regression-only")
    snap = summarize_report_to_snapshot(brep.to_dict(), env_obj)
    timeout_map = {k: set(v) for k, v in (timeout_cases or {}).items()}

    # Build crisp per-failure & timeout triage rows
    triage_rows: List[str] = []
    for sr in brep.solvers:
        sname = sr.metadata.name
        tset = timeout_map.get(sname, set())
        seen_cids: set[str] = set()
        for cid in sorted(tset):
            seen_cids.add(cid)
            triage_rows.append(
                f"<tr style='background:#fef2f2;'>"
                f"<td><code>{html.escape(sname)}</code></td>"
                f"<td><code>{html.escape(cid)}</code></td>"
                f"<td><span style='background:#991b1b;color:#fff;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.78rem;'>HANG / TIMEOUT</span></td>"
                f"<td>Exceeded per-case timeout (killed cleanly by harness)</td></tr>"
            )
        for f in sr.failures:
            if f.case_id in seen_cids:
                continue
            badge_bg = "#d97706" if "nreal" in f.reason else "#dc2626"
            badge_lbl = "nreal MISMATCH" if "nreal" in f.reason else "ACCURACY FAIL"
            triage_rows.append(
                f"<tr style='background:#fffbeb;'>"
                f"<td><code>{html.escape(sname)}</code></td>"
                f"<td><code>{html.escape(f.case_id)}</code></td>"
                f"<td><span style='background:{badge_bg};color:#fff;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.78rem;'>{badge_lbl}</span></td>"
                f"<td>{html.escape(f.evaluator)}: {html.escape(f.reason)}</td></tr>"
            )

    triage_block = ""
    if triage_rows:
        triage_block = (
            "<div style='background:#fff;border:1px solid #fecaca;border-radius:10px;padding:14px;margin-bottom:16px;'>"
            f"<h3 style='margin:0 0 10px 0;color:#991b1b;'>Failure &amp; Hang Triage ({len(triage_rows)} items)</h3>"
            "<table style='width:100%;border-collapse:collapse;font-size:0.85rem;'>"
            "<thead><tr style='background:#f8fafc;border-bottom:1px solid #e2e8f0;text-align:left;'>"
            "<th style='padding:6px 8px;'>Solver</th><th style='padding:6px 8px;'>Unique <code>case_id</code></th>"
            "<th style='padding:6px 8px;'>Category</th><th style='padding:6px 8px;'>Diagnostic Detail</th>"
            "</tr></thead>"
            f"<tbody>{''.join(triage_rows[:60])}</tbody></table></div>"
        )
    else:
        triage_block = (
            "<div style='background:#f0fdf4;border:1px solid #86efac;border-radius:10px;padding:12px;margin-bottom:16px;color:#166534;font-weight:600;'>"
            "All executed cases PASSED with 0 hangs, 0 nreal mismatches, and 0 accuracy failures."
            "</div>"
        )

    # Compact dataset-level summary table
    ds_rows: List[str] = []
    for sr in brep.solvers:
        sname = sr.metadata.name
        tset = timeout_map.get(sname, set())
        for dm in sr.datasets:
            if dm.skipped:
                continue
            hang_cnt = sum(1 for c in tset if c.startswith(dm.dataset_id + "/"))
            ok = dm.passed and (hang_cnt == 0)
            pill = (
                "<span style='background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;font-weight:700;'>PASS</span>"
                if ok
                else "<span style='background:#fee2e2;color:#991b1b;padding:2px 7px;border-radius:4px;font-weight:700;'>FAIL</span>"
            )
            m = dm.scalars
            bwd = f"{m['bwd_max']:.2e}" if "bwd_max" in m else "—"
            fwd_key = "fwd_max" if "fwd_max" in m else ("real_fwd_max" if "real_fwd_max" in m else "")
            fwd = f"{m[fwd_key]:.2e}" if fwd_key else "—"
            mis = int(m.get("nreal_mismatch_count", 0))
            ds_rows.append(
                f"<tr>"
                f"<td><code>{html.escape(sname)}</code></td>"
                f"<td><code>{html.escape(dm.dataset_id)}</code></td>"
                f"<td style='text-align:right;'>{dm.count}</td>"
                f"<td style='text-align:center;'>{pill}</td>"
                f"<td style='text-align:right;'>{hang_cnt}</td>"
                f"<td style='text-align:right;'>{mis}</td>"
                f"<td style='text-align:right;'><code>{bwd}</code></td>"
                f"<td style='text-align:right;'><code>{fwd}</code></td>"
                f"</tr>"
            )

    summary_block = (
        "<div style='background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:14px;'>"
        f"<h3 style='margin:0 0 10px 0;'>{html.escape(title)}</h3>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.86rem;'>"
        "<thead><tr style='background:#f8fafc;border-bottom:1px solid #e2e8f0;text-align:left;'>"
        "<th style='padding:6px 8px;'>Solver</th><th style='padding:6px 8px;'>Dataset</th>"
        "<th style='padding:6px 8px;text-align:right;'>Polys</th><th style='padding:6px 8px;text-align:center;'>Status</th>"
        "<th style='padding:6px 8px;text-align:right;'>Hangs</th><th style='padding:6px 8px;text-align:right;'>nreal mis</th>"
        "<th style='padding:6px 8px;text-align:right;'>bwd_max</th><th style='padding:6px 8px;text-align:right;'>fwd_max</th>"
        "</tr></thead>"
        f"<tbody>{''.join(ds_rows)}</tbody></table></div>"
    )
    _ = snap  # kept available for callers who want full HTML export via render_html_dashboard
    return f"<div style='font-family:system-ui,-apple-system,sans-serif;'>{triage_block}{summary_block}</div>"


def show_troubleshooting_dashboard(
    report: Union[BenchmarkReport, SolverReport],
    *,
    title: str = "polybench Interactive Troubleshooting Dashboard",
    timeout_cases: Optional[Dict[str, Sequence[str]]] = None,
    env: Optional[RunEnvironment] = None,
) -> None:
    """Display the inline troubleshooting dashboard inside Jupyter/Colab."""
    _display_html(
        render_troubleshooting_html(report, title=title, timeout_cases=timeout_cases, env=env)
    )


def find_case_index(ds: LoadedDataset, case_id_or_idx: Union[int, str]) -> int:
    """Resolve an integer index, full `case_id`, or `local_id` to its polynomial index in `ds`."""
    if isinstance(case_id_or_idx, int):
        return case_id_or_idx
    for i, (cid, lid) in enumerate(zip(ds.case_ids, ds.local_ids)):
        if cid == case_id_or_idx or lid == case_id_or_idx:
            return i
    raise KeyError(f"Case {case_id_or_idx!r} not found in dataset {ds.dataset_id!r}.")


def inspect_case_summary(
    ds: LoadedDataset,
    case_id_or_idx: Union[int, str],
    *,
    solver_roots: Optional[Sequence[complex]] = None,
    solver_nreal: Optional[int] = None,
    solver_name: str = "solver",
    timed_out: bool = False,
) -> Dict[str, Any]:
    """Compute a structured diagnostic summary for a single polynomial case."""
    idx = find_case_index(ds, case_id_or_idx)
    coeffs = np.asarray(ds.coeffs_f64[idx])
    r0, r1 = int(ds.poly_root_index[idx]), int(ds.poly_root_index[idx + 1])
    ref_dd = ds.oracle_roots_dd[r0:r1]
    oracle_roots = [complex(float(row[0] + row[1]), float(row[2] + row[3])) for row in ref_dd]
    oracle_real = sorted(
        z.real for z in oracle_roots if abs(z.imag) <= 1e-12 * max(1.0, abs(z))
    )
    info: Dict[str, Any] = {
        "case_id": ds.case_ids[idx],
        "coeff_hash": f"{ds.records[idx].coeff_hash:016x}",
        "degree": int(ds.records[idx].degree),
        "coeffs_asc": coeffs.tolist(),
        "exact_nreal": int(ds.records[idx].exact_nreal),
        "oracle_roots": oracle_roots,
        "oracle_real_roots": oracle_real,
        "solver_name": solver_name,
        "timed_out": timed_out,
    }
    if solver_roots is not None and not timed_out:
        z_sol = np.asarray(solver_roots, dtype=np.complex128)
        info["solver_roots"] = [complex(z) for z in z_sol]
        info["solver_nreal"] = solver_nreal
        if len(z_sol) == len(oracle_roots) and np.all(np.isfinite(z_sol)):
            fwd, _ = exact_min_bottleneck_match(z_sol, ref_dd, pure_relative=False)
            bwd = poly_bwd_err_max(coeffs, z_sol)
            info["fwd_err"] = float(fwd)
            info["bwd_err"] = float(bwd)
    return info


def plot_case_diagnostics(
    ds: LoadedDataset,
    case_id_or_idx: Union[int, str],
    *,
    solver_roots: Optional[Sequence[complex]] = None,
    solver_nreal: Optional[int] = None,
    solver_name: str = "solver",
    timed_out: bool = False,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Plot side-by-side (1) complex root plane and (2) real-axis P(x) curve for visual debugging.

    Uses signed `asinh(P(x) / scale)` on the y-axis so tangent double roots (like `biquad_zero_d`)
    and extreme-scale curves remain readable across orders of magnitude.
    """
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    info = inspect_case_summary(
        ds, case_id_or_idx,
        solver_roots=solver_roots, solver_nreal=solver_nreal,
        solver_name=solver_name, timed_out=timed_out,
    )
    ora = np.asarray(info["oracle_roots"], dtype=np.complex128)
    coeffs = np.asarray(info["coeffs_asc"])
    is_real_poly = not ds.header.is_complex_coeffs

    fig, axes = plt.subplots(1, 2 if is_real_poly else 1, figsize=(11.5 if is_real_poly else 6.0, 4.4))
    ax0 = axes[0] if is_real_poly else axes

    # Panel 1: Complex root plane
    ax0.axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
    ax0.axvline(0.0, color="#94a3b8", lw=0.8, ls="--")
    ax0.scatter(ora.real, ora.imag, s=90, facecolors="none", edgecolors="#2563eb", linewidths=2.0, label="256-bit Oracle", zorder=4)

    if timed_out:
        ax0.text(0.5, 0.5, f"{solver_name}\nHANG / TIMEOUT", transform=ax0.transAxes,
                 ha="center", va="center", fontsize=12, fontweight="bold", color="#991b1b",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#fee2e2", edgecolor="#dc2626"))
    elif solver_roots is not None:
        z_sol = np.asarray(solver_roots, dtype=np.complex128)
        if solver_nreal is not None and solver_nreal >= 0:
            z_plot = z_sol[:solver_nreal]
        else:
            z_plot = z_sol[np.isfinite(z_sol)]
        if len(z_plot) > 0:
            ax0.scatter(z_plot.real, z_plot.imag, s=60, marker="x", color="#dc2626", linewidths=2.0, label=solver_name, zorder=5)

    title_extra = " [HANG]" if timed_out else (
        f" | nreal: oracle={info['exact_nreal']} vs got={solver_nreal}" if solver_nreal is not None else ""
    )
    ax0.set_title(f"Complex Plane: {info['case_id']}{title_extra}", fontsize=10)
    ax0.set_xlabel("Re(z)")
    ax0.set_ylabel("Im(z)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="best", fontsize=8.5)

    # Panel 2: Real-axis P(x) curve (great for visualizing missed tangent / double real roots!)
    if is_real_poly:
        ax1 = axes[1]
        ora_r = np.asarray(info["oracle_real_roots"], dtype=np.float64)
        if len(ora_r) > 0:
            lo, hi = float(np.min(ora_r)), float(np.max(ora_r))
            span = max(hi - lo, max(abs(lo), abs(hi), 1.0) * 0.4)
            xs = np.linspace(lo - 0.35 * span, hi + 0.35 * span, 600)
        else:
            r_scale = max(1.0, float(np.max(np.abs(ora)))) if len(ora) else 2.0
            xs = np.linspace(-1.5 * r_scale, 1.5 * r_scale, 600)

        # Evaluate P(x) safely in float64 using Horner after coefficient max-norm scaling
        c_desc = np.asarray(coeffs[::-1], dtype=np.float64)
        c_max = float(np.max(np.abs(c_desc))) if len(c_desc) else 1.0
        if c_max > 0.0 and math.isfinite(c_max):
            c_desc = c_desc / c_max
        with np.errstate(over="ignore", invalid="ignore"):
            ys = np.zeros_like(xs)
            for ck in c_desc:
                ys = ys * xs + ck
            finite_y = ys[np.isfinite(ys)]
            y_scale = float(np.median(np.abs(finite_y))) if len(finite_y) else 1.0
            if y_scale <= 0.0 or not math.isfinite(y_scale):
                y_scale = 1.0
            ys_plot = np.arcsinh(np.clip(ys / y_scale, -1e12, 1e12))

        ax1.axhline(0.0, color="#64748b", lw=1.0, ls="--")
        ax1.plot(xs, ys_plot, color="#0f172a", lw=1.6, label="asinh(P(x) / scale)")
        if len(ora_r) > 0:
            ax1.scatter(ora_r, np.zeros_like(ora_r), s=95, facecolors="none", edgecolors="#2563eb", linewidths=2.0, label="Oracle real roots", zorder=4)
        if (not timed_out) and (solver_roots is not None):
            z_sol = np.asarray(solver_roots, dtype=np.complex128)
            nr = solver_nreal if (solver_nreal is not None and solver_nreal >= 0) else len(z_sol)
            got_r = [float(z.real) for z in z_sol[:nr] if np.isfinite(z) and abs(z.imag) <= 1e-10 * max(1.0, abs(z))]
            if got_r:
                ax1.scatter(got_r, np.zeros(len(got_r)), s=65, marker="x", color="#dc2626", linewidths=2.0, label=f"{solver_name} real roots", zorder=5)
        ax1.set_title("Real-Axis Profile y = asinh(P(x) / scale)", fontsize=10)
        ax1.set_xlabel("x (real)")
        ax1.set_ylabel("asinh(P(x) / scale)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig
