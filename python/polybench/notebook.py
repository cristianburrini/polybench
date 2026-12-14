# SPDX-License-Identifier: MIT
"""Interactive Jupyter / Google Colab troubleshooting dashboard & diagnostic plotter for polybench.

Provides a 2-level interactive drilldown dashboard:
  Dataset Summary Table -> Per-Dataset Test Case Table (filterable) -> Per-Case Inspector
  (exact ascending coefficients, copyable C++/Python repro, expected 256-bit oracle vs solver
  roots, and inline vector SVG complex-plane + real-axis P(x) diagnostic plots).

Gracefully degrades when IPython or matplotlib are absent (usable interactively in
Jupyter/Colab, statically in GitHub notebook previews, and headlessly in CI/nbclient).
"""

from __future__ import annotations

import html
import math
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .adapters_generic import load_registry
from .dashboard import RunEnvironment, summarize_report_to_snapshot
from .evaluators import CaseResult, exact_min_bottleneck_match, poly_bwd_err_max
from .format import LoadedDataset
from .issue_report import IssueBundleRunResult
from .runner import BenchmarkReport, SolverReport


def _display_html(markup: str) -> None:
    """Display HTML inline when running inside IPython/Jupyter."""
    try:
        from IPython.display import HTML, display  # type: ignore[import-not-found]

        display(HTML(markup))
    except Exception:
        pass


def render_solver_registry_html(registry_path: Optional[Union[str, Path]] = None) -> str:
    """Render a neutral, alphabetical HTML table of all solvers in `adapters/registry.json`."""
    entries = load_registry(registry_path)
    rows = []
    for e in entries:
        caps = ", ".join(f"<code>{html.escape(c)}</code>" for c in e.get("capabilities", []))
        web = e.get("website", "")
        dl = e.get("download_url", "")
        name_cell = (
            f'<a href="{html.escape(web)}" target="_blank" rel="noopener"><strong>{html.escape(e["name"])}</strong></a>'
            if web
            else f'<strong>{html.escape(e["name"])}</strong>'
        )
        dl_cell = f'<a href="{html.escape(dl)}" target="_blank" rel="noopener">Download</a>' if dl else "—"
        inst = f'<code>{html.escape(e["install_cmd"])}</code>' if e.get("install_cmd") else "—"
        rows.append(
            f"<tr style='border-bottom:1px solid #e2e8f0;'>"
            f"<td style='padding:6px 8px;'><code>{html.escape(e['id'])}</code></td>"
            f"<td style='padding:6px 8px;'>{name_cell}</td>"
            f"<td style='padding:6px 8px;'>{html.escape(e.get('language', ''))}</td>"
            f"<td style='padding:6px 8px;'>{html.escape(e.get('license', ''))}</td>"
            f"<td style='padding:6px 8px;'>{caps}</td>"
            f"<td style='padding:6px 8px;'>{dl_cell} / {inst}</td>"
            f"</tr>"
        )
    return (
        "<div style='font-family:system-ui,-apple-system,sans-serif;background:#fff;color:#0f172a;"
        "border:1px solid #e2e8f0;border-radius:10px;padding:14px;overflow-x:auto;'>"
        "<h3 style='margin:0 0 8px 0;color:#0f172a;'>polybench Solver Registry</h3>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.88rem;color:#0f172a;'>"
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


def _fmt_sci(v: Optional[float]) -> str:
    if v is None:
        return "—"
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Inf"
    if v == 0.0:
        return "0.00e+00"
    return f"{v:.2e}"


def _fmt_num(v: Any) -> str:
    if isinstance(v, complex):
        return f"({v.real:.17g}{'+' if v.imag >= 0 else ''}{v.imag:.17g}j)"
    return f"{float(v):.17g}"


def _coeff_scale_ratio(coeffs_asc: Sequence[Any]) -> Optional[float]:
    if not coeffs_asc:
        return None
    lead = abs(coeffs_asc[-1])
    if lead == 0.0 or not math.isfinite(lead):
        return None
    mx = max(abs(c) for c in coeffs_asc)
    return float(mx / lead) if math.isfinite(mx) else None


def _cluster_points(pts: Sequence[Tuple[float, float]], tol: float) -> List[Tuple[float, float, int]]:
    """Group coincident roots (e.g. double/quadruple roots) to display multiplicity badges."""
    clusters: List[Tuple[float, float, int]] = []
    for x, y in pts:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        merged = False
        for k, (cx, cy, cnt) in enumerate(clusters):
            if math.hypot(x - cx, y - cy) <= tol:
                clusters[k] = ((cx * cnt + x) / (cnt + 1), (cy * cnt + y) / (cnt + 1), cnt + 1)
                merged = True
                break
        if not merged:
            clusters.append((x, y, 1))
    return clusters


def render_case_diagnostics_svg(
    case: CaseResult,
    *,
    solver_name: str = "solver",
) -> str:
    """Render a lightweight, crisp side-by-side inline SVG diagnostic plot for a single case:
      1) Complex Root Plane (256-bit oracle circles vs solver X markers / HANG banner)
      2) Real-Axis Profile y = asinh(P(x) / scale) for real-coefficient polynomials.
    """
    is_real_poly = not case.is_complex
    W = 760 if is_real_poly else 380
    H = 250
    svg_parts: List[str] = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' "
        f"style='width:100%;max-width:{W}px;height:auto;background:#fff;border:1px solid #e2e8f0;border-radius:8px;display:block;'>"
    ]

    # ---------- Panel 1: Complex Root Plane ----------
    px0, py0, pw, ph = 46, 30, 310, 182
    ora_pts = [(z.real, z.imag) for z in case.oracle_roots if math.isfinite(z.real) and math.isfinite(z.imag)]
    sol_pts: List[Tuple[float, float]] = []
    if not case.timed_out:
        z_sol = case.solver_roots
        if case.solver_nreal is not None and case.solver_nreal >= 0:
            z_plot = z_sol[: case.solver_nreal]
        else:
            z_plot = [z for z in z_sol if math.isfinite(z.real) and math.isfinite(z.imag)]
        sol_pts = [(z.real, z.imag) for z in z_plot if math.isfinite(z.real) and math.isfinite(z.imag)]

    all_x = [p[0] for p in ora_pts] + [p[0] for p in sol_pts]
    all_y = [p[1] for p in ora_pts] + [p[1] for p in sol_pts]
    # Guard bounds against wildly diverged solver roots so oracle stays readable
    if ora_pts:
        ox_lo, ox_hi = min(p[0] for p in ora_pts), max(p[0] for p in ora_pts)
        oy_lo, oy_hi = min(p[1] for p in ora_pts), max(p[1] for p in ora_pts)
        orad = max(1.0, max(abs(ox_lo), abs(ox_hi), abs(oy_lo), abs(oy_hi)))
        sane_sol = [p for p in sol_pts if abs(p[0]) <= 10.0 * orad and abs(p[1]) <= 10.0 * orad]
        xs_b = [p[0] for p in ora_pts] + [p[0] for p in sane_sol]
        ys_b = [p[1] for p in ora_pts] + [p[1] for p in sane_sol]
    else:
        xs_b = all_x or [-1.0, 1.0]
        ys_b = all_y or [-1.0, 1.0]

    xmin, xmax = min(xs_b), max(xs_b)
    ymin, ymax = min(ys_b), max(ys_b)
    xspan = max(xmax - xmin, max(abs(xmin), abs(xmax), 1.0) * 0.4)
    yspan = max(ymax - ymin, max(abs(ymin), abs(ymax), 1.0) * 0.4, xspan * 0.35)
    xmin -= 0.18 * xspan
    xmax += 0.18 * xspan
    ymin -= 0.18 * yspan
    ymax += 0.18 * yspan

    def mx1(x: float) -> float:
        return px0 + (x - xmin) / max(xmax - xmin, 1e-300) * pw

    def my1(y: float) -> float:
        return py0 + ph - (y - ymin) / max(ymax - ymin, 1e-300) * ph

    svg_parts.append(f"<rect x='{px0}' y='{py0}' width='{pw}' height='{ph}' fill='#f8fafc' stroke='#cbd5e1'/>")
    if xmin <= 0.0 <= xmax:
        zx = mx1(0.0)
        svg_parts.append(f"<line x1='{zx:.1f}' y1='{py0}' x2='{zx:.1f}' y2='{py0+ph}' stroke='#cbd5e1' stroke-dasharray='3,3'/>")
    if ymin <= 0.0 <= ymax:
        zy = my1(0.0)
        svg_parts.append(f"<line x1='{px0}' y1='{zy:.1f}' x2='{px0+pw}' y2='{zy:.1f}' stroke='#94a3b8' stroke-dasharray='3,3'/>")

    # Oracle circles with multiplicity annotation
    tol_c = 1e-6 * max(xmax - xmin, ymax - ymin, 1.0)
    for cx, cy, cnt in _cluster_points(ora_pts, tol_c):
        sx, sy = mx1(cx), my1(cy)
        svg_parts.append(f"<circle cx='{sx:.1f}' cy='{sy:.1f}' r='6' fill='none' stroke='#2563eb' stroke-width='2'/>")
        if cnt > 1:
            svg_parts.append(
                f"<text x='{sx+8:.1f}' y='{sy-6:.1f}' font-size='9.5' font-weight='700' fill='#1d4ed8'>×{cnt}</text>"
            )

    if case.timed_out:
        svg_parts.append(
            f"<rect x='{px0+48}' y='{py0+62}' width='{pw-96}' height='54' rx='8' fill='#fee2e2' stroke='#dc2626' stroke-width='1.5'/>"
            f"<text x='{px0+pw/2:.1f}' y='{py0+84}' text-anchor='middle' font-size='11' font-weight='700' fill='#991b1b'>{html.escape(solver_name)}</text>"
            f"<text x='{px0+pw/2:.1f}' y='{py0+102}' text-anchor='middle' font-size='11' font-weight='700' fill='#991b1b'>HANG / TIMEOUT</text>"
        )
    else:
        for sx_v, sy_v in sol_pts:
            if not (xmin <= sx_v <= xmax and ymin <= sy_v <= ymax):
                continue
            sx, sy = mx1(sx_v), my1(sy_v)
            svg_parts.append(
                f"<line x1='{sx-4.5:.1f}' y1='{sy-4.5:.1f}' x2='{sx+4.5:.1f}' y2='{sy+4.5:.1f}' stroke='#dc2626' stroke-width='2'/>"
                f"<line x1='{sx-4.5:.1f}' y1='{sy+4.5:.1f}' x2='{sx+4.5:.1f}' y2='{sy-4.5:.1f}' stroke='#dc2626' stroke-width='2'/>"
            )

    svg_parts.append(
        f"<text x='{px0+pw/2:.1f}' y='18' text-anchor='middle' font-size='11' font-weight='600' fill='#0f172a'>"
        f"Complex Root Plane (○ Oracle vs × {html.escape(solver_name)})</text>"
        f"<text x='{px0}' y='{py0+ph+14}' font-size='9' fill='#475569'>{xmin:.3g}</text>"
        f"<text x='{px0+pw}' y='{py0+ph+14}' text-anchor='end' font-size='9' fill='#475569'>{xmax:.3g}</text>"
        f"<text x='{px0+pw/2:.1f}' y='{py0+ph+26}' text-anchor='middle' font-size='9.5' fill='#334155'>Re(z)</text>"
        f"<text x='{px0-5}' y='{py0+9}' text-anchor='end' font-size='9' fill='#475569'>{ymax:.2g}</text>"
        f"<text x='{px0-5}' y='{py0+ph}' text-anchor='end' font-size='9' fill='#475569'>{ymin:.2g}</text>"
    )

    # ---------- Panel 2: Real-Axis Profile y = asinh(P(x) / scale) ----------
    if is_real_poly:
        qx0, qy0, qw, qh = 418, 30, 322, 182
        ora_r = np.asarray(case.oracle_real_roots, dtype=np.float64)
        if len(ora_r) > 0:
            rlo, rhi = float(np.min(ora_r)), float(np.max(ora_r))
            rspan = max(rhi - rlo, max(abs(rlo), abs(rhi), 1.0) * 0.4)
            xs = np.linspace(rlo - 0.35 * rspan, rhi + 0.35 * rspan, 110)
        else:
            r_scale = max(1.0, max((abs(z) for z in case.oracle_roots), default=2.0))
            xs = np.linspace(-1.5 * r_scale, 1.5 * r_scale, 110)

        c_desc = np.asarray(case.coeffs_asc[::-1], dtype=np.float64)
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

        x2min, x2max = float(xs[0]), float(xs[-1])
        f_yp = ys_plot[np.isfinite(ys_plot)]
        y2min = min(float(np.min(f_yp)), -0.5) if len(f_yp) else -1.0
        y2max = max(float(np.max(f_yp)), 0.5) if len(f_yp) else 1.0
        ypad = 0.12 * max(y2max - y2min, 1.0)
        y2min -= ypad
        y2max += ypad

        def mx2(x: float) -> float:
            return qx0 + (x - x2min) / max(x2max - x2min, 1e-300) * qw

        def my2(y: float) -> float:
            return qy0 + qh - (y - y2min) / max(y2max - y2min, 1e-300) * qh

        svg_parts.append(f"<rect x='{qx0}' y='{qy0}' width='{qw}' height='{qh}' fill='#f8fafc' stroke='#cbd5e1'/>")
        zy2 = my2(0.0)
        svg_parts.append(f"<line x1='{qx0}' y1='{zy2:.1f}' x2='{qx0+qw}' y2='{zy2:.1f}' stroke='#64748b' stroke-dasharray='4,3'/>")

        poly_pts = [
            f"{mx2(float(xv)):.1f},{my2(float(yv)):.1f}"
            for xv, yv in zip(xs, ys_plot)
            if math.isfinite(float(yv))
        ]
        if len(poly_pts) >= 2:
            svg_parts.append(
                f"<polyline fill='none' stroke='#0f172a' stroke-width='1.7' points='{' '.join(poly_pts)}'/>"
            )

        # Oracle real roots on y = 0
        rtol = 1e-6 * max(x2max - x2min, 1.0)
        for rx, _, cnt in _cluster_points([(float(v), 0.0) for v in ora_r], rtol):
            sx = mx2(rx)
            svg_parts.append(f"<circle cx='{sx:.1f}' cy='{zy2:.1f}' r='6' fill='none' stroke='#2563eb' stroke-width='2'/>")
            if cnt > 1:
                svg_parts.append(
                    f"<text x='{sx+7:.1f}' y='{zy2-7:.1f}' font-size='9.5' font-weight='700' fill='#1d4ed8'>×{cnt}</text>"
                )

        if not case.timed_out:
            nr = case.solver_nreal if (case.solver_nreal is not None and case.solver_nreal >= 0) else len(case.solver_roots)
            got_r = [
                float(z.real)
                for z in case.solver_roots[:nr]
                if math.isfinite(z.real) and math.isfinite(z.imag) and abs(z.imag) <= 1e-10 * max(1.0, abs(z))
            ]
            for gr in got_r:
                if x2min <= gr <= x2max:
                    sx = mx2(gr)
                    svg_parts.append(
                        f"<line x1='{sx-4.5:.1f}' y1='{zy2-4.5:.1f}' x2='{sx+4.5:.1f}' y2='{zy2+4.5:.1f}' stroke='#dc2626' stroke-width='2'/>"
                        f"<line x1='{sx-4.5:.1f}' y1='{zy2+4.5:.1f}' x2='{sx+4.5:.1f}' y2='{zy2-4.5:.1f}' stroke='#dc2626' stroke-width='2'/>"
                    )

        svg_parts.append(
            f"<text x='{qx0+qw/2:.1f}' y='18' text-anchor='middle' font-size='11' font-weight='600' fill='#0f172a'>"
            f"Real-Axis Profile y = asinh(P(x) / scale)</text>"
            f"<text x='{qx0}' y='{qy0+qh+14}' font-size='9' fill='#475569'>{x2min:.3g}</text>"
            f"<text x='{qx0+qw}' y='{qy0+qh+14}' text-anchor='end' font-size='9' fill='#475569'>{x2max:.3g}</text>"
            f"<text x='{qx0+qw/2:.1f}' y='{qy0+qh+26}' text-anchor='middle' font-size='9.5' fill='#334155'>x (real)</text>"
            f"<text x='{qx0-5}' y='{qy0+9}' text-anchor='end' font-size='9' fill='#475569'>{y2max:.2g}</text>"
            f"<text x='{qx0-5}' y='{qy0+qh}' text-anchor='end' font-size='9' fill='#475569'>{y2min:.2g}</text>"
        )

    svg_parts.append("</svg>")
    return "".join(svg_parts)


def _status_pill(status: str) -> str:
    if status == "HANG":
        return "<span style='background:#991b1b;color:#fff;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;'>HANG / TIMEOUT</span>"
    if status == "NREAL_MISMATCH":
        return "<span style='background:#d97706;color:#fff;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;'>nreal MISMATCH</span>"
    if status == "ACCURACY_FAIL":
        return "<span style='background:#dc2626;color:#fff;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;'>ACCURACY FAIL</span>"
    return "<span style='background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;'>PASS</span>"


def _render_case_inspector_body(
    case: CaseResult,
    *,
    dataset_id: str,
    solver_name: str,
    include_svg: bool,
) -> str:
    """Render the expanded Level-2 Inspector Card for a single test case."""
    scale = _coeff_scale_ratio(case.coeffs_asc)
    scale_str = f"{scale:.2e}" if scale is not None else "—"
    nr_str = f"{case.solver_nreal} / {case.exact_nreal}" if case.solver_nreal is not None else f"— / {case.exact_nreal}"

    reasons_html = ""
    if case.reasons:
        items = "".join(f"<li>{html.escape(r)}</li>" for r in case.reasons)
        reasons_html = (
            "<div style='background:#fef2f2;border:1px solid #fecaca;border-radius:6px;padding:8px 10px;margin:8px 0;color:#991b1b;font-size:0.82rem;'>"
            f"<strong>Diagnostic Notes:</strong><ul style='margin:4px 0 0 18px;padding:0;'>{items}</ul></div>"
        )

    # Exact ascending coefficients + copyable C++ & Python snippets
    if case.is_complex:
        coeff_list_str = ", ".join(_fmt_num(c) for c in case.coeffs_asc)
        cpp_decl = (
            f"// {case.case_id} (complex ascending c[0..{case.degree}])\n"
            f"const std::complex<double> c[{case.degree + 1}] = {{"
            + ", ".join(f"{{{c.real:.17g}, {c.imag:.17g}}}" for c in case.coeffs_asc)
            + "};"
        )
        py_decl = f"c_asc = np.array([{coeff_list_str}], dtype=np.complex128)"
    else:
        coeff_list_str = ", ".join(f"{float(c):.17g}" for c in case.coeffs_asc)
        cpp_decl = (
            f"// {case.case_id} (ascending: c[0] + c[1]*x + ... + c[{case.degree}]*x^{case.degree})\n"
            f"const double c[{case.degree + 1}] = {{{coeff_list_str}}};"
        )
        py_decl = f"c_asc = np.array([{coeff_list_str}], dtype=np.float64)"

    plot_snippet = (
        f"pb.notebook.plot_case_diagnostics(ds_map[{dataset_id!r}], {case.local_id!r}, "
        f"solver_name={solver_name!r})"
    )

    # Expected 256-bit Oracle vs Solver roots table
    n_rows = max(len(case.oracle_roots), len(case.solver_roots))
    root_rows: List[str] = []
    for k in range(n_rows):
        if k < len(case.oracle_roots):
            oz = case.oracle_roots[k]
            is_r = abs(oz.imag) <= 1e-12 * max(1.0, abs(oz))
            ora_cell = (
                f"<code>{oz.real:.15g}</code> <span style='color:#2563eb;font-size:0.74rem;'>(real)</span>"
                if is_r
                else f"<code>{oz.real:.10g} {'+' if oz.imag >= 0 else '-'} {abs(oz.imag):.10g}i</code>"
            )
        else:
            ora_cell = "—"

        if case.timed_out:
            sol_cell = "<span style='color:#991b1b;font-weight:600;'>HANG / TIMEOUT</span>" if k == 0 else "—"
        elif k < len(case.solver_roots):
            if case.solver_nreal is not None and k >= max(0, case.solver_nreal):
                sol_cell = "<span style='color:#94a3b8;'>— (real-only unused slot)</span>"
            else:
                sz = case.solver_roots[k]
                if not (math.isfinite(sz.real) and math.isfinite(sz.imag)):
                    sol_cell = "<span style='color:#dc2626;font-weight:600;'>NaN / Inf</span>"
                elif abs(sz.imag) <= 1e-12 * max(1.0, abs(sz)):
                    sol_cell = f"<code>{sz.real:.15g}</code>"
                else:
                    sol_cell = f"<code>{sz.real:.10g} {'+' if sz.imag >= 0 else '-'} {abs(sz.imag):.10g}i</code>"
        else:
            sol_cell = "—"

        root_rows.append(
            f"<tr style='border-bottom:1px solid #f1f5f9;'>"
            f"<td style='padding:3px 6px;color:#64748b;'>{k}</td>"
            f"<td style='padding:3px 6px;'>{ora_cell}</td>"
            f"<td style='padding:3px 6px;'>{sol_cell}</td>"
            f"</tr>"
        )

    svg_block = (
        f"<div style='margin:10px 0;'>{render_case_diagnostics_svg(case, solver_name=solver_name)}</div>"
        if include_svg
        else (
            "<div style='background:#f8fafc;border:1px dashed #cbd5e1;border-radius:6px;padding:8px 10px;margin:8px 0;font-size:0.80rem;color:#475569;'>"
            f"Inline SVG capped for large dataset; render high-DPI matplotlib figure via: <code>{html.escape(plot_snippet)}</code>"
            "</div>"
        )
    )

    return (
        "<div style='background:#ffffff;border-top:1px solid #e2e8f0;padding:12px 14px;color:#0f172a;'>"
        "<div style='display:flex;flex-wrap:wrap;gap:14px;font-size:0.80rem;color:#334155;margin-bottom:6px;'>"
        f"<span><strong>case_id:</strong> <code>{html.escape(case.case_id)}</code></span>"
        f"<span><strong>hash:</strong> <code>{html.escape(case.coeff_hash)}</code></span>"
        f"<span><strong>deg:</strong> {case.degree}</span>"
        f"<span><strong>max|c_k/c_D|:</strong> <code>{scale_str}</code></span>"
        f"<span><strong>nreal (got/ora):</strong> <code>{html.escape(nr_str)}</code></span>"
        f"<span><strong>bwd_err:</strong> <code>{_fmt_sci(case.bwd_err)}</code></span>"
        f"<span><strong>fwd_err:</strong> <code>{_fmt_sci(case.fwd_err)}</code></span>"
        "</div>"
        f"{reasons_html}"
        f"{svg_block}"
        "<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:12px;margin-top:8px;'>"
        "<div style='background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:10px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;'>"
        "<strong style='font-size:0.82rem;color:#0f172a;'>Coefficients &amp; Minimal Repro</strong>"
        "<button type='button' class='pb-copy-btn' style='font-size:0.74rem;padding:2px 8px;border:1px solid #cbd5e1;background:#fff;border-radius:4px;cursor:pointer;color:#0f172a;'>Copy C++</button>"
        "</div>"
        f"<pre class='pb-cpp-snip' style='margin:0 0 6px 0;padding:7px;background:#0f172a;color:#e2e8f0;border-radius:6px;font-size:0.75rem;overflow-x:auto;white-space:pre-wrap;'>{html.escape(cpp_decl)}</pre>"
        f"<pre style='margin:0 0 6px 0;padding:6px;background:#f1f5f9;color:#0f172a;border-radius:6px;font-size:0.74rem;overflow-x:auto;white-space:pre-wrap;'>{html.escape(py_decl)}</pre>"
        f"<div style='font-size:0.74rem;color:#475569;'>Matplotlib inspector: <code>{html.escape(plot_snippet)}</code></div>"
        "</div>"
        "<div style='background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:10px;'>"
        "<strong style='font-size:0.82rem;color:#0f172a;display:block;margin-bottom:6px;'>Expected 256-bit Oracle Roots vs Solver Output</strong>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.78rem;'>"
        "<thead><tr style='border-bottom:1px solid #cbd5e1;text-align:left;color:#475569;'>"
        "<th style='padding:3px 6px;'>#</th><th style='padding:3px 6px;'>256-bit Oracle</th>"
        f"<th style='padding:3px 6px;'>{html.escape(solver_name)}</th></tr></thead>"
        f"<tbody>{''.join(root_rows)}</tbody></table>"
        "</div>"
        "</div>"
        "</div>"
    )


def render_troubleshooting_html(
    report: Union[BenchmarkReport, SolverReport],
    *,
    title: str = "polybench Interactive Troubleshooting Dashboard",
    timeout_cases: Optional[Dict[str, Sequence[str]]] = None,
    env: Optional[RunEnvironment] = None,
    max_inline_plots_per_dataset: int = 64,
) -> str:
    """Render an inline HTML troubleshooting dashboard with 2-level interactive drilldown:
      1. Click any dataset row to inspect all its test cases (filterable by status & search).
      2. Click any test case row to inspect exact ascending coefficients, copyable C++/Python
         repro, expected 256-bit oracle vs solver roots, and inline SVG diagnostic plots.
    """
    if isinstance(report, SolverReport):
        brep = BenchmarkReport(seed=0, mode="full", solvers=[report])
    else:
        brep = report

    env_obj = env or RunEnvironment(entry_point="jupyter-workbench", hw_tier="ci-regression-only")
    _ = summarize_report_to_snapshot(brep.to_dict(), env_obj)
    timeout_map = {k: set(v) for k, v in (timeout_cases or {}).items()}
    root_id = f"pb_dash_{uuid.uuid4().hex[:8]}"

    # Map (solver_name, dataset_id) -> panel_id and (solver_name, case_id) -> (panel_id, case_dom_id)
    panel_id_map: Dict[Tuple[str, str], str] = {}
    case_dom_map: Dict[Tuple[str, str], Tuple[str, str]] = {}
    panel_blocks: List[str] = []
    panel_idx = 0
    first_failing_panel_opened = False

    # Build per-dataset drilldown panels first so triage & summary rows can link directly to them
    for sr in brep.solvers:
        sname = sr.metadata.name
        tset = timeout_map.get(sname, set())
        for dm in sr.datasets:
            if dm.skipped or not dm.case_results:
                continue
            pid = f"{root_id}_ds_{panel_idx}"
            panel_idx += 1
            panel_id_map[(sname, dm.dataset_id)] = pid

            n_total = len(dm.case_results)
            n_hang = 0
            n_fail = 0
            case_blocks: List[str] = []
            plot_budget = max_inline_plots_per_dataset

            # Count failures/hangs first and allocate SVG plot budget (always plot all failing/hanging first!)
            for c in dm.case_results:
                is_hang = c.timed_out or (c.case_id in tset)
                st = "HANG" if is_hang else c.status
                if is_hang:
                    n_hang += 1
                if st != "PASS":
                    n_fail += 1
            pass_plot_budget = max(0, plot_budget - n_fail)

            for c_idx, c in enumerate(dm.case_results):
                cdid = f"{pid}_c_{c_idx}"
                case_dom_map[(sname, c.case_id)] = (pid, cdid)
                is_hang = c.timed_out or (c.case_id in tset)
                eff_status = "HANG" if is_hang else c.status
                is_pass = eff_status == "PASS"

                if not is_pass:
                    include_svg = True
                elif pass_plot_budget > 0:
                    include_svg = True
                    pass_plot_budget -= 1
                else:
                    include_svg = False

                case_for_render = (
                    CaseResult(
                        case_id=c.case_id,
                        local_id=c.local_id,
                        coeff_hash=c.coeff_hash,
                        degree=c.degree,
                        is_complex=c.is_complex,
                        coeffs_asc=c.coeffs_asc,
                        oracle_roots=c.oracle_roots,
                        oracle_real_roots=c.oracle_real_roots,
                        exact_nreal=c.exact_nreal,
                        solver_roots=c.solver_roots,
                        solver_nreal=-1 if is_hang else c.solver_nreal,
                        fwd_err=None if is_hang else c.fwd_err,
                        bwd_err=None if is_hang else c.bwd_err,
                        timed_out=is_hang,
                        status=eff_status,
                        reasons=c.reasons or (["Exceeded per-case timeout (killed cleanly by harness)"] if is_hang else []),
                    )
                    if (is_hang and not c.timed_out)
                    else c
                )

                nr_disp = (
                    f"{case_for_render.solver_nreal} / {case_for_render.exact_nreal}"
                    if case_for_render.solver_nreal is not None
                    else f"— / {case_for_render.exact_nreal}"
                )
                row_bg = "#fef2f2" if eff_status == "HANG" else ("#fffbeb" if not is_pass else "#ffffff")
                hang_cell = "<strong style='color:#991b1b;'>YES</strong>" if is_hang else "<span style='color:#94a3b8;'>—</span>"
                inspector_body = _render_case_inspector_body(
                    case_for_render,
                    dataset_id=dm.dataset_id,
                    solver_name=sname,
                    include_svg=include_svg,
                )

                case_blocks.append(
                    f"<details id='{cdid}' class='pb-case' data-status='{'pass' if is_pass else 'fail'}' "
                    f"data-cid='{html.escape(c.case_id.lower())}' "
                    f"style='border-bottom:1px solid #e2e8f0;background:{row_bg};'>"
                    "<summary class='pb-case-sum' style='display:grid;"
                    "grid-template-columns:2.2fr 1.15fr 0.55fr 0.9fr 0.9fr 0.9fr 0.85fr;"
                    "gap:6px;align-items:center;padding:7px 10px;cursor:pointer;font-size:0.82rem;list-style:none;'>"
                    f"<span style='font-weight:600;color:#0f172a;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;' title='{html.escape(c.case_id)}'>"
                    f"<span class='pb-chev' style='display:inline-block;width:14px;color:#64748b;'>▸</span><code>{html.escape(c.local_id)}</code></span>"
                    f"<span>{_status_pill(eff_status)}</span>"
                    f"<span style='text-align:center;'>{hang_cell}</span>"
                    f"<span style='text-align:right;'><code>{html.escape(nr_disp)}</code></span>"
                    f"<span style='text-align:right;'><code>{_fmt_sci(case_for_render.bwd_err)}</code></span>"
                    f"<span style='text-align:right;'><code>{_fmt_sci(case_for_render.fwd_err)}</code></span>"
                    "<span style='text-align:right;color:#2563eb;font-weight:600;font-size:0.76rem;'>Inspect &amp; Plot</span>"
                    "</summary>"
                    f"{inspector_body}"
                    "</details>"
                )

            open_attr = ""
            if n_fail > 0 and not first_failing_panel_opened:
                open_attr = " open"
                first_failing_panel_opened = True

            n_pass = n_total - n_fail
            panel_pill = (
                "<span style='background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.76rem;'>PASS</span>"
                if (dm.passed and n_hang == 0 and n_fail == 0)
                else "<span style='background:#fee2e2;color:#991b1b;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.76rem;'>FAIL</span>"
            )
            trunc_note = (
                f" <span style='color:#64748b;font-weight:400;font-size:0.78rem;'>(showing {n_total} of {dm.count} cases; all failures retained)</span>"
                if n_total < dm.count
                else ""
            )

            panel_blocks.append(
                f"<details id='{pid}' class='pb-ds-panel'{open_attr} "
                "style='background:#fff;border:1px solid #cbd5e1;border-radius:10px;margin-top:12px;overflow:hidden;'>"
                "<summary style='padding:10px 14px;background:#f8fafc;cursor:pointer;display:flex;flex-wrap:wrap;"
                "align-items:center;justify-content:space-between;gap:10px;border-bottom:1px solid #e2e8f0;font-size:0.88rem;color:#0f172a;'>"
                f"<span><strong>Drilldown:</strong> <code>{html.escape(sname)}</code> · <code>{html.escape(dm.dataset_id)}</code> "
                f"{panel_pill} <span style='color:#475569;font-size:0.80rem;margin-left:6px;'>{n_total} cases · {n_fail} fail · {n_hang} hang</span>{trunc_note}</span>"
                "<span style='color:#2563eb;font-size:0.78rem;font-weight:600;'>Click to toggle test cases ▾</span>"
                "</summary>"
                "<div style='padding:10px 12px;background:#fff;'>"
                "<div class='pb-toolbar' style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px;'>"
                f"<button type='button' class='pb-flt pb-flt-active' data-panel='{pid}' data-mode='all'>All ({n_total})</button>"
                f"<button type='button' class='pb-flt' data-panel='{pid}' data-mode='fail'>Failures &amp; Hangs ({n_fail})</button>"
                f"<button type='button' class='pb-flt' data-panel='{pid}' data-mode='pass'>Passed ({n_pass})</button>"
                f"<input type='search' class='pb-search' data-panel='{pid}' placeholder='Filter case_id...' "
                "style='margin-left:auto;padding:4px 8px;border:1px solid #cbd5e1;border-radius:6px;font-size:0.80rem;min-width:180px;color:#0f172a;background:#fff;'/>"
                f"<button type='button' class='pb-exp-fail' data-panel='{pid}' "
                "style='padding:4px 8px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;cursor:pointer;font-size:0.76rem;color:#0f172a;'>Expand Failures</button>"
                f"<button type='button' class='pb-col-all' data-panel='{pid}' "
                "style='padding:4px 8px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;cursor:pointer;font-size:0.76rem;color:#0f172a;'>Collapse All</button>"
                "</div>"
                "<div style='border:1px solid #e2e8f0;border-radius:8px;overflow:hidden;'>"
                "<div style='display:grid;grid-template-columns:2.2fr 1.15fr 0.55fr 0.9fr 0.9fr 0.9fr 0.85fr;"
                "gap:6px;padding:7px 10px;background:#f1f5f9;border-bottom:1px solid #cbd5e1;font-size:0.78rem;font-weight:700;color:#334155;'>"
                "<span>Test Case ID (click row to inspect)</span><span>Status</span><span style='text-align:center;'>Hang</span>"
                "<span style='text-align:right;'>nreal (got/ora)</span><span style='text-align:right;'>bwd_err</span>"
                "<span style='text-align:right;'>fwd_err</span><span style='text-align:right;'>Diagnostics</span>"
                "</div>"
                f"<div class='pb-case-list'>{''.join(case_blocks)}</div>"
                "</div>"
                "</div>"
                "</details>"
            )

    # Build crisp per-failure & timeout triage rows (with 1-click jump to case inspector!)
    triage_rows: List[str] = []
    for sr in brep.solvers:
        sname = sr.metadata.name
        tset = timeout_map.get(sname, set())
        # Also include any timed_out cases captured in case_results
        for dm in sr.datasets:
            for c in dm.case_results:
                if c.timed_out:
                    tset.add(c.case_id)
        seen_cids: set[str] = set()
        for cid in sorted(tset):
            seen_cids.add(cid)
            jump = case_dom_map.get((sname, cid))
            cid_cell = (
                f"<button type='button' class='pb-jump-case' data-panel='{jump[0]}' data-case='{jump[1]}' "
                "style='background:none;border:none;padding:0;color:#2563eb;text-decoration:underline;cursor:pointer;font-family:monospace;font-size:0.83rem;'>"
                f"{html.escape(cid)}</button>"
                if jump
                else f"<code>{html.escape(cid)}</code>"
            )
            triage_rows.append(
                f"<tr style='background:#fef2f2;border-bottom:1px solid #fecaca;'>"
                f"<td style='padding:5px 8px;'><code>{html.escape(sname)}</code></td>"
                f"<td style='padding:5px 8px;'>{cid_cell}</td>"
                f"<td style='padding:5px 8px;'>{_status_pill('HANG')}</td>"
                f"<td style='padding:5px 8px;'>Exceeded per-case timeout (killed cleanly by harness)</td></tr>"
            )
        for f in sr.failures:
            if f.case_id in seen_cids:
                continue
            seen_cids.add(f.case_id)
            st = "NREAL_MISMATCH" if "nreal" in f.reason else "ACCURACY_FAIL"
            jump = case_dom_map.get((sname, f.case_id))
            cid_cell = (
                f"<button type='button' class='pb-jump-case' data-panel='{jump[0]}' data-case='{jump[1]}' "
                "style='background:none;border:none;padding:0;color:#2563eb;text-decoration:underline;cursor:pointer;font-family:monospace;font-size:0.83rem;'>"
                f"{html.escape(f.case_id)}</button>"
                if jump
                else f"<code>{html.escape(f.case_id)}</code>"
            )
            triage_rows.append(
                f"<tr style='background:#fffbeb;border-bottom:1px solid #fde68a;'>"
                f"<td style='padding:5px 8px;'><code>{html.escape(sname)}</code></td>"
                f"<td style='padding:5px 8px;'>{cid_cell}</td>"
                f"<td style='padding:5px 8px;'>{_status_pill(st)}</td>"
                f"<td style='padding:5px 8px;'>{html.escape(f.evaluator)}: {html.escape(f.reason)}</td></tr>"
            )

    if triage_rows:
        triage_hint = (
            " <span style='font-size:0.78rem;font-weight:400;color:#7f1d1d;'>(click any <code>case_id</code> to jump straight to its coefficients, roots &amp; plot)</span>"
            if case_dom_map
            else ""
        )
        triage_block = (
            "<div style='background:#fff;border:1px solid #fecaca;border-radius:10px;padding:14px;margin-bottom:14px;'>"
            f"<h3 style='margin:0 0 10px 0;color:#991b1b;'>Failure &amp; Hang Triage ({len(triage_rows)} items){triage_hint}</h3>"
            "<table style='width:100%;border-collapse:collapse;font-size:0.84rem;color:#0f172a;'>"
            "<thead><tr style='background:#f8fafc;border-bottom:1px solid #e2e8f0;text-align:left;'>"
            "<th style='padding:6px 8px;'>Solver</th><th style='padding:6px 8px;'>Unique <code>case_id</code></th>"
            "<th style='padding:6px 8px;'>Category</th><th style='padding:6px 8px;'>Diagnostic Detail</th>"
            "</tr></thead>"
            f"<tbody>{''.join(triage_rows[:60])}</tbody></table></div>"
        )
    else:
        triage_block = (
            "<div style='background:#f0fdf4;border:1px solid #86efac;border-radius:10px;padding:12px;margin-bottom:14px;color:#166534;font-weight:600;'>"
            "All executed cases PASSED with 0 hangs, 0 nreal mismatches, and 0 accuracy failures."
            "</div>"
        )

    # Dataset Summary Table with clickable drilldown trigger
    ds_rows: List[str] = []
    for sr in brep.solvers:
        sname = sr.metadata.name
        tset = set(timeout_map.get(sname, set()))
        for dm in sr.datasets:
            if dm.skipped:
                continue
            for c in dm.case_results:
                if c.timed_out:
                    tset.add(c.case_id)
            hang_cnt = sum(1 for c in tset if c.startswith(dm.dataset_id + "/"))
            ok = dm.passed and (hang_cnt == 0)
            pill = _status_pill("PASS" if ok else "ACCURACY_FAIL")
            if not ok:
                pill = "<span style='background:#fee2e2;color:#991b1b;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;'>FAIL</span>"
            m = dm.scalars
            bwd = f"{m['bwd_max']:.2e}" if "bwd_max" in m else "—"
            fwd_key = "fwd_max" if "fwd_max" in m else ("real_fwd_max" if "real_fwd_max" in m else "")
            fwd = f"{m[fwd_key]:.2e}" if fwd_key else "—"
            mis = int(m.get("nreal_mismatch_count", 0))
            pid = panel_id_map.get((sname, dm.dataset_id))
            if pid:
                row_attr = f" class='pb-ds-row' data-panel='{pid}' style='cursor:pointer;border-bottom:1px solid #e2e8f0;'"
                action_cell = (
                    f"<button type='button' class='pb-open-ds' data-panel='{pid}' "
                    "style='padding:3px 9px;border:1px solid #bfdbfe;background:#eff6ff;color:#1d4ed8;"
                    "border-radius:6px;cursor:pointer;font-size:0.76rem;font-weight:600;'>"
                    f"Cases ({len(dm.case_results)}) ▸</button>"
                )
            else:
                row_attr = " style='border-bottom:1px solid #e2e8f0;'"
                action_cell = "<span style='color:#94a3b8;font-size:0.76rem;'>pass capture_cases=True</span>"
            ds_rows.append(
                f"<tr{row_attr}>"
                f"<td style='padding:6px 8px;'><code>{html.escape(sname)}</code></td>"
                f"<td style='padding:6px 8px;'><code>{html.escape(dm.dataset_id)}</code></td>"
                f"<td style='padding:6px 8px;text-align:right;'>{dm.count}</td>"
                f"<td style='padding:6px 8px;text-align:center;'>{pill}</td>"
                f"<td style='padding:6px 8px;text-align:right;'>{hang_cnt}</td>"
                f"<td style='padding:6px 8px;text-align:right;'>{mis}</td>"
                f"<td style='padding:6px 8px;text-align:right;'><code>{bwd}</code></td>"
                f"<td style='padding:6px 8px;text-align:right;'><code>{fwd}</code></td>"
                f"<td style='padding:6px 8px;text-align:right;'>{action_cell}</td>"
                f"</tr>"
            )

    summary_block = (
        "<div style='background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:14px;'>"
        f"<h3 style='margin:0 0 10px 0;color:#0f172a;'>{html.escape(title)}</h3>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.85rem;color:#0f172a;'>"
        "<thead><tr style='background:#f8fafc;border-bottom:2px solid #cbd5e1;text-align:left;'>"
        "<th style='padding:6px 8px;'>Solver</th><th style='padding:6px 8px;'>Dataset</th>"
        "<th style='padding:6px 8px;text-align:right;'>Polys</th><th style='padding:6px 8px;text-align:center;'>Status</th>"
        "<th style='padding:6px 8px;text-align:right;'>Hangs</th><th style='padding:6px 8px;text-align:right;'>nreal mis</th>"
        "<th style='padding:6px 8px;text-align:right;'>bwd_max</th><th style='padding:6px 8px;text-align:right;'>fwd_max</th>"
        "<th style='padding:6px 8px;text-align:right;'>Drilldown</th>"
        "</tr></thead>"
        f"<tbody>{''.join(ds_rows)}</tbody></table></div>"
    )

    drilldown_section = ""
    if panel_blocks:
        drilldown_section = (
            "<div style='margin-top:14px;'>"
            "<div style='font-size:0.84rem;color:#334155;margin-bottom:4px;'>"
            "<strong>Interactive Dataset &amp; Test Case Drilldown:</strong> "
            "click any dataset above (or panel below) to browse cases, and click any <code>case_id</code> "
            "to inspect exact coefficients, oracle vs solver roots, copyable C++ repro, and diagnostic plots."
            "</div>"
            f"{''.join(panel_blocks)}"
            "</div>"
        )

    style_block = (
        f"<style>"
        f"#{root_id} .pb-ds-row:hover {{ background:#f8fafc; }}"
        f"#{root_id} .pb-case-sum::-webkit-details-marker {{ display:none; }}"
        f"#{root_id} .pb-case[open] > .pb-case-sum .pb-chev {{ transform:rotate(90deg); }}"
        f"#{root_id} .pb-case-sum:hover {{ filter:brightness(0.97); }}"
        f"#{root_id} .pb-flt {{ padding:4px 10px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#334155;cursor:pointer;font-size:0.78rem;font-weight:600; }}"
        f"#{root_id} .pb-flt-active {{ background:#1d4ed8;border-color:#1d4ed8;color:#fff; }}"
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
        "    var st=el.getAttribute('data-status');"
        "    var cid=el.getAttribute('data-cid')||'';"
        "    var okM=(mode==='all')||(st===mode);"
        "    var okQ=(!q)||(cid.indexOf(q)>=0);"
        "    el.style.display=(okM&&okQ)?'':'none';"
        "  });"
        "}"
        "root.querySelectorAll('.pb-ds-row, .pb-open-ds').forEach(function(el){"
        "  el.addEventListener('click',function(ev){"
        "    ev.stopPropagation();"
        "    var pid=el.getAttribute('data-panel');"
        "    var p=document.getElementById(pid);if(!p)return;"
        "    p.open=true;p.scrollIntoView({behavior:'smooth',block:'nearest'});"
        "  });"
        "});"
        "root.querySelectorAll('.pb-jump-case').forEach(function(btn){"
        "  btn.addEventListener('click',function(){"
        "    var pid=btn.getAttribute('data-panel');var cid=btn.getAttribute('data-case');"
        "    var p=document.getElementById(pid);var c=document.getElementById(cid);"
        "    if(p){p.open=true;var allB=p.querySelector('.pb-flt[data-mode=\"all\"]');"
        "      if(allB){p.querySelectorAll('.pb-flt').forEach(function(b){b.classList.remove('pb-flt-active');});"
        "        allB.classList.add('pb-flt-active');var inp=p.querySelector('.pb-search');if(inp)inp.value='';applyFilter(pid);}}"
        "    if(c){c.open=true;c.scrollIntoView({behavior:'smooth',block:'center'});}"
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
        "root.querySelectorAll('.pb-exp-fail').forEach(function(btn){"
        "  btn.addEventListener('click',function(){"
        "    var p=document.getElementById(btn.getAttribute('data-panel'));if(!p)return;"
        "    p.querySelectorAll('.pb-case[data-status=\"fail\"]').forEach(function(el){el.open=true;});"
        "  });"
        "});"
        "root.querySelectorAll('.pb-col-all').forEach(function(btn){"
        "  btn.addEventListener('click',function(){"
        "    var p=document.getElementById(btn.getAttribute('data-panel'));if(!p)return;"
        "    p.querySelectorAll('.pb-case').forEach(function(el){el.open=false;});"
        "  });"
        "});"
        "root.querySelectorAll('.pb-copy-btn').forEach(function(btn){"
        "  btn.addEventListener('click',function(){"
        "    var box=btn.parentElement.parentElement.querySelector('.pb-cpp-snip');"
        "    if(box && navigator.clipboard){navigator.clipboard.writeText(box.textContent||'');btn.textContent='Copied!';setTimeout(function(){btn.textContent='Copy C++';},1200);}"
        "  });"
        "});"
        "})();</script>"
    )

    return (
        f"<div id='{root_id}' style='font-family:system-ui,-apple-system,sans-serif;color:#0f172a;'>"
        f"{style_block}{triage_block}{summary_block}{drilldown_section}{script_block}</div>"
    )


def show_troubleshooting_dashboard(
    report: Union[BenchmarkReport, SolverReport],
    *,
    title: str = "polybench Interactive Troubleshooting Dashboard",
    timeout_cases: Optional[Dict[str, Sequence[str]]] = None,
    env: Optional[RunEnvironment] = None,
    max_inline_plots_per_dataset: int = 64,
) -> None:
    """Display the inline troubleshooting dashboard with interactive drilldown in Jupyter/Colab."""
    _display_html(
        render_troubleshooting_html(
            report,
            title=title,
            timeout_cases=timeout_cases,
            env=env,
            max_inline_plots_per_dataset=max_inline_plots_per_dataset,
        )
    )


def _mini_markdown_to_html(md_text: str) -> str:
    """Zero-dependency safe Markdown subset renderer (headings, lists, code blocks, inline code, bold, links)."""
    if not md_text or not md_text.strip():
        return ""

    def _inline(s: str) -> str:
        esc = html.escape(s)
        esc = re.sub(r"`([^`]+)`", r"<code style='background:#f1f5f9;padding:1px 4px;border-radius:3px;'>\1</code>", esc)
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(
            r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
            r"<a href='\2' target='_blank' rel='noopener' style='color:#1d4ed8;'>\1</a>",
            esc,
        )
        return esc

    lines = md_text.replace("\r\n", "\n").split("\n")
    out: List[str] = []
    in_code = False
    code_buf: List[str] = []
    in_ul = False

    def _close_ul() -> None:
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    for raw in lines:
        if raw.strip().startswith("```"):
            _close_ul()
            if in_code:
                out.append(
                    "<pre style='margin:6px 0;padding:8px 10px;background:#0f172a;color:#e2e8f0;"
                    "border-radius:6px;font-size:0.78rem;overflow-x:auto;'>"
                    f"{html.escape(chr(10).join(code_buf))}</pre>"
                )
                code_buf.clear()
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(raw)
            continue

        stripped = raw.strip()
        if not stripped:
            _close_ul()
            continue
        if stripped.startswith("### "):
            _close_ul()
            out.append(f"<h4 style='margin:10px 0 4px 0;font-size:0.92rem;color:#0f172a;'>{_inline(stripped[4:])}</h4>")
        elif stripped.startswith("## "):
            _close_ul()
            out.append(f"<h3 style='margin:10px 0 6px 0;font-size:0.98rem;color:#0f172a;'>{_inline(stripped[3:])}</h3>")
        elif stripped.startswith(("- ", "* ")):
            if not in_ul:
                out.append("<ul style='margin:4px 0 6px 18px;padding:0;'>")
                in_ul = True
            out.append(f"<li style='margin:2px 0;'>{_inline(stripped[2:])}</li>")
        else:
            _close_ul()
            out.append(f"<p style='margin:4px 0;line-height:1.45;'>{_inline(stripped)}</p>")

    _close_ul()
    if in_code and code_buf:
        out.append(
            "<pre style='margin:6px 0;padding:8px 10px;background:#0f172a;color:#e2e8f0;"
            "border-radius:6px;font-size:0.78rem;overflow-x:auto;'>"
            f"{html.escape(chr(10).join(code_buf))}</pre>"
        )
    return "".join(out)


def _priority_pill(priority: str) -> str:
    p = priority.strip().upper()
    if p.startswith("P0") or "CRIT" in p:
        bg = "#991b1b"
    elif p.startswith("P1") or "HIGH" in p:
        bg = "#dc2626"
    elif p.startswith("P2") or "MED" in p:
        bg = "#d97706"
    else:
        bg = "#2563eb"
    return (
        f"<span style='background:{bg};color:#fff;padding:2px 7px;border-radius:4px;"
        f"font-weight:700;font-size:0.74rem;white-space:nowrap;'>{html.escape(priority)}</span>"
    )


def render_issue_report_html(
    run_result: IssueBundleRunResult,
    *,
    max_inline_plots_per_dataset: int = 64,
    include_docs_footer: bool = True,
) -> str:
    """Render a 3-level interactive Multi-Issue Report Dashboard:
      Level 0: Issue Table (ID, Priority, Category, Title/Description, Live REPRODUCED / FIXED status)
      Level 1: Click an Issue -> Issue Details + Live Dataset Troubleshooting Dashboard + Analysis/Fix
      Level 2: Click a Dataset -> Filterable Test Cases Table
      Level 3: Click a Case ID -> Coefficients, Copyable C++/Python Repro, Oracle vs Solver Roots & SVG Plot
    """
    b = run_result.bundle
    root_id = f"pb_iss_{uuid.uuid4().hex[:8]}"

    intro_html = ""
    if b.intro_markdown.strip():
        intro_html = (
            "<div style='margin-top:10px;padding:10px 12px;background:#f8fafc;border-left:3px solid #2563eb;"
            "border-radius:0 6px 6px 0;font-size:0.86rem;color:#1e293b;'>"
            f"{_mini_markdown_to_html(b.intro_markdown)}</div>"
        )

    rec_line = f" · <strong>To:</strong> {html.escape(b.recipient)}" if b.recipient else ""
    header_card = (
        "<div style='background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:14px 16px;margin-bottom:14px;'>"
        "<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;'>"
        f"<div><h2 style='margin:0;font-size:1.15rem;color:#0f172a;'>{html.escape(b.report_title)}</h2>"
        f"<div style='font-size:0.82rem;color:#475569;margin-top:3px;'>"
        f"<strong>Solver:</strong> <code>{html.escape(run_result.solver_name)}</code> "
        f"(<code>{html.escape(run_result.solver_ref)}</code>){rec_line}</div></div>"
        "<div style='display:flex;gap:8px;align-items:center;font-size:0.80rem;'>"
        f"<span style='background:#f1f5f9;color:#0f172a;padding:4px 10px;border-radius:6px;font-weight:700;'>Issues: {len(run_result.results)}</span>"
        f"<span style='background:#fee2e2;color:#991b1b;padding:4px 10px;border-radius:6px;font-weight:700;'>Reproduced: {run_result.reproduced_count}</span>"
        f"<span style='background:#dcfce7;color:#166534;padding:4px 10px;border-radius:6px;font-weight:700;'>Fixed: {run_result.fixed_count}</span>"
        "</div></div>"
        f"{intro_html}</div>"
    )

    table_rows: List[str] = []
    issue_panels: List[str] = []
    first_repro_opened = False

    for idx, r in enumerate(run_result.results):
        iss = r.issue
        panel_id = f"{root_id}_iss_{idx}"
        live_pill = (
            "<span style='background:#fee2e2;color:#991b1b;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.75rem;'>REPRODUCED</span>"
            if r.reproduced
            else "<span style='background:#dcfce7;color:#166534;padding:2px 8px;border-radius:4px;font-weight:700;font-size:0.75rem;'>FIXED</span>"
        )
        counts_txt = f"{r.total_cases} ({r.failed_cases} fail / {r.hang_cases} hang)"

        table_rows.append(
            f"<tr class='pb-iss-row' data-panel='{panel_id}' style='cursor:pointer;border-bottom:1px solid #e2e8f0;'>"
            f"<td style='padding:7px 8px;'><code><strong>{html.escape(iss.id)}</strong></code></td>"
            f"<td style='padding:7px 8px;'>{_priority_pill(iss.priority)}</td>"
            f"<td style='padding:7px 8px;font-size:0.78rem;color:#334155;'><code>{html.escape(iss.category)}</code></td>"
            f"<td style='padding:7px 8px;'><div style='font-weight:600;color:#0f172a;'>{html.escape(iss.title)}</div>"
            f"<div style='font-size:0.79rem;color:#475569;margin-top:2px;'>{html.escape(iss.description)}</div></td>"
            f"<td style='padding:7px 8px;text-align:right;font-size:0.80rem;white-space:nowrap;'><code>{html.escape(counts_txt)}</code></td>"
            f"<td style='padding:7px 8px;text-align:center;'>{live_pill}</td>"
            f"<td style='padding:7px 8px;text-align:right;'>"
            f"<button type='button' class='pb-open-iss' data-panel='{panel_id}' "
            "style='padding:3px 9px;border:1px solid #bfdbfe;background:#eff6ff;color:#1d4ed8;"
            "border-radius:6px;cursor:pointer;font-size:0.76rem;font-weight:600;white-space:nowrap;'>Inspect ▸</button></td>"
            "</tr>"
        )

        inner_dash = render_troubleshooting_html(
            r.report,
            title=f"{iss.id} — {iss.title}",
            timeout_cases={run_result.solver_name: r.timeout_cases},
            max_inline_plots_per_dataset=max_inline_plots_per_dataset,
        )
        analysis_block = ""
        if iss.analysis_markdown.strip():
            analysis_block = (
                "<div style='margin-top:12px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;padding:12px 14px;font-size:0.85rem;color:#1e293b;'>"
                "<div style='font-weight:700;color:#0f172a;margin-bottom:6px;'>Analysis &amp; Notes</div>"
                f"{_mini_markdown_to_html(iss.analysis_markdown)}</div>"
            )

        open_attr = ""
        if r.reproduced and not first_repro_opened:
            open_attr = " open"
            first_repro_opened = True

        issue_panels.append(
            f"<details id='{panel_id}' class='pb-issue-panel'{open_attr} "
            "style='background:#fff;border:1px solid #94a3b8;border-radius:10px;margin-top:14px;overflow:hidden;'>"
            "<summary style='padding:11px 14px;background:#f1f5f9;cursor:pointer;display:flex;flex-wrap:wrap;"
            "align-items:center;justify-content:space-between;gap:10px;border-bottom:1px solid #cbd5e1;color:#0f172a;'>"
            f"<span style='display:flex;flex-wrap:wrap;align-items:center;gap:8px;'>"
            f"<code><strong>{html.escape(iss.id)}</strong></code> {_priority_pill(iss.priority)} "
            f"<strong>{html.escape(iss.title)}</strong> {live_pill}</span>"
            "<span style='color:#1d4ed8;font-size:0.80rem;font-weight:600;'>Click to toggle issue ▾</span>"
            "</summary>"
            "<div style='padding:12px 14px;background:#fff;'>"
            f"{('<p style=\"margin:0 0 10px 0;font-size:0.86rem;color:#334155;\">' + html.escape(iss.description) + '</p>') if iss.description else ''}"
            f"{inner_dash}"
            f"{analysis_block}"
            "</div></details>"
        )

    issue_table_card = (
        "<div style='background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:14px;'>"
        "<h3 style='margin:0 0 8px 0;color:#0f172a;'>Reported Issues (click any row to drill down)</h3>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.85rem;color:#0f172a;'>"
        "<thead><tr style='background:#f8fafc;border-bottom:2px solid #cbd5e1;text-align:left;'>"
        "<th style='padding:6px 8px;'>ID</th><th style='padding:6px 8px;'>Priority</th>"
        "<th style='padding:6px 8px;'>Category</th><th style='padding:6px 8px;'>Title &amp; Description</th>"
        "<th style='padding:6px 8px;text-align:right;'>Cases</th><th style='padding:6px 8px;text-align:center;'>Status</th>"
        "<th style='padding:6px 8px;text-align:right;'>Action</th>"
        "</tr></thead>"
        f"<tbody>{''.join(table_rows)}</tbody></table></div>"
    )

    footer_html = ""
    if b.footer_markdown.strip():
        footer_html = (
            "<div style='margin-top:14px;background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:12px 14px;font-size:0.86rem;color:#1e293b;'>"
            f"{_mini_markdown_to_html(b.footer_markdown)}</div>"
        )

    docs_footer = ""
    if include_docs_footer:
        docs_footer = (
            "<div style='margin-top:14px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:10px 14px;font-size:0.82rem;color:#334155;'>"
            "<strong>Further Analysis &amp; Documentation:</strong> "
            "<a href='https://github.com/cristianburrini/polybench/blob/master/docs/README.md' target='_blank' rel='noopener' style='color:#1d4ed8;'>Documentation Hub</a> · "
            "<a href='https://github.com/cristianburrini/polybench/blob/master/docs/datasets.md' target='_blank' rel='noopener' style='color:#1d4ed8;'>Dataset Catalog (51 shards)</a> · "
            "<a href='https://github.com/cristianburrini/polybench/blob/master/docs/api_python.md' target='_blank' rel='noopener' style='color:#1d4ed8;'>Python API</a> · "
            "<a href='https://github.com/cristianburrini/polybench/blob/master/docs/api_cpp.md' target='_blank' rel='noopener' style='color:#1d4ed8;'>C++ API</a> · "
            "<a href='https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/01_api_and_case_analysis.ipynb' target='_blank' rel='noopener' style='color:#1d4ed8;'>API &amp; Custom Analysis Demo (Colab)</a>"
            "</div>"
        )

    style_block = f"<style>#{root_id} .pb-iss-row:hover {{ background:#f8fafc; }}</style>"
    script_block = (
        "<script>(function(){"
        f"var root=document.getElementById('{root_id}');if(!root)return;"
        "root.querySelectorAll('.pb-iss-row, .pb-open-iss').forEach(function(el){"
        "  el.addEventListener('click',function(ev){"
        "    ev.stopPropagation();"
        "    var pid=el.getAttribute('data-panel');"
        "    var p=document.getElementById(pid);if(!p)return;"
        "    p.open=true;p.scrollIntoView({behavior:'smooth',block:'start'});"
        "  });"
        "});"
        "})();</script>"
    )

    return (
        f"<div id='{root_id}' style='font-family:system-ui,-apple-system,sans-serif;color:#0f172a;'>"
        f"{style_block}{header_card}{issue_table_card}{''.join(issue_panels)}{footer_html}{docs_footer}{script_block}</div>"
    )


def show_issue_report(
    run_result: IssueBundleRunResult,
    *,
    max_inline_plots_per_dataset: int = 64,
    include_docs_footer: bool = True,
) -> None:
    """Display the 3-level interactive multi-issue report dashboard in Jupyter/Colab."""
    _display_html(
        render_issue_report_html(
            run_result,
            max_inline_plots_per_dataset=max_inline_plots_per_dataset,
            include_docs_footer=include_docs_footer,
        )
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
