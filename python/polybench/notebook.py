# SPDX-License-Identifier: MIT
"""Interactive Jupyter / Google Colab troubleshooting dashboard, multi-issue launcher,
diagnostic plotter, and Markdown / HTML / PDF exporters for polybench.

Provides a 3-level interactive drilldown:
  Issue Table (REPRODUCED / FIXED) -> Dataset Summary -> Filterable Test Cases -> Case Inspector
  (tabbed Algebraic / Python Notebook / C++ representations, full-width Expected Reference vs.
  Solver Roots table, and inline vector SVG complex-plane + real-axis P(x) diagnostic plots).
"""

from __future__ import annotations

import html
import json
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
from .issue_report import IssueBundle, IssueBundleRunResult, load_issue_bundle, run_issue_bundle
from .runner import BenchmarkReport, SolverReport


def _display_html(markup: str) -> None:
    """Display HTML inline when running inside IPython/Jupyter."""
    try:
        from IPython.display import HTML, display  # type: ignore[import-not-found]

        display(HTML(markup))
    except Exception:
        pass


def render_solver_registry_html(registry_path: Optional[Union[str, Path]] = None) -> str:
    """Render an alphabetical HTML table of all solvers in `adapters/registry.json`."""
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
    """Display the Solver Registry table inline in Jupyter/Colab."""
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


def format_polynomial_algebraic(coeffs_asc: Sequence[Any], is_complex: bool = False) -> str:
    """Format a polynomial with every monomial written plainly from highest degree down to degree 0.

    Example: `P(x) = 1*x^4 - 1.01e+154*x^3 + 1e+306*x^2 - 1.1e+307*x + 1e+307`
    """
    deg = len(coeffs_asc) - 1
    if deg < 0:
        return "P(x) = 0"
    terms: List[str] = []
    for k in range(deg, -1, -1):
        c = coeffs_asc[k]
        var = "" if k == 0 else ("*x" if k == 1 else f"*x^{k}")
        if is_complex:
            z = complex(c)
            sign_im = "+" if z.imag >= 0 else "-"
            coef_str = f"({z.real:.17g} {sign_im} {abs(z.imag):.17g}i)"
            if not terms:
                terms.append(f"{coef_str}{var}")
            else:
                terms.append(f"+ {coef_str}{var}")
        else:
            val = float(c)
            if not terms:
                terms.append(f"{val:.17g}{var}")
            else:
                if val < 0.0:
                    terms.append(f"- {abs(val):.17g}{var}")
                else:
                    terms.append(f"+ {val:.17g}{var}")
    return "P(x) = " + " ".join(terms)


def format_case_python_snippet(
    case: CaseResult,
    *,
    dataset_id: str,
    solver_name: str = "solver",
    solver_ref: str = "",
) -> str:
    """Generate a copy-and-run Jupyter/Python snippet defining `c_asc` and invoking the solver."""
    if case.is_complex:
        c_list = ", ".join(_fmt_num(c) for c in case.coeffs_asc)
        c_line = f"c_asc = np.array([{c_list}], dtype=np.complex128)  # ascending: c[0] + c[1]*x + ... + c[{case.degree}]*x^{case.degree}"
    else:
        c_list = ", ".join(f"{float(c):.17g}" for c in case.coeffs_asc)
        c_line = f"c_asc = np.array([{c_list}], dtype=np.float64)  # ascending: c[0] + c[1]*x + ... + c[{case.degree}]*x^{case.degree}"

    sname_l = solver_name.lower()
    lines = [
        f"# Test Case: {case.case_id}",
        "import numpy as np",
        "import polybench as pb",
        "",
        c_line,
        "",
    ]
    if "yuksel" in sname_l or "cypoly" in sname_l:
        commit_val = solver_ref if solver_ref else "62da186e0b2f2d3673d1f18386c66caf5798cd9b"
        lines.extend([
            f"adapter = pb.load_yuksel_cypoly_adapter(commit={commit_val!r}, x_error=1e-12, timeout_s=2.0)",
            f"ds_one = pb.DatasetStore.from_manifests(['manifests/public_manifest.json']).select(ids=[{dataset_id!r}])[0]",
            f"idx = pb.notebook.find_case_index(ds_one, {case.local_id!r})",
            "req = pb.MultiLaneRequest(ds_one.subset_lanes([idx]), mode=pb.EvalMode.REAL_ONLY)",
            "resp = pb.MultiLaneResponse(req)",
            "adapter.solve(req, resp)",
            "print('Real roots found:', resp.nreal[0], '| Roots:', resp.roots[0], '| Timeouts:', adapter.timeout_cases)",
        ])
    elif "ferrari" in sname_l:
        lines.extend([
            "from adapters.python.numpy_adapters import FerrariNumpyAdapter",
            "adapter = FerrariNumpyAdapter()",
            f"ds_one = pb.DatasetStore.from_manifests(['manifests/public_manifest.json']).select(ids=[{dataset_id!r}])[0]",
            f"idx = pb.notebook.find_case_index(ds_one, {case.local_id!r})",
            "req = pb.MultiLaneRequest(ds_one.subset_lanes([idx]))",
            "resp = pb.MultiLaneResponse(req)",
            "adapter.solve(req, resp)",
            "print('Computed roots:', resp.roots[0])",
        ])
    elif "scipy" in sname_l:
        lines.extend([
            "from adapters.python.numpy_adapters import ScipyCompanionAdapter",
            "adapter = ScipyCompanionAdapter()",
            f"ds_one = pb.DatasetStore.from_manifests(['manifests/public_manifest.json']).select(ids=[{dataset_id!r}])[0]",
            f"idx = pb.notebook.find_case_index(ds_one, {case.local_id!r})",
            "req = pb.MultiLaneRequest(ds_one.subset_lanes([idx]))",
            "resp = pb.MultiLaneResponse(req)",
            "adapter.solve(req, resp)",
            "print('Computed roots:', resp.roots[0])",
        ])
    elif "polypp" in sname_l:
        lines.extend([
            "from adapters.python.polypp_py_adapter import PolyppBatchAdapter",
            "adapter = PolyppBatchAdapter(precision_bits=53, omp=True)",
            f"ds_one = pb.DatasetStore.from_manifests(['manifests/public_manifest.json']).select(ids=[{dataset_id!r}])[0]",
            f"idx = pb.notebook.find_case_index(ds_one, {case.local_id!r})",
            "req = pb.MultiLaneRequest(ds_one.subset_lanes([idx]))",
            "resp = pb.MultiLaneResponse(req)",
            "adapter.solve(req, resp)",
            "print('Computed roots:', resp.roots[0])",
        ])
    else:
        lines.extend([
            "# Invoke solver (NumPy np.roots expects descending coefficients -> reverse c_asc)",
            "roots = np.roots(c_asc[::-1])",
            "print('Computed roots:', roots)",
        ])
    return "\n".join(lines)


def format_case_cpp_snippet(case: CaseResult, *, solver_name: str = "solver") -> str:
    """Generate a C++ snippet declaring ascending coefficients and (when known) the solver call."""
    sname_l = solver_name.lower()
    if case.is_complex:
        c_list = ", ".join(f"{{{complex(c).real:.17g}, {complex(c).imag:.17g}}}" for c in case.coeffs_asc)
        decl = (
            f"// Test Case: {case.case_id}\n"
            f"// Ascending coefficient order: P(x) = c[0] + c[1]*x + ... + c[{case.degree}]*x^{case.degree}\n"
            f"const std::complex<double> c[{case.degree + 1}] = {{{c_list}}};"
        )
    else:
        c_list = ", ".join(f"{float(c):.17g}" for c in case.coeffs_asc)
        decl = (
            f"// Test Case: {case.case_id}\n"
            f"// Ascending coefficient order: P(x) = c[0] + c[1]*x + ... + c[{case.degree}]*x^{case.degree}\n"
            f"const double c[{case.degree + 1}] = {{{c_list}}};"
        )
    if ("yuksel" in sname_l or "cypoly" in sname_l) and not case.is_complex:
        decl += (
            f"\ndouble roots[{case.degree}];\n"
            f"int nreal = cy::PolynomialRoots<{case.degree}, double>(roots, c, 1e-12);"
        )
    return decl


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
    """Render a lightweight side-by-side inline SVG diagnostic plot for a single case:
      1) Complex Root Plane (256-bit reference circles vs solver X markers / Timeout banner)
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

    if ora_pts:
        ox_lo, ox_hi = min(p[0] for p in ora_pts), max(p[0] for p in ora_pts)
        oy_lo, oy_hi = min(p[1] for p in ora_pts), max(p[1] for p in ora_pts)
        orad = max(1.0, max(abs(ox_lo), abs(ox_hi), abs(oy_lo), abs(oy_hi)))
        sane_sol = [p for p in sol_pts if abs(p[0]) <= 10.0 * orad and abs(p[1]) <= 10.0 * orad]
        xs_b = [p[0] for p in ora_pts] + [p[0] for p in sane_sol]
        ys_b = [p[1] for p in ora_pts] + [p[1] for p in sane_sol]
    else:
        xs_b = [p[0] for p in sol_pts] or [-1.0, 1.0]
        ys_b = [p[1] for p in sol_pts] or [-1.0, 1.0]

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
            f"<text x='{px0+pw/2:.1f}' y='{py0+102}' text-anchor='middle' font-size='11' font-weight='700' fill='#991b1b'>TIMEOUT / HANG</text>"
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
        f"Complex Root Plane (○ Reference vs × {html.escape(solver_name)})</text>"
        f"<text x='{px0}' y='{py0+ph+14}' font-size='9' fill='#475569'>{xmin:.3g}</text>"
        f"<text x='{px0+pw}' y='{py0+ph+14}' text-anchor='end' font-size='9' fill='#475569'>{xmax:.3g}</text>"
        f"<text x='{px0+pw/2:.1f}' y='{py0+ph+26}' text-anchor='middle' font-size='9.5' fill='#334155'>Real Part</text>"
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
            f"<text x='{qx0+qw/2:.1f}' y='{qy0+qh+26}' text-anchor='middle' font-size='9.5' fill='#334155'>x (real axis)</text>"
            f"<text x='{qx0-5}' y='{qy0+9}' text-anchor='end' font-size='9' fill='#475569'>{y2max:.2g}</text>"
            f"<text x='{qx0-5}' y='{qy0+qh}' text-anchor='end' font-size='9' fill='#475569'>{y2min:.2g}</text>"
        )

    svg_parts.append("</svg>")
    return "".join(svg_parts)


def _status_pill(status: str) -> str:
    if status == "HANG":
        return "<span style='background:#991b1b;color:#fff;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;white-space:nowrap;'>Timeout / Hang</span>"
    if status == "NREAL_MISMATCH":
        return "<span style='background:#d97706;color:#fff;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;white-space:nowrap;'>Real Root Count Mismatch</span>"
    if status == "ACCURACY_FAIL":
        return "<span style='background:#dc2626;color:#fff;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;white-space:nowrap;'>Accuracy Failure</span>"
    return "<span style='background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;white-space:nowrap;'>Passed</span>"


def _render_case_inspector_body(
    case: CaseResult,
    *,
    dataset_id: str,
    solver_name: str,
    solver_ref: str = "",
    include_svg: bool,
) -> str:
    """Render the expanded Case Inspector Card with:
      1) Human-readable metrics strip
      2) Inline vector SVG diagnostic plot
      3) Tabbed Polynomial Representations (Algebraic Form | Python / Notebook | C++ Code)
      4) Full-width Expected 256-bit Reference Roots vs. Solver Output table (stacked below).
    """
    scale = _coeff_scale_ratio(case.coeffs_asc)
    scale_str = f"{scale:.2e}" if scale is not None else "—"
    nr_str = (
        f"{case.solver_nreal} / {case.exact_nreal}"
        if case.solver_nreal is not None
        else f"— / {case.exact_nreal}"
    )

    reasons_html = ""
    if case.reasons:
        items = "".join(f"<li>{html.escape(r)}</li>" for r in case.reasons)
        reasons_html = (
            "<div style='background:#fef2f2;border:1px solid #fecaca;border-radius:6px;padding:8px 10px;margin:8px 0;color:#991b1b;font-size:0.82rem;'>"
            f"<strong>Failure Details:</strong><ul style='margin:4px 0 0 18px;padding:0;'>{items}</ul></div>"
        )

    alg_text = format_polynomial_algebraic(case.coeffs_asc, is_complex=case.is_complex)
    py_code = format_case_python_snippet(
        case, dataset_id=dataset_id, solver_name=solver_name, solver_ref=solver_ref
    )
    cpp_code = format_case_cpp_snippet(case, solver_name=solver_name)
    tab_group = f"pb_tabs_{uuid.uuid4().hex[:8]}"

    # Expected 256-bit Reference Roots vs. Solver Output table (full width, stacked below polynomial panel)
    n_rows = max(len(case.oracle_roots), len(case.solver_roots))
    root_rows: List[str] = []
    for k in range(n_rows):
        if k < len(case.oracle_roots):
            oz = case.oracle_roots[k]
            is_r = abs(oz.imag) <= 1e-12 * max(1.0, abs(oz))
            ora_cell = (
                f"<code>{oz.real:.15g}</code> <span style='color:#2563eb;font-size:0.74rem;'>(real)</span>"
                if is_r
                else f"<code>{oz.real:.12g} {'+' if oz.imag >= 0 else '-'} {abs(oz.imag):.12g}i</code> <span style='color:#64748b;font-size:0.74rem;'>(complex)</span>"
            )
        else:
            ora_cell = "—"

        if case.timed_out:
            sol_cell = "<span style='color:#991b1b;font-weight:600;'>Timeout / Hang (no roots returned)</span>" if k == 0 else "—"
        elif k < len(case.solver_roots):
            if case.solver_nreal is not None and k >= max(0, case.solver_nreal):
                sol_cell = "<span style='color:#94a3b8;'>— (unused slot; real-roots-only solver)</span>"
            else:
                sz = case.solver_roots[k]
                if not (math.isfinite(sz.real) and math.isfinite(sz.imag)):
                    sol_cell = "<span style='color:#dc2626;font-weight:600;'>Not Finite (NaN / Inf)</span>"
                elif abs(sz.imag) <= 1e-12 * max(1.0, abs(sz)):
                    sol_cell = f"<code>{sz.real:.15g}</code>"
                else:
                    sol_cell = f"<code>{sz.real:.12g} {'+' if sz.imag >= 0 else '-'} {abs(sz.imag):.12g}i</code>"
        else:
            sol_cell = "—"

        root_rows.append(
            f"<tr style='border-bottom:1px solid #e2e8f0;'>"
            f"<td style='padding:5px 8px;color:#64748b;width:44px;'>{k + 1}</td>"
            f"<td style='padding:5px 8px;'>{ora_cell}</td>"
            f"<td style='padding:5px 8px;'>{sol_cell}</td>"
            f"</tr>"
        )

    svg_block = (
        f"<div style='margin:10px 0;'>{render_case_diagnostics_svg(case, solver_name=solver_name)}</div>"
        if include_svg
        else (
            "<div style='background:#f8fafc;border:1px dashed #cbd5e1;border-radius:6px;padding:8px 10px;margin:8px 0;font-size:0.80rem;color:#475569;'>"
            "Inline plot omitted for compactness on large dataset; use the Python / Notebook tab below to plot this case."
            "</div>"
        )
    )

    poly_tabs_card = (
        f"<div class='pb-tab-card' data-tabgroup='{tab_group}' "
        "style='background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;overflow:hidden;margin-top:10px;'>"
        "<div style='display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;"
        "padding:6px 10px;background:#f1f5f9;border-bottom:1px solid #cbd5e1;'>"
        "<div style='display:flex;flex-wrap:wrap;gap:6px;align-items:center;'>"
        "<strong style='font-size:0.81rem;color:#0f172a;margin-right:4px;'>Polynomial &amp; Repro:</strong>"
        f"<button type='button' class='pb-tab-btn pb-tab-active' data-tabgroup='{tab_group}' data-tab='alg'>Algebraic Form</button>"
        f"<button type='button' class='pb-tab-btn' data-tabgroup='{tab_group}' data-tab='py'>Python / Notebook</button>"
        f"<button type='button' class='pb-tab-btn' data-tabgroup='{tab_group}' data-tab='cpp'>C++ Code</button>"
        "</div>"
        f"<button type='button' class='pb-copy-tab pb-no-print' data-tabgroup='{tab_group}' "
        "style='font-size:0.75rem;padding:3px 9px;border:1px solid #cbd5e1;background:#fff;border-radius:5px;cursor:pointer;color:#0f172a;font-weight:600;'>Copy Active Tab</button>"
        "</div>"
        "<div style='padding:10px 12px;background:#fff;'>"
        f"<div class='pb-tab-pane' data-tabgroup='{tab_group}' data-tab='alg' style='display:block;'>"
        "<div style='font-size:0.77rem;color:#475569;margin-bottom:5px;'>Explicit monomial expansion (descending powers of x):</div>"
        f"<pre class='pb-tab-code' style='margin:0;padding:10px 12px;background:#f8fafc;color:#0f172a;border:1px solid #e2e8f0;border-radius:6px;font-size:0.83rem;overflow-x:auto;white-space:pre-wrap;line-height:1.5;'>{html.escape(alg_text)}</pre>"
        "</div>"
        f"<div class='pb-tab-pane' data-tabgroup='{tab_group}' data-tab='py' style='display:none;'>"
        "<div style='font-size:0.77rem;color:#475569;margin-bottom:5px;'>Self-contained Python / Jupyter snippet to load this polynomial and invoke the solver:</div>"
        f"<pre class='pb-tab-code' style='margin:0;padding:10px 12px;background:#0f172a;color:#e2e8f0;border-radius:6px;font-size:0.77rem;overflow-x:auto;white-space:pre-wrap;'>{html.escape(py_code)}</pre>"
        "</div>"
        f"<div class='pb-tab-pane' data-tabgroup='{tab_group}' data-tab='cpp' style='display:none;'>"
        "<div style='font-size:0.77rem;color:#475569;margin-bottom:5px;'>C++ declaration using ascending coefficient order (<code>c[0]</code> is the constant term, <code>c[D]</code> is the leading term):</div>"
        f"<pre class='pb-tab-code' style='margin:0;padding:10px 12px;background:#0f172a;color:#e2e8f0;border-radius:6px;font-size:0.77rem;overflow-x:auto;white-space:pre-wrap;'>{html.escape(cpp_code)}</pre>"
        "</div>"
        "</div>"
        "</div>"
    )

    roots_table_card = (
        "<div style='background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;padding:10px 12px;margin-top:10px;'>"
        "<strong style='font-size:0.84rem;color:#0f172a;display:block;margin-bottom:6px;'>Expected 256-bit Reference Roots vs. Solver Output</strong>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.81rem;background:#fff;border:1px solid #e2e8f0;'>"
        "<thead><tr style='background:#f1f5f9;border-bottom:1px solid #cbd5e1;text-align:left;color:#334155;'>"
        "<th style='padding:6px 8px;'>Root #</th>"
        "<th style='padding:6px 8px;'>Expected Reference Root (256-bit)</th>"
        f"<th style='padding:6px 8px;'>Solver Output ({html.escape(solver_name)})</th>"
        "</tr></thead>"
        f"<tbody>{''.join(root_rows)}</tbody></table>"
        "</div>"
    )

    return (
        "<div style='background:#ffffff;border-top:1px solid #e2e8f0;padding:12px 14px;color:#0f172a;'>"
        "<div style='display:flex;flex-wrap:wrap;gap:14px;font-size:0.81rem;color:#334155;margin-bottom:6px;'>"
        f"<span><strong>Test Case ID:</strong> <code>{html.escape(case.case_id)}</code></span>"
        f"<span><strong>Degree:</strong> {case.degree}</span>"
        f"<span title='Ratio max|c_k| / |c_D| measuring coefficient dynamic range'><strong>Coefficient Scale Ratio:</strong> <code>{scale_str}</code></span>"
        f"<span><strong>Real Roots (Solver / Expected):</strong> <code>{html.escape(nr_str)}</code></span>"
        f"<span title='Max normalized residual |P(z)| / sum(|c_k| |z|^k)'><strong>Backward Error (Residual):</strong> <code>{_fmt_sci(case.bwd_err)}</code></span>"
        f"<span title='Max distance from expected 256-bit reference roots'><strong>Root Error (vs. Reference):</strong> <code>{_fmt_sci(case.fwd_err)}</code></span>"
        f"<span><strong>Coefficient Hash:</strong> <code>{html.escape(case.coeff_hash)}</code></span>"
        "</div>"
        f"{reasons_html}"
        f"{svg_block}"
        f"{poly_tabs_card}"
        f"{roots_table_card}"
        "</div>"
    )


def export_troubleshooting_markdown(
    report: Union[BenchmarkReport, SolverReport],
    *,
    title: str = "polybench Evaluation Report",
    timeout_cases: Optional[Dict[str, Sequence[str]]] = None,
) -> str:
    """Export a troubleshooting report (including all captured failing/hanging cases) as clean Markdown."""
    brep = BenchmarkReport(seed=0, mode="full", solvers=[report]) if isinstance(report, SolverReport) else report
    timeout_map = {k: set(v) for k, v in (timeout_cases or {}).items()}
    lines: List[str] = [f"# {title}", ""]

    lines.append("## Dataset Summary")
    lines.append("")
    lines.append("| Solver | Dataset | Test Cases | Status | Timeouts / Hangs | Real-Root Mismatches | Worst Backward Error | Worst Root Error |")
    lines.append("| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |")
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
            ok = dm.passed and hang_cnt == 0
            m = dm.scalars
            bwd = _fmt_sci(m.get("bwd_max"))
            fwd_key = "fwd_max" if "fwd_max" in m else ("real_fwd_max" if "real_fwd_max" in m else "")
            fwd = _fmt_sci(m.get(fwd_key)) if fwd_key else "—"
            mis = int(m.get("nreal_mismatch_count", 0))
            lines.append(
                f"| `{sname}` | `{dm.dataset_id}` | {dm.count} | {'Passed' if ok else 'Failed'} | "
                f"{hang_cnt} | {mis} | `{bwd}` | `{fwd}` |"
            )
    lines.append("")

    for sr in brep.solvers:
        sname = sr.metadata.name
        tset = set(timeout_map.get(sname, set()))
        for dm in sr.datasets:
            if dm.skipped or not dm.case_results:
                continue
            lines.append(f"## Dataset Details: `{sname}` on `{dm.dataset_id}`")
            lines.append("")
            lines.append("| Test Case ID | Status | Timeout / Hang | Real Roots (Solver / Expected) | Backward Error (Residual) | Root Error (vs. Reference) |")
            lines.append("| :--- | :--- | :---: | ---: | ---: | ---: |")
            bad_cases: List[CaseResult] = []
            for c in dm.case_results:
                is_hang = c.timed_out or (c.case_id in tset)
                st = "Timeout / Hang" if is_hang else (
                    "Real Root Count Mismatch" if c.status == "NREAL_MISMATCH" else (
                        "Accuracy Failure" if c.status == "ACCURACY_FAIL" else "Passed"
                    )
                )
                nr_s = f"{-1 if is_hang else c.solver_nreal} / {c.exact_nreal}" if (is_hang or c.solver_nreal is not None) else f"— / {c.exact_nreal}"
                lines.append(
                    f"| `{c.local_id}` | {st} | {'Yes' if is_hang else 'No'} | `{nr_s}` | `{_fmt_sci(None if is_hang else c.bwd_err)}` | `{_fmt_sci(None if is_hang else c.fwd_err)}` |"
                )
                if is_hang or c.status != "PASS":
                    bad_cases.append(c)
            lines.append("")

            for c in bad_cases:
                lines.append(f"### Case `{c.case_id}`")
                lines.append("")
                lines.append(f"- **Algebraic Form:** `{format_polynomial_algebraic(c.coeffs_asc, is_complex=c.is_complex)}`")
                lines.append(f"- **Real Roots (Solver / Expected):** `{c.solver_nreal} / {c.exact_nreal}`")
                lines.append(f"- **Backward Error (Residual):** `{_fmt_sci(c.bwd_err)}` · **Root Error (vs. Reference):** `{_fmt_sci(c.fwd_err)}`")
                if c.reasons:
                    lines.append(f"- **Failure Details:** {'; '.join(c.reasons)}")
                lines.append("")
                lines.append("```cpp")
                lines.append(format_case_cpp_snippet(c, solver_name=sname))
                lines.append("```")
                lines.append("")
                lines.append("| Root # | Expected Reference Root (256-bit) | Solver Output |")
                lines.append("| ---: | :--- | :--- |")
                n_r = max(len(c.oracle_roots), len(c.solver_roots))
                for k in range(n_r):
                    o_txt = _fmt_num(c.oracle_roots[k]) if k < len(c.oracle_roots) else "—"
                    if c.timed_out:
                        s_txt = "Timeout / Hang" if k == 0 else "—"
                    elif k < len(c.solver_roots):
                        if c.solver_nreal is not None and k >= max(0, c.solver_nreal):
                            s_txt = "—"
                        else:
                            s_txt = _fmt_num(c.solver_roots[k])
                    else:
                        s_txt = "—"
                    lines.append(f"| {k + 1} | `{o_txt}` | `{s_txt}` |")
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export_issue_report_markdown(run_result: IssueBundleRunResult) -> str:
    """Export an entire multi-issue report (all issues, datasets, failing cases, and analyses) as Markdown."""
    b = run_result.bundle
    lines: List[str] = [
        f"# {b.report_title}",
        "",
        f"- **Solver:** `{run_result.solver_name}` (`{run_result.solver_ref}`)",
    ]
    if b.recipient:
        lines.append(f"- **Recipient:** {b.recipient}")
    lines.append(f"- **Summary:** {len(run_result.results)} issues ({run_result.reproduced_count} reproduced, {run_result.fixed_count} fixed)")
    lines.append("")
    if b.intro_markdown.strip():
        lines.append(b.intro_markdown.strip())
        lines.append("")

    lines.append("## Reported Issues")
    lines.append("")
    lines.append("| Issue ID | Priority | Category | Title | Cases (Fail / Hang) | Live Status |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | :---: |")
    for r in run_result.results:
        iss = r.issue
        st = "REPRODUCED" if r.reproduced else "FIXED"
        lines.append(
            f"| `{iss.id}` | {iss.priority} | {iss.category} | {iss.title} | "
            f"{r.total_cases} ({r.failed_cases} / {r.hang_cases}) | **{st}** |"
        )
    lines.append("")

    for r in run_result.results:
        iss = r.issue
        st = "REPRODUCED" if r.reproduced else "FIXED"
        lines.append("---")
        lines.append("")
        lines.append(f"## {iss.id}: {iss.title} [{st}]")
        lines.append("")
        lines.append(f"- **Priority:** {iss.priority} · **Category:** {iss.category}")
        if iss.description:
            lines.append(f"- **Description:** {iss.description}")
        lines.append("")
        sub_md = export_troubleshooting_markdown(
            r.report,
            title=f"{iss.id} Results",
            timeout_cases={run_result.solver_name: r.timeout_cases},
        )
        # Demote top heading from sub_md so hierarchy stays clean
        for ln in sub_md.splitlines()[1:]:
            if ln.startswith("### "):
                lines.append("#### " + ln[4:])
            elif ln.startswith("## "):
                lines.append("### " + ln[3:])
            else:
                lines.append(ln)
        if iss.analysis_markdown.strip():
            lines.append("")
            lines.append("### Analysis & Suggested Fix")
            lines.append("")
            lines.append(iss.analysis_markdown.strip())
            lines.append("")

    if b.footer_markdown.strip():
        lines.append("---")
        lines.append("")
        lines.append(b.footer_markdown.strip())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def export_standalone_html(body_html: str, *, title: str = "polybench Report") -> str:
    """Wrap rendered report HTML in a complete standalone offline-readable HTML document."""
    return (
        "<!doctype html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>\n"
        f"<title>{html.escape(title)}</title>\n"
        "<style>@media print { .pb-no-print { display:none !important; } body { background:#fff !important; } }</style>\n"
        "</head>\n<body style='max-width:1180px;margin:24px auto;padding:0 16px;background:#f8fafc;'>\n"
        f"{body_html}\n</body>\n</html>\n"
    )


def _export_toolbar_html(root_id: str, filename_stem: str, markdown_text: str) -> str:
    """Render Export Markdown / HTML / PDF buttons plus embedded Markdown payload."""
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", filename_stem).strip("_") or "polybench_report"
    md_json = json.dumps(markdown_text).replace("</", "<\\/")
    return (
        f"<div class='pb-export-bar pb-no-print' data-root='{root_id}' data-stem='{html.escape(safe_stem)}' "
        "style='display:flex;flex-wrap:wrap;gap:6px;align-items:center;'>"
        "<span style='font-size:0.78rem;color:#475569;font-weight:600;margin-right:2px;'>Export:</span>"
        f"<button type='button' class='pb-exp-md' data-root='{root_id}' "
        "style='padding:4px 10px;border:1px solid #cbd5e1;background:#fff;color:#0f172a;border-radius:6px;cursor:pointer;font-size:0.76rem;font-weight:600;'>Markdown (.md)</button>"
        f"<button type='button' class='pb-exp-html' data-root='{root_id}' "
        "style='padding:4px 10px;border:1px solid #cbd5e1;background:#fff;color:#0f172a;border-radius:6px;cursor:pointer;font-size:0.76rem;font-weight:600;'>HTML (.html)</button>"
        f"<button type='button' class='pb-exp-pdf' data-root='{root_id}' "
        "style='padding:4px 10px;border:1px solid #cbd5e1;background:#fff;color:#0f172a;border-radius:6px;cursor:pointer;font-size:0.76rem;font-weight:600;'>PDF (Print)</button>"
        f"<script type='application/json' class='pb-md-payload'>{md_json}</script>"
        "</div>"
    )


def _export_script_snippet(root_id: str, doc_title: str) -> str:
    title_js = json.dumps(doc_title)
    return (
        "(function(){"
        f"var r=document.getElementById('{root_id}');if(!r)return;"
        "function dl(name,mime,txt){"
        "  var b=new Blob([txt],{type:mime});var u=URL.createObjectURL(b);"
        "  var a=document.createElement('a');a.href=u;a.download=name;document.body.appendChild(a);a.click();"
        "  setTimeout(function(){document.body.removeChild(a);URL.revokeObjectURL(u);},300);"
        "}"
        "var bar=r.querySelector('.pb-export-bar[data-root=\"'+r.id+'\"]');if(!bar)return;"
        "var stem=bar.getAttribute('data-stem')||'polybench_report';"
        "var mdEl=bar.querySelector('.pb-md-payload');"
        "var mdBtn=bar.querySelector('.pb-exp-md');"
        "if(mdBtn&&mdEl){mdBtn.addEventListener('click',function(){"
        "  try{dl(stem+'.md','text/markdown;charset=utf-8',JSON.parse(mdEl.textContent));}catch(e){}"
        "});}"
        "var htmlBtn=bar.querySelector('.pb-exp-html');"
        "if(htmlBtn){htmlBtn.addEventListener('click',function(){"
        "  var doc='<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">'"
        f"    +'<title>'+{title_js}+'</title>'"
        "    +'<style>@media print{.pb-no-print{display:none!important;}}</style>'"
        "    +'</head><body style=\"max-width:1180px;margin:24px auto;padding:0 16px;background:#f8fafc;\">'"
        "    +r.outerHTML+'</body></html>';"
        "  dl(stem+'.html','text/html;charset=utf-8',doc);"
        "});}"
        "var pdfBtn=bar.querySelector('.pb-exp-pdf');"
        "if(pdfBtn){pdfBtn.addEventListener('click',function(){"
        "  var dets=Array.prototype.slice.call(r.querySelectorAll('details'));"
        "  var prev=dets.map(function(d){return d.open;});"
        "  dets.forEach(function(d){d.open=true;});"
        "  var w=null;try{w=window.open('','_blank');}catch(e){w=null;}"
        "  if(w&&w.document){"
        "    w.document.open();"
        f"    w.document.write('<!doctype html><html><head><meta charset=\"utf-8\"><title>'+{title_js}+'</title>'"
        "      +'<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1050px;margin:16px auto;color:#0f172a;}"
        "      .pb-no-print{display:none!important;} details{break-inside:avoid-page;}</style></head><body>'"
        "      +r.outerHTML+'</body></html>');"
        "    w.document.close();setTimeout(function(){w.focus();w.print();},250);"
        "    dets.forEach(function(d,i){d.open=prev[i];});"
        "  }else{"
        "    window.print();"
        "    setTimeout(function(){dets.forEach(function(d,i){d.open=prev[i];});},500);"
        "  }"
        "});}"
        "})();"
    )


def render_troubleshooting_html(
    report: Union[BenchmarkReport, SolverReport],
    *,
    title: str = "polybench Interactive Troubleshooting Dashboard",
    timeout_cases: Optional[Dict[str, Sequence[str]]] = None,
    env: Optional[RunEnvironment] = None,
    max_inline_plots_per_dataset: int = 64,
    show_export_bar: bool = True,
    solver_ref: str = "",
) -> str:
    """Render an inline HTML troubleshooting dashboard with interactive 2-level drilldown,
    human-readable labels, tabbed polynomial representations, and Markdown/HTML/PDF export.
    """
    if isinstance(report, SolverReport):
        brep = BenchmarkReport(seed=0, mode="full", solvers=[report])
    else:
        brep = report

    env_obj = env or RunEnvironment(entry_point="jupyter-workbench", hw_tier="ci-regression-only")
    _ = summarize_report_to_snapshot(brep.to_dict(), env_obj)
    timeout_map = {k: set(v) for k, v in (timeout_cases or {}).items()}
    root_id = f"pb_dash_{uuid.uuid4().hex[:8]}"

    panel_id_map: Dict[Tuple[str, str], str] = {}
    case_dom_map: Dict[Tuple[str, str], Tuple[str, str]] = {}
    panel_blocks: List[str] = []
    panel_idx = 0
    first_failing_panel_opened = False

    for sr in brep.solvers:
        sname = sr.metadata.name
        sref = solver_ref or sr.metadata.version
        tset = set(timeout_map.get(sname, set()))
        for dm in sr.datasets:
            if dm.skipped or not dm.case_results:
                continue
            pid = f"{root_id}_ds_{panel_idx}"
            panel_idx += 1
            panel_id_map[(sname, dm.dataset_id)] = pid

            n_total = len(dm.case_results)
            n_hang = 0
            n_fail = 0
            for c in dm.case_results:
                is_hang = c.timed_out or (c.case_id in tset)
                st = "HANG" if is_hang else c.status
                if is_hang:
                    n_hang += 1
                if st != "PASS":
                    n_fail += 1
            pass_plot_budget = max(0, max_inline_plots_per_dataset - n_fail)
            case_blocks: List[str] = []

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
                        reasons=c.reasons or (["Exceeded per-case timeout (terminated cleanly by harness)"] if is_hang else []),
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
                hang_cell = "<strong style='color:#991b1b;'>Yes</strong>" if is_hang else "<span style='color:#94a3b8;'>No</span>"
                inspector_body = _render_case_inspector_body(
                    case_for_render,
                    dataset_id=dm.dataset_id,
                    solver_name=sname,
                    solver_ref=sref,
                    include_svg=include_svg,
                )

                case_blocks.append(
                    f"<details id='{cdid}' class='pb-case' data-status='{'pass' if is_pass else 'fail'}' "
                    f"data-cid='{html.escape(c.case_id.lower())}' "
                    f"style='border-bottom:1px solid #e2e8f0;background:{row_bg};'>"
                    "<summary class='pb-case-sum' style='display:grid;"
                    "grid-template-columns:2.1fr 1.45fr 0.7fr 1.05fr 1.05fr 1.05fr 0.85fr;"
                    "gap:6px;align-items:center;padding:7px 10px;cursor:pointer;font-size:0.82rem;list-style:none;'>"
                    f"<span style='font-weight:600;color:#0f172a;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;' title='{html.escape(c.case_id)}'>"
                    f"<span class='pb-chev' style='display:inline-block;width:14px;color:#64748b;'>▸</span><code>{html.escape(c.local_id)}</code></span>"
                    f"<span>{_status_pill(eff_status)}</span>"
                    f"<span style='text-align:center;'>{hang_cell}</span>"
                    f"<span style='text-align:right;'><code>{html.escape(nr_disp)}</code></span>"
                    f"<span style='text-align:right;'><code>{_fmt_sci(case_for_render.bwd_err)}</code></span>"
                    f"<span style='text-align:right;'><code>{_fmt_sci(case_for_render.fwd_err)}</code></span>"
                    "<span class='pb-no-print' style='text-align:right;color:#2563eb;font-weight:600;font-size:0.76rem;'>Inspect &amp; Plot</span>"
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
                "<span style='background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.76rem;'>Passed</span>"
                if (dm.passed and n_hang == 0 and n_fail == 0)
                else "<span style='background:#fee2e2;color:#991b1b;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.76rem;'>Failed</span>"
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
                f"<span><strong>Dataset Cases:</strong> <code>{html.escape(sname)}</code> · <code>{html.escape(dm.dataset_id)}</code> "
                f"{panel_pill} <span style='color:#475569;font-size:0.80rem;margin-left:6px;'>{n_total} cases · {n_fail} failed · {n_hang} timed out</span>{trunc_note}</span>"
                "<span class='pb-no-print' style='color:#2563eb;font-size:0.78rem;font-weight:600;'>Click to toggle test cases ▾</span>"
                "</summary>"
                "<div style='padding:10px 12px;background:#fff;'>"
                "<div class='pb-toolbar pb-no-print' style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px;'>"
                f"<button type='button' class='pb-flt pb-flt-active' data-panel='{pid}' data-mode='all'>All ({n_total})</button>"
                f"<button type='button' class='pb-flt' data-panel='{pid}' data-mode='fail'>Failures &amp; Timeouts ({n_fail})</button>"
                f"<button type='button' class='pb-flt' data-panel='{pid}' data-mode='pass'>Passed ({n_pass})</button>"
                f"<input type='search' class='pb-search' data-panel='{pid}' placeholder='Filter by test case ID...' "
                "style='margin-left:auto;padding:4px 8px;border:1px solid #cbd5e1;border-radius:6px;font-size:0.80rem;min-width:190px;color:#0f172a;background:#fff;'/>"
                f"<button type='button' class='pb-exp-fail' data-panel='{pid}' "
                "style='padding:4px 8px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;cursor:pointer;font-size:0.76rem;color:#0f172a;'>Expand Failures</button>"
                f"<button type='button' class='pb-col-all' data-panel='{pid}' "
                "style='padding:4px 8px;border:1px solid #cbd5e1;border-radius:6px;background:#f8fafc;cursor:pointer;font-size:0.76rem;color:#0f172a;'>Collapse All</button>"
                "</div>"
                "<div style='border:1px solid #e2e8f0;border-radius:8px;overflow:hidden;'>"
                "<div style='display:grid;grid-template-columns:2.1fr 1.45fr 0.7fr 1.05fr 1.05fr 1.05fr 0.85fr;"
                "gap:6px;padding:7px 10px;background:#f1f5f9;border-bottom:1px solid #cbd5e1;font-size:0.76rem;font-weight:700;color:#334155;'>"
                "<span>Test Case ID (click to inspect)</span>"
                "<span>Outcome</span>"
                "<span style='text-align:center;'>Timed Out</span>"
                "<span style='text-align:right;' title='Number of real roots returned by solver vs expected 256-bit reference'>Real Roots (Solver / Exp.)</span>"
                "<span style='text-align:right;' title='Normalized polynomial residual |P(z)| / sum(|c_k| |z|^k)'>Backward Error</span>"
                "<span style='text-align:right;' title='Max distance from expected 256-bit reference roots'>Root Error</span>"
                "<span class='pb-no-print' style='text-align:right;'>Details</span>"
                "</div>"
                f"<div class='pb-case-list'>{''.join(case_blocks)}</div>"
                "</div>"
                "</div>"
                "</details>"
            )

    triage_rows: List[str] = []
    for sr in brep.solvers:
        sname = sr.metadata.name
        tset = set(timeout_map.get(sname, set()))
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
                f"<td style='padding:5px 8px;'>Exceeded per-case timeout (terminated cleanly by harness)</td></tr>"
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
            " <span class='pb-no-print' style='font-size:0.78rem;font-weight:400;color:#7f1d1d;'>(click any Test Case ID to jump to its polynomial, roots, and plot)</span>"
            if case_dom_map
            else ""
        )
        triage_block = (
            "<div style='background:#fff;border:1px solid #fecaca;border-radius:10px;padding:14px;margin-bottom:14px;'>"
            f"<h3 style='margin:0 0 10px 0;color:#991b1b;'>Failed &amp; Timed-Out Test Cases ({len(triage_rows)}){triage_hint}</h3>"
            "<table style='width:100%;border-collapse:collapse;font-size:0.84rem;color:#0f172a;'>"
            "<thead><tr style='background:#f8fafc;border-bottom:1px solid #e2e8f0;text-align:left;'>"
            "<th style='padding:6px 8px;'>Solver</th><th style='padding:6px 8px;'>Test Case ID</th>"
            "<th style='padding:6px 8px;'>Category</th><th style='padding:6px 8px;'>Diagnostic Detail</th>"
            "</tr></thead>"
            f"<tbody>{''.join(triage_rows[:60])}</tbody></table></div>"
        )
    else:
        triage_block = (
            "<div style='background:#f0fdf4;border:1px solid #86efac;border-radius:10px;padding:12px;margin-bottom:14px;color:#166534;font-weight:600;'>"
            "All executed test cases passed with 0 timeouts, 0 real-root count mismatches, and 0 accuracy failures."
            "</div>"
        )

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
            pill = (
                "<span style='background:#dcfce7;color:#166534;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;'>Passed</span>"
                if ok
                else "<span style='background:#fee2e2;color:#991b1b;padding:2px 7px;border-radius:4px;font-weight:700;font-size:0.74rem;'>Failed</span>"
            )
            m = dm.scalars
            bwd = _fmt_sci(m.get("bwd_max"))
            fwd_key = "fwd_max" if "fwd_max" in m else ("real_fwd_max" if "real_fwd_max" in m else "")
            fwd = _fmt_sci(m.get(fwd_key)) if fwd_key else "—"
            mis = int(m.get("nreal_mismatch_count", 0))
            pid = panel_id_map.get((sname, dm.dataset_id))
            if pid:
                row_attr = f" class='pb-ds-row' data-panel='{pid}' style='cursor:pointer;border-bottom:1px solid #e2e8f0;'"
                action_cell = (
                    f"<button type='button' class='pb-open-ds pb-no-print' data-panel='{pid}' "
                    "style='padding:3px 9px;border:1px solid #bfdbfe;background:#eff6ff;color:#1d4ed8;"
                    "border-radius:6px;cursor:pointer;font-size:0.76rem;font-weight:600;white-space:nowrap;'>"
                    f"Cases ({len(dm.case_results)}) ▸</button>"
                )
            else:
                row_attr = " style='border-bottom:1px solid #e2e8f0;'"
                action_cell = "<span style='color:#94a3b8;font-size:0.76rem;'>capture_cases=True</span>"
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
                f"<td class='pb-no-print' style='padding:6px 8px;text-align:right;'>{action_cell}</td>"
                f"</tr>"
            )

    exp_bar = ""
    exp_js = ""
    if show_export_bar:
        md_text = export_troubleshooting_markdown(brep, title=title, timeout_cases=timeout_cases)
        exp_bar = _export_toolbar_html(root_id, title, md_text)
        exp_js = _export_script_snippet(root_id, title)

    summary_block = (
        "<div style='background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:14px;'>"
        "<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px;'>"
        f"<h3 style='margin:0;color:#0f172a;'>{html.escape(title)}</h3>"
        f"{exp_bar}</div>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.84rem;color:#0f172a;'>"
        "<thead><tr style='background:#f8fafc;border-bottom:2px solid #cbd5e1;text-align:left;'>"
        "<th style='padding:6px 8px;'>Solver</th>"
        "<th style='padding:6px 8px;'>Dataset</th>"
        "<th style='padding:6px 8px;text-align:right;'>Test Cases</th>"
        "<th style='padding:6px 8px;text-align:center;'>Status</th>"
        "<th style='padding:6px 8px;text-align:right;'>Timeouts / Hangs</th>"
        "<th style='padding:6px 8px;text-align:right;' title='Cases where real root count differed from expected 256-bit reference'>Real-Root Mismatches</th>"
        "<th style='padding:6px 8px;text-align:right;' title='Worst normalized residual |P(z)| / sum(|c_k| |z|^k) across dataset'>Worst Backward Error</th>"
        "<th style='padding:6px 8px;text-align:right;' title='Worst distance from expected 256-bit reference roots across dataset'>Worst Root Error</th>"
        "<th class='pb-no-print' style='padding:6px 8px;text-align:right;'>Drilldown</th>"
        "</tr></thead>"
        f"<tbody>{''.join(ds_rows)}</tbody></table></div>"
    )

    drilldown_section = ""
    if panel_blocks:
        drilldown_section = (
            "<div style='margin-top:14px;'>"
            "<div class='pb-no-print' style='font-size:0.84rem;color:#334155;margin-bottom:4px;'>"
            "<strong>Dataset &amp; Test Case Drilldown:</strong> "
            "click any dataset row above (or panel below) to view test cases, then click any Test Case ID "
            "for algebraic / Python / C++ representations, expected reference vs. solver roots, and diagnostic plots."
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
        "root.querySelectorAll('.pb-tab-btn').forEach(function(btn){"
        "  btn.addEventListener('click',function(){"
        "    var g=btn.getAttribute('data-tabgroup');var t=btn.getAttribute('data-tab');"
        "    var card=root.querySelector('.pb-tab-card[data-tabgroup=\"'+g+'\"]');if(!card)return;"
        "    card.querySelectorAll('.pb-tab-btn').forEach(function(b){b.classList.remove('pb-tab-active');});"
        "    btn.classList.add('pb-tab-active');"
        "    card.querySelectorAll('.pb-tab-pane').forEach(function(pn){"
        "      pn.style.display=(pn.getAttribute('data-tab')===t)?'block':'none';"
        "    });"
        "  });"
        "});"
        "root.querySelectorAll('.pb-copy-tab').forEach(function(btn){"
        "  btn.addEventListener('click',function(){"
        "    var g=btn.getAttribute('data-tabgroup');"
        "    var card=root.querySelector('.pb-tab-card[data-tabgroup=\"'+g+'\"]');if(!card)return;"
        "    var active=card.querySelector('.pb-tab-btn.pb-tab-active');"
        "    var t=active?active.getAttribute('data-tab'):'alg';"
        "    var pane=card.querySelector('.pb-tab-pane[data-tab=\"'+t+'\"] .pb-tab-code');"
        "    if(pane&&navigator.clipboard){navigator.clipboard.writeText(pane.textContent||'');"
        "      var old=btn.textContent;btn.textContent='Copied!';setTimeout(function(){btn.textContent=old;},1200);}"
        "  });"
        "});"
        f"{exp_js}"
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
    """Render a 3-level interactive Multi-Issue Report Dashboard with Markdown / HTML / PDF export:
      Level 0: Issue Table (ID, Priority, Category, Title & Description, Live REPRODUCED / FIXED status)
      Level 1: Click an Issue -> Dataset Summary + Analysis / Suggested Fix
      Level 2: Click a Dataset -> Filterable Test Cases Table
      Level 3: Click a Case ID -> Tabbed Algebraic/Python/C++ views, Reference vs Solver Roots, SVG Plot
    """
    b = run_result.bundle
    root_id = f"pb_iss_{uuid.uuid4().hex[:8]}"
    md_full = export_issue_report_markdown(run_result)
    exp_bar = _export_toolbar_html(root_id, b.report_title, md_full)
    exp_js = _export_script_snippet(root_id, b.report_title)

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
        "<div style='display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:10px;'>"
        f"<div><h2 style='margin:0;font-size:1.15rem;color:#0f172a;'>{html.escape(b.report_title)}</h2>"
        f"<div style='font-size:0.82rem;color:#475569;margin-top:3px;'>"
        f"<strong>Solver:</strong> <code>{html.escape(run_result.solver_name)}</code> "
        f"(<code>{html.escape(run_result.solver_ref)}</code>){rec_line}</div></div>"
        "<div style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;'>"
        f"<span style='background:#f1f5f9;color:#0f172a;padding:4px 10px;border-radius:6px;font-weight:700;font-size:0.79rem;'>Issues: {len(run_result.results)}</span>"
        f"<span style='background:#fee2e2;color:#991b1b;padding:4px 10px;border-radius:6px;font-weight:700;font-size:0.79rem;'>Reproduced: {run_result.reproduced_count}</span>"
        f"<span style='background:#dcfce7;color:#166534;padding:4px 10px;border-radius:6px;font-weight:700;font-size:0.79rem;'>Fixed: {run_result.fixed_count}</span>"
        f"{exp_bar}"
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
        counts_txt = f"{r.total_cases} ({r.failed_cases} failed, {r.hang_cases} timed out)"

        table_rows.append(
            f"<tr class='pb-iss-row' data-panel='{panel_id}' style='cursor:pointer;border-bottom:1px solid #e2e8f0;'>"
            f"<td style='padding:7px 8px;'><code><strong>{html.escape(iss.id)}</strong></code></td>"
            f"<td style='padding:7px 8px;'>{_priority_pill(iss.priority)}</td>"
            f"<td style='padding:7px 8px;font-size:0.78rem;color:#334155;'><code>{html.escape(iss.category)}</code></td>"
            f"<td style='padding:7px 8px;'><div style='font-weight:600;color:#0f172a;'>{html.escape(iss.title)}</div>"
            f"<div style='font-size:0.79rem;color:#475569;margin-top:2px;'>{html.escape(iss.description)}</div></td>"
            f"<td style='padding:7px 8px;text-align:right;font-size:0.80rem;white-space:nowrap;'><code>{html.escape(counts_txt)}</code></td>"
            f"<td style='padding:7px 8px;text-align:center;'>{live_pill}</td>"
            f"<td class='pb-no-print' style='padding:7px 8px;text-align:right;'>"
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
            show_export_bar=False,
            solver_ref=run_result.solver_ref,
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
            "<span class='pb-no-print' style='color:#1d4ed8;font-size:0.80rem;font-weight:600;'>Click to toggle issue ▾</span>"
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
        "<th style='padding:6px 8px;'>Issue ID</th><th style='padding:6px 8px;'>Priority</th>"
        "<th style='padding:6px 8px;'>Category</th><th style='padding:6px 8px;'>Title &amp; Description</th>"
        "<th style='padding:6px 8px;text-align:right;'>Test Cases</th><th style='padding:6px 8px;text-align:center;'>Live Status</th>"
        "<th class='pb-no-print' style='padding:6px 8px;text-align:right;'>Action</th>"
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
            "<div class='pb-no-print' style='margin-top:14px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:10px 14px;font-size:0.82rem;color:#334155;'>"
            "<strong>Further Analysis &amp; Documentation:</strong> "
            "<a href='https://github.com/cristianburrini/polybench/blob/master/docs/README.md' target='_blank' rel='noopener' style='color:#1d4ed8;'>Documentation Hub</a> · "
            "<a href='https://github.com/cristianburrini/polybench/blob/master/docs/datasets.md' target='_blank' rel='noopener' style='color:#1d4ed8;'>Dataset Catalog (51 shards)</a> · "
            "<a href='https://github.com/cristianburrini/polybench/blob/master/docs/api_python.md' target='_blank' rel='noopener' style='color:#1d4ed8;'>Python API</a> · "
            "<a href='https://github.com/cristianburrini/polybench/blob/master/docs/api_cpp.md' target='_blank' rel='noopener' style='color:#1d4ed8;'>C++ API</a> · "
            "<a href='https://colab.research.google.com/github/cristianburrini/polybench/blob/master/notebooks/01_api_and_case_analysis.ipynb' target='_blank' rel='noopener' style='color:#1d4ed8;'>API &amp; Custom Analysis Demo (Colab)</a>"
            "</div>"
        )

    style_block = (
        f"<style>#{root_id} .pb-iss-row:hover {{ background:#f8fafc; }} "
        f"@media print {{ #{root_id} .pb-no-print {{ display:none !important; }} }}</style>"
    )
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
        f"{exp_js}"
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


def render_issue_loader_html(
    *,
    callback_name: str = "polybench.run_issue_ui",
    initial_report_html: str = "",
    has_colab_backend: bool = False,
) -> str:
    """Render an intuitive Drag-and-Drop / File Picker + Multi-Line Textarea loader card
    for Google Colab and static preview."""
    lid = f"pb_ldr_{uuid.uuid4().hex[:8]}"
    colab_hint = (
        ""
        if has_colab_backend
        else (
            "<div style='margin-top:8px;font-size:0.78rem;color:#64748b;'>"
            "<em>Interactive drag-and-drop execution activates automatically when running in Google Colab (or JupyterLab with ipywidgets).</em>"
            "</div>"
        )
    )
    js_backend = "true" if has_colab_backend else "false"
    cb_js = json.dumps(callback_name)

    return (
        f"<div id='{lid}' style='font-family:system-ui,-apple-system,sans-serif;color:#0f172a;'>"
        "<div class='pb-no-print' style='background:#fff;border:1px solid #cbd5e1;border-radius:12px;padding:16px 18px;margin-bottom:16px;'>"
        "<h3 style='margin:0 0 6px 0;font-size:1.02rem;color:#0f172a;'>Load an Issue Report Bundle</h3>"
        "<p style='margin:0 0 12px 0;font-size:0.83rem;color:#475569;'>"
        "Drop a <code>.json</code> / <code>.txt</code> report file below, choose a file from your computer, "
        "or paste a <code>pbissue1:...</code> token / JSON bundle into the text box."
        "</p>"
        "<div class='pb-dropzone' "
        "style='border:2px dashed #94a3b8;border-radius:10px;padding:18px;text-align:center;background:#f8fafc;cursor:pointer;transition:border-color 0.15s,background 0.15s;'>"
        "<div style='font-size:0.88rem;font-weight:600;color:#1e293b;'>Drag &amp; drop a report bundle file here</div>"
        "<div style='font-size:0.78rem;color:#64748b;margin:4px 0 10px 0;'>Supports .json bundles and .txt files containing a pbissue1:... token</div>"
        "<label style='display:inline-block;padding:6px 14px;background:#eff6ff;border:1px solid #93c5fd;color:#1d4ed8;border-radius:6px;font-size:0.81rem;font-weight:600;cursor:pointer;'>"
        "Choose File from Computer"
        "<input type='file' class='pb-file-input' accept='.json,.txt,application/json,text/plain' style='display:none;'/>"
        "</label>"
        "<div class='pb-file-status' style='margin-top:8px;font-size:0.79rem;color:#166534;font-weight:600;'></div>"
        "</div>"
        "<div style='margin-top:12px;'>"
        "<label style='display:block;font-size:0.82rem;font-weight:600;color:#334155;margin-bottom:4px;'>"
        "Or paste <code>pbissue1:...</code> token, raw JSON bundle, or HTTPS URL:</label>"
        "<textarea class='pb-textarea' rows='5' placeholder='Paste pbissue1:... token or full JSON bundle here...' "
        "style='width:100%;box-sizing:border-box;padding:9px 10px;border:1px solid #cbd5e1;border-radius:8px;"
        "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:0.80rem;color:#0f172a;background:#fff;resize:vertical;'></textarea>"
        "</div>"
        "<div style='display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:10px;'>"
        "<input type='text' class='pb-ref-input' placeholder='Optional: override solver commit SHA or branch to verify a fix' "
        "style='flex:1 1 260px;padding:7px 10px;border:1px solid #cbd5e1;border-radius:6px;font-size:0.81rem;color:#0f172a;background:#fff;'/>"
        "<button type='button' class='pb-run-btn' "
        "style='padding:8px 16px;background:#1d4ed8;color:#fff;border:none;border-radius:6px;font-size:0.83rem;font-weight:700;cursor:pointer;'>Run Issue Report ▶</button>"
        "<button type='button' class='pb-demo-btn' "
        "style='padding:8px 14px;background:#f1f5f9;color:#0f172a;border:1px solid #cbd5e1;border-radius:6px;font-size:0.81rem;font-weight:600;cursor:pointer;'>Run Built-In Demo</button>"
        "</div>"
        "<div class='pb-run-status' style='margin-top:8px;font-size:0.81rem;color:#334155;'></div>"
        f"{colab_hint}"
        "</div>"
        f"<div class='pb-report-out'>{initial_report_html}</div>"
        "<script>(function(){"
        f"var box=document.getElementById('{lid}');if(!box)return;"
        "var dz=box.querySelector('.pb-dropzone');"
        "var fi=box.querySelector('.pb-file-input');"
        "var fs=box.querySelector('.pb-file-status');"
        "var ta=box.querySelector('.pb-textarea');"
        "var ri=box.querySelector('.pb-ref-input');"
        "var rb=box.querySelector('.pb-run-btn');"
        "var db=box.querySelector('.pb-demo-btn');"
        "var st=box.querySelector('.pb-run-status');"
        "var out=box.querySelector('.pb-report-out');"
        "function loadFile(file){"
        "  if(!file)return;"
        "  var rdr=new FileReader();"
        "  rdr.onload=function(ev){ta.value=String(ev.target.result||'');fs.textContent='Loaded file: '+file.name+' ('+file.size+' bytes) — click Run Issue Report.';};"
        "  rdr.readAsText(file);"
        "}"
        "fi.addEventListener('change',function(){if(fi.files&&fi.files[0])loadFile(fi.files[0]);});"
        "dz.addEventListener('dragover',function(ev){ev.preventDefault();dz.style.borderColor='#2563eb';dz.style.background='#eff6ff';});"
        "dz.addEventListener('dragleave',function(){dz.style.borderColor='#94a3b8';dz.style.background='#f8fafc';});"
        "dz.addEventListener('drop',function(ev){ev.preventDefault();dz.style.borderColor='#94a3b8';dz.style.background='#f8fafc';"
        "  if(ev.dataTransfer&&ev.dataTransfer.files&&ev.dataTransfer.files[0])loadFile(ev.dataTransfer.files[0]);});"
        "function activateScripts(container){"
        "  container.querySelectorAll('script').forEach(function(old){"
        "    if(old.type&&old.type!=='text/javascript')return;"
        "    var s=document.createElement('script');s.textContent=old.textContent;old.parentNode.replaceChild(s,old);"
        "  });"
        "}"
        "async function executePayload(payload){"
        f"  if(!{js_backend}||typeof google==='undefined'||!google.colab||!google.colab.kernel){{"
        "    st.style.color='#b45309';st.textContent='Live button execution requires Google Colab (or run the Python cell directly in Jupyter).';return;"
        "  }}"
        "  st.style.color='#1d4ed8';st.textContent='Running solver on all issues in bundle (compiling/fetching if needed)...';"
        "  rb.disabled=true;db.disabled=true;"
        "  try{"
        f"    var res=await google.colab.kernel.invokeFunction({cb_js},[payload,ri.value.trim()],{{}});"
        "    var data=res&&res.data&&res.data['application/json']?res.data['application/json']:null;"
        "    if(data&&data.ok){"
        "      out.innerHTML=data.html;activateScripts(out);"
        "      st.style.color='#166534';st.textContent='Completed: '+data.summary;"
        "    }else{"
        "      st.style.color='#dc2626';st.textContent='Error: '+(data&&data.error?data.error:'Unexpected kernel response');"
        "    }"
        "  }catch(err){st.style.color='#dc2626';st.textContent='Execution failed: '+err;}"
        "  finally{rb.disabled=false;db.disabled=false;}"
        "}"
        "rb.addEventListener('click',function(){executePayload(ta.value.trim());});"
        "db.addEventListener('click',function(){executePayload('__DEMO__');});"
        "})();</script>"
        "</div>"
    )


def show_issue_report_launcher(
    store: Any,
    *,
    default_bundle: Optional[Union[IssueBundle, Dict[str, Any], str, Path]] = None,
    custom_adapter: Any = None,
    repo_root: Optional[Path] = None,
    auto_run_demo: bool = True,
) -> None:
    """Display an intuitive interactive Issue Report Loader UI:
      - In Google Colab: Drag-and-Drop / File Picker + multi-line Textarea wired to Python via `google.colab.output`.
      - In JupyterLab / VS Code (with `ipywidgets`): native FileUpload + Textarea + Run button.
      - In headless / static execution: renders the loader card + built-in demo (or `default_bundle`) output.
    """

    def _run_and_render(payload: str, ref_override: str) -> Tuple[str, str]:
        if (not payload or payload == "__DEMO__") and default_bundle is not None:
            b = load_issue_bundle(default_bundle)
        elif payload:
            b = load_issue_bundle(payload)
        else:
            raise ValueError("Please drop a .json/.txt file or paste a pbissue1:... token / JSON bundle first.")
        res = run_issue_bundle(
            b,
            store,
            adapter=custom_adapter,
            solver_ref_override=ref_override or None,
            repo_root=repo_root,
        )
        summary = f"{len(res.results)} issues ({res.reproduced_count} reproduced, {res.fixed_count} fixed)"
        return render_issue_report_html(res), summary

    # 1. Google Colab native callback path (true drag-and-drop + textarea!)
    try:
        from google.colab import output as colab_output  # type: ignore[import-not-found]
        from IPython.display import JSON  # type: ignore[import-not-found]

        cb_name = f"polybench.run_issue_{uuid.uuid4().hex[:6]}"

        def _colab_cb(payload: str, ref_override: str) -> Any:
            try:
                rep_html, summary = _run_and_render(payload, ref_override)
                return JSON({"ok": True, "html": rep_html, "summary": summary})
            except Exception as exc:
                return JSON({"ok": False, "error": str(exc)})

        colab_output.register_callback(cb_name, _colab_cb)
        init_html = ""
        if auto_run_demo and default_bundle is not None:
            init_html, _ = _run_and_render("__DEMO__", "")
        _display_html(
            render_issue_loader_html(
                callback_name=cb_name,
                initial_report_html=init_html,
                has_colab_backend=True,
            )
        )
        return
    except Exception:
        pass

    # 2. JupyterLab / VS Code ipywidgets path (when running interactively with a live kernel)
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]
        from IPython.display import HTML, clear_output, display  # type: ignore[import-not-found]
        import ipywidgets as widgets  # type: ignore[import-not-found]

        ip = get_ipython()
        # Only use ipywidgets if running in an interactive frontend (not headless nbclient/test)
        if ip is not None and getattr(ip, "kernel", None) is not None and not getattr(ip, "_pb_headless", False):
            # In nbclient headless execution, ipywidgets views are blank on GitHub; detect via env
            import os

            if os.environ.get("POLYBENCH_HEADLESS_NB") != "1":
                uploader = widgets.FileUpload(accept=".json,.txt", multiple=False, description="Upload .json/.txt")
                textarea = widgets.Textarea(
                    placeholder="Or paste pbissue1:... token, raw JSON bundle, or HTTPS URL...",
                    layout=widgets.Layout(width="100%", height="110px"),
                )
                ref_box = widgets.Text(
                    placeholder="Optional: override solver commit SHA or branch to verify a fix",
                    layout=widgets.Layout(width="60%"),
                )
                run_btn = widgets.Button(description="Run Issue Report", button_style="primary")
                demo_btn = widgets.Button(description="Run Built-In Demo")
                out_area = widgets.Output()

                def _on_upload(change: Any) -> None:
                    val = change["new"]
                    if not val:
                        return
                    item = val[0] if isinstance(val, (list, tuple)) else next(iter(val.values()))
                    raw = item["content"].tobytes() if hasattr(item["content"], "tobytes") else bytes(item["content"])
                    textarea.value = raw.decode("utf-8")

                uploader.observe(_on_upload, names="value")

                def _exec(payload: str) -> None:
                    with out_area:
                        clear_output(wait=True)
                        try:
                            rep_html, _ = _run_and_render(payload, ref_box.value.strip())
                            display(HTML(rep_html))
                        except Exception as exc:
                            display(HTML(f"<div style='color:#dc2626;font-weight:600;'>Error: {html.escape(str(exc))}</div>"))

                run_btn.on_click(lambda _: _exec(textarea.value.strip()))
                demo_btn.on_click(lambda _: _exec("__DEMO__"))

                display(widgets.VBox([uploader, textarea, widgets.HBox([ref_box, run_btn, demo_btn]), out_area]))
                if auto_run_demo and default_bundle is not None:
                    _exec("__DEMO__")
                return
    except Exception:
        pass

    # 3. Headless / static fallback (renders dropzone + textarea UI + initial demo report)
    init_html = ""
    if auto_run_demo and default_bundle is not None:
        init_html, _ = _run_and_render("__DEMO__", "")
    _display_html(
        render_issue_loader_html(
            initial_report_html=init_html,
            has_colab_backend=False,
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
        "algebraic_form": format_polynomial_algebraic(coeffs.tolist(), is_complex=bool(ds.header.is_complex_coeffs)),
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
    """Plot side-by-side (1) complex root plane and (2) real-axis P(x) curve for visual debugging."""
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

    ax0.axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
    ax0.axvline(0.0, color="#94a3b8", lw=0.8, ls="--")
    ax0.scatter(ora.real, ora.imag, s=90, facecolors="none", edgecolors="#2563eb", linewidths=2.0, label="256-bit Reference", zorder=4)

    if timed_out:
        ax0.text(0.5, 0.5, f"{solver_name}\nTIMEOUT / HANG", transform=ax0.transAxes,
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

    title_extra = " [TIMEOUT]" if timed_out else (
        f" | Real roots: expected={info['exact_nreal']} vs solver={solver_nreal}" if solver_nreal is not None else ""
    )
    ax0.set_title(f"Complex Root Plane: {info['case_id']}{title_extra}", fontsize=10)
    ax0.set_xlabel("Real Part")
    ax0.set_ylabel("Imaginary Part")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="best", fontsize=8.5)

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
            ax1.scatter(ora_r, np.zeros_like(ora_r), s=95, facecolors="none", edgecolors="#2563eb", linewidths=2.0, label="Expected real roots", zorder=4)
        if (not timed_out) and (solver_roots is not None):
            z_sol = np.asarray(solver_roots, dtype=np.complex128)
            nr = solver_nreal if (solver_nreal is not None and solver_nreal >= 0) else len(z_sol)
            got_r = [float(z.real) for z in z_sol[:nr] if np.isfinite(z) and abs(z.imag) <= 1e-10 * max(1.0, abs(z))]
            if got_r:
                ax1.scatter(got_r, np.zeros(len(got_r)), s=65, marker="x", color="#dc2626", linewidths=2.0, label=f"{solver_name} real roots", zorder=5)
        ax1.set_title("Real-Axis Profile y = asinh(P(x) / scale)", fontsize=10)
        ax1.set_xlabel("x (real axis)")
        ax1.set_ylabel("asinh(P(x) / scale)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig
