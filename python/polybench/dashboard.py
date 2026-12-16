# SPDX-License-Identifier: MIT
"""Zero-dependency Accuracy x Performance Dashboard & Regression Engine for polybench.

Consumes standardized `report_schema_v1.json` outputs produced by any C++ or Python
`polybench` runner, organizes datasets into canonical Scenario Classes, validates
Scenario-Class Contract completeness (missing required cells = RED), checks same-HW
relative speed regressions (AMBER WARN on non-reference desktop CI runners; HARD FAIL
on certified reference hardware), and generates:
  - Self-contained interactive HTML dashboard (`index.html`, zero external CDN deps)
  - GitHub-flavored Markdown report (`DASHBOARD.md`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as _dt
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# Canonical 15 Standard + 16th Large-N Soak Scenario Classes
SCENARIO_CLASSES: List[Tuple[str, str]] = [
    ("toms_table1", "1. ACM TOMS Table 1–26 (Strict Table 2)"),
    ("quartic_samples", "2. Quartic Samples A–F (Real)"),
    ("near_biquad", "3. Near-Biquadratic Stress (Real & Complex + d20)"),
    ("extreme_scales", "4. Extreme Scales & B1–B5 Regressions (Real & Complex)"),
    ("quartic_cmplx", "5. Complex Quartics C1–C3"),
    ("low_degree_real", "6. Low-Degree Real (D = 1..3)"),
    ("med_degree_real", "7. Medium-Degree Real (D = 5..16)"),
    ("high_degree_real", "8. High-Degree & D>64 Fallback (D = 20..70)"),
    ("cmplx_general", "9. Complex General-Degree (D = 8, 16)"),
    ("warm_start", "10. Warm-Start Continuation (Real & Complex)"),
    ("fp32_tier_a", "11. FP32 Tier-A (Real & Complex, 24-bit)"),
    ("ill_cond_clusters", "12. Ill-Conditioned, Clusters & Multiplicity"),
    ("industry_classics", "13. Industry Classic Suites (Jenkins–Traub & MPSolve)"),
    ("tier3_mp", "14. Tier-3 Multiprecision (Aurentz 1–20, deg 5..252)"),
    ("graphics_raytracing", "15. Graphics & Ray-Tracing [0, 1] (Torus, Grazing, Bézier, CCD)"),
    ("large_n_soak", "16. Large-N Memory, GPU & Statistical Tail Soak"),
]

STANDARD_SCENARIO_CLASSES: List[Tuple[str, str]] = [
    (k, v) for k, v in SCENARIO_CLASSES if k != "large_n_soak"
]

SCENARIO_LABELS: Dict[str, str] = dict(SCENARIO_CLASSES)
SCENARIO_ORDER: Dict[str, int] = {k: i for i, (k, _) in enumerate(SCENARIO_CLASSES)}

HW_TIER_BANNERS: Dict[str, Tuple[str, str]] = {
    "ci-regression-only": (
        "warn",
        "CI Regression Hardware Only (Non-Reference Desktop HW): Authoritative for functional accuracy "
        "and same-HW relative version comparison. Raw ns/poly values are NOT certified market benchmarks — "
        "Certified Reference Hardware TBD.",
    ),
    "provisional-market-hw": (
        "warn",
        "Provisional Benchmark Hardware (Certified Reference HW TBD): All competitors were executed "
        "back-to-back on the exact same machine for valid relative speedup & accuracy-Pareto comparison. "
        "Absolute ns/poly timings will be re-certified once Reference Hardware is provisioned.",
    ),
    "cloud-snapshot": (
        "info",
        "Cloud VM Snapshot (Shared Runner): Authoritative for functional accuracy across OS/compilers; "
        "speed numbers are informational snapshots (excluded from hard timing gates).",
    ),
    "certified-reference": (
        "ok",
        "Certified Reference Benchmark Hardware: Fixed-frequency isolated hardware validated for both "
        "functional accuracy and hard performance regression gating.",
    ),
}


def classify_dataset(dataset_id: str, tags: Sequence[str] = ()) -> str:
    """Map a dataset_id (and optional tags) to a canonical Scenario Class key."""
    did = dataset_id.lower()
    tset = {t.lower() for t in tags}
    if did.startswith("soak_") or did.startswith("proc_") or "large_n_soak" in tset:
        return "large_n_soak"
    if "toms_table1" in did or "table1" in did:
        return "toms_table1"
    if did.startswith("gfx_") or "graphics" in tset or "ray_tracing" in tset:
        return "graphics_raytracing"
    if did.startswith("quartic_sample_") or did.startswith("perf_quartic_real"):
        return "quartic_samples"
    if "near_biquad" in did:
        return "near_biquad"
    if "extreme_scales" in did:
        return "extreme_scales"
    if did.startswith("quartic_cmplx_c") or did.startswith("perf_quartic_cmplx"):
        return "quartic_cmplx"
    if did.startswith("fp32_") or "fp32" in tset:
        return "fp32_tier_a"
    if did.startswith("warm_") or "warm_start" in tset:
        return "warm_start"
    if "aurentz" in did or "tier_c" in tset or "multiprecision" in tset:
        return "tier3_mp"
    if "jenkins_traub" in did or "mpsolve_poltests" in did or "industry_classic" in tset:
        return "industry_classics"
    if any(k in did for k in ("wilkinson", "mignotte", "multiplicity", "tight_clusters")):
        return "ill_cond_clusters"
    if "cmplx" in did and did.startswith("poly_"):
        return "cmplx_general"
    if did in ("poly_well_cond_d01", "poly_well_cond_d02", "poly_well_cond_d03"):
        return "low_degree_real"
    if did in ("poly_well_cond_d05", "poly_well_cond_d08", "poly_well_cond_d12", "poly_well_cond_d16") or did.startswith(("perf_poly_d08", "perf_poly_d16")):
        return "med_degree_real"
    if did in ("poly_well_cond_d20", "poly_well_cond_d32", "poly_well_cond_d64", "poly_well_cond_d70") or did.startswith(("perf_poly_d20", "perf_poly_d32")):
        return "high_degree_real"
    return "other"


@dataclass
class RunEnvironment:
    platform: str = "linux-x86_64"
    compiler: str = "unknown"
    entry_point: str = "cpp"
    hw_tier: str = "ci-regression-only"
    cpu_model: str = "unknown"
    commit_sha: str = "local"
    branch: str = "unknown"
    timestamp_utc: str = ""
    cpu_cores: int = 0
    cpu_threads: int = 0
    omp_threads: int = 0
    omp_chunk: int = 0
    methodology_notes: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp_utc:
            self.timestamp_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "platform": self.platform,
            "compiler": self.compiler,
            "entry_point": self.entry_point,
            "hw_tier": self.hw_tier,
            "cpu_model": self.cpu_model,
            "commit_sha": self.commit_sha,
            "branch": self.branch,
            "timestamp_utc": self.timestamp_utc,
            "cpu_cores": self.cpu_cores,
            "cpu_threads": self.cpu_threads,
            "omp_threads": self.omp_threads,
            "omp_chunk": self.omp_chunk,
            "methodology_notes": self.methodology_notes,
        }


def _finite_max(vals: Sequence[Optional[float]]) -> Optional[float]:
    fin = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return max(fin) if fin else None


def _finite_median(vals: Sequence[Optional[float]]) -> Optional[float]:
    fin = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)) and float(v) > 0.0)
    if not fin:
        return None
    mid = len(fin) // 2
    return fin[mid] if (len(fin) % 2 == 1) else 0.5 * (fin[mid - 1] + fin[mid])


def _finite_min(vals: Sequence[Optional[float]]) -> Optional[float]:
    fin = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return min(fin) if fin else None


def summarize_report_to_snapshot(
    report: Dict[str, Any],
    env: RunEnvironment,
    *,
    required_classes: Optional[Sequence[str]] = None,
    required_datasets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Convert one or more solver blocks in a `report_schema_v1` dict into a compact
    dashboard snapshot grouped by Scenario Class, evaluating contract completeness."""
    solvers_out: List[Dict[str, Any]] = []
    covered_classes: set[str] = set()
    covered_datasets: set[str] = set()
    any_failure = False

    for sr in report.get("solvers", []):
        md = sr.get("metadata", {})
        by_class: Dict[str, List[Dict[str, Any]]] = {}
        active_datasets: List[Dict[str, Any]] = []
        for dm in sr.get("datasets", []):
            if dm.get("skipped", False):
                continue
            did = str(dm.get("dataset_id", ""))
            cls = classify_dataset(did, dm.get("tags", []))
            covered_classes.add(cls)
            covered_datasets.add(did)
            by_class.setdefault(cls, []).append(dm)
            active_datasets.append(dm)

        class_rows: Dict[str, Dict[str, Any]] = {}
        for cls, items in sorted(by_class.items(), key=lambda kv: SCENARIO_ORDER.get(kv[0], 99)):
            ns_vals = [it.get("metrics", {}).get("ns_per_poly_median") for it in items]
            ns_p90_vals = [it.get("metrics", {}).get("ns_per_poly_p90") for it in items]
            ns_p99_vals = [it.get("metrics", {}).get("ns_per_poly_p99") for it in items]
            win_vals = [it.get("metrics", {}).get("timed_window_ms") for it in items]
            bwd_p50_vals = [it.get("metrics", {}).get("bwd_p50", it.get("metrics", {}).get("bwd_median", it.get("metrics", {}).get("first_root_bwd_p50", it.get("metrics", {}).get("interval_bwd_p50")))) for it in items]
            bwd_p99_vals = [it.get("metrics", {}).get("bwd_p99", it.get("metrics", {}).get("first_root_bwd_p99", it.get("metrics", {}).get("interval_bwd_p99"))) for it in items]
            bwd_vals = [it.get("metrics", {}).get("bwd_max", it.get("metrics", {}).get("first_root_bwd_max", it.get("metrics", {}).get("interval_bwd_max"))) for it in items]
            fwd_p50_vals = [it.get("metrics", {}).get("fwd_p50", it.get("metrics", {}).get("fwd_median", it.get("metrics", {}).get("first_root_fwd_p50", it.get("metrics", {}).get("interval_fwd_p50", it.get("metrics", {}).get("real_fwd_p50"))))) for it in items]
            fwd_p99_vals = [it.get("metrics", {}).get("fwd_p99", it.get("metrics", {}).get("first_root_fwd_p99", it.get("metrics", {}).get("interval_fwd_p99", it.get("metrics", {}).get("real_fwd_p99")))) for it in items]
            fwd_vals = [it.get("metrics", {}).get("fwd_max", it.get("metrics", {}).get("first_root_fwd_max", it.get("metrics", {}).get("interval_fwd_max", it.get("metrics", {}).get("real_fwd_max")))) for it in items]
            warm_vals = [it.get("metrics", {}).get("warm_hit_rate_pct") for it in items if "warm_hit_rate_pct" in it.get("metrics", {})]
            cert_vals = [it.get("metrics", {}).get("certification_rate") for it in items if "certification_rate" in it.get("metrics", {})]
            nreal_mm = sum(float(it.get("metrics", {}).get("nreal_well_cond_mismatches", 0.0)) for it in items)
            fc = sum(float(it.get("metrics", {}).get("false_certifications", 0.0)) for it in items)
            rf = sum(float(it.get("metrics", {}).get("rouche_bijection_failures", 0.0)) for it in items)
            d20_reg = sum(float(it.get("metrics", {}).get("d20_regressions", 0.0)) for it in items)
            t1_v = sum(float(it.get("metrics", {}).get("toms_table1_violations", 0.0)) for it in items)
            passed = all(bool(it.get("passed", True)) for it in items)
            if not passed:
                any_failure = True
            class_rows[cls] = {
                "label": SCENARIO_LABELS.get(cls, cls),
                "datasets": [str(it.get("dataset_id", "")) for it in items],
                "count": int(sum(int(it.get("count", 0)) for it in items)),
                "ns_per_poly_median": _finite_median(ns_vals),
                "ns_per_poly_p90": _finite_median(ns_p90_vals),
                "ns_per_poly_p99": _finite_median(ns_p99_vals),
                "timed_window_ms": _finite_min(win_vals),
                "bwd_p50": _finite_max(bwd_p50_vals),
                "bwd_p99": _finite_max(bwd_p99_vals),
                "bwd_max": _finite_max(bwd_vals),
                "fwd_p50": _finite_max(fwd_p50_vals),
                "fwd_p99": _finite_max(fwd_p99_vals),
                "fwd_max": _finite_max(fwd_vals),
                "warm_hit_rate_pct": _finite_min(warm_vals),
                "certification_rate": _finite_min(cert_vals),
                "nreal_well_cond_mismatches": nreal_mm,
                "false_certifications": fc,
                "rouche_bijection_failures": rf,
                "d20_regressions": d20_reg,
                "toms_table1_violations": t1_v,
                "passed": passed,
            }

        solver_passed = bool(sr.get("passed", True)) and all(r["passed"] for r in class_rows.values())
        if not solver_passed:
            any_failure = True

        solvers_out.append({
            "name": str(md.get("name", "unknown")),
            "version": str(md.get("version", "")),
            "isa": str(md.get("isa", "")),
            "threads": int(md.get("threads", 1)),
            "coeff_type": str(md.get("coeff_type", "FP64")),
            "precision_bits": int(md.get("precision_bits", 53)),
            "passed": solver_passed,
            "failure_count": len(sr.get("failures", [])),
            "sample_failures": sr.get("failures", [])[:15],
            "by_class": class_rows,
        })

    missing_classes = [c for c in (required_classes or []) if c not in covered_classes]
    missing_datasets = [d for d in (required_datasets or []) if d not in covered_datasets]
    contract_passed = (len(missing_classes) == 0) and (len(missing_datasets) == 0)
    overall_passed = (not any_failure) and contract_passed

    return {
        "schema_version": 1,
        "env": env.to_dict(),
        "mode": str(report.get("mode", "full")),
        "seed": report.get("seed", 0),
        "overall_passed": overall_passed,
        "contract_passed": contract_passed,
        "missing_classes": missing_classes,
        "missing_datasets": missing_datasets,
        "covered_classes": sorted(covered_classes, key=lambda c: SCENARIO_ORDER.get(c, 99)),
        "solvers": solvers_out,
    }


def merge_reports_to_snapshot(
    report_paths: Sequence[Union[str, Path]],
    env: RunEnvironment,
    *,
    required_classes: Optional[Sequence[str]] = None,
    required_datasets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Merge multiple `report_schema_v1.json` files from the same environment/run into one snapshot."""
    combined: Dict[str, Any] = {"schema_version": 1, "mode": "full", "seed": 0, "solvers": []}
    for rp in report_paths:
        data = json.loads(Path(rp).read_text(encoding="utf-8"))
        combined["mode"] = data.get("mode", combined["mode"])
        combined["seed"] = data.get("seed", combined["seed"])
        combined["solvers"].extend(data.get("solvers", []))
    return summarize_report_to_snapshot(
        combined, env, required_classes=required_classes, required_datasets=required_datasets
    )


def load_history(history_path: Union[str, Path]) -> List[Dict[str, Any]]:
    p = Path(history_path)
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def append_snapshot(history_path: Union[str, Path], snapshot: Dict[str, Any], max_entries: int = 500) -> List[Dict[str, Any]]:
    p = Path(history_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = load_history(p)
    rows.append(snapshot)
    if len(rows) > max_entries:
        rows = rows[-max_entries:]
    p.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n", encoding="utf-8")
    return rows


@dataclass
class RegressionFinding:
    severity: str  # "FAIL" | "WARN"
    kind: str      # "accuracy" | "contract" | "performance"
    solver: str
    scenario_class: str
    message: str


@dataclass
class RegressionReport:
    passed: bool
    hard_fail_count: int
    warn_count: int
    findings: List[RegressionFinding] = field(default_factory=list)


def check_regression(
    current: Dict[str, Any],
    history: Sequence[Dict[str, Any]],
    *,
    max_slowdown_pct: float = 15.0,
    rolling_window: int = 5,
) -> RegressionReport:
    """Check accuracy, contract completeness, and same-HW relative speed regressions.

    Policy:
      - Missing required Scenario Classes / datasets -> HARD FAIL (RED)
      - Any solver / dataset accuracy or certification failure -> HARD FAIL (RED)
      - Throughput slowdown > max_slowdown_pct vs rolling same-HW median:
          * hw_tier == 'certified-reference' -> HARD FAIL (RED)
          * hw_tier in ('ci-regression-only', 'provisional-market-hw', 'cloud-snapshot') -> AMBER WARN
    """
    findings: List[RegressionFinding] = []
    env = current.get("env", {})
    hw_tier = str(env.get("hw_tier", "ci-regression-only"))
    plat = str(env.get("platform", ""))
    ep = str(env.get("entry_point", ""))

    for mc in current.get("missing_classes", []):
        findings.append(RegressionFinding(
            severity="FAIL",
            kind="contract",
            solver="(contract)",
            scenario_class=mc,
            message=f"Required scenario class '{SCENARIO_LABELS.get(mc, mc)}' has no test coverage (MISSING)",
        ))
    for md in current.get("missing_datasets", []):
        findings.append(RegressionFinding(
            severity="FAIL",
            kind="contract",
            solver="(contract)",
            scenario_class=classify_dataset(md),
            message=f"Required dataset '{md}' was not executed (MISSING)",
        ))

    # Filter prior history to the exact same platform + entry_point + commit != current
    cur_sha = str(env.get("commit_sha", ""))
    same_hw = [
        h for h in history
        if h.get("env", {}).get("platform") == plat
        and h.get("env", {}).get("entry_point") == ep
        and (not cur_sha or h.get("env", {}).get("commit_sha") != cur_sha or h is not current)
    ][-rolling_window:]

    for sr in current.get("solvers", []):
        sname = sr.get("name", "unknown")
        for cls, row in sr.get("by_class", {}).items():
            if not row.get("passed", True):
                findings.append(RegressionFinding(
                    severity="FAIL",
                    kind="accuracy",
                    solver=sname,
                    scenario_class=cls,
                    message=(
                        f"Accuracy/gate failure in {row.get('label', cls)}: "
                        f"bwd_max={_fmt_sci(row.get('bwd_max'))}, fwd_max={_fmt_sci(row.get('fwd_max'))}, "
                        f"false_certs={int(row.get('false_certifications', 0))}, "
                        f"d20_reg={int(row.get('d20_regressions', 0))}, "
                        f"t1_viol={int(row.get('toms_table1_violations', 0))}"
                    ),
                ))
            cur_ns = row.get("ns_per_poly_median")
            if cur_ns is None or cur_ns <= 0 or hw_tier == "cloud-snapshot":
                continue
            prev_vals: List[float] = []
            for h in same_hw:
                for psr in h.get("solvers", []):
                    if psr.get("name") == sname:
                        prow = psr.get("by_class", {}).get(cls)
                        if prow and prow.get("ns_per_poly_median"):
                            prev_vals.append(float(prow["ns_per_poly_median"]))
            base_ns = _finite_median(prev_vals)
            if base_ns and base_ns > 0:
                delta_pct = 100.0 * (float(cur_ns) - base_ns) / base_ns
                if delta_pct > max_slowdown_pct:
                    sev = "FAIL" if hw_tier == "certified-reference" else "WARN"
                    findings.append(RegressionFinding(
                        severity=sev,
                        kind="performance",
                        solver=sname,
                        scenario_class=cls,
                        message=(
                            f"Throughput slowed +{delta_pct:.1f}% ({base_ns:.1f} -> {cur_ns:.1f} ns/poly) "
                            f"vs rolling {len(prev_vals)}-run median on {plat} [{hw_tier}]"
                        ),
                    ))

    hard_fails = sum(1 for f in findings if f.severity == "FAIL")
    warns = sum(1 for f in findings if f.severity == "WARN")
    return RegressionReport(passed=(hard_fails == 0), hard_fail_count=hard_fails, warn_count=warns, findings=findings)


def _fmt_sci(v: Optional[float]) -> str:
    if v is None or not math.isfinite(v):
        return "—"
    return f"{v:.2e}"


def _fmt_ns(v: Optional[float]) -> str:
    if v is None or not math.isfinite(v) or v <= 0:
        return "—"
    if v >= 1e6:
        return f"{v / 1e6:.2f} ms"
    if v >= 1e3:
        return f"{v / 1e3:.2f} µs"
    return f"{v:.1f} ns"


def render_markdown_dashboard(
    snapshots: Sequence[Dict[str, Any]],
    *,
    title: str = "polybench Measured Performance & Accuracy Dashboard",
    reg_report: Optional[RegressionReport] = None,
) -> str:
    """Render a clean GitHub-flavored Markdown summary from the latest snapshot(s)."""
    if not snapshots:
        return f"# {title}\n\n_No snapshots recorded yet._\n"

    latest = snapshots[-1]
    env = latest.get("env", {})
    hw_tier = str(env.get("hw_tier", "ci-regression-only"))
    _, banner_txt = HW_TIER_BANNERS.get(hw_tier, HW_TIER_BANNERS["ci-regression-only"])
    status_emoji = "PASS (GREEN)" if latest.get("overall_passed", False) else "FAIL (RED)"

    lines: List[str] = [
        f"# {title}",
        "",
        f"> **Status:** `{status_emoji}` | **Platform:** `{env.get('platform')}` | "
        f"**Entry Point:** `{env.get('entry_point')}` | **Commit:** `{str(env.get('commit_sha', ''))[:10]}` | "
        f"**Timestamp:** `{env.get('timestamp_utc')}`",
        ">",
        f"> **Hardware Policy (`{hw_tier}`):** {banner_txt}",
        "",
    ]

    if latest.get("missing_classes") or latest.get("missing_datasets"):
        lines.append("## Contract Completeness Failures (RED)")
        for mc in latest.get("missing_classes", []):
            lines.append(f"- **MISSING Scenario Class:** `{mc}` — {SCENARIO_LABELS.get(mc, mc)}")
        for md in latest.get("missing_datasets", []):
            lines.append(f"- **MISSING Dataset:** `{md}`")
        lines.append("")

    if reg_report and reg_report.findings:
        lines.append(f"## Automated Checks (`{reg_report.hard_fail_count}` FAIL, `{reg_report.warn_count}` WARN)")
        for f in reg_report.findings[:30]:
            lines.append(f"- **[{f.severity}]** `{f.solver}` / `{f.scenario_class}` ({f.kind}): {f.message}")
        lines.append("")

    # Build Scenario-Class summary table across solvers in latest snapshot
    solvers = latest.get("solvers", [])
    all_classes = sorted(
        {c for s in solvers for c in s.get("by_class", {}).keys()} | set(latest.get("missing_classes", [])),
        key=lambda c: SCENARIO_ORDER.get(c, 99),
    )

    lines.append("## Measured Performance & Accuracy by Scenario Class")
    lines.append("")
    lines.append("| Scenario Class | Solver | Status | Speed `P50 / P90 / P99` | `bwd (P50 / P99 / max)` | `fwd (P50 / P99 / max)` | Warm / Cert |")
    lines.append("| :--- | :--- | :---: | ---: | ---: | ---: | :--- |")
    for cls in all_classes:
        label = SCENARIO_LABELS.get(cls, cls)
        if cls in latest.get("missing_classes", []):
            lines.append(f"| **{label}** | *(none)* | **RED (MISSING)** | — | — | — | Contract gap |")
            continue
        for s in solvers:
            row = s.get("by_class", {}).get(cls)
            if not row:
                continue
            st = "PASS" if row.get("passed", True) else "**FAIL (RED)**"
            notes = []
            if row.get("warm_hit_rate_pct") is not None:
                notes.append(f"warm={row['warm_hit_rate_pct']:.1f}%")
            if row.get("certification_rate") is not None:
                notes.append(f"cert={100.0 * row['certification_rate']:.1f}%")
            if row.get("nreal_well_cond_mismatches", 0) > 0:
                notes.append(f"nreal_mis={int(row['nreal_well_cond_mismatches'])}")
            if row.get("false_certifications", 0) > 0:
                notes.append(f"false_cert={int(row['false_certifications'])}")
            if row.get("d20_regressions", 0) > 0:
                notes.append(f"d20_reg={int(row['d20_regressions'])}")
            if row.get("toms_table1_violations", 0) > 0:
                notes.append(f"t1_viol={int(row['toms_table1_violations'])}")
            p50 = _fmt_ns(row.get("ns_per_poly_median"))
            p90 = _fmt_ns(row.get("ns_per_poly_p90")) if row.get("ns_per_poly_p90") else "—"
            p99 = _fmt_ns(row.get("ns_per_poly_p99")) if row.get("ns_per_poly_p99") else "—"
            spd_str = f"{p50} / {p90} / {p99}" if (p90 != "—" or p99 != "—") else p50
            bwd_str = (
                f"`{_fmt_sci(row.get('bwd_p50'))}` / `{_fmt_sci(row.get('bwd_p99'))}` / `{_fmt_sci(row.get('bwd_max'))}`"
                if row.get("bwd_p50") is not None
                else f"`{_fmt_sci(row.get('bwd_max'))}`"
            )
            fwd_str = (
                f"`{_fmt_sci(row.get('fwd_p50'))}` / `{_fmt_sci(row.get('fwd_p99'))}` / `{_fmt_sci(row.get('fwd_max'))}`"
                if row.get("fwd_p50") is not None
                else f"`{_fmt_sci(row.get('fwd_max'))}`"
            )
            lines.append(
                f"| {label} | `{s['name']}` | {st} | {spd_str} | "
                f"{bwd_str} | {fwd_str} | "
                f"{', '.join(notes) if notes else '—'} |"
            )
    lines.append("")

    # Automatic Solver Configuration, Hardware/Threading Setup & Apples-to-Apples Fairness Legend
    lines.append("## Solver Configuration, Test Setup & Apples-to-Apples Legend")
    lines.append("")
    topo_parts = [f"CPU: `{env.get('cpu_model', 'unknown')}`"]
    if env.get("cpu_cores"):
        topo_parts.append(f"Physical Cores: `{env['cpu_cores']}`")
    if env.get("cpu_threads"):
        topo_parts.append(f"Logical HW Threads: `{env['cpu_threads']}`")
    if env.get("omp_threads"):
        topo_parts.append(f"OpenMP Threads: `{env['omp_threads']}`")
    if env.get("omp_chunk"):
        topo_parts.append(f"OpenMP Chunk: `{env['omp_chunk']}`")
    win_mins = [
        r.get("timed_window_ms")
        for s in solvers
        for r in s.get("by_class", {}).values()
        if r.get("timed_window_ms") and r.get("timed_window_ms") > 0
    ]
    if win_mins:
        topo_parts.append(f"Min Timed Window: `{min(win_mins):.0f} ms`")
    lines.append(f"- **Hardware & Threading Setup:** {' | '.join(topo_parts)}")
    lines.append(f"- **Toolchain & Mode:** Compiler `{env.get('compiler', 'unknown')}` | Platform `{env.get('platform', 'unknown')}` | Mode `{latest.get('mode', 'full')}` | HW Tier `{hw_tier}`")
    if env.get("methodology_notes"):
        lines.append(f"- **Apples-to-Apples Notes & Caveats:** {env['methodology_notes']}")
    lines.append("")
    lines.append("| Solver | Version | Precision | ISA / Backend | Threads | Overall |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | :---: |")
    for s in solvers:
        prec = f"{s.get('coeff_type', 'FP64')} ({s.get('precision_bits', 53)}-bit)" if s.get("precision_bits", 53) > 0 else f"{s.get('coeff_type', 'MP')} (arbitrary)"
        lines.append(
            f"| `{s['name']}` | `{s.get('version', '')}` | {prec} | `{s.get('isa', '')}` | {int(s.get('threads', 1))} | {'PASS' if s.get('passed', True) else '**FAIL**'} |"
        )
    lines.append("")
    lines.append(
        "**Metric Legend:** `Speed P50 / P90 / P99` = median, 90th, and 99th percentile latency per polynomial (`ns/poly`) across timed repeats inside `adapter.solve()` only (layout conversion and workspace allocation run outside the timer in `adapter.prepare()`); "
        "`bwd` = Oettli–Prager normwise backward error; `fwd` = minimum-bottleneck relative forward root error vs. 256-bit/512-bit dual oracle (or `real_fwd` in `REAL_ONLY` mode); "
        "`nreal_mis` = well-conditioned real-root count mismatches; `warm` = warm-start hit rate; `cert` = certified root rate (`false_cert = 0` required)."
    )
    lines.append("")
    return "\n".join(lines)


def _build_pareto_svg(latest: Dict[str, Any]) -> str:
    """Build a zero-dependency inline SVG Accuracy-vs-Throughput Pareto plot (log-log)."""
    pts: List[Tuple[str, float, float, bool]] = []
    palette = [
        "#2563eb", "#059669", "#7c3aed", "#d97706", "#dc2626",
        "#0891b2", "#4f46e5", "#be123c", "#65a30d", "#0f766e",
    ]
    for s in latest.get("solvers", []):
        ns_list = [r["ns_per_poly_median"] for r in s.get("by_class", {}).values() if r.get("ns_per_poly_median")]
        bwd_list = [r["bwd_max"] for r in s.get("by_class", {}).values() if r.get("bwd_max") is not None and math.isfinite(r["bwd_max"])]
        med_ns = _finite_median(ns_list)
        max_bwd = _finite_max(bwd_list)
        if med_ns and max_bwd is not None:
            pts.append((s["name"], med_ns, max(max_bwd, 1e-17), bool(s.get("passed", True))))
    if not pts:
        return "<p class='muted'>No timing + backward-error points available for Pareto chart.</p>"

    w, h = 760, 320
    pad_l, pad_r, pad_t, pad_b = 75, 210, 26, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lx = [math.log10(max(1.0, p[1])) for p in pts]
    ly = [math.log10(max(1e-17, p[2])) for p in pts]
    xmin, xmax = min(lx) - 0.3, max(lx) + 0.3
    ymin, ymax = min(-16.5, min(ly) - 0.5), max(-1.0, max(ly) + 0.5)
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0

    def sx(v: float) -> float:
        return pad_l + (math.log10(max(1.0, v)) - xmin) / (xmax - xmin) * pw

    def sy(v: float) -> float:
        return pad_t + ph - (math.log10(max(1e-17, v)) - ymin) / (ymax - ymin) * ph

    elems = [
        f'<svg viewBox="0 0 {w} {h}" class="pareto-svg" role="img" aria-label="Accuracy vs Speed Pareto Frontier">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]
    # Grid lines
    for exp_y in range(int(math.ceil(ymin)), int(math.floor(ymax)) + 1, 3):
        yy = sy(10.0 ** exp_y)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        elems.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">1e{exp_y}</text>')
    for exp_x in range(int(math.ceil(xmin)), int(math.floor(xmax)) + 1):
        xx = sx(10.0 ** exp_x)
        elems.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        elems.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" font-size="11" fill="#475569">{_fmt_ns(10.0 ** exp_x)}</text>')

    elems.append(f'<text x="{pad_l + pw / 2:.1f}" y="{h - 8}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">Median Latency per Polynomial (lower is faster &larr;)</text>')
    elems.append(f'<text x="16" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b" transform="rotate(-90 16 {pad_t + ph / 2:.1f})">Worst bwd_max (lower is better &larr;)</text>')

    for idx, (nm, ns, bwd, ok) in enumerate(pts):
        col = palette[idx % len(palette)] if ok else "#dc2626"
        cx, cy = sx(ns), sy(bwd)
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col}" stroke="#ffffff" stroke-width="1.5"><title>{html.escape(nm)}: {_fmt_ns(ns)}, bwd_max={bwd:.2e}</title></circle>')
        ly_leg = pad_t + 14 + idx * 20
        if ly_leg < h - 10:
            elems.append(f'<circle cx="{pad_l + pw + 14}" cy="{ly_leg - 4}" r="5" fill="{col}"/>')
            elems.append(f'<text x="{pad_l + pw + 24}" y="{ly_leg}" font-size="11" fill="#0f172a">{html.escape(nm[:24])}</text>')

    elems.append("</svg>")
    return "\n".join(elems)


def render_html_dashboard(
    snapshots: Sequence[Dict[str, Any]],
    *,
    title: str = "polybench Performance & Accuracy Dashboard",
    reg_report: Optional[RegressionReport] = None,
) -> str:
    """Render a self-contained zero-CDN interactive HTML dashboard."""
    latest = snapshots[-1] if snapshots else {"env": {}, "solvers": [], "overall_passed": False, "missing_classes": []}
    env = latest.get("env", {})
    hw_tier = str(env.get("hw_tier", "ci-regression-only"))
    banner_cls, banner_txt = HW_TIER_BANNERS.get(hw_tier, HW_TIER_BANNERS["ci-regression-only"])
    overall_ok = bool(latest.get("overall_passed", False))
    status_badge = "PASS — ALL GATES GREEN" if overall_ok else "FAIL — FUNCTIONAL / CONTRACT GAPS DETECTED"
    status_cls = "badge-pass" if overall_ok else "badge-fail"
    pareto_svg = _build_pareto_svg(latest)

    # Embedded JSON payload for client-side platform/solver filtering & trend sparklines
    data_json = json.dumps(list(snapshots[-60:]), separators=(",", ":")).replace("</", "<\\/")
    findings_html = ""
    if reg_report and reg_report.findings:
        items = "".join(
            f'<li class="finding-{f.severity.lower()}"><strong>[{html.escape(f.severity)}]</strong> '
            f'<code>{html.escape(f.solver)}</code> / <code>{html.escape(f.scenario_class)}</code> '
            f'({html.escape(f.kind)}): {html.escape(f.message)}</li>'
            for f in reg_report.findings[:40]
        )
        findings_html = f'<section class="card"><h2>Automated Accuracy, Contract &amp; Regression Checks</h2><ul class="findings">{items}</ul></section>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  :root {{ --bg:#f1f5f9; --card:#ffffff; --text:#0f172a; --muted:#64748b; --border:#e2e8f0; --pass:#16a34a; --fail:#dc2626; --warn:#d97706; --accent:#2563eb; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  .wrap {{ max-width:1320px; margin:0 auto; padding:20px; }}
  header {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px; }}
  h1 {{ margin:0; font-size:1.55rem; }}
  h2 {{ margin:0 0 12px 0; font-size:1.15rem; }}
  .badge {{ padding:6px 12px; border-radius:999px; font-weight:700; font-size:0.85rem; letter-spacing:0.02em; }}
  .badge-pass {{ background:#dcfce7; color:#166534; border:1px solid #86efac; }}
  .badge-fail {{ background:#fee2e2; color:#991b1b; border:1px solid #fca5a5; }}
  .badge-warn {{ background:#fef3c7; color:#92400e; border:1px solid #fcd34d; }}
  .banner {{ padding:12px 16px; border-radius:8px; margin-bottom:16px; font-size:0.9rem; border-left:4px solid; }}
  .banner-warn {{ background:#fffbeb; border-color:#d97706; color:#78350f; }}
  .banner-info {{ background:#eff6ff; border-color:#2563eb; color:#1e3a8a; }}
  .banner-ok {{ background:#f0fdf4; border-color:#16a34a; color:#14532d; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px; box-shadow:0 1px 2px rgba(15,23,42,0.04); }}
  .meta-bar {{ display:flex; flex-wrap:wrap; gap:16px; font-size:0.86rem; color:var(--muted); margin-bottom:12px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:12px; align-items:center; margin-bottom:12px; }}
  select, input {{ padding:6px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:0.88rem; background:#fff; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.86rem; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ background:#f8fafc; font-weight:600; position:sticky; top:0; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  tr.row-fail {{ background:#fef2f2; }}
  .pill-pass {{ background:#dcfce7; color:#166534; padding:2px 8px; border-radius:4px; font-weight:600; font-size:0.78rem; }}
  .pill-fail {{ background:#fee2e2; color:#991b1b; padding:2px 8px; border-radius:4px; font-weight:700; font-size:0.78rem; }}
  .findings {{ margin:0; padding-left:20px; font-size:0.88rem; }}
  .finding-fail {{ color:#991b1b; margin-bottom:4px; }}
  .finding-warn {{ color:#92400e; margin-bottom:4px; }}
  .pareto-svg {{ width:100%; max-width:820px; height:auto; display:block; }}
  .muted {{ color:var(--muted); font-size:0.85rem; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:0.84em; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{html.escape(title)}</h1>
    <span class="badge {status_cls}">{status_badge}</span>
  </header>

  <div class="banner banner-{banner_cls}">
    <strong>Hardware Tier: <code>{html.escape(hw_tier)}</code></strong> &mdash; {html.escape(banner_txt)}
  </div>

  <div class="meta-bar">
    <span><strong>Platform:</strong> <code>{html.escape(str(env.get('platform', '')))}</code></span>
    <span><strong>Entry Point:</strong> <code>{html.escape(str(env.get('entry_point', '')))}</code></span>
    <span><strong>Compiler:</strong> <code>{html.escape(str(env.get('compiler', '')))}</code></span>
    <span><strong>CPU:</strong> <code>{html.escape(str(env.get('cpu_model', '')))}</code></span>
    <span><strong>Commit:</strong> <code>{html.escape(str(env.get('commit_sha', ''))[:12])}</code></span>
    <span><strong>Updated:</strong> <code>{html.escape(str(env.get('timestamp_utc', '')))}</code></span>
    <span><strong>Snapshots in History:</strong> {len(snapshots)}</span>
  </div>

  {findings_html}

  <section class="card">
    <h2>Measured Performance &amp; Accuracy by Scenario Class</h2>
    <div class="controls">
      <label>Snapshot: <select id="snapSel"></select></label>
      <label>Solver filter: <select id="solverSel"><option value="">All Solvers</option></select></label>
      <label>Status: <select id="statusSel"><option value="">All</option><option value="fail">Failures / Missing Only</option><option value="pass">Passing Only</option></select></label>
    </div>
    <div style="overflow-x:auto;">
      <table id="matrixTbl">
        <thead>
          <tr>
            <th>Scenario Class</th>
            <th>Solver</th>
            <th>Status</th>
            <th class="num">Polys</th>
            <th class="num">Speed P50</th>
            <th class="num">Speed P90 / P99</th>
            <th class="num">bwd (P50 / P99 / max)</th>
            <th class="num">fwd (P50 / P99 / max)</th>
            <th>Extra KPIs (Warm / Cert / Contract)</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Solver Configuration, Test Setup &amp; Apples-to-Apples Legend</h2>
    <div id="setupMeta" class="meta-bar"></div>
    <div style="overflow-x:auto;">
      <table id="solverCfgTbl">
        <thead>
          <tr>
            <th>Solver</th>
            <th>Version</th>
            <th>Precision</th>
            <th>ISA / Backend</th>
            <th class="num">Threads</th>
            <th>Overall</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <p class="muted" style="margin-top:10px;">
      <strong>Metric Legend:</strong> <code>Speed P50 / P90 / P99</code> = median, 90th, and 99th percentile latency per polynomial inside <code>adapter.solve()</code> only (data layout conversion and workspace allocation occur outside the timer in <code>adapter.prepare()</code>).
      <code>bwd</code> = Oettli&ndash;Prager normwise backward error; <code>fwd</code> = minimum-bottleneck relative forward error vs. 256/512-bit dual oracle (or <code>real_fwd</code> in <code>REAL_ONLY</code> mode);
      <code>nreal_mis</code> = well-conditioned real-root count mismatches; <code>warm</code> = warm-start hit rate; <code>cert</code> = certified root rate (<code>false_cert=0</code> required).
    </p>
  </section>

  <section class="card">
    <h2>Accuracy vs. Throughput Pareto Frontier (Latest Snapshot)</h2>
    {pareto_svg}
  </section>

  <footer class="muted">Generated by <code>polybench.dashboard</code> (MIT) &mdash; zero external runtime dependencies.</footer>
</div>

<script>
const SNAPSHOTS = {data_json};
const SCENARIO_LABELS = {json.dumps(SCENARIO_LABELS)};
const SCENARIO_ORDER = {json.dumps(SCENARIO_ORDER)};

function fmtNs(v) {{
  if (v == null || !isFinite(v) || v <= 0) return "—";
  if (v >= 1e6) return (v / 1e6).toFixed(2) + " ms";
  if (v >= 1e3) return (v / 1e3).toFixed(2) + " µs";
  return v.toFixed(1) + " ns";
}}
function fmtSci(v) {{
  if (v == null || !isFinite(v)) return "—";
  return Number(v).toExponential(2);
}}

const snapSel = document.getElementById("snapSel");
const solverSel = document.getElementById("solverSel");
const statusSel = document.getElementById("statusSel");
const tbody = document.querySelector("#matrixTbl tbody");

SNAPSHOTS.forEach((s, i) => {{
  const opt = document.createElement("option");
  opt.value = String(i);
  const e = s.env || {{}};
  opt.textContent = `#${{i + 1}} ${{e.timestamp_utc || ""}} | ${{e.platform || ""}}/${{e.entry_point || ""}} | ${{(e.commit_sha || "").slice(0,8)}} (${{s.overall_passed ? "GREEN" : "RED"}})`;
  snapSel.appendChild(opt);
}});
snapSel.value = String(Math.max(0, SNAPSHOTS.length - 1));

function populateSolvers() {{
  const cur = solverSel.value;
  solverSel.innerHTML = '<option value="">All Solvers</option>';
  const s = SNAPSHOTS[Number(snapSel.value)];
  if (!s) return;
  (s.solvers || []).forEach(sr => {{
    const opt = document.createElement("option");
    opt.value = sr.name;
    opt.textContent = sr.name + " (" + sr.isa + ")";
    solverSel.appendChild(opt);
  }});
  solverSel.value = cur;
}}

function renderTable() {{
  tbody.innerHTML = "";
  const s = SNAPSHOTS[Number(snapSel.value)];
  if (!s) return;
  const fSolver = solverSel.value;
  const fStatus = statusSel.value;
  const missingSet = new Set(s.missing_classes || []);
  const classSet = new Set(s.missing_classes || []);
  (s.solvers || []).forEach(sr => Object.keys(sr.by_class || {{}}).forEach(c => classSet.add(c)));
  const classes = Array.from(classSet).sort((a,b) => (SCENARIO_ORDER[a] ?? 99) - (SCENARIO_ORDER[b] ?? 99));

  for (const cls of classes) {{
    const label = SCENARIO_LABELS[cls] || cls;
    if (missingSet.has(cls)) {{
      if (fStatus === "pass") continue;
      const tr = document.createElement("tr");
      tr.className = "row-fail";
      tr.innerHTML = `<td><strong>${{label}}</strong></td><td><em>(no solver)</em></td><td><span class="pill-fail">MISSING (RED)</span></td><td class="num">0</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td>Required contract scenario missing</td>`;
      tbody.appendChild(tr);
      continue;
    }}
    for (const sr of (s.solvers || [])) {{
      if (fSolver && sr.name !== fSolver) continue;
      const row = (sr.by_class || {{}})[cls];
      if (!row) continue;
      const ok = !!row.passed;
      if (fStatus === "fail" && ok) continue;
      if (fStatus === "pass" && !ok) continue;
      const kpis = [];
      if (row.warm_hit_rate_pct != null) kpis.push("warm=" + row.warm_hit_rate_pct.toFixed(1) + "%");
      if (row.certification_rate != null) kpis.push("cert=" + (100 * row.certification_rate).toFixed(1) + "%");
      if (row.nreal_well_cond_mismatches > 0) kpis.push("nreal_mis=" + row.nreal_well_cond_mismatches);
      if (row.false_certifications > 0) kpis.push("false_cert=" + row.false_certifications);
      if (row.d20_regressions > 0) kpis.push("d20_reg=" + row.d20_regressions);
      if (row.toms_table1_violations > 0) kpis.push("t1_viol=" + row.toms_table1_violations);
      const p90p99 = (row.ns_per_poly_p90 || row.ns_per_poly_p99) ? (fmtNs(row.ns_per_poly_p90) + " / " + fmtNs(row.ns_per_poly_p99)) : "—";
      const bwdTriple = (row.bwd_p50 != null) ? (fmtSci(row.bwd_p50) + " / " + fmtSci(row.bwd_p99) + " / " + fmtSci(row.bwd_max)) : fmtSci(row.bwd_max);
      const fwdTriple = (row.fwd_p50 != null) ? (fmtSci(row.fwd_p50) + " / " + fmtSci(row.fwd_p99) + " / " + fmtSci(row.fwd_max)) : fmtSci(row.fwd_max);
      const tr = document.createElement("tr");
      if (!ok) tr.className = "row-fail";
      tr.innerHTML = `<td>${{label}}</td><td><code>${{sr.name}}</code></td><td><span class="${{ok ? "pill-pass" : "pill-fail"}}">${{ok ? "PASS" : "FAIL"}}</span></td><td class="num">${{row.count}}</td><td class="num">${{fmtNs(row.ns_per_poly_median)}}</td><td class="num">${{p90p99}}</td><td class="num"><code>${{bwdTriple}}</code></td><td class="num"><code>${{fwdTriple}}</code></td><td>${{kpis.join(", ") || "—"}}</td>`;
      tbody.appendChild(tr);
    }}
  }}
  renderSolverConfig(s);
}}

function renderSolverConfig(s) {{
  const sm = document.getElementById("setupMeta");
  const cfgBody = document.querySelector("#solverCfgTbl tbody");
  if (!sm || !cfgBody) return;
  const e = s.env || {{}};
  const bits = [];
  if (e.cpu_cores) bits.push(`<span><strong>Physical Cores:</strong> <code>${{e.cpu_cores}}</code></span>`);
  if (e.cpu_threads) bits.push(`<span><strong>HW Threads:</strong> <code>${{e.cpu_threads}}</code></span>`);
  if (e.omp_threads) bits.push(`<span><strong>OMP Threads:</strong> <code>${{e.omp_threads}}</code></span>`);
  if (e.omp_chunk) bits.push(`<span><strong>OMP Chunk:</strong> <code>${{e.omp_chunk}}</code></span>`);
  if (e.methodology_notes) bits.push(`<span><strong>Fairness Notes:</strong> ${{e.methodology_notes}}</span>`);
  sm.innerHTML = bits.join("");
  cfgBody.innerHTML = "";
  (s.solvers || []).forEach(sr => {{
    const tr = document.createElement("tr");
    const prec = sr.precision_bits > 0 ? `${{sr.coeff_type}} (${{sr.precision_bits}}-bit)` : `${{sr.coeff_type}} (arbitrary)`;
    tr.innerHTML = `<td><code>${{sr.name}}</code></td><td><code>${{sr.version || ""}}</code></td><td>${{prec}}</td><td><code>${{sr.isa || ""}}</code></td><td class="num">${{sr.threads || 1}}</td><td><span class="${{sr.passed ? "pill-pass" : "pill-fail"}}">${{sr.passed ? "PASS" : "FAIL"}}</span></td>`;
    cfgBody.appendChild(tr);
  }});
}}

snapSel.addEventListener("change", () => {{ populateSolvers(); renderTable(); }});
solverSel.addEventListener("change", renderTable);
statusSel.addEventListener("change", renderTable);
populateSolvers();
renderTable();
</script>
</body>
</html>
"""


def build_dashboard_files(
    history_path: Union[str, Path],
    out_dir: Union[str, Path],
    *,
    title: str = "polybench Measured Performance & Accuracy Dashboard",
    max_slowdown_pct: float = 15.0,
) -> Tuple[Path, Path, RegressionReport]:
    """Read history.jsonl, run regression checks on the latest snapshot, and write index.html + DASHBOARD.md."""
    snapshots = load_history(history_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reg = (
        check_regression(snapshots[-1], snapshots[:-1], max_slowdown_pct=max_slowdown_pct)
        if snapshots
        else RegressionReport(passed=False, hard_fail_count=1, warn_count=0)
    )
    html_path = out / "index.html"
    md_path = out / "DASHBOARD.md"
    html_path.write_text(render_html_dashboard(snapshots, title=title, reg_report=reg), encoding="utf-8")
    md_path.write_text(render_markdown_dashboard(snapshots, title=title, reg_report=reg), encoding="utf-8")
    return html_path, md_path, reg
