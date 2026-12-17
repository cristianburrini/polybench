# SPDX-License-Identifier: MIT
"""Multi-issue solver bug report bundles: schema, off-band codec, adapter resolver, and runner.

Enables sharing one or more related solver issues off-band (as plain JSON or a compact
single-line `pbissue1:...` token via email, chat, or private attachment) and executing all
issues live in a single generic notebook or CLI run with REPRODUCED / FIXED verification.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .adapter import EvalMode, SolverAdapter
from .adapters_generic import (
    CallableAdapter,
    SubprocessCliAdapter,
    build_cpp_cli_adapter,
    load_yuksel_cypoly_adapter,
)
from .evaluators import (
    BackwardStabilityEvaluator,
    FirstRootEvaluator,
    ForwardAccuracyEvaluator,
    IEvaluator,
    IntervalRealRootEvaluator,
    PerformanceEvaluator,
    RealRootEvaluator,
)
from .manifest import DatasetStore
from .runner import GatePolicy, Runner, SolverReport

TOKEN_PREFIX = "pbissue1:"


def _parse_eval_mode(name: Optional[str]) -> EvalMode:
    if not name:
        return EvalMode.STANDARD
    key = name.strip().upper()
    mapping = {
        "STANDARD": EvalMode.STANDARD,
        "REAL_ONLY": EvalMode.REAL_ONLY,
        "CERTIFIED": EvalMode.CERTIFIED,
        "DIAGNOSED": EvalMode.DIAGNOSED,
        "REAL_INTERVAL": EvalMode.REAL_INTERVAL,
        "INTERVAL": EvalMode.REAL_INTERVAL,
        "FIRST_ROOT": EvalMode.FIRST_ROOT,
    }
    if key not in mapping:
        raise ValueError(f"Unknown eval_mode {name!r}; expected one of {sorted(mapping.keys())}")
    return mapping[key]


@dataclass
class SolverSpec:
    """Serializable specification of the solver under test."""

    id: str
    ref: str = ""
    x_error: float = 1e-12
    timeout_s: float = 2.0
    eval_mode: str = "standard"
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SolverSpec":
        return cls(
            id=str(d.get("id", "")).strip(),
            ref=str(d.get("ref", "")).strip(),
            x_error=float(d.get("x_error", 1e-12)),
            timeout_s=float(d.get("timeout_s", 2.0)),
            eval_mode=str(d.get("eval_mode", "standard")),
            extra=dict(d.get("extra", {}) or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id,
            "ref": self.ref,
            "x_error": self.x_error,
            "timeout_s": self.timeout_s,
            "eval_mode": self.eval_mode,
        }
        if self.extra:
            out["extra"] = self.extra
        return out


@dataclass
class IssueItem:
    """Single reproducible issue entry inside a multi-issue bundle."""

    id: str
    title: str
    priority: str = "P1-High"
    category: str = "ACCURACY"
    description: str = ""
    datasets: List[str] = field(default_factory=list)
    case_ids: List[str] = field(default_factory=list)
    eval_mode: Optional[str] = None
    gate: Dict[str, float] = field(default_factory=dict)
    analysis_markdown: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "IssueItem":
        return cls(
            id=str(d["id"]),
            title=str(d["title"]),
            priority=str(d.get("priority", "P1-High")),
            category=str(d.get("category", "ACCURACY")),
            description=str(d.get("description", "")),
            datasets=[str(x) for x in d.get("datasets", [])],
            case_ids=[str(x) for x in d.get("case_ids", [])],
            eval_mode=str(d["eval_mode"]) if d.get("eval_mode") else None,
            gate={str(k): float(v) for k, v in (d.get("gate", {}) or {}).items()},
            analysis_markdown=str(d.get("analysis_markdown", "")),
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "priority": self.priority,
            "category": self.category,
            "description": self.description,
            "datasets": list(self.datasets),
        }
        if self.case_ids:
            out["case_ids"] = list(self.case_ids)
        if self.eval_mode:
            out["eval_mode"] = self.eval_mode
        if self.gate:
            out["gate"] = dict(self.gate)
        if self.analysis_markdown:
            out["analysis_markdown"] = self.analysis_markdown
        return out


@dataclass
class IssueBundle:
    """Portable, off-band multi-issue report bundle."""

    report_title: str
    solver: SolverSpec
    issues: List[IssueItem]
    recipient: str = ""
    intro_markdown: str = ""
    footer_markdown: str = ""
    schema_version: int = 1

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "IssueBundle":
        if "issues" not in d or not isinstance(d["issues"], list) or not d["issues"]:
            raise ValueError("IssueBundle JSON must contain a non-empty 'issues' list.")
        return cls(
            schema_version=int(d.get("schema_version", 1)),
            report_title=str(d.get("report_title", "polybench Issue Report")),
            recipient=str(d.get("recipient", "")),
            intro_markdown=str(d.get("intro_markdown", "")),
            footer_markdown=str(d.get("footer_markdown", "")),
            solver=SolverSpec.from_dict(d.get("solver", {}) or {}),
            issues=[IssueItem.from_dict(item) for item in d["issues"]],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "report_title": self.report_title,
            "recipient": self.recipient,
            "intro_markdown": self.intro_markdown,
            "footer_markdown": self.footer_markdown,
            "solver": self.solver.to_dict(),
            "issues": [i.to_dict() for i in self.issues],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent) + "\n"

    def to_token(self) -> str:
        """Encode bundle as a compact, single-line URL-safe `pbissue1:...` token for email/chat."""
        raw = json.dumps(self.to_dict(), separators=(",", ":")).encode("utf-8")
        comp = zlib.compress(raw, level=9)
        return TOKEN_PREFIX + base64.urlsafe_b64encode(comp).decode("ascii")


def decode_issue_token(token: str) -> IssueBundle:
    """Decode a compact `pbissue1:...` token back into an `IssueBundle`."""
    s = token.strip()
    if not s.startswith(TOKEN_PREFIX):
        raise ValueError(f"Expected token starting with {TOKEN_PREFIX!r}")
    payload = s[len(TOKEN_PREFIX) :]
    raw = zlib.decompress(base64.urlsafe_b64decode(payload.encode("ascii")))
    return IssueBundle.from_dict(json.loads(raw.decode("utf-8")))


def load_issue_bundle(source: Union[str, Path, Dict[str, Any], IssueBundle]) -> IssueBundle:
    """Load an `IssueBundle` from a JSON string, `pbissue1:` token, local file path, URL, or dict."""
    if isinstance(source, IssueBundle):
        return source
    if isinstance(source, dict):
        return IssueBundle.from_dict(source)
    if isinstance(source, Path):
        return IssueBundle.from_dict(json.loads(source.read_text(encoding="utf-8")))

    text = str(source).strip()
    if not text:
        raise ValueError("Empty issue bundle source.")
    if text.startswith(TOKEN_PREFIX):
        return decode_issue_token(text)
    if text.startswith("{"):
        return IssueBundle.from_dict(json.loads(text))
    if text.startswith(("http://", "https://")):
        with urllib.request.urlopen(text, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
        return load_issue_bundle(raw)
    p = Path(text)
    if p.is_file():
        content = p.read_text(encoding="utf-8").strip()
        if content.startswith(TOKEN_PREFIX):
            return decode_issue_token(content)
        return IssueBundle.from_dict(json.loads(content))
    raise ValueError(
        "Unrecognized issue bundle source: pass raw JSON, a 'pbissue1:...' token, a local .json path, or an HTTP(S) URL."
    )


def _load_py_adapter_module(mod_name: str, repo_root: Optional[Path] = None) -> Any:
    roots: List[Path] = []
    if repo_root is not None:
        roots.append(Path(repo_root))
    here = Path(__file__).resolve()
    roots.extend([here.parents[2], Path.cwd()])
    for r in roots:
        cand = r / "adapters" / "python" / f"{mod_name}.py"
        if cand.is_file():
            spec = importlib.util.spec_from_file_location(f"_pb_reg_{mod_name}", cand)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    return None


def resolve_solver_adapter(
    spec: SolverSpec,
    *,
    solver_ref_override: Optional[str] = None,
    repo_root: Optional[Path] = None,
) -> SolverAdapter:
    """Instantiate a `SolverAdapter` from a `SolverSpec`."""
    sid = spec.id.strip().lower()
    ref = (solver_ref_override if solver_ref_override else spec.ref).strip()

    if sid in ("yuksel", "cypolynomial", "cycodebase"):
        return load_yuksel_cypoly_adapter(
            commit=ref or "62da186e0b2f2d3673d1f18386c66caf5798cd9b",
            x_error=spec.x_error,
            timeout_s=spec.timeout_s,
        )

    if sid == "numpy":
        mod = _load_py_adapter_module("numpy_adapters", repo_root)
        if mod is not None:
            return mod.NumpyBatchedEigvalsAdapter()
        return CallableAdapter("numpy-roots", lambda c: np.roots(c[::-1]), version=np.__version__)

    if sid == "numpy_roots":
        return CallableAdapter("numpy-roots", lambda c: np.roots(c[::-1]), version=np.__version__)

    if sid == "ferrari":
        mod = _load_py_adapter_module("numpy_adapters", repo_root)
        if mod is None:
            raise RuntimeError("adapters/python/numpy_adapters.py not found for FerrariNumpyAdapter")
        return mod.FerrariNumpyAdapter()

    if sid == "scipy":
        mod = _load_py_adapter_module("numpy_adapters", repo_root)
        if mod is None:
            raise RuntimeError("adapters/python/numpy_adapters.py not found for ScipyCompanionAdapter")
        return mod.ScipyCompanionAdapter()

    if sid == "polypp":
        mod = _load_py_adapter_module("polypp_py_adapter", repo_root)
        if mod is None:
            raise RuntimeError("adapters/python/polypp_py_adapter.py not found for PolyppBatchAdapter")
        nt = int(spec.extra.get("num_threads", 0 if bool(spec.extra.get("omp", True)) else 1))
        if _parse_eval_mode(spec.eval_mode) == EvalMode.REAL_ONLY:
            return mod.PolyppRealOnlyAdapter(num_threads=nt)
        return mod.PolyppBatchAdapter(
            precision_bits=int(spec.extra.get("precision_bits", 53)),
            num_threads=nt,
            certified=bool(spec.extra.get("certified", False)),
        )

    if sid == "cpp_snippet":
        ex = spec.extra
        return build_cpp_cli_adapter(
            name=str(ex.get("name", "custom-cpp")),
            includes_cpp=str(ex.get("includes_cpp", "")),
            solve_body_cpp=str(ex["solve_body_cpp"]),
            header_urls=ex.get("header_urls"),
            include_dirs=ex.get("include_dirs"),
            link_flags=ex.get("link_flags"),
            cxx_flags=ex.get("cxx_flags"),
            version=ref or "custom",
            supports_complex=bool(ex.get("supports_complex", True)),
            real_only=bool(ex.get("real_only", False)),
            supported_degrees=ex.get("supported_degrees"),
            timeout_s=spec.timeout_s,
        )

    if sid == "cli":
        ex = spec.extra
        return SubprocessCliAdapter(
            name=str(ex.get("name", "custom-cli")),
            cmd=list(ex["cmd"]),
            version=ref or "cli",
            supports_complex=bool(ex.get("supports_complex", True)),
            real_only=bool(ex.get("real_only", False)),
            supported_degrees=ex.get("supported_degrees"),
            timeout_s=spec.timeout_s,
        )

    raise ValueError(
        f"Unsupported solver id {spec.id!r}. Use a built-in id "
        "(yuksel, numpy, numpy_roots, scipy, ferrari, polypp, cpp_snippet, cli) "
        "or pass a custom SolverAdapter instance directly to run_issue_bundle(..., adapter=...)."
    )


@dataclass
class IssueRunResult:
    """Execution result for one issue inside a bundle."""

    issue: IssueItem
    report: SolverReport
    timeout_cases: List[str] = field(default_factory=list)
    reproduced: bool = False  # True if failure/hang occurred; False means all checks passed (FIXED)
    total_cases: int = 0
    failed_cases: int = 0
    hang_cases: int = 0


@dataclass
class IssueBundleRunResult:
    """Aggregated live execution results for an entire multi-issue report bundle."""

    bundle: IssueBundle
    solver_name: str
    solver_ref: str
    results: List[IssueRunResult]

    @property
    def reproduced_count(self) -> int:
        return sum(1 for r in self.results if r.reproduced)

    @property
    def fixed_count(self) -> int:
        return sum(1 for r in self.results if not r.reproduced)


def _evaluators_for_mode(eval_mode: EvalMode) -> List[IEvaluator]:
    if eval_mode == EvalMode.REAL_ONLY:
        return [RealRootEvaluator(), PerformanceEvaluator(warmup=0, repeats=1)]
    if eval_mode == EvalMode.REAL_INTERVAL:
        return [IntervalRealRootEvaluator(), PerformanceEvaluator(warmup=0, repeats=1)]
    if eval_mode == EvalMode.FIRST_ROOT:
        return [FirstRootEvaluator(), PerformanceEvaluator(warmup=0, repeats=1)]
    return [
        ForwardAccuracyEvaluator(),
        BackwardStabilityEvaluator(),
        RealRootEvaluator(),
        PerformanceEvaluator(warmup=0, repeats=1),
    ]


def _gate_from_dict(g: Dict[str, float], eval_mode: EvalMode) -> GatePolicy:
    if g:
        return GatePolicy(
            max_bwd_err=g.get("max_bwd_err"),
            max_fwd_err=g.get("max_fwd_err"),
            max_non_finite=g.get("max_non_finite", 0.0),
            min_nreal_match_rate=g.get("min_nreal_match_rate"),
            max_false_misses=g.get("max_false_misses"),
            max_false_hits=g.get("max_false_hits"),
        )
    if eval_mode == EvalMode.REAL_ONLY:
        return GatePolicy(min_nreal_match_rate=1.0, max_non_finite=0.0)
    if eval_mode in (EvalMode.REAL_INTERVAL, EvalMode.FIRST_ROOT):
        return GatePolicy(max_false_misses=0.0, max_false_hits=0.0, max_non_finite=0.0)
    return GatePolicy(max_bwd_err=1e-10, max_non_finite=0.0)


def run_issue_bundle(
    bundle: Union[IssueBundle, str, Path, Dict[str, Any]],
    store: DatasetStore,
    *,
    adapter: Optional[SolverAdapter] = None,
    solver_ref_override: Optional[str] = None,
    repo_root: Optional[Path] = None,
    capture_max_cases: int = 256,
) -> IssueBundleRunResult:
    """Execute every issue in an `IssueBundle` against `store` and return live REPRODUCED / FIXED results."""
    b = load_issue_bundle(bundle)
    adp = adapter or resolve_solver_adapter(
        b.solver, solver_ref_override=solver_ref_override, repo_root=repo_root
    )
    meta = adp.metadata()
    eff_ref = (solver_ref_override if solver_ref_override else b.solver.ref) or meta.version

    # Cache loaded datasets across issues so each shard is read only once
    ds_cache: Dict[str, Any] = {}
    all_ds_ids = sorted({did for iss in b.issues for did in iss.datasets})
    if all_ds_ids:
        for ds in store.select(ids=all_ds_ids):
            ds_cache[ds.dataset_id] = ds

    issue_results: List[IssueRunResult] = []
    for iss in b.issues:
        eval_mode = _parse_eval_mode(iss.eval_mode or b.solver.eval_mode)
        gate = _gate_from_dict(iss.gate, eval_mode)
        runner = Runner(evaluators=_evaluators_for_mode(eval_mode))
        issue_ds = [ds_cache[did] for did in iss.datasets if did in ds_cache]
        if not issue_ds:
            raise KeyError(
                f"Issue {iss.id!r} references dataset(s) {iss.datasets} not found in manifest."
            )

        if hasattr(adp, "timeout_cases") and isinstance(getattr(adp, "timeout_cases"), list):
            getattr(adp, "timeout_cases").clear()

        sol_rep = runner.run_solver(
            adp,
            issue_ds,
            mode="full",
            case_ids=iss.case_ids or None,
            eval_mode=eval_mode,
            gate=gate,
            capture_cases=True,
            capture_max_cases=capture_max_cases,
        )
        tcases = list(getattr(adp, "timeout_cases", ()) or ())
        total_c = sum(len(dm.case_results) for dm in sol_rep.datasets if not dm.skipped)
        hang_c = sum(
            1
            for dm in sol_rep.datasets
            if not dm.skipped
            for c in dm.case_results
            if c.timed_out or c.case_id in tcases
        )
        fail_c = sum(
            1
            for dm in sol_rep.datasets
            if not dm.skipped
            for c in dm.case_results
            if c.status != "PASS" or c.timed_out or c.case_id in tcases
        )
        reproduced = (not sol_rep.passed) or (hang_c > 0) or (fail_c > 0)
        issue_results.append(
            IssueRunResult(
                issue=iss,
                report=sol_rep,
                timeout_cases=tcases,
                reproduced=reproduced,
                total_cases=total_c,
                failed_cases=fail_c,
                hang_cases=hang_c,
            )
        )

    return IssueBundleRunResult(
        bundle=b,
        solver_name=meta.name,
        solver_ref=eff_ref,
        results=issue_results,
    )
