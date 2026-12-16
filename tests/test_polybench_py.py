# SPDX-License-Identifier: MIT
"""Comprehensive Python self-tests for polybench, including C++ <-> Python binary interop."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import polybench as pb
from polybench.cli import main as cli_main
from polybench.manifest import build_manifest_from_dir


def _make_quad_shard(
    path: Path,
    dataset_id: str = "py_quad_test",
    lanes: int = 6,
    steps: int = 1,
    exact_bits: int = 53,
):
    kind = pb.DatasetKind.SEQUENCE if steps > 1 else pb.DatasetKind.INDEPENDENT
    coeffs = []
    roots_dd = []
    nreal = []
    names = []
    radii = []
    kappa = []
    lane_offsets = [0]
    for m in range(lanes):
        for t in range(steps):
            r1 = 1.0 + 0.25 * m + 0.0625 * t
            r2 = -2.0 - 0.125 * m
            coeffs.append([r1 * r2, -(r1 + r2), 1.0])
            roots_dd.append(np.array([[r1, 0.0, 0.0, 0.0], [r2, 0.0, 0.0, 0.0]], dtype=np.float64))
            nreal.append(2)
            names.append(f"case_m{m}_t{t}")
            radii.append(np.array([1e-60, 1e-60]))
            kappa.append(np.array([2.0, 2.0]))
        lane_offsets.append(len(coeffs))

    pb.write_pbench_file(
        path,
        dataset_id=dataset_id,
        meta={
            "summary": "Synthetic quadratic test shard",
            "math_family": "quadratic_synthetic",
            "failure_modes_targeted": ["unit_smoke"],
            "tags": ["quadratic", "smoke"],
            "sampling_policy": "stratified",
            "default_sample_count": 3,
        },
        coeffs_list=coeffs,
        roots_dd_list=roots_dd,
        dataset_kind=kind,
        coeff_encoding=pb.NumericType.FP32 if exact_bits <= 24 else pb.NumericType.FP64,
        root_encoding=pb.NumericType.DD106,
        is_complex_coeffs=False,
        coeff_exact_bits=exact_bits,
        oracle_bits=256,
        lane_offsets=lane_offsets,
        case_names=names,
        exact_nreal=nreal,
        oracle_radii=radii,
        oracle_kappa=kappa,
    )


class NumpyQuadBatchAdapter(pb.SolverAdapter):
    def __init__(self, precision_bits: int = 53, inject_false_cert: bool = False):
        self.precision_bits = precision_bits
        self.inject_false_cert = inject_false_cert

    def metadata(self) -> pb.SolverMetadata:
        return pb.SolverMetadata(
            name="numpy-quad-batch",
            version="1.0",
            isa="numpy",
            coeff_type=pb.NumericType.FP32 if self.precision_bits <= 24 else pb.NumericType.FP64,
            precision_bits=self.precision_bits,
            caps=pb.CAP_WARM_STATE | pb.CAP_CERTIFIED | pb.CAP_REAL_ONLY,
        )

    def solve(self, req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus:
        if req.uniform_steps > 1:
            for t in range(req.uniform_steps):
                v = req.step_view(t)
                b = v[1] / v[2]
                c = v[0] / v[2]
                d = np.sqrt(np.maximum(0.0, b * b - 4.0 * c))
                r = np.stack([0.5 * (-b + d), 0.5 * (-b - d)], axis=1)
                resp.set_step_roots(t, r, warm_hits=np.ones(req.num_lanes, dtype=np.uint8))
            return pb.SolveStatus.OK

        v = req.flat_view()
        b = v[1] / v[2]
        c = v[0] / v[2]
        d = np.sqrt(np.maximum(0.0, b * b - 4.0 * c))
        r = np.stack([0.5 * (-b + d), 0.5 * (-b - d)], axis=1).astype(np.complex128)
        if self.inject_false_cert:
            r[0, 0] += 1e-4
            rad = np.full(r.shape, 1e-30)
        else:
            rad = np.full(r.shape, 1e-12)
        cids = np.tile(np.array([0, 1], dtype=np.int32), (req.num_polys, 1))
        st = np.full(r.shape, int(pb.RootStatus.ISOLATED), dtype=np.uint8)
        resp.set_flat_certified(r, rad, cids, st)
        resp.nreal = np.full(req.num_polys, 2, dtype=np.int32)
        return pb.SolveStatus.OK


def test_pbench_roundtrip_and_gz(tmp_path: Path):
    p_raw = tmp_path / "test_seq.pbench"
    p_gz = tmp_path / "test_seq.pbench.gz"
    _make_quad_shard(p_raw, "seq_demo", lanes=4, steps=5)
    _make_quad_shard(p_gz, "seq_demo", lanes=4, steps=5)

    ds1 = pb.read_pbench_file(p_raw)
    ds2 = pb.read_pbench_file(p_gz)
    assert ds1.num_polys == 20
    assert ds1.num_lanes == 4
    assert ds1.header.uniform_steps == 5
    assert ds1.case_ids[0] == "seq_demo/case_m0_t0"
    assert ds1.case_ids[-1] == "seq_demo/case_m3_t4"
    assert ds1.records[0].coeff_hash == ds2.records[0].coeff_hash


def test_mp_rational_encoding_roundtrip(tmp_path: Path):
    p = tmp_path / "mp_rat.pbench"
    pb.write_pbench_file(
        p,
        dataset_id="aurentz_mini",
        meta={"summary": "Exact rational test", "tags": ["mp"]},
        coeffs_list=[["-2/1", "0/1", "1/1"]],
        roots_dd_list=[np.array([[np.sqrt(2.0), 0.0, 0.0, 0.0], [-np.sqrt(2.0), 0.0, 0.0, 0.0]])],
        coeff_encoding=pb.NumericType.MP_RATIONAL,
        root_encoding=pb.NumericType.MP_DYADIC,
        mp_roots_str=[["0x1.6a09e667f3bcc908b2fb1366ea95p+0,0x0p+0", "-0x1.6a09e667f3bcc908b2fb1366ea95p+0,0x0p+0"]],
        coeff_exact_bits=0,
        oracle_bits=512,
        case_names=["sqrt2"],
    )
    ds = pb.read_pbench_file(p)
    assert ds.case_ids == ["aurentz_mini/sqrt2"]
    assert ds.mp_coeffs_str == [["-2/1", "0/1", "1/1"]]
    assert abs(ds.oracle_roots_dd[0, 0] - np.sqrt(2.0)) < 1e-15


def test_runner_evaluators_precision_and_repro(tmp_path: Path):
    p64 = tmp_path / "q64.pbench"
    p32 = tmp_path / "q32.pbench"
    pseq = tmp_path / "qseq.pbench"
    _make_quad_shard(p64, "q64", lanes=8, steps=1, exact_bits=53)
    _make_quad_shard(p32, "q32", lanes=8, steps=1, exact_bits=24)
    _make_quad_shard(pseq, "qseq", lanes=6, steps=4, exact_bits=53)

    datasets = [pb.read_pbench_file(p) for p in (p32, p64, pseq)]
    runner = pb.Runner()
    rep = runner.compare(
        [NumpyQuadBatchAdapter(53)],
        datasets,
        mode="full",
        gate=pb.GatePolicy(max_bwd_err=1e-12, max_fwd_err=1e-12, min_nreal_match_rate=1.0),
    )
    assert rep.all_passed
    assert rep.solvers[0].datasets[2].scalars["warm_hit_rate_pct"] == 100.0

    # FP32 solver skips 53-bit shard by default
    rep_f32 = runner.run_solver(NumpyQuadBatchAdapter(24), [datasets[1]], mode="full")
    assert rep_f32.datasets[0].skipped

    # False certification must fail & export 1-case repro
    repro_dir = tmp_path / "repros"
    rep_bad = runner.run_solver(
        NumpyQuadBatchAdapter(53, inject_false_cert=True),
        [datasets[1]],
        mode="full",
        repro_dir=repro_dir,
    )
    assert not rep_bad.passed
    assert rep_bad.datasets[0].scalars["false_certifications"] >= 1.0
    assert any(Path(f.repro_path).exists() for f in rep_bad.failures if f.repro_path)


def test_manifest_catalog_and_cli(tmp_path: Path, capsys):
    _make_quad_shard(tmp_path / "q64.pbench", "q64", lanes=5, steps=1, exact_bits=53)
    _make_quad_shard(tmp_path / "q32.pbench", "q32", lanes=5, steps=1, exact_bits=24)
    mpath = tmp_path / "manifest.json"
    assert cli_main(["index", "build", "--dir", str(tmp_path), "--name", "test-v1", "--output", str(mpath)]) == 0
    assert mpath.exists()

    assert cli_main(["catalog", "query", "--manifest", str(mpath), "--max-bits", "24", "--json"]) == 0
    out = capsys.readouterr().out
    # Extract JSON array from stdout (skip index build print)
    js = json.loads(out[out.index("["):])
    assert len(js) == 1 and js[0]["id"] == "q32"

    jsonl_path = tmp_path / "catalog.jsonl"
    assert cli_main(["catalog", "export", "--manifest", str(mpath), "--output", str(jsonl_path)]) == 0
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2 and all("text" in d for d in lines)


def test_stale_cache_refreshes_from_url(tmp_path: Path, monkeypatch):
    """When a persistent cache holds an outdated shard with a mismatched SHA-256,
    resolve_and_fetch must re-download from entry.url and verify the fresh digest."""
    fresh_src = tmp_path / "fresh" / "s.pbench"
    _make_quad_shard(fresh_src, "s", lanes=3, steps=1, exact_bits=53)
    fresh_sha = pb.manifest.sha256_file(fresh_src)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    stale = cache_dir / "s.pbench"
    stale.write_bytes(b"stale-v1-bytes")

    entry = pb.ManifestEntry(
        id="s",
        file="s.pbench",
        sha256=fresh_sha,
        url="https://example.invalid/s.pbench",
    )
    calls = []

    def fake_urlretrieve(url: str, dst: Path):
        calls.append(url)
        Path(dst).write_bytes(fresh_src.read_bytes())
        return str(dst), None

    monkeypatch.setattr(pb.manifest.urllib.request, "urlretrieve", fake_urlretrieve)
    store = pb.DatasetStore(cache_dir=cache_dir)
    resolved = store.resolve_and_fetch(entry)
    assert resolved == stale
    assert calls == ["https://example.invalid/s.pbench"]
    assert pb.manifest.sha256_file(resolved) == fresh_sha

    # Without a download URL, a SHA-256 mismatch must still fail loudly
    stale.write_bytes(b"corrupt")
    entry_no_url = pb.ManifestEntry(id="s", file="s.pbench", sha256=fresh_sha, url="")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        store.resolve_and_fetch(entry_no_url)


def test_dashboard_red_warn_and_green_cycle(tmp_path: Path):
    """Verify polybench.dashboard detects missing contract classes (RED), accuracy failures (RED),
    same-HW speed regressions (AMBER WARN on ci-regression-only, HARD FAIL on certified-reference),
    and passes cleanly (GREEN) once gaps are fixed."""
    r1 = tmp_path / "rep_red.json"
    r1.write_text(json.dumps({
        "schema_version": 1, "mode": "full", "seed": 1,
        "solvers": [{
            "metadata": {"name": "solver-a", "version": "1.0", "isa": "avx2", "threads": 1, "coeff_type": "FP64", "precision_bits": 53},
            "passed": False,
            "failures": [{"case_id": "quartic_toms_table1_26/case_19", "reason": "bwd fail"}],
            "datasets": [
                {"dataset_id": "quartic_toms_table1_26", "tags": ["quartic"], "count": 28, "skipped": False, "passed": False,
                 "metrics": {"ns_per_poly_median": 100.0, "bwd_max": 1e-4, "fwd_max": 1e-4, "toms_table1_violations": 1.0}},
            ],
        }],
    }), encoding="utf-8")

    hist = tmp_path / "history.jsonl"
    out_red = tmp_path / "dash_red"
    assert cli_main([
        "dashboard", "ingest", "--report", str(r1), "--history", str(hist),
        "--platform", "linux-x86_64", "--entry-point", "cpp", "--hw-tier", "ci-regression-only",
        "--commit-sha", "aaa1111", "--require-class", "toms_table1", "--require-class", "industry_classics",
    ]) == 0
    assert cli_main(["dashboard", "build", "--history", str(hist), "--out-dir", str(out_red)]) == 0
    assert cli_main(["dashboard", "check", "--history", str(hist)]) == 1  # RED (accuracy + missing class)
    html_red = (out_red / "index.html").read_text(encoding="utf-8")
    md_red = (out_red / "DASHBOARD.md").read_text(encoding="utf-8")
    assert "FAIL" in html_red and "Non-Reference Desktop HW" in html_red
    assert "MISSING" in md_red

    # Now fix both gaps -> GREEN
    r2 = tmp_path / "rep_green.json"
    r2.write_text(json.dumps({
        "schema_version": 1, "mode": "full", "seed": 1,
        "solvers": [{
            "metadata": {"name": "solver-a", "version": "1.0", "isa": "avx2", "threads": 1, "coeff_type": "FP64", "precision_bits": 53},
            "passed": True, "failures": [],
            "datasets": [
                {"dataset_id": "quartic_toms_table1_26", "tags": ["quartic"], "count": 28, "skipped": False, "passed": True,
                 "metrics": {"ns_per_poly_median": 100.0, "bwd_max": 1e-16, "fwd_max": 1e-16, "toms_table1_violations": 0.0}},
                {"dataset_id": "poly_jenkins_traub_493", "tags": ["industry_classic"], "count": 12, "skipped": False, "passed": True,
                 "metrics": {"ns_per_poly_median": 500.0, "bwd_max": 1e-15, "fwd_max": 1e-14}},
            ],
        }],
    }), encoding="utf-8")
    assert cli_main([
        "dashboard", "ingest", "--report", str(r2), "--history", str(hist),
        "--platform", "linux-x86_64", "--entry-point", "cpp", "--hw-tier", "ci-regression-only",
        "--commit-sha", "bbb2222", "--require-class", "toms_table1", "--require-class", "industry_classics",
    ]) == 0
    assert cli_main(["dashboard", "check", "--history", str(hist)]) == 0  # GREEN!

    # Slowdown >15% on ci-regression-only -> AMBER WARN (still exit 0); on certified-reference -> HARD FAIL (exit 1)
    r3 = tmp_path / "rep_slow.json"
    r3.write_text(r2.read_text(encoding="utf-8").replace("100.0", "140.0"), encoding="utf-8")
    assert cli_main([
        "dashboard", "ingest", "--report", str(r3), "--history", str(hist),
        "--platform", "linux-x86_64", "--entry-point", "cpp", "--hw-tier", "ci-regression-only",
        "--commit-sha", "ccc3333", "--require-class", "toms_table1", "--require-class", "industry_classics",
    ]) == 0
    assert cli_main(["dashboard", "check", "--history", str(hist), "--max-slowdown-pct", "15"]) == 0
    assert cli_main([
        "dashboard", "ingest", "--report", str(r3), "--history", str(hist),
        "--platform", "linux-x86_64", "--entry-point", "cpp", "--hw-tier", "certified-reference",
        "--commit-sha", "ddd4444", "--require-class", "toms_table1", "--require-class", "industry_classics",
        "--cpu-cores", "4", "--cpu-threads", "8", "--omp-threads", "8", "--omp-chunk", "16",
        "--notes", "Layout-neutral prepare() enabled; equal chunk=16.",
    ]) == 0
    assert cli_main(["dashboard", "check", "--history", str(hist), "--max-slowdown-pct", "15"]) == 1
    out_cfg = tmp_path / "dash_cfg"
    assert cli_main(["dashboard", "build", "--history", str(hist), "--out-dir", str(out_cfg)]) == 0
    md_cfg = (out_cfg / "DASHBOARD.md").read_text(encoding="utf-8")
    html_cfg = (out_cfg / "index.html").read_text(encoding="utf-8")
    assert "Solver Configuration, Test Setup & Apples-to-Apples Legend" in md_cfg
    assert "Physical Cores: `4`" in md_cfg and "OpenMP Chunk: `16`" in md_cfg
    assert "Layout-neutral prepare() enabled" in md_cfg
    assert "solverCfgTbl" in html_cfg and "Metric Legend" in html_cfg


def test_min_bench_ms_and_p50_p90_p99_percentiles(tmp_path: Path):
    """Verify min_bench_ms timed window calibration and P50/P90/P99 latency & error metrics."""
    shard = tmp_path / "timed.pbench"
    _make_quad_shard(shard, "timed_ds", lanes=8, steps=1, exact_bits=53)
    ds = pb.read_pbench_file(shard)
    runner = pb.Runner(evaluators=[
        pb.ForwardAccuracyEvaluator(),
        pb.BackwardStabilityEvaluator(),
        pb.PerformanceEvaluator(warmup=1, repeats=5, min_bench_ms=40.0),
    ])
    rep = runner.run_solver(NumpyQuadBatchAdapter(), [ds], mode="full")
    assert rep.passed
    m = rep.datasets[0].scalars
    assert m["timed_window_ms"] >= 30.0
    assert m["inner_iters"] >= 1.0
    for key in ("ns_per_poly_p50", "ns_per_poly_p90", "ns_per_poly_p99",
                "bwd_p50", "bwd_p90", "bwd_p99", "fwd_p50", "fwd_p90", "fwd_p99"):
        assert key in m and np.isfinite(m[key])
    assert m["ns_per_poly_p99"] >= m["ns_per_poly_p50"]


def test_cpp_python_binary_interop(tmp_path: Path):
    """If the C++ test binary is built, verify C++ reads Python-written .pbench byte-identically."""
    repo_root = Path(__file__).resolve().parent.parent
    if sys.platform == "win32":
        candidates = [
            repo_root / "build" / "Release" / "test_polybench_cpp.exe",
            repo_root / "build" / "test_polybench_cpp.exe",
        ]
    else:
        candidates = [repo_root / "build" / "test_polybench_cpp"]
    cpp_bin = next((c for c in candidates if c.exists()), None)
    if cpp_bin is None:
        pytest.skip("C++ test binary not built in build/")

    shard = tmp_path / "interop.pbench"
    _make_quad_shard(shard, "interop_ds", lanes=3, steps=2, exact_bits=53)
    py_ds = pb.read_pbench_file(shard)
    res = subprocess.run([str(cpp_bin), "--verify-file", str(shard)], capture_output=True, text=True, check=True)
    assert f"id=interop_ds" in res.stdout
    assert f"polys=6 lanes=3" in res.stdout
    assert f"case0={py_ds.case_ids[0]}" in res.stdout
    assert f"hash0={py_ds.records[0].coeff_hash:016x}" in res.stdout


def test_interval_and_first_root_evaluators_py(tmp_path: Path):
    """Verify IntervalRealRootEvaluator, FirstRootEvaluator, and graphics_raytracing dashboard class."""
    shard = tmp_path / "gfx_quad.pbench"
    coeffs = [
        np.array([0.2 * 0.7, -(0.2 + 0.7), 1.0], dtype=np.float64),
        np.array([-0.5 * 0.4, -(-0.5 + 0.4), 1.0], dtype=np.float64),
        np.array([2.0 * 3.0, -(2.0 + 3.0), 1.0], dtype=np.float64),
        np.array([1.25, -1.0, 1.0], dtype=np.float64),
    ]
    roots = [
        np.array([[0.2, 0.0, 0.0, 0.0], [0.7, 0.0, 0.0, 0.0]]),
        np.array([[-0.5, 0.0, 0.0, 0.0], [0.4, 0.0, 0.0, 0.0]]),
        np.array([[2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]]),
        np.array([[0.5, 0.0, 1.0, 0.0], [0.5, 0.0, -1.0, 0.0]]),
    ]
    pb.write_pbench_file(
        shard,
        dataset_id="gfx_ray_test_quad",
        meta={"tags": ["graphics", "ray_tracing"]},
        coeffs_list=coeffs,
        roots_dd_list=roots,
        exact_nreal=[2, 2, 2, 0],
    )
    ds = pb.read_pbench_file(shard)
    assert pb.dashboard.classify_dataset(ds.dataset_id, ds.meta.get("tags", [])) == "graphics_raytracing"

    class FirstQuadAdapter(pb.SolverAdapter):
        def metadata(self):
            return pb.SolverMetadata(
                name="py-first-quad",
                caps=pb.CAP_REAL_ONLY | pb.CAP_INTERVAL | pb.CAP_FIRST_ROOT,
            )

        def solve(self, req: pb.MultiLaneRequest, resp: pb.MultiLaneResponse) -> pb.SolveStatus:
            tmin, tmax = req.options.interval_min, req.options.interval_max
            resp.first_root = np.full(req.num_polys, np.nan, dtype=np.float64)
            resp.hit_mask = np.zeros(req.num_polys, dtype=np.uint8)
            for m in range(req.num_lanes):
                c = req.lane(m)[0]
                rs = [r.real for r in np.roots(c[::-1]) if abs(r.imag) < 1e-12 and tmin <= r.real <= tmax]
                if rs:
                    resp.hit_mask[m] = 1
                    resp.first_root[m] = min(rs)
            return pb.SolveStatus.OK

    runner = pb.Runner()
    rep = runner.run_solver(
        FirstQuadAdapter(),
        [ds],
        eval_mode=pb.EvalMode.FIRST_ROOT,
        gate=pb.GatePolicy(max_false_misses=0.0, max_false_hits=0.0),
    )
    assert rep.passed
    sc = rep.datasets[0].scalars
    assert sc["hit_rate"] == pytest.approx(0.5)
    assert sc["false_miss_count"] == 0.0
    assert sc["false_hit_count"] == 0.0
    assert sc["first_root_fwd_max"] < 1e-14


def test_solver_registry_symmetry_and_lookup():
    """Verify adapters/registry.json is alphabetically sorted, symmetric, and keeps polypp public-SDK-only."""
    repo_root = Path(__file__).resolve().parent.parent
    reg_path = repo_root / "adapters" / "registry.json"
    assert reg_path.is_file()

    entries = pb.load_registry(reg_path)
    ids = [e["id"] for e in entries]
    assert ids == sorted(ids, key=str.lower)
    assert set(ids) >= {"eigen3", "ferrari", "gsl", "mpsolve", "numpy", "polypp", "scipy", "yuksel"}

    required_keys = {"id", "name", "language", "license", "website", "download_url", "install_cmd", "capabilities", "notes"}
    for e in entries:
        assert required_keys.issubset(e.keys()), f"Missing keys in {e.get('id')}"
        assert any(k in e for k in ("adapter_cpp", "adapter_python"))
        if "adapter_cpp" in e:
            assert (repo_root / e["adapter_cpp"]).is_file(), f"Missing {e['adapter_cpp']}"
        if "adapter_python" in e:
            py_rel = e["adapter_python"].split(":")[0]
            assert (repo_root / py_rel).is_file(), f"Missing {py_rel}"

    polypp_entry = pb.get_solver_entry("polypp", reg_path)
    assert "Proprietary" in polypp_entry["license"]
    sdk_hdr = (repo_root / polypp_entry["adapter_cpp"]).read_text(encoding="utf-8")
    assert "polypp_capi.h" in sdk_hdr
    assert "core/" not in sdk_hdr

    yuksel_entry = pb.get_solver_entry("yuksel", reg_path)
    assert yuksel_entry["license"] == "MIT"
    with pytest.raises(KeyError):
        pb.get_solver_entry("nonexistent_solver_xyz", reg_path)


def test_callable_and_subprocess_cli_adapters_with_timeout(tmp_path: Path):
    """Verify CallableAdapter (scalar, batched, real-only) and SubprocessCliAdapter with hang/timeout recovery."""
    shard = tmp_path / "generic_quad.pbench"
    _make_quad_shard(shard, "gen_q", lanes=4, steps=1, exact_bits=53)
    ds = pb.read_pbench_file(shard)

    runner = pb.Runner(evaluators=[
        pb.ForwardAccuracyEvaluator(),
        pb.BackwardStabilityEvaluator(),
        pb.RealRootEvaluator(),
    ])

    # 1) Scalar CallableAdapter
    a_scalar = pb.CallableAdapter("py-np-roots", lambda c: np.roots(c[::-1]))
    rep_s = runner.run_solver(a_scalar, [ds], mode="full", gate=pb.GatePolicy(max_bwd_err=1e-12, max_fwd_err=1e-12))
    assert rep_s.passed

    # 2) Batched CallableAdapter
    def _batched_quad(v: np.ndarray):
        b = v[1] / v[2]
        c = v[0] / v[2]
        d = np.sqrt(np.maximum(0.0, b * b - 4.0 * c))
        return np.stack([0.5 * (-b + d), 0.5 * (-b - d)], axis=1), np.full(v.shape[1], 2, dtype=np.int32)

    a_batch = pb.CallableAdapter("py-quad-batched", _batched_quad, batched=True, real_only=True)
    rep_b = runner.run_solver(a_batch, [ds], mode="full", eval_mode=pb.EvalMode.REAL_ONLY)
    assert rep_b.passed

    # 3) SubprocessCliAdapter with simulated hang on case_m1_t0
    worker = tmp_path / "jsonl_worker.py"
    worker.write_text(
        "import json, sys, time, numpy as np\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    req = json.loads(line)\n"
        "    if req['case_id'].endswith('/case_m1_t0'):\n"
        "        time.sleep(5.0)\n"
        "    c = np.asarray(req['coeffs'], dtype=np.float64)\n"
        "    rs = np.roots(c[::-1])\n"
        "    out = {'status': 'ok', 'nreal': len(rs), 'roots': [[float(z.real), float(z.imag)] for z in rs]}\n"
        "    sys.stdout.write(json.dumps(out) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    a_cli = pb.SubprocessCliAdapter("py-jsonl-hangtest", [sys.executable, "-u", str(worker)], timeout_s=0.4)
    rep_c = runner.run_solver(a_cli, [ds], mode="full", gate=pb.GatePolicy(max_non_finite=0.0))
    assert a_cli.timeout_cases == ["gen_q/case_m1_t0"]
    assert not rep_c.passed  # NaN roots from hung case must fail non-finite gate
    assert rep_c.datasets[0].scalars["non_finite_count"] >= 1.0


def test_build_cpp_cli_adapter_and_posix_hang_isolation(tmp_path: Path):
    """When g++ is available on POSIX, verify cached C++ compilation & fork()+alarm() hang isolation."""
    import os
    import shutil

    if os.name != "posix" or not shutil.which("g++"):
        pytest.skip("POSIX g++ required for fork()+alarm() C++ hang isolation test")

    shard = tmp_path / "cpp_hang.pbench"
    coeffs = [
        np.array([-2.0, 1.0, 1.0], dtype=np.float64),        # roots -2, 1
        np.array([-1000.0, 0.0, 1.0], dtype=np.float64),     # triggers intentional hang
        np.array([-6.0, -1.0, 1.0], dtype=np.float64),       # roots -2, 3
    ]
    roots = [
        np.array([[-2.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        np.array([[-np.sqrt(1000.0), 0.0, 0.0, 0.0], [np.sqrt(1000.0), 0.0, 0.0, 0.0]]),
        np.array([[-2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]]),
    ]
    pb.write_pbench_file(
        shard,
        dataset_id="cpp_hang_ds",
        meta={"tags": ["quadratic"]},
        coeffs_list=coeffs,
        roots_dd_list=roots,
        case_names=["ok_0", "hang_1", "ok_2"],
        exact_nreal=[2, 2, 2],
    )
    ds = pb.read_pbench_file(shard)
    adapter = pb.build_cpp_cli_adapter(
        "test-cpp-quad-hang",
        includes_cpp="#include <cmath>",
        solve_body_cpp=(
            "if (c_real[0] < -999.0) { volatile int spin = 1; while (spin) {} }\n"
            "double b = c_real[1] / c_real[2], c = c_real[0] / c_real[2];\n"
            "double d = std::sqrt(std::max(0.0, b * b - 4.0 * c));\n"
            "out.nreal = 2;\n"
            "out.roots[0] = {0.5 * (-b - d), 0.0};\n"
            "out.roots[1] = {0.5 * (-b + d), 0.0};\n"
        ),
        cache_dir=tmp_path / "cpp_cache",
        real_only=True,
        timeout_s=1.0,
    )
    req = pb.MultiLaneRequest(ds, mode=pb.EvalMode.REAL_ONLY)
    resp = pb.MultiLaneResponse(req)
    assert adapter.solve(req, resp) == pb.SolveStatus.OK
    assert adapter.timeout_cases == ["cpp_hang_ds/hang_1"]
    assert abs(resp.roots[0][0].real - (-2.0)) < 1e-14
    assert np.all(np.isnan(resp.roots[1].real))
    assert abs(resp.roots[2][1].real - 3.0) < 1e-14
    # Exact in-process C++ per-case latency must be recorded for completed cases and NaN on hung case
    assert resp.case_latency_ns is not None
    assert np.isfinite(resp.case_latency_ns[0]) and resp.case_latency_ns[0] >= 0.0
    assert np.isnan(resp.case_latency_ns[1])
    assert np.isfinite(resp.case_latency_ns[2]) and resp.case_latency_ns[2] >= 0.0


def test_notebook_html_and_plot_diagnostics(tmp_path: Path):
    """Verify notebook HTML registry/triage renderers, case summary, and optional matplotlib plot."""
    repo_root = Path(__file__).resolve().parent.parent
    reg_html = pb.notebook.render_solver_registry_html(repo_root / "adapters" / "registry.json")
    assert "polybench Solver Registry" in reg_html
    assert reg_html.index("eigen3") < reg_html.index("polypp") < reg_html.index("yuksel")

    shard = tmp_path / "nb_quad.pbench"
    _make_quad_shard(shard, "nb_q", lanes=3, steps=1, exact_bits=53)
    ds = pb.read_pbench_file(shard)
    runner = pb.Runner(evaluators=[pb.ForwardAccuracyEvaluator(), pb.RealRootEvaluator()])
    rep = runner.run_solver(NumpyQuadBatchAdapter(), [ds], mode="full", capture_cases=True)
    assert len(rep.datasets[0].case_results) == 3
    assert rep.datasets[0].case_results[0].status == "PASS"

    svg = pb.notebook.render_case_diagnostics_svg(rep.datasets[0].case_results[0], solver_name="unit-solver")
    assert "<svg " in svg and "Real-Axis Profile" in svg

    dash_html = pb.notebook.render_troubleshooting_html(
        rep,
        title="Unit Test Triage",
        timeout_cases={"numpy-quad-batch": ["nb_q/case_m0_t0"]},
    )
    assert "Unit Test Triage" in dash_html
    assert "Timeout / Hang" in dash_html
    assert "nb_q/case_m0_t0" in dash_html
    assert "pb-ds-panel" in dash_html
    assert "pb-case" in dash_html
    assert "pb-jump-case" in dash_html
    assert "pb-tab-card" in dash_html
    assert "Algebraic Form" in dash_html
    assert "Python / Notebook" in dash_html
    assert "C++ Code" in dash_html
    assert "const double c[3]" in dash_html
    assert "Worst Backward Error" in dash_html and "Worst Root Error" in dash_html
    assert "Markdown (.md)" in dash_html and "HTML (.html)" in dash_html and "PDF (Print)" in dash_html
    assert dash_html.index("pb-tab-card") < dash_html.index("Expected 256-bit Reference Roots vs. Solver Output")
    assert "<svg " in dash_html

    # Algebraic explicit monomial formatting
    alg = pb.notebook.format_polynomial_algebraic([0.0, 0.0, -1.0, 0.0, 1.0])
    assert alg == "P(x) = 1*x^4 + 0*x^3 - 1*x^2 + 0*x + 0"
    ldr_html = pb.notebook.render_issue_loader_html(has_colab_backend=True)
    assert "pb-dropzone" in ldr_html and "<textarea" in ldr_html and "type='file'" in ldr_html

    info = pb.notebook.inspect_case_summary(
        ds, "case_m0_t0", solver_roots=[1.0, -2.0], solver_nreal=2, solver_name="unit-solver"
    )
    assert info["case_id"] == "nb_q/case_m0_t0"
    assert info["exact_nreal"] == 2
    assert info["fwd_err"] < 1e-14

    try:
        import matplotlib  # noqa: F401
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    png_path = tmp_path / "diag.png"
    fig = pb.notebook.plot_case_diagnostics(
        ds, "case_m0_t0", solver_roots=[1.0, -2.0], solver_nreal=2, solver_name="unit-solver", save_path=png_path
    )
    plt.close(fig)
    assert png_path.is_file() and png_path.stat().st_size > 1000


def test_executed_notebooks_and_docs_valid():
    """Verify all shipped generic notebooks & docs exist, have executed outputs with zero errors, and no solver-specific repros are committed."""
    repo_root = Path(__file__).resolve().parent.parent
    assert not (repo_root / "notebooks" / "repros").exists(), "Solver-specific repros should stay off-band, not committed in notebooks/repros/"

    for doc_name in ("README.md", "datasets.md", "api_python.md", "api_cpp.md", "issue_reporting.md"):
        dp = repo_root / "docs" / doc_name
        assert dp.is_file() and dp.stat().st_size > 500, f"Missing or empty doc: {dp}"

    nb_specs = [
        (repo_root / "notebooks" / "dataset_solver_explorer.ipynb", ["pb-ds-tbody", "pb-sol-grid", "pb-run-eval"]),
        (repo_root / "notebooks" / "issue_report.ipynb", ["pb-dropzone", "<textarea", "pb-run-btn"]),
        (repo_root / "notebooks" / "01_api_and_case_analysis.ipynb", ["pb-ds-panel", "pb-case", "pb-tab-card", "pb-export-bar", "<svg "]),
        (repo_root / "notebooks" / "polybench_workbench.ipynb", ["pb-ds-panel", "pb-case", "pb-tab-card", "pb-export-bar", "<svg "]),
    ]
    for p, expected_markers in nb_specs:
        assert p.is_file(), f"Missing notebook {p}"
        nb = json.loads(p.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(code_cells) >= 2
        html_joined = []
        for cell in code_cells:
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", f"Error output in {p.name}: {out}"
                h = out.get("data", {}).get("text/html")
                if h:
                    html_joined.append("".join(h) if isinstance(h, list) else h)
        all_html = "\n".join(html_joined)
        for marker in expected_markers:
            assert marker in all_html, f"Expected {marker!r} in rendered outputs of {p.name}"


def test_multi_issue_bundle_codec_runner_html_and_cli(tmp_path: Path, capsys):
    """Verify off-band IssueBundle JSON/token codec, live REPRODUCED/FIXED execution, 3-level HTML drilldown, and CLI."""
    shard = tmp_path / "iss_quad.pbench"
    _make_quad_shard(shard, "iss_q", lanes=4, steps=1, exact_bits=53)
    mpath = tmp_path / "manifest.json"
    assert cli_main(["index", "build", "--dir", str(tmp_path), "--name", "iss-v1", "--output", str(mpath)]) == 0
    store = pb.DatasetStore.from_manifests([mpath])

    bundle = pb.IssueBundle.from_dict({
        "schema_version": 1,
        "report_title": "Synthetic Multi-Issue Verification",
        "recipient": "Maintainer",
        "intro_markdown": "Context intro with **bold** and `code`.",
        "footer_markdown": "Closing note.",
        "solver": {"id": "numpy_roots", "eval_mode": "standard"},
        "issues": [
            {
                "id": "ISS-001",
                "title": "Injected bad root on case_m0_t0",
                "priority": "P0-Critical",
                "category": "ACCURACY",
                "description": "Triggers a failure on case_m0_t0.",
                "datasets": ["iss_q"],
                "case_ids": ["case_m0_t0"],
                "gate": {"max_bwd_err": 1e-10, "max_non_finite": 0.0},
                "analysis_markdown": "### Root cause\nInjected perturbation `1e-2`.",
            },
            {
                "id": "ISS-002",
                "title": "Clean passing case_m1_t0",
                "priority": "P2-Medium",
                "category": "ACCURACY",
                "description": "Should pass cleanly and show FIXED.",
                "datasets": ["iss_q"],
                "case_ids": ["case_m1_t0"],
                "gate": {"max_bwd_err": 1e-10, "max_non_finite": 0.0},
            },
        ],
    })

    # Round-trip JSON + compact pbissue1: token
    tok = bundle.to_token()
    assert tok.startswith("pbissue1:")
    decoded = pb.load_issue_bundle(tok)
    assert decoded.report_title == bundle.report_title
    assert len(decoded.issues) == 2

    # Custom adapter that fails ISS-001 (case_m0_t0) and passes ISS-002 (case_m1_t0)
    def _flaky_solver(c_asc):
        rs = np.roots(c_asc[::-1])
        # case_m0_t0 has r1=1.0, r2=-2.0 -> c0 = -2.0
        if abs(c_asc[0] - (-2.0)) < 1e-12:
            rs = rs.copy()
            rs[0] += 0.1
        return rs

    flaky = pb.CallableAdapter("flaky-quad", _flaky_solver)
    res = pb.run_issue_bundle(decoded, store, adapter=flaky)
    assert res.reproduced_count == 1
    assert res.fixed_count == 1
    assert res.results[0].reproduced is True
    assert res.results[1].reproduced is False

    html_doc = pb.notebook.render_issue_report_html(res)
    for token in ("ISS-001", "ISS-002", "P0-Critical", "REPRODUCED", "FIXED",
                  "pb-issue-panel", "pb-iss-row", "pb-ds-panel", "pb-case", "<svg ", "Root cause"):
        assert token in html_doc

    # CLI validate / encode / decode / run (--html-out)
    bpath = tmp_path / "bundle.json"
    bpath.write_text(bundle.to_json(), encoding="utf-8")
    assert cli_main(["issue", "validate", str(bpath)]) == 0
    assert cli_main(["issue", "encode", str(bpath)]) == 0
    enc_out = capsys.readouterr().out.strip().splitlines()[-1]
    assert enc_out.startswith("pbissue1:")
    assert cli_main(["issue", "decode", enc_out]) == 0
    html_out = tmp_path / "out_report.html"
    md_out = tmp_path / "out_report.md"
    # numpy_roots passes both issues cleanly -> exit code 0 (all fixed)
    assert cli_main([
        "issue", "run", str(bpath), "--manifest", str(mpath),
        "--html-out", str(html_out), "--md-out", str(md_out),
    ]) == 0
    assert html_out.is_file() and "Synthetic Multi-Issue Verification" in html_out.read_text(encoding="utf-8")
    assert md_out.is_file() and "## Reported Issues" in md_out.read_text(encoding="utf-8")


def test_colab_bootstrap_updates_existing_clone_and_reloads():
    """Regression test: if a Colab VM already cloned an older polybench into /content/polybench,
    re-running a newer notebook must update the clone and purge stale sys.modules entries."""
    repo_root = Path(__file__).resolve().parent.parent
    for rel in (
        "notebooks/dataset_solver_explorer.ipynb",
        "notebooks/issue_report.ipynb",
        "notebooks/01_api_and_case_analysis.ipynb",
        "notebooks/polybench_workbench.ipynb",
    ):
        nb = json.loads((repo_root / rel).read_text(encoding="utf-8"))
        code_src = "\n".join(
            "".join(c.get("source", []))
            for c in nb["cells"]
            if c.get("cell_type") == "code"
        )
        assert "/content/polybench" in code_src, f"Missing Colab clone bootstrap in {rel}"
        assert "fetch" in code_src and "origin/master" in code_src, (
            f"{rel} skips updating existing /content/polybench clone, causing stale AttributeError in reused Colab VMs"
        )
        assert "sys.modules" in code_src, (
            f"{rel} must purge cached polybench modules from sys.modules after updating /content/polybench"
        )


def test_all_generated_html_javascript_valid_syntax(tmp_path: Path):
    """Regression test: every inline <script> block emitted by notebook.py and shipped notebooks
    must be syntactically valid JavaScript (verified via node --check and balanced braces)."""
    import re
    import shutil

    repo_root = Path(__file__).resolve().parent.parent
    shard = tmp_path / "js_quad.pbench"
    _make_quad_shard(shard, "js_q", lanes=3, steps=1, exact_bits=53)
    mpath = tmp_path / "manifest.json"
    assert cli_main(["index", "build", "--dir", str(tmp_path), "--name", "js-v1", "--output", str(mpath)]) == 0
    store = pb.DatasetStore.from_manifests([mpath])
    ds = pb.read_pbench_file(shard)

    runner = pb.Runner(evaluators=[pb.ForwardAccuracyEvaluator(), pb.RealRootEvaluator()])
    rep = runner.run_solver(NumpyQuadBatchAdapter(), [ds], mode="full", capture_cases=True)
    bundle = pb.IssueBundle.from_dict({
        "schema_version": 1,
        "report_title": "JS Check",
        "solver": {"id": "numpy_roots"},
        "issues": [{"id": "JS-1", "title": "Check", "datasets": ["js_q"], "case_ids": ["case_m0_t0"]}],
    })
    run_res = pb.run_issue_bundle(bundle, store)

    exp_res = pb.explorer.run_explorer_evaluation(
        store, ["js_q"], [{"id": "numpy"}, {"id": "numpy_roots"}],
        sampling="full", eval_mode="standard", repeats=1, repo_root=repo_root,
    )
    blobs = [
        ("loader_colab", pb.notebook.render_issue_loader_html(has_colab_backend=True)),
        ("loader_static", pb.notebook.render_issue_loader_html(has_colab_backend=False)),
        ("explorer_launcher_colab", pb.explorer.render_explorer_launcher_html(
            pb.explorer.list_dataset_catalog(store), pb.explorer.detect_registry_solvers(repo_root), has_colab_backend=True
        )),
        ("explorer_results", pb.explorer.render_explorer_results_html(exp_res)),
        ("troubleshooting", pb.notebook.render_troubleshooting_html(rep, title="JS Dash")),
        ("issue_report", pb.notebook.render_issue_report_html(run_res)),
    ]
    for rel in (
        "notebooks/dataset_solver_explorer.ipynb",
        "notebooks/issue_report.ipynb",
        "notebooks/01_api_and_case_analysis.ipynb",
        "notebooks/polybench_workbench.ipynb",
    ):
        nb = json.loads((repo_root / rel).read_text(encoding="utf-8"))
        joined = "\n".join(
            "".join(o["data"]["text/html"]) if isinstance(o["data"]["text/html"], list) else o["data"]["text/html"]
            for c in nb["cells"]
            for o in c.get("outputs", [])
            if "text/html" in o.get("data", {})
        )
        blobs.append((rel, joined))

    node = shutil.which("node")
    checked = 0
    for label, markup in blobs:
        # Google Colab's display(HTML(...)) strips <script> elements from the DOM before running JS;
        # never store data inside <script type='application/json'> blocks!
        assert "type='application/json'" not in markup and 'type="application/json"' not in markup, (
            f"{label} uses <script type='application/json'> which Google Colab strips from the DOM"
        )
        for idx, (attrs, body) in enumerate(re.findall(r"<script([^>]*)>(.*?)</script>", markup, flags=re.S)):
            checked += 1
            if node:
                js_file = tmp_path / f"chk_{checked}.js"
                js_file.write_text(body, encoding="utf-8")
                res = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
                assert res.returncode == 0, f"JS SyntaxError in {label} script #{idx}:\n{res.stderr}"
            else:
                # Fallback brace balance sanity check when node is not installed
                assert body.count("{") == body.count("}"), f"Unbalanced braces in {label} script #{idx}"
    assert checked >= 6

    # Functional end-to-end JS execution test in Node.js simulating a Colab Run button click
    if node:
        ldr = pb.notebook.render_issue_loader_html(callback_name="polybench.test_cb", has_colab_backend=True)
        m_id = re.search(r"id='(pb_ldr_[0-9a-f]+)'", ldr)
        m_js = re.search(r"<script>(.*?)</script>", ldr, flags=re.S)
        assert m_id and m_js
        harness = f"""
const listeners = {{}};
const makeEl = (extra={{}}) => ({{
  value: '', textContent: '', innerHTML: '', disabled: false, style: {{}},
  addEventListener(ev, fn) {{ (listeners[this._cls + ':' + ev] ||= []).push(fn); }},
  querySelectorAll() {{ return []; }},
  ...extra,
}});
const els = {{
  '.pb-dropzone': makeEl({{_cls: 'dz'}}),
  '.pb-file-input': makeEl({{_cls: 'fi'}}),
  '.pb-file-status': makeEl({{_cls: 'fs'}}),
  '.pb-textarea': makeEl({{_cls: 'ta', value: '{{"schema_version":1,"issues":[]}}'}}),
  '.pb-ref-input': makeEl({{_cls: 'ri', value: 'abc123'}}),
  '.pb-run-btn': makeEl({{_cls: 'rb'}}),
  '.pb-run-status': makeEl({{_cls: 'st'}}),
  '.pb-report-out': makeEl({{_cls: 'out'}}),
}};
global.document = {{
  getElementById(id) {{
    if (id !== '{m_id.group(1)}') return null;
    return {{ querySelector: (sel) => els[sel] || null }};
  }},
}};
let invoked = null;
global.google = {{
  colab: {{
    kernel: {{
      async invokeFunction(name, args) {{
        invoked = {{ name, args }};
        return {{ data: {{ 'application/json': {{ ok: true, html: '<div>RENDERED_REPORT</div>', summary: '1 issues (1 reproduced, 0 fixed)' }} }} }};
      }},
    }},
  }},
}};
{m_js.group(1)}
(async () => {{
  const clicks = listeners['rb:click'] || [];
  if (clicks.length !== 1) throw new Error('Run button listener not attached');
  await clicks[0]();
  await new Promise(r => setTimeout(r, 20));
  if (!invoked || invoked.name !== 'polybench.test_cb') throw new Error('invokeFunction not called');
  if (invoked.args[1] !== 'abc123') throw new Error('ref override not passed');
  if (!els['.pb-report-out'].innerHTML.includes('RENDERED_REPORT')) throw new Error('Report HTML not rendered');
  if (!els['.pb-run-status'].textContent.includes('Completed:')) throw new Error('Status not updated');
  console.log('COLAB_LOADER_E2E_OK');
}})().catch(e => {{ console.error(e); process.exit(1); }});
"""
        sim_file = tmp_path / "sim_colab_loader.js"
        sim_file.write_text(harness, encoding="utf-8")
        sim = subprocess.run([node, str(sim_file)], capture_output=True, text=True)
        assert sim.returncode == 0 and "COLAB_LOADER_E2E_OK" in sim.stdout, f"Colab JS simulation failed:\n{sim.stdout}\n{sim.stderr}"

        # Functional E2E JS simulation for Explorer in Colab (zero <script> tags in DOM):
        # verify category filter chips, domain filter, search box, step switching, and Run Evaluation click.
        sim_cat = [
            {
                "id": "quartic_stress", "category": "quartic", "count": 64, "degree": "4",
                "domain": "real", "summary": "Near-double quartic roots", "tags": ["quartic", "stress"],
                "precision_badge": "", "default_selected": True,
            },
            {
                "id": "graphics_ray", "category": "graphics", "count": 32, "degree": "2-4",
                "domain": "complex", "summary": "Ray-surface intersection", "tags": ["ray", "graphics"],
                "precision_badge": "FP32", "default_selected": False,
            },
        ]
        sim_sols = [
            {
                "id": "numpy_roots", "name": "NumPy roots()", "language": "Python", "license": "BSD-3",
                "timing_note": "Exact per-case", "ready": True, "default_checked": True,
                "install_cmd": "", "extra_opts": {},
            },
        ]
        exp_html = pb.explorer.render_explorer_launcher_html(
            sim_cat, sim_sols, callback_name="polybench.test_exp_cb", has_colab_backend=True
        )
        m_eid = re.search(r"id='(pb_exui_[0-9a-f]+)'", exp_html)
        m_ejs = re.search(r"<script>(.*?)</script>", exp_html, flags=re.S)
        assert m_eid and m_ejs
        exp_harness = f"""
function makeNode(tag, attrs={{}}) {{
  const cls = new Set((attrs.class || '').split(/\\s+/).filter(Boolean));
  const node = {{
    tag, attrs: {{...attrs}}, value: attrs.value || '', textContent: '', _innerHTML: '',
    disabled: false, style: {{}}, children: [], _listeners: {{}},
    classList: {{
      add(c) {{ cls.add(c); }},
      remove(c) {{ cls.delete(c); }},
      contains(c) {{ return cls.has(c); }},
      toggle(c, force) {{ if (force === undefined) {{ cls.has(c) ? cls.delete(c) : cls.add(c); }} else {{ force ? cls.add(c) : cls.delete(c); }} }},
    }},
    getAttribute(k) {{ return this.attrs[k] ?? null; }},
    addEventListener(ev, fn) {{ (this._listeners[ev] ||= []).push(fn); }},
    async dispatch(ev) {{ for (const fn of (this._listeners[ev] || [])) await fn({{ target: this }}); }},
    appendChild(ch) {{ this.children.push(ch); return ch; }},
    querySelectorAll() {{ return []; }},
  }};
  Object.defineProperty(node, 'innerHTML', {{
    get() {{ return this._innerHTML; }},
    set(v) {{ this._innerHTML = String(v); if (v === '') this.children = []; }},
  }});
  return node;
}}
const panes = [makeNode('div', {{'data-step': '1'}}), makeNode('div', {{'data-step': '2'}}), makeNode('div', {{'data-step': '3'}})];
const stepBtns = [makeNode('button', {{'data-step': '1'}}), makeNode('button', {{'data-step': '2'}}), makeNode('button', {{'data-step': '3'}})];
const chips = [
  makeNode('button', {{'data-cat': 'all', class: 'pb-cat-active'}}),
  makeNode('button', {{'data-cat': 'quartic'}}),
  makeNode('button', {{'data-cat': 'graphics'}}),
];
const single = {{
  '.pb-ds-cnt': makeNode('span'),
  '.pb-sol-cnt': makeNode('span'),
  '.pb-dom-flt': makeNode('select', {{value: 'all'}}),
  '.pb-ds-search': makeNode('input', {{value: ''}}),
  '.pb-ds-tbody': makeNode('tbody'),
  '.pb-sol-grid': makeNode('div'),
  '.pb-next-solvers': makeNode('button'),
  '.pb-back-ds': makeNode('button'),
  '.pb-run-eval': makeNode('button'),
  '.pb-eval-status': makeNode('div'),
  '.pb-exp-results': makeNode('div'),
  '.pb-opt-sampling': makeNode('select', {{value: 'full'}}),
  '.pb-opt-eval': makeNode('select', {{value: 'standard'}}),
  '.pb-opt-timeout': makeNode('input', {{value: '2.0'}}),
  '.pb-opt-repeats': makeNode('input', {{value: '3'}}),
}};
const allMap = {{
  '.pb-step-pane': panes,
  '.pb-step-btn': stepBtns,
  '.pb-cat-chip': chips,
}};
global.document = {{
  createElement(tag) {{ return makeNode(tag); }},
  getElementById(id) {{
    if (id !== '{m_eid.group(1)}') return null;
    return {{
      querySelector: (sel) => single[sel] || null,
      querySelectorAll: (sel) => allMap[sel] || [],
    }};
  }},
}};
let invoked = null;
global.google = {{
  colab: {{
    kernel: {{
      async invokeFunction(name, args) {{
        invoked = {{ name, args }};
        return {{ data: {{ 'application/json': {{ ok: true, html: '<div>EXPLORER_SCORECARD_OK</div>', summary: '1 solver-dataset runs completed' }} }} }};
      }},
    }},
  }},
}};
{m_ejs.group(1)}
(async () => {{
  const tb = single['.pb-ds-tbody'];
  if (tb.children.length !== 2) throw new Error('Expected 2 initial rows, got ' + tb.children.length);
  if (single['.pb-ds-cnt'].textContent !== '1') throw new Error('Expected ds count 1, got ' + single['.pb-ds-cnt'].textContent);
  if (single['.pb-sol-cnt'].textContent !== '1') throw new Error('Expected sol count 1, got ' + single['.pb-sol-cnt'].textContent);

  // 1. Click category filter chip 'quartic'
  await chips[1].dispatch('click');
  if (tb.children.length !== 1 || !tb.children[0].innerHTML.includes('quartic_stress'))
    throw new Error('Quartic chip filter failed: rows=' + tb.children.length);
  if (!chips[1].classList.contains('pb-cat-active') || chips[0].classList.contains('pb-cat-active'))
    throw new Error('Active chip class not updated');

  // 2. Domain filter 'complex' on top of 'quartic' -> 0 rows
  single['.pb-dom-flt'].value = 'complex';
  await single['.pb-dom-flt'].dispatch('change');
  if (tb.children.length !== 0) throw new Error('Domain filter failed: expected 0, got ' + tb.children.length);

  // 3. Reset domain to 'all' + click 'all' chip -> 2 rows, then search 'graphics' -> 1 row
  single['.pb-dom-flt'].value = 'all';
  await chips[0].dispatch('click');
  if (tb.children.length !== 2) throw new Error('Reset to all failed: rows=' + tb.children.length);
  single['.pb-ds-search'].value = 'graphics';
  await single['.pb-ds-search'].dispatch('input');
  if (tb.children.length !== 1 || !tb.children[0].innerHTML.includes('graphics_ray'))
    throw new Error('Search filter failed: rows=' + tb.children.length);

  // 4. Next: Select Solvers switches to step 2
  await single['.pb-next-solvers'].dispatch('click');
  if (panes[1].style.display !== 'block' || panes[0].style.display !== 'none')
    throw new Error('Step 2 transition failed');

  // 5. Run Evaluation invokes Colab callback and switches to step 3
  await single['.pb-run-eval'].dispatch('click');
  await new Promise(r => setTimeout(r, 20));
  if (!invoked || invoked.name !== 'polybench.test_exp_cb') throw new Error('Explorer invokeFunction not called');
  const req = JSON.parse(invoked.args[0]);
  if (req.dataset_ids[0] !== 'quartic_stress' || req.solvers[0].id !== 'numpy_roots')
    throw new Error('Unexpected explorer payload: ' + invoked.args[0]);
  if (!single['.pb-exp-results'].innerHTML.includes('EXPLORER_SCORECARD_OK'))
    throw new Error('Explorer results HTML not injected');
  if (panes[2].style.display !== 'block') throw new Error('Step 3 transition failed');
  console.log('COLAB_EXPLORER_E2E_OK');
}})().catch(e => {{ console.error(e); process.exit(1); }});
"""
        exp_sim_file = tmp_path / "sim_colab_explorer.js"
        exp_sim_file.write_text(exp_harness, encoding="utf-8")
        exp_sim = subprocess.run([node, str(exp_sim_file)], capture_output=True, text=True)
        assert exp_sim.returncode == 0 and "COLAB_EXPLORER_E2E_OK" in exp_sim.stdout, (
            f"Colab Explorer JS simulation failed:\n{exp_sim.stdout}\n{exp_sim.stderr}"
        )


def test_explorer_catalog_latency_distinction_and_issue_bridge(tmp_path: Path):
    """Verify Dataset & Solver Explorer catalog (no redundant oracle column), scalar vs batched latency,
    Markdown/HTML rendering, and Issue Bundle bridge."""
    repo_root = Path(__file__).resolve().parent.parent
    shard = tmp_path / "exp_q.pbench"
    _make_quad_shard(shard, "exp_q", lanes=4, steps=1, exact_bits=53)
    mpath = tmp_path / "manifest.json"
    assert cli_main(["index", "build", "--dir", str(tmp_path), "--name", "exp-v1", "--output", str(mpath)]) == 0
    store = pb.DatasetStore.from_manifests([mpath])

    cat = pb.explorer.list_dataset_catalog(store)
    assert len(cat) == 1 and cat[0]["id"] == "exp_q"
    sols = pb.explorer.detect_registry_solvers(repo_root)
    sol_ids = {s["id"] for s in sols}
    assert {"numpy", "numpy_roots", "ferrari", "yuksel"}.issubset(sol_ids)

    launcher_html = pb.explorer.render_explorer_launcher_html(cat, sols, has_colab_backend=True)
    assert "Precision / Oracle" not in launcher_html
    assert "256-bit dual-oracle" in launcher_html

    res = pb.explorer.run_explorer_evaluation(
        store,
        ["exp_q"],
        [{"id": "numpy"}, {"id": "numpy_roots"}],
        sampling="full",
        eval_mode="standard",
        repeats=2,
        repo_root=repo_root,
    )
    by_sid = {r.solver_id: r for r in res.rows}
    assert by_sid["numpy"].timing_kind == "batched_aggregate"
    assert by_sid["numpy_roots"].timing_kind == "per_case_in_process"

    sr_batched = next(s for s in res.report.solvers if s.metadata.name == "numpy-batched-eigvals")
    sr_scalar = next(s for s in res.report.solvers if s.metadata.name == "numpy-roots")
    assert all(c.latency_ns is None for c in sr_batched.datasets[0].case_results)
    assert all(c.latency_ns is not None and c.latency_ns >= 0.0 for c in sr_scalar.datasets[0].case_results)

    res_html = pb.explorer.render_explorer_results_html(res)
    for tok in ("Comparative Performance &amp; Accuracy Scorecard", "Median Latency", "P90 / P99 Latency",
                "Throughput", "batched (see aggregate)", "Create Issue Bundle", "Markdown (.md)", "pb-tab-card", "<svg "):
        assert tok in res_html

    md_doc = pb.explorer.export_explorer_markdown(res)
    assert "## Comparative Performance & Accuracy Scorecard" in md_doc
    assert "batched (see aggregate)" in md_doc

    # Inject a failing case status and verify Issue Bundle bridge generates a valid reloadable bundle
    sr_scalar.datasets[0].case_results[0].status = "ACCURACY_FAIL"
    bundle = pb.explorer.build_issue_bundle_from_explorer(
        res, solver_name=sr_scalar.metadata.name, selected_case_ids=[sr_scalar.datasets[0].case_results[0].case_id]
    )
    decoded = pb.load_issue_bundle(bundle.to_token())
    assert len(decoded.issues) == 1 and decoded.issues[0].category == "ACCURACY"


def test_gzip_cpp_interop_and_manifest_compression(tmp_path: Path):
    """Verify Python .pbench.gz generation, manifest compression fields, fetch --decompress, and C++ gzip reader."""
    import gzip
    import os

    sdir = tmp_path / "shards"
    sdir.mkdir()
    p_small = sdir / "small_q.pbench"
    p_big = sdir / "big_q.pbench"
    _make_quad_shard(p_small, "small_q", lanes=4, steps=1, exact_bits=53)
    _make_quad_shard(p_big, "big_q", lanes=120, steps=1, exact_bits=53)

    # Compress shards >= 10 KB via build_manifest_from_dir
    man = pb.build_manifest_from_dir(
        sdir, name="test-comp", base_url="", compress="gzip", compress_above_kb=10
    )
    by_id = {d["id"]: d for d in man["datasets"]}
    assert by_id["small_q"]["compression"] == "none"
    assert by_id["small_q"]["file"] == "small_q.pbench"
    assert by_id["big_q"]["compression"] == "gzip"
    assert by_id["big_q"]["file"] == "big_q.pbench.gz"
    assert by_id["big_q"]["compressed_size_bytes"] > 0
    assert by_id["big_q"]["uncompressed_sha256"]

    # Verify fetch --decompress into cache validates uncompressed_sha256
    mpath = sdir / "manifest.json"
    mpath.write_text(json.dumps(man, indent=2), encoding="utf-8")
    cache = tmp_path / "cache"
    store = pb.DatasetStore.from_manifests([mpath], cache_dir=cache)
    big_entry = store.query(ids=["big_q"])[0]
    decomp_path = store.resolve_and_fetch(big_entry, decompress=True)
    assert decomp_path.name == "big_q.pbench"
    assert pb.read_pbench_file(decomp_path).num_polys == 120

    # If C++ test binary is built for the current OS, verify C++ PbenchReader::load_file transparently inflates .pbench.gz!
    repo_root = Path(__file__).resolve().parent.parent
    cands = (
        (repo_root / "build" / "test_polybench_cpp.exe", repo_root / "build" / "Release" / "test_polybench_cpp.exe")
        if os.name == "nt"
        else (repo_root / "build" / "test_polybench_cpp",)
    )
    cpp_bin = next((c for c in cands if c.is_file()), None)
    if cpp_bin is not None:
        gz_path = sdir / "big_q.pbench.gz"
        py_ds = pb.read_pbench_file(gz_path)
        res = subprocess.run([str(cpp_bin), "--verify-file", str(gz_path)], capture_output=True, text=True, check=True)
        assert "id=big_q" in res.stdout
        assert "polys=120 lanes=120" in res.stdout
        assert f"hash0={py_ds.records[0].coeff_hash:016x}" in res.stdout


def test_certify_shard_proof_and_tamper_detection(tmp_path: Path):
    """Verify arbitrary-precision Vieta/residual certification and tamper detection (duplicated root & cert_hash)."""
    pytest.importorskip("mpmath")
    from polybench.cli import main as cli_main

    sdir = tmp_path / "cert_shards"
    sdir.mkdir()
    good = sdir / "good_q.pbench"
    _make_quad_shard(good, "good_q", lanes=8, steps=1, exact_bits=53)

    res_ok = pb.certify_shard(good, verify_bits=256)
    assert res_ok.passed
    assert res_ok.polys_verified == 8
    assert res_ok.roots_verified == 16
    assert res_ok.max_vieta_rel_err < 1e-28
    assert res_ok.max_bwd_err_hp < 1e-28
    assert res_ok.nreal_mismatches == 0
    assert len(res_ok.cert_hash) == 64

    # Construct a tampered shard with a duplicated root (residual P(z)=0 STILL holds, but Vieta MUST catch it!)
    bad = sdir / "dup_root.pbench"
    c = [np.array([6.0, -5.0, 1.0], dtype=np.float64)]  # (x-2)(x-3)
    dup_r = [np.array([[2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]])]  # duplicated root 2, missing 3!
    pb.write_pbench_file(bad, dataset_id="dup_root", meta={}, coeffs_list=c, roots_dd_list=dup_r, exact_nreal=[2])
    res_bad = pb.certify_shard(bad, verify_bits=256)
    assert not res_bad.passed
    assert any("Vieta" in f for f in res_bad.failures)

    # Build certified manifest via CLI and verify O(1) --verify-manifest
    man_path = tmp_path / "cert_manifest.json"
    bad.unlink()
    rc = cli_main([
        "index", "build", "--dir", str(sdir), "--name", "cert-test",
        "--compress", "gzip", "--compress-above-kb", "0", "--certify", "--output", str(man_path),
    ])
    assert rc == 0
    assert cli_main(["certify", "--verify-manifest", str(man_path)]) == 0

    # Tamper with cert_hash -> --verify-manifest MUST fail
    data = json.loads(man_path.read_text(encoding="utf-8"))
    data["datasets"][0]["certification"]["max_vieta_rel_err"] = 1e-9  # alters canonical payload without updating hash
    man_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    assert cli_main(["certify", "--verify-manifest", str(man_path)]) == 1


def test_catalog_docs_generator_and_drift_check_and_filtered_fetch(tmp_path: Path):
    """Verify polybench catalog docs Markdown/HTML generation, --check drift gate, and --exclude-tag fetch."""
    from polybench.cli import main as cli_main

    sdir = tmp_path / "docs_shards"
    sdir.mkdir()
    p1 = sdir / "pr_quad.pbench"
    p2 = sdir / "soak_quad.pbench"
    pb.write_pbench_file(
        p1, dataset_id="pr_quad",
        meta={"summary": "PR gate quad", "tags": ["quartic", "real"], "recommended_for": ["pr_gate"]},
        coeffs_list=[np.array([6.0, -5.0, 1.0])],
        roots_dd_list=[np.array([[2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]])],
        exact_nreal=[2],
    )
    pb.write_pbench_file(
        p2, dataset_id="soak_quad",
        meta={"summary": "Soak quad", "tags": ["quartic", "real", "soak"], "recommended_for": ["soak"]},
        coeffs_list=[np.array([6.0, -5.0, 1.0])],
        roots_dd_list=[np.array([[2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]])],
        exact_nreal=[2],
    )
    man_path = sdir / "manifest.json"
    assert cli_main(["index", "build", "--dir", str(sdir), "--name", "docs-test", "--output", str(man_path)]) == 0

    # Filtered fetch: pr_gate excluding soak must match only pr_quad
    store = pb.DatasetStore.from_manifests([man_path])
    pr_only = store.query(recommended_for="pr_gate", exclude_tags=["soak"])
    assert [e.id for e in pr_only] == ["pr_quad"]

    # Generate Markdown doc and verify --check passes
    doc_md = tmp_path / "DATASETS.md"
    assert cli_main([
        "catalog", "docs", "--manifest", str(man_path), "--title", "Test Catalog", "--output", str(doc_md)
    ]) == 0
    txt = doc_md.read_text(encoding="utf-8")
    assert "## Scenario-Class Rollup" in txt
    assert "`pr_quad`" in txt and "`soak_quad`" in txt
    assert cli_main([
        "catalog", "docs", "--manifest", str(man_path), "--title", "Test Catalog", "--check", str(doc_md)
    ]) == 0

    # Mutate doc -> --check MUST exit 1 with drift
    doc_md.write_text(txt + "\nstale line\n", encoding="utf-8")
    assert cli_main([
        "catalog", "docs", "--manifest", str(man_path), "--title", "Test Catalog", "--check", str(doc_md)
    ]) == 1

    # HTML generation
    doc_html = tmp_path / "catalog.html"
    assert cli_main([
        "catalog", "docs", "--manifest", str(man_path), "--format", "html", "--output", str(doc_html)
    ]) == 0
    assert "<table>" in doc_html.read_text(encoding="utf-8")


def test_streaming_runner_and_procedural_soak_py(tmp_path: Path):
    """Verify Python Runner.compare_streaming, procedural soak recipes, and Class 16 classification."""
    sdir = tmp_path / "stream_shards"
    sdir.mkdir()
    _make_quad_shard(sdir / "q1.pbench", "q1", lanes=6, steps=1, exact_bits=53)
    _make_quad_shard(sdir / "q2.pbench", "q2", lanes=6, steps=1, exact_bits=53)
    man = pb.build_manifest_from_dir(sdir, name="stream-test")
    mpath = sdir / "manifest.json"
    mpath.write_text(json.dumps(man, indent=2), encoding="utf-8")

    store = pb.DatasetStore.from_manifests([mpath])
    adapter = pb.CallableAdapter("py-np-roots", lambda c: np.roots(c[::-1]))
    runner = pb.Runner()
    br = runner.compare_streaming(store, store.query(), [adapter], gate=pb.GatePolicy(max_bwd_err=1e-11))
    assert br.all_passed
    assert len(br.solvers[0].datasets) == 2
    assert br.solvers[0].datasets[0].scalars["working_set_bytes"] > 0

    # Procedural soak recipes + Class 16 classification
    assert pb.dashboard.classify_dataset("soak_quartic_near_biquad_200k", ["soak"]) == "large_n_soak"
    assert pb.dashboard.classify_dataset("proc_near_biquad_fam123_real_d4", ["procedural"]) == "large_n_soak"
    spec = pb.ProceduralSpec(recipe="poly_gaussian_dense", count=16, degree=3, seed=0x1234)
    br_soak = runner.run_procedural_soak([adapter], spec, chunk_lanes=6, gate=pb.GatePolicy(max_bwd_err=1e-10))
    assert br_soak.all_passed
    assert len(br_soak.solvers[0].datasets) == 3  # 6 + 6 + 4
    # BackwardStabilityEvaluator MUST run on oracle-free procedural datasets!
    assert "bwd_max" in br_soak.solvers[0].datasets[0].scalars
    assert br_soak.solvers[0].datasets[0].scalars["bwd_max"] < 1e-10
    assert "vieta_max" in br_soak.solvers[0].datasets[0].scalars

    # Verify statanalysis_general_d (Samples A-E for arbitrary degree D >= 2)
    spec_sa = pb.ProceduralSpec(recipe="statanalysis_general_d", count=10, degree=6, seed=0x5678)
    br_sa = runner.run_procedural_soak([adapter], spec_sa, chunk_lanes=10, gate=pb.GatePolicy(max_bwd_err=1e-9))
    assert br_sa.all_passed
    assert br_sa.solvers[0].datasets[0].scalars["bwd_max"] < 1e-9


def test_certify_mp_dyadic_ultra_tight_conjugate_pair(tmp_path: Path):
    """Regression: 512-bit MP_DYADIC real polynomial with ultra-tight conjugate pair (Im ~ 1e-25)
    must NOT misclassify non-real roots as real during exact_nreal certification."""
    import mpmath as mp

    mp.mp.dps = 120
    # x^2 + 1e-50 = (x - 1e-25 i)(x + 1e-25 i), exact_nreal = 0, exact FP64 coeffs!
    c = np.array([1e-50, 0.0, 1.0], dtype=np.float64)
    im_exact = mp.sqrt(mp.mpf(float.fromhex(float(1e-50).hex())))
    # Format as comma-separated high-precision MP_DYADIC strings ("re,im")
    r_pos = f"0.0,{mp.nstr(im_exact, 100)}"
    r_neg = f"0.0,-{mp.nstr(im_exact, 100)}"
    roots_dd = np.array(
        [[0.0, 0.0, float(im_exact), 0.0], [0.0, 0.0, -float(im_exact), 0.0]],
        dtype=np.float64,
    )
    shard = tmp_path / "tight_conj_mp.pbench"
    pb.write_pbench_file(
        shard,
        dataset_id="tight_conj_mp",
        meta={"summary": "Ultra-tight conjugate pair", "tags": ["tier_qd", "real"]},
        coeffs_list=[c],
        roots_dd_list=[roots_dd],
        coeff_encoding=pb.NumericType.FP64,
        root_encoding=pb.NumericType.MP_DYADIC,
        is_complex_coeffs=False,
        coeff_exact_bits=53,
        oracle_bits=512,
        exact_nreal=[0],
        oracle_radii=[np.array([1e-100, 1e-100], dtype=np.float64)],
        mp_roots_str=[[r_pos, r_neg]],
    )
    res = pb.certify_shard(shard, verify_bits=512, workers=1)
    assert res.passed, f"Certification unexpectedly failed: {res.failures}"
    assert res.nreal_mismatches == 0
    assert res.max_vieta_rel_err < 1e-90


def test_parse_mp_scalar_to_dd_preserves_106bits_and_cert_soundness():
    """Regression: parse_mp_scalar_to_dd must preserve both hi and lo limbs (106-bit DD)
    for C99 hexfloats, rationals, and decimals so CertificationSoundnessEvaluator matches C++."""
    from fractions import Fraction
    import math
    from polybench.format import parse_mp_scalar_to_dd

    # pi hexfloat (first 128+ bits) — exact value differs from float(pi) by ~1.2246e-16
    pi_hex = "0x1.921fb54442d18469898cc51701b839a252049c1114cf98e8p+1"
    hi, lo = parse_mp_scalar_to_dd(pi_hex)
    assert hi == math.pi
    assert abs(lo - 1.2246467991473532e-16) < 1e-30

    # Negative hexfloat with sub-ULP perturbation (as in MP_DYADIC Mignotte shards)
    frac_hex = "8f5c28f5c28f49b697f0bd18817c3d1434b63a778acebd96"
    s_neg = f"-0x2.{frac_hex}p-8"
    nhi, nlo = parse_mp_scalar_to_dd(s_neg)
    assert abs(nhi - (-0.01)) <= 1e-17
    assert nlo != 0.0
    # Verify (nhi + nlo) matches exact Fraction to < 1e-32
    exact_neg = -Fraction(int("2" + frac_hex, 16), 1 << (8 + 4 * len(frac_hex)))
    dd_err = abs((Fraction.from_float(nhi) + Fraction.from_float(nlo)) - exact_neg)
    assert float(dd_err) < 1e-32

    # Rational 1/3 -> hi + lo must be accurate to < 1e-31
    rhi, rlo = parse_mp_scalar_to_dd("1/3")
    assert rlo != 0.0
    assert abs(float(Fraction.from_float(rhi) + Fraction.from_float(rlo) - Fraction(1, 3))) < 1e-31

    # CertificationSoundnessEvaluator: solver root sits 1 ULP below hi, true oracle root is
    # hi + (-0.45 ULP), so true distance is 0.55 ULP <= disk radius 0.70 ULP.
    # Dropping lo makes dist = 1.0 ULP > 0.70 ULP -> false certification!
    z_solver = math.nextafter(1.0, 0.0)  # 1.0 - 1.1102230246251565e-16
    # Construct hexfloat = 1.0 - 0.45 * 2^-53 = 0x1.fffffffffffff8cp-1? Easier: 1.0 - 0.5 ULP + 2^-58
    # 1.0 - 2^-54 = 1.0 - 5.5511e-17: hi rounds to 1.0 (ties to even), lo = -5.5511e-17 -> dist to z_solver = 5.5511e-17
    # Use 1.0 - 0.4375 * 2^-53 = 0x1.fffffffffffff9p-1 (rounds to 1.0, lo = -4.857e-17)
    r_hex = "0x1.fffffffffffff9p-1"
    rhi_c, rlo_c = parse_mp_scalar_to_dd(r_hex)
    assert rhi_c == 1.0 and rlo_c < -4.0e-17
    dist_true = pb.evaluators._dd_dist(np.array([rhi_c, rlo_c, 0.0, 0.0]), complex(z_solver, 0.0))
    assert dist_true < 7.0e-17


def test_real_root_evaluator_fp64_bifurcation_neighborhood():
    """Regression: RealRootEvaluator must treat conjugate pairs inside the FP64
    backward-stability bifurcation neighborhood (|Im(z)| <= 100 * kappa * eps_f64 * max(1, |z|))
    as singular bifurcations, while still catching well-conditioned nreal mismatches."""
    # Poly 0: near-real conjugate pair (im = 1.94e-10, kappa = 7.17e7 -> kappa * eps = 1.59e-8 >> |im|)
    # Poly 1: well-conditioned conjugate pair (im = 1e-2, kappa = 5.0 -> kappa * eps = 1.1e-15 << |im|)
    coeffs = [
        np.array([0.01, -0.2, 1.0], dtype=np.float64),
        np.array([1.0001, -2.0, 1.0], dtype=np.float64),
    ]
    roots_dd = [
        np.array([[0.1, 0.0, 1.94e-10, 0.0], [0.1, 0.0, -1.94e-10, 0.0]], dtype=np.float64),
        np.array([[1.0, 0.0, 1.0e-2, 0.0], [1.0, 0.0, -1.0e-2, 0.0]], dtype=np.float64),
    ]
    kappas = [
        np.array([7.17e7, 7.17e7], dtype=np.float64),
        np.array([5.0, 5.0], dtype=np.float64),
    ]
    blob = pb.write_pbench_bytes(
        dataset_id="bifurc_test",
        meta={"summary": "Bifurcation test", "tags": ["real"]},
        coeffs_list=coeffs,
        roots_dd_list=roots_dd,
        exact_nreal=[0, 0],
        oracle_kappa=kappas,
    )
    ds = pb.read_pbench_bytes(blob)
    req = pb.MultiLaneRequest(ds, mode=pb.EvalMode.REAL_ONLY)
    resp = pb.MultiLaneResponse(req)
    # Solver misclassifies BOTH as having 2 real roots
    resp.nreal = np.array([2, 2], dtype=np.int32)
    resp.roots[0] = np.array([0.1, 0.1], dtype=np.complex128)
    resp.roots[1] = np.array([1.0, 1.0], dtype=np.complex128)

    ev = pb.RealRootEvaluator()
    out = pb.DatasetMetrics(dataset_id=ds.dataset_id)
    fails = []
    ev.evaluate_dataset(ds, resp, pb.TimingStats(), out, fails)
    assert out.scalars["nreal_mismatch_count"] == 2.0
    # Poly 0 is inside the FP64 bifurcation neighborhood (excused), Poly 1 is well-conditioned (caught!)
    assert out.scalars["nreal_well_cond_mismatches"] == 1.0
    assert len(fails) == 1 and fails[0].poly_index == 1


def test_certification_soundness_dd106_quantization_for_qd212_exact_root():
    """Regression: when an exact dyadic root (e.g. 0.25) is stored in DD106 as
    (0.25 - 2^-55, +2^-55 - 2^-108) = 0.25 - 2^-108, a QD-212 solver certifying z=0.25
    with radius 1e-62 must NOT be flagged as a false certification due to DD106 truncation."""
    im_hi = float.fromhex("0x1.fffffffffffffp-3")   # 0.25 - 2^-55
    im_lo = float.fromhex("0x1.fffffffffffffp-56")  # +2^-55 - 2^-108
    coeffs = [np.array([0.0625, 0.0, 1.0], dtype=np.float64)]  # x^2 + 0.0625 = (x - 0.25i)(x + 0.25i)
    roots_dd = [np.array([[0.0, 0.0, im_hi, im_lo], [0.0, 0.0, -im_hi, -im_lo]], dtype=np.float64)]
    blob = pb.write_pbench_bytes(
        dataset_id="qd_exact_dyadic",
        meta={"summary": "DD106 quantization test", "tags": ["real"]},
        coeffs_list=coeffs,
        roots_dd_list=roots_dd,
        oracle_radii=[np.array([1e-118, 1e-118], dtype=np.float64)],
    )
    ds = pb.read_pbench_bytes(blob)
    req = pb.MultiLaneRequest(ds)
    resp = pb.MultiLaneResponse(req)
    resp.roots[0] = np.array([0.25j, -0.25j], dtype=np.complex128)
    resp.radii = [np.array([3.5e-62, 3.5e-62], dtype=np.float64)]
    resp.cluster_ids = [np.array([0, 1], dtype=np.int32)]
    resp.root_status = [np.array([int(pb.RootStatus.ISOLATED), int(pb.RootStatus.ISOLATED)], dtype=np.uint8)]

    ev = pb.CertificationSoundnessEvaluator()
    out = pb.DatasetMetrics(dataset_id=ds.dataset_id)
    fails = []
    ev.evaluate_dataset(ds, resp, pb.TimingStats(), out, fails)
    assert out.scalars["false_certifications"] == 0.0
    assert out.scalars["rouche_bijection_failures"] == 0.0

    # A genuinely bad disk (off by 1e-20 with rad 1e-62) MUST still be caught!
    resp.roots[0] = np.array([0.25j + 1e-20, -0.25j], dtype=np.complex128)
    out2 = pb.DatasetMetrics(dataset_id=ds.dataset_id)
    fails2 = []
    ev.evaluate_dataset(ds, resp, pb.TimingStats(), out2, fails2)
    assert out2.scalars["false_certifications"] == 1.0


def test_set_flat_certified_square_n_equals_d_no_transpose():
    """Regression: set_flat_certified must NOT transpose (N, D) arrays when N == D."""
    coeffs = [np.array([1.0, -2.0, 1.0], dtype=np.float64) for _ in range(2)]
    roots_dd = [np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64) for _ in range(2)]
    ds = pb.read_pbench_bytes(pb.write_pbench_bytes(
        dataset_id="sq_nd", meta={"summary": "Square N==D"}, coeffs_list=coeffs, roots_dd_list=roots_dd
    ))
    req = pb.MultiLaneRequest(ds)
    resp = pb.MultiLaneResponse(req)
    # Row 0 has radii [1e-10, 2e-10], Row 1 has radii [3e-10, 4e-10] (N=2, D=2)
    roots = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.complex128)
    radii = np.array([[1e-10, 2e-10], [3e-10, 4e-10]], dtype=np.float64)
    cids = np.array([[0, 1], [10, 11]], dtype=np.int32)
    st = np.array([[1, 2], [2, 1]], dtype=np.uint8)
    resp.set_flat_certified(roots, radii, cids, st)
    assert np.allclose(resp.radii[0], [1e-10, 2e-10])
    assert np.allclose(resp.radii[1], [3e-10, 4e-10])
    assert list(resp.cluster_ids[0]) == [0, 1]
    assert list(resp.root_status[0]) == [1, 2]










