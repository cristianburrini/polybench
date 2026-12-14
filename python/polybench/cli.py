# SPDX-License-Identifier: MIT
"""polybench CLI: index build, catalog query/export, inspect, and fetch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .dashboard import (
    SCENARIO_CLASSES,
    RunEnvironment,
    append_snapshot,
    build_dashboard_files,
    check_regression,
    load_history,
    merge_reports_to_snapshot,
)
from .format import read_pbench_file
from .manifest import DatasetStore, build_manifest_from_dir


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="polybench", description="Modular polynomial solver evaluation CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # polybench index build
    p_idx = sub.add_parser("index", help="Build or update manifest.json from .pbench shards")
    idx_sub = p_idx.add_subparsers(dest="idx_cmd", required=True)
    p_ib = idx_sub.add_parser("build", help="Scan shard directory and write manifest.json")
    p_ib.add_argument("--dir", required=True, help="Directory containing .pbench(.gz) shards")
    p_ib.add_argument("--name", required=True, help="Manifest name (e.g. polybench-public-v1)")
    p_ib.add_argument("--base-url", default="", help="Base download URL prefix for release assets")
    p_ib.add_argument("--output", required=True, help="Output manifest.json path")

    # polybench catalog query / export
    p_cat = sub.add_parser("catalog", help="Query or export AI-searchable dataset catalog")
    cat_sub = p_cat.add_subparsers(dest="cat_cmd", required=True)

    p_cq = cat_sub.add_parser("query", help="Filter datasets from manifest(s) without downloading binaries")
    p_cq.add_argument("--manifest", action="append", required=True)
    p_cq.add_argument("--id", action="append", dest="ids")
    p_cq.add_argument("--tag", action="append", dest="tags")
    p_cq.add_argument("--family")
    p_cq.add_argument("--failure-mode")
    p_cq.add_argument("--domain", choices=["real", "complex"])
    p_cq.add_argument("--kind", choices=["independent", "sequence"])
    p_cq.add_argument("--recommended-for")
    p_cq.add_argument("--max-bits", type=int)
    p_cq.add_argument("--json", action="store_true", dest="as_json")

    p_ce = cat_sub.add_parser("export", help="Export federated manifests as JSONL for RAG ingestion")
    p_ce.add_argument("--manifest", action="append", required=True)
    p_ce.add_argument("--format", choices=["jsonl"], default="jsonl")
    p_ce.add_argument("--output", default="-")

    # polybench inspect
    p_ins = sub.add_parser("inspect", help="Inspect a .pbench shard header, metadata, and sample case_ids")
    p_ins.add_argument("shard")
    p_ins.add_argument("--cases", type=int, default=5)

    # polybench fetch
    p_fetch = sub.add_parser("fetch", help="Fetch and SHA-256 verify shards into local cache")
    p_fetch.add_argument("--manifest", action="append", required=True)
    p_fetch.add_argument("--cache-dir", default=None)
    p_fetch.add_argument("--id", action="append", dest="ids")
    p_fetch.add_argument("--tag", action="append", dest="tags")

    # polybench dashboard {ingest, build, check}
    p_dash = sub.add_parser("dashboard", help="Ingest reports, build interactive HTML/MD dashboard, and check regressions")
    dash_sub = p_dash.add_subparsers(dest="dash_cmd", required=True)

    p_di = dash_sub.add_parser("ingest", help="Ingest report_schema_v1.json file(s) into history.jsonl")
    p_di.add_argument("--report", action="append", required=True, help="Input report_schema_v1.json path (repeatable)")
    p_di.add_argument("--history", required=True, help="Append-only history.jsonl path")
    p_di.add_argument("--platform", default="linux-x86_64")
    p_di.add_argument("--compiler", default="unknown")
    p_di.add_argument("--entry-point", default="cpp")
    p_di.add_argument("--hw-tier", default="ci-regression-only",
                      choices=["ci-regression-only", "provisional-market-hw", "cloud-snapshot", "certified-reference"])
    p_di.add_argument("--cpu-model", default="unknown")
    p_di.add_argument("--cpu-cores", type=int, default=0)
    p_di.add_argument("--cpu-threads", type=int, default=0)
    p_di.add_argument("--omp-threads", type=int, default=0)
    p_di.add_argument("--omp-chunk", type=int, default=0)
    p_di.add_argument("--notes", default="")
    p_di.add_argument("--commit-sha", default="local")
    p_di.add_argument("--branch", default="unknown")
    p_di.add_argument("--require-class", action="append", dest="req_classes", default=None,
                      help="Required Scenario Class key (pass 'all' for all 14 canonical classes)")
    p_di.add_argument("--require-dataset", action="append", dest="req_datasets", default=None)

    p_db = dash_sub.add_parser("build", help="Render self-contained index.html and DASHBOARD.md from history.jsonl")
    p_db.add_argument("--history", required=True)
    p_db.add_argument("--out-dir", required=True)
    p_db.add_argument("--title", default="polybench Measured Performance & Accuracy Dashboard")
    p_db.add_argument("--max-slowdown-pct", type=float, default=15.0)

    p_dc = dash_sub.add_parser("check", help="Evaluate accuracy, contract completeness, and same-HW speed regressions")
    p_dc.add_argument("--history", required=True)
    p_dc.add_argument("--max-slowdown-pct", type=float, default=15.0)

    args = parser.parse_args(argv)

    if args.cmd == "index" and args.idx_cmd == "build":
        manifest = build_manifest_from_dir(args.dir, name=args.name, base_url=args.base_url)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(manifest['datasets'])} dataset entries to {out}")
        return 0

    if args.cmd == "catalog" and args.cat_cmd == "query":
        store = DatasetStore.from_manifests(args.manifest)
        matches = store.query(
            ids=args.ids,
            tags=args.tags,
            family=args.family,
            failure_mode=args.failure_mode,
            domain=args.domain,
            kind=args.kind,
            recommended_for=args.recommended_for,
            max_bits=args.max_bits,
        )
        if args.as_json:
            print(json.dumps([m.to_dict() for m in matches], indent=2))
        else:
            for m in matches:
                print(
                    f"{m.id:36s} | {m.kind:11s} | deg={m.degree_range} | {m.coeff_domain:7s} | "
                    f"{m.coeff_exact_bits:3d}b/{m.oracle_bits:3d}b | n={m.cost_hint.get('count', '?')} | "
                    f"tags={','.join(m.tags)}"
                )
        return 0

    if args.cmd == "catalog" and args.cat_cmd == "export":
        store = DatasetStore.from_manifests(args.manifest)
        jsonl = store.export_jsonl()
        if args.output == "-":
            sys.stdout.write(jsonl)
        else:
            Path(args.output).write_text(jsonl, encoding="utf-8")
        return 0

    if args.cmd == "inspect":
        ds = read_pbench_file(args.shard)
        h = ds.header
        print(f"dataset_id:      {ds.dataset_id}")
        print(f"kind:            {h.dataset_kind.name} (lanes={h.num_lanes}, uniform_steps={h.uniform_steps})")
        print(f"num_polys:       {h.num_polys} (deg=[{h.degree_min}, {h.degree_max}])")
        print(f"encodings:       coeffs={h.coeff_encoding.name} ({h.coeff_exact_bits}b, {'complex' if h.is_complex_coeffs else 'real'}), "
              f"roots={h.root_encoding.name} ({h.oracle_bits}b oracle)")
        print(f"summary:         {ds.meta.get('summary', '')}")
        print(f"sample case_ids: {ds.case_ids[:args.cases]}")
        return 0

    if args.cmd == "fetch":
        store = DatasetStore.from_manifests(args.manifest, cache_dir=args.cache_dir)
        entries = store.query(ids=args.ids, tags=args.tags)
        for e in entries:
            p = store.resolve_and_fetch(e)
            print(f"OK {e.id} -> {p}")
        return 0

    if args.cmd == "dashboard":
        if args.dash_cmd == "ingest":
            req_cls = args.req_classes or []
            if "all" in req_cls:
                req_cls = [k for k, _ in SCENARIO_CLASSES]
            env = RunEnvironment(
                platform=args.platform,
                compiler=args.compiler,
                entry_point=args.entry_point,
                hw_tier=args.hw_tier,
                cpu_model=args.cpu_model,
                cpu_cores=args.cpu_cores,
                cpu_threads=args.cpu_threads,
                omp_threads=args.omp_threads,
                omp_chunk=args.omp_chunk,
                methodology_notes=args.notes,
                commit_sha=args.commit_sha,
                branch=args.branch,
            )
            snap = merge_reports_to_snapshot(
                args.report, env, required_classes=req_cls, required_datasets=args.req_datasets
            )
            rows = append_snapshot(args.history, snap)
            st = "GREEN" if snap["overall_passed"] else "RED"
            print(f"Ingested snapshot #{len(rows)} [{st}] -> {args.history} "
                  f"(solvers={len(snap['solvers'])}, missing_classes={len(snap['missing_classes'])})")
            return 0
        if args.dash_cmd == "build":
            hp, mp, reg = build_dashboard_files(
                args.history, args.out_dir, title=args.title, max_slowdown_pct=args.max_slowdown_pct
            )
            print(f"Built dashboard: {hp} & {mp} (passed={reg.passed}, fails={reg.hard_fail_count}, warns={reg.warn_count})")
            return 0
        if args.dash_cmd == "check":
            rows = load_history(args.history)
            if not rows:
                print("No snapshots in history.", file=sys.stderr)
                return 2
            reg = check_regression(rows[-1], rows[:-1], max_slowdown_pct=args.max_slowdown_pct)
            for f in reg.findings:
                print(f"[{f.severity}] {f.solver} / {f.scenario_class} ({f.kind}): {f.message}")
            print(f"Dashboard check: {'PASS' if reg.passed else 'FAIL'} "
                  f"(hard_fails={reg.hard_fail_count}, warns={reg.warn_count})")
            return 0 if reg.passed else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
