# SPDX-License-Identifier: MIT
"""polybench CLI: index build, catalog query/export, inspect, and fetch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .catalog_docs import check_catalog_doc, generate_catalog_html, generate_catalog_markdown
from .certify import certify_shard, verify_entry_certification, verify_manifest_certifications
from .dashboard import (
    SCENARIO_CLASSES,
    STANDARD_SCENARIO_CLASSES,
    RunEnvironment,
    append_snapshot,
    build_dashboard_files,
    check_regression,
    load_history,
    merge_reports_to_snapshot,
)
from .format import read_pbench_file
from .generators import PROCEDURAL_RECIPES, ProceduralSpec, generate_procedural_dataset
from .issue_report import decode_issue_token, load_issue_bundle, run_issue_bundle
from .manifest import DatasetStore, build_manifest_from_dir
from .notebook import export_issue_report_markdown, export_standalone_html, render_issue_report_html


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
    p_ib.add_argument("--compress", choices=["none", "gzip"], default="none", help="Compress shards above threshold")
    p_ib.add_argument("--compress-above-kb", type=int, default=512, help="Size threshold in KB for gzip compression")
    p_ib.add_argument("--certify", action="store_true", help="Mathematically certify every shard and embed cert_hash")
    p_ib.add_argument("--verify-bits", type=int, default=256, help="Working precision bits for certification")
    p_ib.add_argument("--workers", type=int, default=1, help="Parallel worker processes for certification")

    # polybench certify
    p_cert = sub.add_parser("certify", help="Mathematically certify .pbench(.gz) shards or verify manifest cert_hash")
    p_cert.add_argument("shards", nargs="*", help="One or more .pbench(.gz) shard files to certify")
    p_cert.add_argument("--verify-manifest", action="append", dest="verify_manifests",
                        help="O(1) verify cert_hash attestations in manifest JSON (repeatable)")
    p_cert.add_argument("--update-manifest", default=None,
                        help="Certify every shard referenced by a manifest and write certification blocks in-place")
    p_cert.add_argument("--cache-dir", default=None, help="Shard directory/cache for --update-manifest")
    p_cert.add_argument("--verify-bits", type=int, default=None, help="Arbitrary-precision bits (default >= max(256, oracle+64))")
    p_cert.add_argument("--workers", type=int, default=1, help="Parallel worker processes")

    # polybench catalog query / export / docs
    p_cat = sub.add_parser("catalog", help="Query, export, or render documentation for dataset catalogs")
    cat_sub = p_cat.add_subparsers(dest="cat_cmd", required=True)

    p_cq = cat_sub.add_parser("query", help="Filter datasets from manifest(s) without downloading binaries")
    p_cq.add_argument("--manifest", action="append", required=True)
    p_cq.add_argument("--id", action="append", dest="ids")
    p_cq.add_argument("--tag", action="append", dest="tags")
    p_cq.add_argument("--exclude-tag", action="append", dest="exclude_tags")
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

    p_cd = cat_sub.add_parser("docs", help="Generate or drift-check human-readable Markdown/HTML shard documentation")
    p_cd.add_argument("--manifest", action="append", required=True)
    p_cd.add_argument("--title", default="polybench Dataset & Shard Catalog")
    p_cd.add_argument("--intro-file", default=None, help="Optional Markdown intro prepended before generated tables")
    p_cd.add_argument("--format", choices=["md", "html"], default="md", dest="doc_format")
    p_cd.add_argument("--output", default=None, help="Output documentation file path (or stdout if omitted without --check)")
    p_cd.add_argument("--check", default=None, help="Verify existing doc file matches generated output (exit 1 on drift)")
    p_cd.add_argument("--regen-cmd", default=None, help="Optional regeneration command recorded in header")

    # polybench inspect
    p_ins = sub.add_parser("inspect", help="Inspect a .pbench(.gz) shard header, metadata, and sample case_ids")
    p_ins.add_argument("shard")
    p_ins.add_argument("--cases", type=int, default=5)

    # polybench fetch
    p_fetch = sub.add_parser("fetch", help="Fetch and SHA-256 verify shards into local cache")
    p_fetch.add_argument("--manifest", action="append", required=True)
    p_fetch.add_argument("--cache-dir", default=None)
    p_fetch.add_argument("--id", action="append", dest="ids")
    p_fetch.add_argument("--tag", action="append", dest="tags")
    p_fetch.add_argument("--exclude-tag", action="append", dest="exclude_tags")
    p_fetch.add_argument("--recommended-for", default=None)
    p_fetch.add_argument("--decompress", action="store_true", help="Decompress .pbench.gz into cache and verify uncompressed_sha256")
    p_fetch.add_argument("--verify-cert", action="store_true", help="Require valid certification cert_hash on every fetched entry")

    # polybench soak
    p_soak = sub.add_parser("soak", help="List or preview deterministic procedural soak recipes")
    p_soak.add_argument("--list-recipes", action="store_true")
    p_soak.add_argument("--recipe", default=None)
    p_soak.add_argument("--count", type=int, default=1024)
    p_soak.add_argument("--degree", type=int, default=4)
    p_soak.add_argument("--steps", type=int, default=1)
    p_soak.add_argument("--seed", default="0x20261216")
    p_soak.add_argument("--complex", action="store_true", dest="is_complex")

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

    # polybench issue {validate, encode, decode, run}
    p_iss = sub.add_parser("issue", help="Validate, encode/decode, or execute off-band multi-issue report bundles")
    iss_sub = p_iss.add_subparsers(dest="iss_cmd", required=True)

    p_iv = iss_sub.add_parser("validate", help="Validate an issue bundle JSON or pbissue1: token")
    p_iv.add_argument("source", help="Path to bundle .json, raw JSON, or pbissue1: token")

    p_ie = iss_sub.add_parser("encode", help="Encode an issue bundle JSON into a compact single-line pbissue1: token")
    p_ie.add_argument("source", help="Path to bundle .json")

    p_id = iss_sub.add_parser("decode", help="Decode a pbissue1: token into formatted JSON")
    p_id.add_argument("token", help="pbissue1:... token string")

    p_ir = iss_sub.add_parser("run", help="Execute a multi-issue bundle and optionally export interactive HTML")
    p_ir.add_argument("source", help="Path to bundle .json or pbissue1: token")
    p_ir.add_argument("--manifest", action="append", required=True)
    p_ir.add_argument("--cache-dir", default=None)
    p_ir.add_argument("--solver-ref", default=None, help="Override solver ref/commit to verify a fix")
    p_ir.add_argument("--html-out", default=None, help="Optional output path for standalone interactive HTML report")
    p_ir.add_argument("--md-out", default=None, help="Optional output path for Markdown report")

    args = parser.parse_args(argv)

    if args.cmd == "index" and args.idx_cmd == "build":
        manifest = build_manifest_from_dir(
            args.dir,
            name=args.name,
            base_url=args.base_url,
            compress=args.compress,
            compress_above_kb=args.compress_above_kb,
            certify=args.certify,
            verify_bits=args.verify_bits,
            workers=args.workers,
        )
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(manifest['datasets'])} dataset entries to {out}")
        return 0

    if args.cmd == "certify":
        all_ok = True
        if args.verify_manifests:
            for mp in args.verify_manifests:
                ok, errs = verify_manifest_certifications(mp)
                if ok:
                    data = json.loads(Path(mp).read_text(encoding="utf-8"))
                    print(f"CERTIFIED {mp}: {len(data.get('datasets', []))} shards verified (O(1) cert_hash OK)")
                else:
                    all_ok = False
                    print(f"CERTIFICATION FAILED {mp}:", file=sys.stderr)
                    for err in errs:
                        print(f"  - {err}", file=sys.stderr)
            return 0 if all_ok else 1

        if args.update_manifest:
            mp = Path(args.update_manifest)
            data = json.loads(mp.read_text(encoding="utf-8"))
            store = DatasetStore(cache_dir=args.cache_dir)
            store.add_manifest(mp)
            entry_map = {e.id: e for e in store.entries}
            for item in data.get("datasets", []):
                e = entry_map[item["id"]]
                shard_path = store.resolve_and_fetch(e)
                res = certify_shard(shard_path, verify_bits=args.verify_bits, workers=args.workers)
                if not res.passed:
                    all_ok = False
                    print(f"FAIL {e.id}: {res.failures[:3]}", file=sys.stderr)
                else:
                    item["certification"] = res.to_manifest_dict()
                    print(
                        f"CERTIFIED {e.id:36s} | N={res.polys_verified:6d} | "
                        f"vieta={res.max_vieta_rel_err:.2e} | bwd={res.max_bwd_err_hp:.2e} | "
                        f"hash={res.cert_hash[:12]}"
                    )
            if all_ok:
                mp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                print(f"Updated manifest certifications -> {mp}")
            return 0 if all_ok else 1

        if not args.shards:
            print("Specify shard path(s), --verify-manifest, or --update-manifest.", file=sys.stderr)
            return 2
        for sp in args.shards:
            res = certify_shard(sp, verify_bits=args.verify_bits, workers=args.workers)
            st = "CERTIFIED" if res.passed else "FAIL"
            print(
                f"[{st}] {res.dataset_id:34s} | N={res.polys_verified:6d} | "
                f"vieta={res.max_vieta_rel_err:.2e} | bwd={res.max_bwd_err_hp:.2e} | "
                f"conj={res.max_conj_err_hp:.2e} | nr_mm={res.nreal_mismatches} | hash={res.cert_hash[:12]}"
            )
            if not res.passed:
                all_ok = False
                for fl in res.failures[:10]:
                    print(f"  - {fl}", file=sys.stderr)
        return 0 if all_ok else 1

    if args.cmd == "catalog" and args.cat_cmd == "query":
        store = DatasetStore.from_manifests(args.manifest)
        matches = store.query(
            ids=args.ids,
            tags=args.tags,
            exclude_tags=args.exclude_tags,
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

    if args.cmd == "catalog" and args.cat_cmd == "docs":
        intro_text = Path(args.intro_file).read_text(encoding="utf-8") if args.intro_file else ""
        if args.check:
            ok, diff = check_catalog_doc(
                args.manifest,
                args.check,
                title=args.title,
                intro_text=intro_text,
                fmt=args.doc_format,
                regen_cmd=args.regen_cmd,
            )
            if ok:
                print(f"OK: {args.check} is up to date with manifest(s).")
                return 0
            print(f"DRIFT DETECTED in {args.check}:", file=sys.stderr)
            sys.stderr.write(diff)
            return 1
        rendered = (
            generate_catalog_html(args.manifest, title=args.title, intro_text=intro_text)
            if args.doc_format == "html"
            else generate_catalog_markdown(
                args.manifest, title=args.title, intro_text=intro_text, regen_cmd=args.regen_cmd
            )
        )
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8", newline="\n")
            print(f"Wrote catalog documentation -> {out_p}")
        else:
            sys.stdout.write(rendered)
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
        entries = store.query(
            ids=args.ids,
            tags=args.tags,
            exclude_tags=args.exclude_tags,
            recommended_for=args.recommended_for,
        )
        for e in entries:
            if args.verify_cert:
                ok, msg = verify_entry_certification(e.to_dict())
                if not ok:
                    print(f"CERTIFICATION ERROR: {msg}", file=sys.stderr)
                    return 1
            p = store.resolve_and_fetch(e, decompress=args.decompress)
            print(f"OK {e.id} -> {p}")
        return 0

    if args.cmd == "soak":
        if args.list_recipes or not args.recipe:
            for r in PROCEDURAL_RECIPES:
                print(r)
            return 0
        seed_int = int(args.seed, 0)
        ds = generate_procedural_dataset(
            ProceduralSpec(
                recipe=args.recipe,
                count=args.count,
                degree=args.degree,
                steps=args.steps,
                seed=seed_int,
                is_complex=args.is_complex,
            )
        )
        print(
            f"Generated {ds.dataset_id}: N={ds.num_polys} (L={ds.num_lanes}, T={ds.header.uniform_steps}), "
            f"deg={ds.header.degree_min}, domain={'complex' if ds.header.is_complex_coeffs else 'real'}, "
            f"sample_case={ds.case_ids[0] if ds.case_ids else 'none'}"
        )
        return 0

    if args.cmd == "dashboard":
        if args.dash_cmd == "ingest":
            req_cls = args.req_classes or []
            if "all+soak" in req_cls:
                req_cls = [k for k, _ in SCENARIO_CLASSES]
            elif "all" in req_cls:
                req_cls = [k for k, _ in STANDARD_SCENARIO_CLASSES]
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

    if args.cmd == "issue":
        if args.iss_cmd == "validate":
            b = load_issue_bundle(args.source)
            print(f"Valid IssueBundle: {b.report_title!r} | solver={b.solver.id} (ref={b.solver.ref or 'default'}) | issues={len(b.issues)}")
            for iss in b.issues:
                print(f"  - {iss.id:8s} | {iss.priority:12s} | {iss.category:20s} | datasets={iss.datasets} | {iss.title}")
            return 0
        if args.iss_cmd == "encode":
            b = load_issue_bundle(args.source)
            print(b.to_token())
            return 0
        if args.iss_cmd == "decode":
            b = decode_issue_token(args.token)
            sys.stdout.write(b.to_json())
            return 0
        if args.iss_cmd == "run":
            b = load_issue_bundle(args.source)
            store = DatasetStore.from_manifests(args.manifest, cache_dir=args.cache_dir)
            res = run_issue_bundle(b, store, solver_ref_override=args.solver_ref)
            for r in res.results:
                st = "REPRODUCED" if r.reproduced else "FIXED"
                print(f"[{st:10s}] {r.issue.id} ({r.issue.priority}) {r.issue.title} "
                      f"[cases={r.total_cases}, fail={r.failed_cases}, hang={r.hang_cases}]")
            if args.html_out:
                out_p = Path(args.html_out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                doc = export_standalone_html(render_issue_report_html(res), title=b.report_title)
                out_p.write_text(doc, encoding="utf-8")
                print(f"Wrote interactive HTML report -> {out_p}")
            if args.md_out:
                md_p = Path(args.md_out)
                md_p.parent.mkdir(parents=True, exist_ok=True)
                md_p.write_text(export_issue_report_markdown(res), encoding="utf-8")
                print(f"Wrote Markdown report -> {md_p}")
            return 0 if res.reproduced_count == 0 else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
