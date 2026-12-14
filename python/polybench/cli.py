# SPDX-License-Identifier: MIT
"""polybench CLI: index build, catalog query/export, inspect, and fetch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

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

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
