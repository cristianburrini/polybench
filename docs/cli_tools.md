# `polybench` CLI & Offline Tooling Reference

All `polybench` tools are accessible via the `polybench` entry point (or `python3 -m polybench.cli`).

---

## Command Summary

| Command | Purpose |
| :--- | :--- |
| `polybench index build` | Scan a shard directory, optionally gzip-compress large shards and run `certify`, and generate `manifest.json` |
| `polybench certify` | Mathematically certify `.pbench(.gz)` shards at arbitrary precision, update manifests with `cert_hash`, or run O(1) `--verify-manifest` checks |
| `polybench catalog query` | Filter shards from federated manifests without downloading binaries (`--tag`, `--exclude-tag`, `--recommended-for`, `--domain`, `--max-bits`) |
| `polybench catalog export` | Export federated manifests as JSONL for RAG / vector-search ingestion |
| `polybench catalog docs` | Auto-generate deterministic Markdown or HTML shard catalog documentation and enforce zero drift with `--check` |
| `polybench fetch` | Download and SHA-256 verify filtered shards into local cache (optional `--decompress` & `--verify-cert`) |
| `polybench inspect` | Print header, precision tier, metadata, and sample `case_id`s of a local `.pbench(.gz)` shard |
| `polybench soak` | List or preview built-in deterministic SplitMix64 procedural soak recipes |
| `polybench dashboard` | `ingest` JSON reports into `history.jsonl`, `build` interactive HTML/MD dashboards, and `check` same-HW regressions |
| `polybench issue` | `validate`, `encode`, `decode`, and `run` off-band multi-issue reproduction bundles (`pbissue1:`) |

---

## 1. Building Manifests (`polybench index build`)

```bash
# Build manifest with automatic gzip compression for shards >= 512 KB and full mathematical certification
polybench index build \
  --dir datasets_out \
  --name polybench-public-datasets-v6 \
  --base-url https://github.com/cristianburrini/polybench/releases/download/datasets-v6 \
  --compress gzip --compress-above-kb 512 \
  --certify --verify-bits 256 --workers 8 \
  --output manifests/public_manifest.json
```

---

## 2. Mathematical Shard Certification (`polybench certify`)

```bash
# Certify individual shard file(s) at >= 256-bit precision
polybench certify datasets_out/quartic_toms_table1_26.pbench datasets_out/poly_aurentz_mp.pbench

# Certify every shard referenced in a manifest and embed certification + cert_hash blocks in-place
polybench certify --update-manifest manifests/public_manifest.json --cache-dir datasets_out --workers 8

# O(1) CI gate: verify cert_hash and SHA-256 bindings across federated manifests (milliseconds, no multiprecision math)
polybench certify \
  --verify-manifest manifests/public_manifest.json \
  --verify-manifest manifests/soak_manifest.json
```

---

## 3. Querying, Exporting & Documenting Catalogs (`polybench catalog`)

```bash
# Filter shards for a PR gate without downloading binaries
polybench catalog query \
  --manifest manifests/public_manifest.json \
  --recommended-for pr_gate --exclude-tag soak --exclude-tag tier_c

# Export JSONL for AI / RAG indexing
polybench catalog export \
  --manifest manifests/public_manifest.json \
  --manifest manifests/soak_manifest.json \
  --output catalog.jsonl

# Generate human-readable Markdown catalog documentation (Single Source of Truth)
polybench catalog docs \
  --manifest manifests/public_manifest.json \
  --manifest manifests/soak_manifest.json \
  --title "polybench Public & Soak Dataset Catalog" \
  --output docs/datasets.md

# Enforce zero documentation drift in CI (exits 1 with unified diff on mismatch)
polybench catalog docs \
  --manifest manifests/public_manifest.json \
  --manifest manifests/soak_manifest.json \
  --title "polybench Public & Soak Dataset Catalog" \
  --check docs/datasets.md

# Render standalone HTML catalog page
polybench catalog docs \
  --manifest manifests/public_manifest.json \
  --format html --output catalog.html
```

---

## 4. Tier-Aware Fetching (`polybench fetch`)

```bash
# PR CI: fetch ONLY lightweight pr_gate shards (skips soak and Tier-C multiprecision)
polybench fetch \
  --manifest manifests/public_manifest.json \
  --recommended-for pr_gate --exclude-tag soak --exclude-tag tier_c \
  --verify-cert --cache-dir /tmp/polybench_cache

# Nightly / Soak CI: fetch deep-oracle .pbench.gz shards (optionally pre-decompressed in cache)
polybench fetch \
  --manifest manifests/soak_manifest.json \
  --verify-cert --cache-dir /tmp/polybench_cache
```

---

## 5. Procedural Soak Recipes (`polybench soak`)

```bash
# List all built-in deterministic SplitMix64 procedural soak recipes
polybench soak --list-recipes

# Preview a generated batch (bit-identical between C++ generators.hpp and Python generators.py)
polybench soak --recipe near_biquad_fam123_real --count 200000 --seed 0x20261216
polybench soak --recipe gfx_ray_torus_01 --count 262144 --seed 0x20261216
polybench soak --recipe warm_continuation --count 16384 --degree 8 --steps 10
```

---

## 6. Continuous Dashboard & Regression Gating (`polybench dashboard`)

```bash
# Ingest one or more report_schema_v1.json files into append-only history.jsonl
# Use --require-class all (15 standard classes) or --require-class all+soak (all 16 classes)
polybench dashboard ingest \
  --report eval_report.json \
  --history _dash/history.jsonl \
  --platform linux-x86_64 --compiler "g++ 13" --entry-point cpp \
  --hw-tier ci-regression-only --require-class all

# Render self-contained index.html and DASHBOARD.md
polybench dashboard build --history _dash/history.jsonl --out-dir _dash

# Gate on accuracy/contract failures (RED) and >15% same-HW speed regressions
polybench dashboard check --history _dash/history.jsonl --max-slowdown-pct 15.0
```

---

## 7. Offline Oracle Producers (`producers/`)

Producers run **offline** to build immutable shards and are never linked by benchmark consumers:

- `producers/generate_public_datasets.py` — Generates the 51 standard public shards (`public_manifest.json`).
- `producers/generate_soak_datasets.py` — Generates the 3 deep-oracle 100k–200k `.pbench.gz` soak shards (`soak_manifest.json`).
- `producers/mpsolve_fast_producer.cpp` — High-throughput `libmps` (MPSolve 3.2) + OpenMP 256/512-bit batch solver.
- `producers/mpmath_producer.py` — Secondary independent oracle for 2-oracle consensus checks.
- `producers/validate_shard.py` — Validates format headers, SHA-256, oracle radii, and manifest sync.
