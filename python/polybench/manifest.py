# SPDX-License-Identifier: MIT
"""Federated manifest v1, AI-searchable catalog query/export, SHA-256 fetcher, and index builder."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .format import DatasetKind, LoadedDataset, read_pbench_file, sha256_file


@dataclass
class ManifestEntry:
    id: str
    file: str
    url: str = ""
    sha256: str = ""
    compression: str = "none"
    compressed_size_bytes: int = 0
    uncompressed_sha256: str = ""
    summary: str = ""
    math_family: str = ""
    failure_modes_targeted: List[str] = field(default_factory=list)
    domain_tags: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    recommended_for: List[str] = field(default_factory=list)
    kind: str = "independent"
    degree_range: List[int] = field(default_factory=lambda: [0, 0])
    coeff_domain: str = "real"
    coeff_exact_bits: int = 53
    oracle_bits: int = 256
    multiplicity_max: int = 1
    condition_number_summary: Dict[str, float] = field(default_factory=dict)
    cost_hint: Dict[str, Any] = field(default_factory=dict)
    num_polys: int = 0
    num_lanes: int = 0
    sampling_policy: str = "always_full"
    default_sample_count: int = 0
    default_gates: Dict[str, float] = field(default_factory=dict)
    certification: Optional[Dict[str, Any]] = None
    manifest_base_dir: Optional[Path] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any], base_dir: Optional[Path] = None) -> "ManifestEntry":
        fname = str(d["file"])
        default_comp = "gzip" if fname.endswith(".gz") else "none"
        ch = dict(d.get("cost_hint", {}))
        comp_sz = int(d.get("compressed_size_bytes", ch.get("compressed_size_bytes", 0)))
        return cls(
            id=str(d["id"]),
            file=fname,
            url=str(d.get("url", "")),
            sha256=str(d.get("sha256", "")),
            compression=str(d.get("compression", default_comp)),
            compressed_size_bytes=comp_sz,
            uncompressed_sha256=str(d.get("uncompressed_sha256", "")),
            summary=str(d.get("summary", "")),
            math_family=str(d.get("math_family", "")),
            failure_modes_targeted=list(d.get("failure_modes_targeted", [])),
            domain_tags=list(d.get("domain_tags", [])),
            tags=list(d.get("tags", [])),
            recommended_for=list(d.get("recommended_for", [])),
            kind=str(d.get("kind", "independent")),
            degree_range=list(d.get("degree_range", [0, 0])),
            coeff_domain=str(d.get("coeff_domain", "real")),
            coeff_exact_bits=int(d.get("coeff_exact_bits", 53)),
            oracle_bits=int(d.get("oracle_bits", 256)),
            multiplicity_max=int(d.get("multiplicity_max", 1)),
            condition_number_summary=dict(d.get("condition_number_summary", {})),
            cost_hint=ch,
            num_polys=int(d.get("num_polys", ch.get("count", 0))),
            num_lanes=int(d.get("num_lanes", ch.get("lanes", 0))),
            sampling_policy=str(d.get("sampling_policy", "always_full")),
            default_sample_count=int(d.get("default_sample_count", 0)),
            default_gates=dict(d.get("default_gates", {})),
            certification=dict(d["certification"]) if isinstance(d.get("certification"), dict) else None,
            manifest_base_dir=base_dir,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.id,
            "file": self.file,
            "url": self.url,
            "sha256": self.sha256,
            "compression": self.compression,
        }
        if self.compressed_size_bytes > 0:
            out["compressed_size_bytes"] = self.compressed_size_bytes
        if self.uncompressed_sha256:
            out["uncompressed_sha256"] = self.uncompressed_sha256
        out.update({
            "summary": self.summary,
            "math_family": self.math_family,
            "failure_modes_targeted": self.failure_modes_targeted,
            "domain_tags": self.domain_tags,
            "tags": self.tags,
            "kind": self.kind,
            "degree_range": self.degree_range,
            "coeff_domain": self.coeff_domain,
            "coeff_exact_bits": self.coeff_exact_bits,
            "oracle_bits": self.oracle_bits,
            "multiplicity_max": self.multiplicity_max,
            "condition_number_summary": self.condition_number_summary,
            "recommended_for": self.recommended_for,
            "cost_hint": self.cost_hint,
            "num_polys": self.num_polys,
            "num_lanes": self.num_lanes,
            "sampling_policy": self.sampling_policy,
            "default_sample_count": self.default_sample_count,
            "default_gates": self.default_gates,
        })
        if self.certification is not None:
            out["certification"] = self.certification
        return out


class DatasetStore:
    def __init__(self, cache_dir: Optional[Union[str, Path]] = None) -> None:
        default_cache = os.environ.get("POLYBENCH_CACHE_DIR") or str(Path.home() / ".cache" / "polybench")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(default_cache)
        self.entries: List[ManifestEntry] = []

    @classmethod
    def from_manifests(
        cls,
        manifest_paths: Sequence[Union[str, Path]],
        cache_dir: Optional[Union[str, Path]] = None,
    ) -> "DatasetStore":
        store = cls(cache_dir=cache_dir)
        for mp in manifest_paths:
            store.add_manifest(mp)
        return store

    def add_manifest(self, manifest_ref: Union[str, Path]) -> None:
        s = str(manifest_ref)
        if s.startswith(("http://", "https://")):
            with urllib.request.urlopen(s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            base_dir = None
        else:
            p = Path(s)
            data = json.loads(p.read_text(encoding="utf-8"))
            base_dir = p.parent
        for item in data.get("datasets", []):
            self.entries.append(ManifestEntry.from_dict(item, base_dir=base_dir))

    def query(
        self,
        *,
        ids: Optional[Sequence[str]] = None,
        tags: Optional[Sequence[str]] = None,
        exclude_tags: Optional[Sequence[str]] = None,
        family: Optional[str] = None,
        failure_mode: Optional[str] = None,
        domain: Optional[str] = None,
        kind: Optional[str] = None,
        recommended_for: Optional[str] = None,
        max_bits: Optional[int] = None,
    ) -> List[ManifestEntry]:
        out: List[ManifestEntry] = []
        id_set = set(ids) if ids else None
        tag_set = set(tags) if tags else None
        excl_set = set(exclude_tags) if exclude_tags else None
        for e in self.entries:
            if id_set is not None and e.id not in id_set:
                continue
            if tag_set is not None and not (tag_set & set(e.tags)):
                continue
            if excl_set is not None and (excl_set & set(e.tags)):
                continue
            if family and e.math_family != family:
                continue
            if failure_mode and failure_mode not in e.failure_modes_targeted:
                continue
            if domain and e.coeff_domain != domain:
                continue
            if kind and e.kind != kind:
                continue
            if recommended_for and recommended_for not in e.recommended_for:
                continue
            if max_bits is not None and (e.coeff_exact_bits == 0 or e.coeff_exact_bits > max_bits):
                continue
            out.append(e)
        return out

    def resolve_and_fetch(self, entry: ManifestEntry, *, decompress: bool = False) -> Path:
        raw_name = entry.file[:-3] if entry.file.endswith(".gz") else entry.file

        def _maybe_decompress(src: Path) -> Path:
            if not decompress or not src.name.endswith(".gz"):
                return src
            dst = self.cache_dir / raw_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and entry.uncompressed_sha256:
                if sha256_file(dst) == entry.uncompressed_sha256:
                    return dst
            raw_bytes = gzip.decompress(src.read_bytes())
            if entry.uncompressed_sha256 and not entry.uncompressed_sha256.startswith("<"):
                actual = hashlib.sha256(raw_bytes).hexdigest()
                if actual != entry.uncompressed_sha256:
                    raise ValueError(
                        f"Uncompressed SHA-256 mismatch for {entry.id}: "
                        f"expected {entry.uncompressed_sha256}, got {actual}"
                    )
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(raw_bytes)
            tmp.replace(dst)
            return dst

        # 0. If decompress=True and verified raw file already exists in cache, reuse it
        if decompress and entry.file.endswith(".gz") and entry.uncompressed_sha256:
            cached_raw = self.cache_dir / raw_name
            if cached_raw.exists() and sha256_file(cached_raw) == entry.uncompressed_sha256:
                return cached_raw

        # 1. Check alongside manifest
        if entry.manifest_base_dir is not None:
            cand = entry.manifest_base_dir / entry.file
            if cand.exists():
                self._verify_sha256(cand, entry)
                return _maybe_decompress(cand)
        # 2. Check cache (if stale/corrupt and a download URL is available, refresh it)
        cached = self.cache_dir / entry.file
        has_url = bool(entry.url and entry.url.startswith(("http://", "https://")))
        if cached.exists():
            try:
                self._verify_sha256(cached, entry)
                return _maybe_decompress(cached)
            except ValueError:
                if not has_url:
                    raise
        # 3. Download from URL if provided
        if has_url:
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_suffix(cached.suffix + ".tmp")
            urllib.request.urlretrieve(entry.url, tmp)
            try:
                self._verify_sha256(tmp, entry)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
            tmp.replace(cached)
            return _maybe_decompress(cached)
        raise FileNotFoundError(f"Shard {entry.file} not found locally or via URL {entry.url!r}")

    @staticmethod
    def _verify_sha256(path: Path, entry: ManifestEntry) -> None:
        if entry.sha256 and not entry.sha256.startswith("<"):
            actual = sha256_file(path)
            if actual != entry.sha256:
                raise ValueError(f"SHA-256 mismatch for {entry.id}: expected {entry.sha256}, got {actual}")

    def select(self, **query_kwargs: Any) -> List[LoadedDataset]:
        matched = self.query(**query_kwargs)
        out: List[LoadedDataset] = []
        for e in matched:
            path = self.resolve_and_fetch(e)
            ds = read_pbench_file(path)
            ds.meta.setdefault("sampling_policy", e.sampling_policy)
            ds.meta.setdefault("default_sample_count", e.default_sample_count)
            ds.meta.setdefault("tags", e.tags)
            out.append(ds)
        return out

    def export_jsonl(self) -> str:
        lines = []
        for e in self.entries:
            doc = e.to_dict()
            doc["text"] = (
                f"{e.id} ({e.math_family}, {e.coeff_domain}, deg {e.degree_range}, "
                f"{e.coeff_exact_bits}-bit coeffs, {e.oracle_bits}-bit oracle): {e.summary} "
                f"Failure modes: {', '.join(e.failure_modes_targeted)}. Tags: {', '.join(e.tags)}."
            )
            lines.append(json.dumps(doc, separators=(",", ":")))
        return "\n".join(lines) + ("\n" if lines else "")


def build_manifest_from_dir(
    shard_dir: Union[str, Path],
    *,
    name: str,
    base_url: str = "",
    compress: str = "none",
    compress_above_kb: int = 0,
    certify: bool = False,
    verify_bits: int = 256,
    workers: int = 1,
) -> Dict[str, Any]:
    sdir = Path(shard_dir)
    if compress == "gzip":
        threshold = max(0, int(compress_above_kb)) * 1024
        for raw_f in sorted(sdir.glob("*.pbench")):
            if raw_f.stat().st_size >= threshold:
                gz_f = raw_f.with_suffix(".pbench.gz")
                if not gz_f.exists() or gz_f.stat().st_mtime < raw_f.stat().st_mtime:
                    raw_bytes = raw_f.read_bytes()
                    gz_f.write_bytes(gzip.compress(raw_bytes, compresslevel=6, mtime=0))

    # Prefer .pbench.gz over raw .pbench when compress == "gzip" and both exist
    by_stem: Dict[str, Path] = {}
    for f in sorted(sdir.glob("*.pbench")):
        by_stem[f.stem] = f
    for f in sorted(sdir.glob("*.pbench.gz")):
        stem = f.name[:-len(".pbench.gz")]
        if compress == "gzip" or stem not in by_stem:
            by_stem[stem] = f
    files = [by_stem[k] for k in sorted(by_stem.keys())]

    cert_fn = None
    if certify:
        from .certify import certify_shard
        cert_fn = certify_shard

    datasets: List[Dict[str, Any]] = []
    for f in files:
        is_gz = f.name.endswith(".gz")
        wire_bytes = f.read_bytes()
        wire_sha = hashlib.sha256(wire_bytes).hexdigest()
        raw_bytes = gzip.decompress(wire_bytes) if is_gz else wire_bytes
        raw_sha = hashlib.sha256(raw_bytes).hexdigest() if is_gz else wire_sha

        ds = read_pbench_file(f)
        h = ds.header
        m = ds.meta
        kappa_summary: Dict[str, float] = {}
        if ds.oracle_kappa is not None and len(ds.oracle_kappa) > 0:
            fin = ds.oracle_kappa[np.isfinite(ds.oracle_kappa)]
            if len(fin) > 0:
                kappa_summary = {
                    "median": float(np.median(fin)),
                    "p95": float(np.quantile(fin, 0.95)),
                    "max": float(np.max(fin)),
                }
        url = f"{base_url.rstrip('/')}/{f.name}" if base_url else ""
        cost_hint: Dict[str, Any] = {
            "count": int(h.num_polys),
            "lanes": int(h.num_lanes),
            "steps": int(h.uniform_steps),
            "size_bytes": int(len(raw_bytes)),
        }
        if is_gz:
            cost_hint["compressed_size_bytes"] = int(len(wire_bytes))

        cert_block: Optional[Dict[str, Any]] = None
        if cert_fn is not None:
            cert_res = cert_fn(f, verify_bits=verify_bits, workers=workers)
            if not cert_res.passed:
                raise RuntimeError(
                    f"Shard certification FAILED for {f.name}: {cert_res.failures[:3]}"
                )
            cert_block = cert_res.to_manifest_dict()

        entry = ManifestEntry(
            id=ds.dataset_id,
            file=f.name,
            url=url,
            sha256=wire_sha,
            compression="gzip" if is_gz else "none",
            compressed_size_bytes=int(len(wire_bytes)) if is_gz else 0,
            uncompressed_sha256=raw_sha if is_gz else "",
            summary=str(m.get("summary", "")),
            math_family=str(m.get("math_family", "")),
            failure_modes_targeted=list(m.get("failure_modes_targeted", [])),
            domain_tags=list(m.get("domain_tags", [])),
            tags=list(m.get("tags", [])),
            recommended_for=list(m.get("recommended_for", ["pr_gate"])),
            kind="sequence" if h.dataset_kind == DatasetKind.SEQUENCE else "independent",
            degree_range=[int(h.degree_min), int(h.degree_max)],
            coeff_domain="complex" if h.is_complex_coeffs else "real",
            coeff_exact_bits=int(h.coeff_exact_bits),
            oracle_bits=int(h.oracle_bits),
            multiplicity_max=int(m.get("multiplicity_max", 1)),
            condition_number_summary=kappa_summary or dict(m.get("condition_number_summary", {})),
            cost_hint=cost_hint,
            num_polys=int(h.num_polys),
            num_lanes=int(h.num_lanes),
            sampling_policy=str(m.get("sampling_policy", "always_full")),
            default_sample_count=int(m.get("default_sample_count", 0)),
            default_gates=dict(m.get("default_gates", {})),
            certification=cert_block,
        )
        datasets.append(entry.to_dict())
    return {
        "manifest_version": 1,
        "name": name,
        "datasets": datasets,
    }
