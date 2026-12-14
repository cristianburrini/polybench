# SPDX-License-Identifier: MIT
"""Federated manifest v1, AI-searchable catalog query/export, SHA-256 fetcher, and index builder."""

from __future__ import annotations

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
    manifest_base_dir: Optional[Path] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any], base_dir: Optional[Path] = None) -> "ManifestEntry":
        return cls(
            id=str(d["id"]),
            file=str(d["file"]),
            url=str(d.get("url", "")),
            sha256=str(d.get("sha256", "")),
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
            cost_hint=dict(d.get("cost_hint", {})),
            num_polys=int(d.get("num_polys", d.get("cost_hint", {}).get("count", 0))),
            num_lanes=int(d.get("num_lanes", d.get("cost_hint", {}).get("lanes", 0))),
            sampling_policy=str(d.get("sampling_policy", "always_full")),
            default_sample_count=int(d.get("default_sample_count", 0)),
            default_gates=dict(d.get("default_gates", {})),
            manifest_base_dir=base_dir,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "file": self.file,
            "url": self.url,
            "sha256": self.sha256,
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
        }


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
        for e in self.entries:
            if id_set is not None and e.id not in id_set:
                continue
            if tag_set is not None and not (tag_set & set(e.tags)):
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

    def resolve_and_fetch(self, entry: ManifestEntry) -> Path:
        # 1. Check alongside manifest
        if entry.manifest_base_dir is not None:
            cand = entry.manifest_base_dir / entry.file
            if cand.exists():
                self._verify_sha256(cand, entry)
                return cand
        # 2. Check cache (if stale/corrupt and a download URL is available, refresh it)
        cached = self.cache_dir / entry.file
        has_url = bool(entry.url and entry.url.startswith(("http://", "https://")))
        if cached.exists():
            try:
                self._verify_sha256(cached, entry)
                return cached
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
            return cached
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
) -> Dict[str, Any]:
    sdir = Path(shard_dir)
    files = sorted(list(sdir.glob("*.pbench")) + list(sdir.glob("*.pbench.gz")))
    datasets: List[Dict[str, Any]] = []
    for f in files:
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
        entry = ManifestEntry(
            id=ds.dataset_id,
            file=f.name,
            url=url,
            sha256=sha256_file(f),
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
            cost_hint={
                "count": int(h.num_polys),
                "lanes": int(h.num_lanes),
                "steps": int(h.uniform_steps),
                "size_bytes": int(f.stat().st_size),
            },
            num_polys=int(h.num_polys),
            num_lanes=int(h.num_lanes),
            sampling_policy=str(m.get("sampling_policy", "always_full")),
            default_sample_count=int(m.get("default_sample_count", 0)),
            default_gates=dict(m.get("default_gates", {})),
        )
        datasets.append(entry.to_dict())
    return {
        "manifest_version": 1,
        "name": name,
        "datasets": datasets,
    }
