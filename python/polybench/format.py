# SPDX-License-Identifier: MIT
"""Zero-dependency .pbench v1 binary reader/writer (100% byte-compatible with C++17)."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import struct
import zlib
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

PBENCH_MAGIC = b"PBENCH01"
PBENCH_FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct("<8sIBBBBHHIIIIIIIQQQ52sI")
SECTION_STRUCT = struct.Struct("<IIQQ")
POLY_REC_STRUCT = struct.Struct("<IiQQQII")

assert HEADER_STRUCT.size == 128
assert SECTION_STRUCT.size == 24
assert POLY_REC_STRUCT.size == 40


class DatasetKind(IntEnum):
    INDEPENDENT = 0
    SEQUENCE = 1


class NumericType(IntEnum):
    FP32 = 0
    FP64 = 1
    DD106 = 2
    QD212 = 3
    MP_DYADIC = 4
    MP_RATIONAL = 5
    FP80 = 6
    FP128 = 7


class HeaderFlags(IntEnum):
    NONE = 0
    UNIFORM_STEPS = 1 << 0
    HAS_CASE_NAMES = 1 << 1
    HAS_ORACLE_RADII = 1 << 2
    HAS_CLUSTERS = 1 << 3
    HAS_KAPPA = 1 << 4
    HAS_EXACT_NREAL = 1 << 5
    HAS_STEP_DELTAS = 1 << 6
    HAS_PLANTED = 1 << 7


class SectionId(IntEnum):
    METADATA_JSON = 1
    POLY_INDEX = 2
    STRING_TABLE = 3
    LANE_OFFSETS = 4
    STEP_DELTAS = 5
    COEFFS = 6
    ROOTS = 7
    ORACLE_RADII = 8
    ORACLE_CLUSTERS = 9
    ORACLE_KAPPA = 10
    PLANTED_ROOTS = 11


def crc32_ieee(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def fnv1a_64(data: bytes, h: int = 14695981039346656037) -> int:
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def compute_coeff_hash(degree: int, is_complex: bool, encoding: NumericType, raw_bytes: bytes) -> int:
    prefix = struct.pack("<IBB", degree, 1 if is_complex else 0, int(encoding))
    return fnv1a_64(raw_bytes, fnv1a_64(prefix))


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def split_dd(val: float) -> Tuple[float, float]:
    return (float(val), 0.0)


def _two_sum_dd(a: float, b: float) -> Tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return (s, e)


def _parse_hexfloat_to_dd(s: str) -> Tuple[float, float]:
    """Parse C99 hex-float into 106-bit (hi, lo) DD pair (100% parity with C++ parse_hexfloat_to_dd)."""
    hi = float.fromhex(s)
    if not math.isfinite(hi):
        return (hi, 0.0)
    neg = False
    i = 0
    if s and s[0] in "+-":
        neg = s[0] == "-"
        i = 1
    i += 2  # skip "0x" / "0X"
    p_idx = s.find("p", i)
    if p_idx < 0:
        p_idx = s.find("P", i)
    mant = s[i:p_idx] if p_idx >= 0 else s[i:]
    exp2 = int(s[p_idx + 1 :]) if p_idx >= 0 else 0
    if "." in mant:
        int_p, frac_p = mant.split(".", 1)
    else:
        int_p, frac_p = mant, ""
    digits = int_p + frac_p
    first_nz = 0
    while first_nz < len(digits) and digits[first_nz] == "0":
        first_nz += 1
    if first_nz == len(digits):
        return (0.0, 0.0)
    # Keep 34 hex nibbles (136 bits) from first nonzero nibble -> exact 106-bit DD rounding
    sub = digits[first_nz : first_nz + 34]
    m = int(sub, 16)
    if neg:
        m = -m
    e = exp2 + 4 * (len(int_p) - first_nz - len(sub))
    if hi == 0.0:
        k = max(0, m.bit_length() - 64)
        return (0.0, math.ldexp(float(m >> k), e + k))
    f_hi, e_hi = math.frexp(hi)
    m_hi = int(round(f_hi * (1 << 53)))
    e_hi -= 53
    e_min = min(e, e_hi)
    diff = (m << (e - e_min)) - (m_hi << (e_hi - e_min))
    if diff == 0:
        return (hi, 0.0)
    k = max(0, diff.bit_length() - 64)
    lo = math.ldexp(float(diff >> k), e_min + k)
    return _two_sum_dd(hi, lo)


def parse_mp_scalar_to_dd(s: str) -> Tuple[float, float]:
    s = s.strip()
    if s.startswith(("0x", "+0x", "-0x", "0X", "+0X", "-0X")):
        return _parse_hexfloat_to_dd(s)
    if "/" in s:
        from fractions import Fraction

        num, den = s.split("/", 1)
        frac = Fraction(int(num), int(den))
        hi = float(frac)
        if not math.isfinite(hi):
            return (hi, 0.0)
        lo = float(frac - Fraction.from_float(hi))
        return _two_sum_dd(hi, lo)
    hi = float(s)
    if not math.isfinite(hi):
        return (hi, 0.0)
    try:
        from fractions import Fraction

        frac = Fraction(s)
        lo = float(frac - Fraction.from_float(hi))
        return _two_sum_dd(hi, lo)
    except (ValueError, OverflowError):
        return (hi, 0.0)


def parse_mp_complex_to_dd(s: str) -> Tuple[float, float, float, float]:
    if "," in s:
        re_s, im_s = s.split(",", 1)
        rh, rl = parse_mp_scalar_to_dd(re_s)
        ih, il = parse_mp_scalar_to_dd(im_s)
        return (rh, rl, ih, il)
    rh, rl = parse_mp_scalar_to_dd(s)
    return (rh, rl, 0.0, 0.0)


@dataclass
class PolyRecord:
    degree: int
    exact_nreal: int
    coeff_byte_offset: int
    root_byte_offset: int
    coeff_hash: int
    case_name_offset: int = 0
    case_name_len: int = 0


@dataclass
class PbenchHeader:
    format_version: int = PBENCH_FORMAT_VERSION
    dataset_kind: DatasetKind = DatasetKind.INDEPENDENT
    coeff_encoding: NumericType = NumericType.FP64
    root_encoding: NumericType = NumericType.DD106
    is_complex_coeffs: bool = False
    coeff_exact_bits: int = 53
    oracle_bits: int = 256
    flags: int = int(HeaderFlags.UNIFORM_STEPS)
    num_polys: int = 0
    num_lanes: int = 0
    uniform_steps: int = 1
    degree_min: int = 0
    degree_max: int = 0
    num_sections: int = 0
    total_coeffs: int = 0
    total_roots: int = 0
    section_table_offset: int = 128
    header_crc32: int = 0


@dataclass
class LoadedDataset:
    header: PbenchHeader
    meta: Dict[str, Any]
    records: List[PolyRecord]
    local_ids: List[str]
    case_ids: List[str]
    lane_offsets: np.ndarray  # uint32 [L + 1]
    raw_coeffs: bytes
    raw_roots: bytes
    coeffs_f64: List[np.ndarray]  # list of N arrays (ascending c_0..c_D), float64 or complex128
    oracle_roots_dd: np.ndarray   # float64 [total_roots, 4] (re_hi, re_lo, im_hi, im_lo)
    poly_root_index: np.ndarray   # int64 [N + 1]
    step_deltas: Optional[np.ndarray] = None
    oracle_radii: Optional[np.ndarray] = None
    oracle_clusters: Optional[np.ndarray] = None
    oracle_kappa: Optional[np.ndarray] = None
    planted_roots_dd: Optional[np.ndarray] = None
    mp_coeffs_str: Optional[List[List[str]]] = None
    mp_roots_str: Optional[List[List[str]]] = None

    @property
    def dataset_id(self) -> str:
        return str(self.meta.get("dataset_id") or self.meta.get("id") or "unnamed")

    @property
    def num_polys(self) -> int:
        return len(self.records)

    @property
    def num_lanes(self) -> int:
        return max(0, len(self.lane_offsets) - 1)

    @property
    def is_uniform_degree(self) -> bool:
        return self.header.degree_min == self.header.degree_max

    @property
    def is_uniform_steps(self) -> bool:
        return bool(self.header.flags & HeaderFlags.UNIFORM_STEPS) and self.header.uniform_steps >= 1

    def lane_step_of(self, poly_idx: int) -> Tuple[int, int]:
        lane = int(np.searchsorted(self.lane_offsets, poly_idx, side="right")) - 1
        step = poly_idx - int(self.lane_offsets[lane])
        return lane, step

    def subset_lanes(self, selected_lanes: Sequence[int]) -> "LoadedDataset":
        sub_records: List[PolyRecord] = []
        sub_local_ids: List[str] = []
        sub_case_ids: List[str] = []
        sub_lane_offsets = [0]
        raw_c_parts: List[bytes] = []
        raw_r_parts: List[bytes] = []
        sub_coeffs_f64: List[np.ndarray] = []
        sub_roots_dd: List[np.ndarray] = []
        sub_poly_root_index = [0]
        sub_deltas: List[float] = []
        sub_radii: List[np.ndarray] = []
        sub_clusters: List[np.ndarray] = []
        sub_kappa: List[np.ndarray] = []
        sub_planted: List[np.ndarray] = []
        sub_mp_c: List[List[str]] = []
        sub_mp_r: List[List[str]] = []

        c_off = 0
        r_off = 0
        steps_list: List[int] = []
        dmin, dmax = 10**9, 0

        for m in selected_lanes:
            beg = int(self.lane_offsets[m])
            end = int(self.lane_offsets[m + 1])
            steps_list.append(end - beg)
            for i in range(beg, end):
                rec = self.records[i]
                dmin = min(dmin, rec.degree)
                dmax = max(dmax, rec.degree)
                c0 = rec.coeff_byte_offset
                c1 = self.records[i + 1].coeff_byte_offset if i + 1 < len(self.records) else len(self.raw_coeffs)
                r0_b = rec.root_byte_offset
                r1_b = self.records[i + 1].root_byte_offset if i + 1 < len(self.records) else len(self.raw_roots)
                c_slice = self.raw_coeffs[c0:c1]
                r_slice = self.raw_roots[r0_b:r1_b]
                raw_c_parts.append(c_slice)
                raw_r_parts.append(r_slice)
                sub_records.append(PolyRecord(
                    degree=rec.degree,
                    exact_nreal=rec.exact_nreal,
                    coeff_byte_offset=c_off,
                    root_byte_offset=r_off,
                    coeff_hash=rec.coeff_hash,
                ))
                c_off += len(c_slice)
                r_off += len(r_slice)
                sub_local_ids.append(self.local_ids[i])
                sub_case_ids.append(self.case_ids[i])
                sub_coeffs_f64.append(self.coeffs_f64[i])
                ri0, ri1 = int(self.poly_root_index[i]), int(self.poly_root_index[i + 1])
                sub_roots_dd.append(self.oracle_roots_dd[ri0:ri1])
                sub_poly_root_index.append(sub_poly_root_index[-1] + (ri1 - ri0))
                if self.step_deltas is not None:
                    sub_deltas.append(float(self.step_deltas[i]))
                if self.oracle_radii is not None:
                    sub_radii.append(self.oracle_radii[ri0:ri1])
                if self.oracle_clusters is not None:
                    sub_clusters.append(self.oracle_clusters[ri0:ri1])
                if self.oracle_kappa is not None:
                    sub_kappa.append(self.oracle_kappa[ri0:ri1])
                if self.planted_roots_dd is not None:
                    sub_planted.append(self.planted_roots_dd[ri0:ri1])
                if self.mp_coeffs_str is not None:
                    sub_mp_c.append(self.mp_coeffs_str[i])
                if self.mp_roots_str is not None:
                    sub_mp_r.append(self.mp_roots_str[i])
            sub_lane_offsets.append(len(sub_records))

        uniform_steps = steps_list[0] if (steps_list and all(s == steps_list[0] for s in steps_list)) else 0
        flags = int(self.header.flags) | int(HeaderFlags.HAS_CASE_NAMES)
        if uniform_steps >= 1:
            flags |= int(HeaderFlags.UNIFORM_STEPS)
        else:
            flags &= ~int(HeaderFlags.UNIFORM_STEPS)

        new_hdr = PbenchHeader(
            dataset_kind=self.header.dataset_kind,
            coeff_encoding=self.header.coeff_encoding,
            root_encoding=self.header.root_encoding,
            is_complex_coeffs=self.header.is_complex_coeffs,
            coeff_exact_bits=self.header.coeff_exact_bits,
            oracle_bits=self.header.oracle_bits,
            flags=flags,
            num_polys=len(sub_records),
            num_lanes=len(selected_lanes),
            uniform_steps=uniform_steps,
            degree_min=dmin if sub_records else 0,
            degree_max=dmax if sub_records else 0,
            total_coeffs=sum(r.degree + 1 for r in sub_records),
            total_roots=sum(r.degree for r in sub_records),
        )
        return LoadedDataset(
            header=new_hdr,
            meta=dict(self.meta),
            records=sub_records,
            local_ids=sub_local_ids,
            case_ids=sub_case_ids,
            lane_offsets=np.asarray(sub_lane_offsets, dtype=np.uint32),
            raw_coeffs=b"".join(raw_c_parts),
            raw_roots=b"".join(raw_r_parts),
            coeffs_f64=sub_coeffs_f64,
            oracle_roots_dd=np.vstack(sub_roots_dd) if sub_roots_dd else np.zeros((0, 4), dtype=np.float64),
            poly_root_index=np.asarray(sub_poly_root_index, dtype=np.int64),
            step_deltas=np.asarray(sub_deltas, dtype=np.float64) if self.step_deltas is not None else None,
            oracle_radii=np.concatenate(sub_radii) if (self.oracle_radii is not None and sub_radii) else None,
            oracle_clusters=np.concatenate(sub_clusters) if (self.oracle_clusters is not None and sub_clusters) else None,
            oracle_kappa=np.concatenate(sub_kappa) if (self.oracle_kappa is not None and sub_kappa) else None,
            planted_roots_dd=np.vstack(sub_planted) if (self.planted_roots_dd is not None and sub_planted) else None,
            mp_coeffs_str=sub_mp_c if self.mp_coeffs_str is not None else None,
            mp_roots_str=sub_mp_r if self.mp_roots_str is not None else None,
        )


def read_pbench_bytes(data: bytes) -> LoadedDataset:
    if len(data) < 128:
        raise ValueError("Truncated .pbench header")
    fields = HEADER_STRUCT.unpack_from(data, 0)
    magic = fields[0]
    if magic != PBENCH_MAGIC:
        raise ValueError(f"Invalid .pbench magic: {magic!r}")
    expected_crc = fields[19]
    actual_crc = crc32_ieee(data[:124])
    if expected_crc != actual_crc:
        raise ValueError(f"Header CRC-32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}")

    hdr = PbenchHeader(
        format_version=fields[1],
        dataset_kind=DatasetKind(fields[2]),
        coeff_encoding=NumericType(fields[3]),
        root_encoding=NumericType(fields[4]),
        is_complex_coeffs=bool(fields[5]),
        coeff_exact_bits=fields[6],
        oracle_bits=fields[7],
        flags=fields[8],
        num_polys=fields[9],
        num_lanes=fields[10],
        uniform_steps=fields[11],
        degree_min=fields[12],
        degree_max=fields[13],
        num_sections=fields[14],
        total_coeffs=fields[15],
        total_roots=fields[16],
        section_table_offset=fields[17],
        header_crc32=expected_crc,
    )
    if hdr.format_version != PBENCH_FORMAT_VERSION:
        raise ValueError(f"Unsupported .pbench format_version: {hdr.format_version}")

    secs: Dict[int, Tuple[int, int]] = {}
    off = hdr.section_table_offset
    for _ in range(hdr.num_sections):
        sid, _, soff, ssz = SECTION_STRUCT.unpack_from(data, off)
        off += SECTION_STRUCT.size
        secs[sid] = (soff, ssz)

    meta: Dict[str, Any] = {}
    if SectionId.METADATA_JSON in secs:
        soff, ssz = secs[SectionId.METADATA_JSON]
        meta = json.loads(data[soff:soff + ssz].decode("utf-8"))
    dataset_id = str(meta.get("dataset_id") or meta.get("id") or "unnamed")

    soff, ssz = secs[SectionId.POLY_INDEX]
    records: List[PolyRecord] = []
    for i in range(hdr.num_polys):
        rec_t = POLY_REC_STRUCT.unpack_from(data, soff + i * POLY_REC_STRUCT.size)
        records.append(PolyRecord(*rec_t))

    if SectionId.LANE_OFFSETS in secs:
        lo_off, lo_sz = secs[SectionId.LANE_OFFSETS]
        lane_offsets = np.frombuffer(data, dtype="<u4", count=lo_sz // 4, offset=lo_off).copy()
    else:
        lane_offsets = np.arange(hdr.num_polys + 1, dtype=np.uint32)

    str_tbl = b""
    if SectionId.STRING_TABLE in secs:
        st_off, st_sz = secs[SectionId.STRING_TABLE]
        str_tbl = data[st_off:st_off + st_sz]

    local_ids: List[str] = []
    case_ids: List[str] = []
    for i, rec in enumerate(records):
        if rec.case_name_len > 0 and rec.case_name_offset + rec.case_name_len <= len(str_tbl):
            lid = str_tbl[rec.case_name_offset:rec.case_name_offset + rec.case_name_len].decode("utf-8")
        elif hdr.dataset_kind == DatasetKind.SEQUENCE:
            lane = int(np.searchsorted(lane_offsets, i, side="right")) - 1
            step = i - int(lane_offsets[lane])
            lid = f"seq{lane:04d}_step{step:02d}"
        else:
            lid = f"{i:06d}"
        local_ids.append(lid)
        case_ids.append(lid if "/" in lid else f"{dataset_id}/{lid}")

    step_deltas = None
    if SectionId.STEP_DELTAS in secs:
        sd_off, sd_sz = secs[SectionId.STEP_DELTAS]
        step_deltas = np.frombuffer(data, dtype="<f8", count=sd_sz // 8, offset=sd_off).copy()

    c_off, c_sz = secs[SectionId.COEFFS]
    raw_coeffs = data[c_off:c_off + c_sz]
    coeffs_f64: List[np.ndarray] = []
    mp_coeffs_str: Optional[List[List[str]]] = [] if hdr.coeff_encoding in (NumericType.MP_DYADIC, NumericType.MP_RATIONAL) else None

    for rec in records:
        nc = rec.degree + 1
        bo = rec.coeff_byte_offset
        if hdr.coeff_encoding == NumericType.FP32:
            if not hdr.is_complex_coeffs:
                arr = np.frombuffer(raw_coeffs, dtype="<f4", count=nc, offset=bo).astype(np.float64)
            else:
                raw = np.frombuffer(raw_coeffs, dtype="<f4", count=2 * nc, offset=bo).astype(np.float64)
                arr = raw[0::2] + 1j * raw[1::2]
        elif hdr.coeff_encoding == NumericType.FP64:
            if not hdr.is_complex_coeffs:
                arr = np.frombuffer(raw_coeffs, dtype="<f8", count=nc, offset=bo).copy()
            else:
                raw = np.frombuffer(raw_coeffs, dtype="<f8", count=2 * nc, offset=bo)
                arr = raw[0::2] + 1j * raw[1::2]
        elif hdr.coeff_encoding == NumericType.DD106:
            if not hdr.is_complex_coeffs:
                raw = np.frombuffer(raw_coeffs, dtype="<f8", count=2 * nc, offset=bo)
                arr = raw[0::2] + raw[1::2]
            else:
                raw = np.frombuffer(raw_coeffs, dtype="<f8", count=4 * nc, offset=bo)
                arr = (raw[0::4] + raw[1::4]) + 1j * (raw[2::4] + raw[3::4])
        elif hdr.coeff_encoding == NumericType.QD212:
            if not hdr.is_complex_coeffs:
                raw = np.frombuffer(raw_coeffs, dtype="<f8", count=4 * nc, offset=bo)
                arr = raw[0::4] + raw[1::4]
            else:
                raw = np.frombuffer(raw_coeffs, dtype="<f8", count=8 * nc, offset=bo)
                arr = (raw[0::8] + raw[1::8]) + 1j * (raw[4::8] + raw[5::8])
        else:
            pos = bo
            strs: List[str] = []
            vals = []
            for _ in range(nc):
                (slen,) = struct.unpack_from("<I", raw_coeffs, pos)
                pos += 4
                s = raw_coeffs[pos:pos + slen].decode("utf-8")
                pos += slen
                strs.append(s)
                rh, rl, ih, il = parse_mp_complex_to_dd(s)
                vals.append(complex(rh + rl, ih + il) if hdr.is_complex_coeffs else (rh + rl))
            assert mp_coeffs_str is not None
            mp_coeffs_str.append(strs)
            arr = np.asarray(vals, dtype=np.complex128 if hdr.is_complex_coeffs else np.float64)
        coeffs_f64.append(arr)

    r_off, r_sz = secs[SectionId.ROOTS]
    raw_roots = data[r_off:r_off + r_sz]
    poly_root_index = np.zeros(hdr.num_polys + 1, dtype=np.int64)
    roots_dd = np.zeros((hdr.total_roots, 4), dtype=np.float64)
    mp_roots_str: Optional[List[List[str]]] = [] if hdr.root_encoding == NumericType.MP_DYADIC else None

    r_cursor = 0
    for i, rec in enumerate(records):
        deg = rec.degree
        bo = rec.root_byte_offset
        if hdr.root_encoding == NumericType.DD106:
            arr = np.frombuffer(raw_roots, dtype="<f8", count=4 * deg, offset=bo).reshape(deg, 4)
            roots_dd[r_cursor:r_cursor + deg] = arr
        elif hdr.root_encoding == NumericType.QD212:
            arr = np.frombuffer(raw_roots, dtype="<f8", count=8 * deg, offset=bo).reshape(deg, 8)
            roots_dd[r_cursor:r_cursor + deg, 0:2] = arr[:, 0:2]
            roots_dd[r_cursor:r_cursor + deg, 2:4] = arr[:, 4:6]
        else:
            pos = bo
            rstrs: List[str] = []
            for k in range(deg):
                (slen,) = struct.unpack_from("<I", raw_roots, pos)
                pos += 4
                s = raw_roots[pos:pos + slen].decode("utf-8")
                pos += slen
                rstrs.append(s)
                roots_dd[r_cursor + k] = parse_mp_complex_to_dd(s)
            assert mp_roots_str is not None
            mp_roots_str.append(rstrs)
        r_cursor += deg
        poly_root_index[i + 1] = r_cursor

    oracle_radii = None
    if SectionId.ORACLE_RADII in secs:
        o, sz = secs[SectionId.ORACLE_RADII]
        oracle_radii = np.frombuffer(data, dtype="<f8", count=sz // 8, offset=o).copy()

    oracle_clusters = None
    if SectionId.ORACLE_CLUSTERS in secs:
        o, sz = secs[SectionId.ORACLE_CLUSTERS]
        oracle_clusters = np.frombuffer(data, dtype="<i4", count=sz // 4, offset=o).copy()

    oracle_kappa = None
    if SectionId.ORACLE_KAPPA in secs:
        o, sz = secs[SectionId.ORACLE_KAPPA]
        oracle_kappa = np.frombuffer(data, dtype="<f8", count=sz // 8, offset=o).copy()

    planted_roots_dd = None
    if SectionId.PLANTED_ROOTS in secs:
        o, sz = secs[SectionId.PLANTED_ROOTS]
        planted_roots_dd = np.frombuffer(data, dtype="<f8", count=sz // 8, offset=o).reshape(-1, 4).copy()

    return LoadedDataset(
        header=hdr,
        meta=meta,
        records=records,
        local_ids=local_ids,
        case_ids=case_ids,
        lane_offsets=lane_offsets,
        raw_coeffs=raw_coeffs,
        raw_roots=raw_roots,
        coeffs_f64=coeffs_f64,
        oracle_roots_dd=roots_dd,
        poly_root_index=poly_root_index,
        step_deltas=step_deltas,
        oracle_radii=oracle_radii,
        oracle_clusters=oracle_clusters,
        oracle_kappa=oracle_kappa,
        planted_roots_dd=planted_roots_dd,
        mp_coeffs_str=mp_coeffs_str,
        mp_roots_str=mp_roots_str,
    )


def read_pbench_file(path: Union[str, Path]) -> LoadedDataset:
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix == ".gz" or raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return read_pbench_bytes(raw)


def write_pbench_bytes(
    *,
    dataset_id: str,
    meta: Dict[str, Any],
    coeffs_list: Sequence[Any],
    roots_dd_list: Sequence[np.ndarray],
    dataset_kind: DatasetKind = DatasetKind.INDEPENDENT,
    coeff_encoding: NumericType = NumericType.FP64,
    root_encoding: NumericType = NumericType.DD106,
    is_complex_coeffs: bool = False,
    coeff_exact_bits: int = 53,
    oracle_bits: int = 256,
    lane_offsets: Optional[Sequence[int]] = None,
    case_names: Optional[Sequence[str]] = None,
    exact_nreal: Optional[Sequence[int]] = None,
    step_deltas: Optional[Sequence[float]] = None,
    oracle_radii: Optional[Sequence[np.ndarray]] = None,
    oracle_clusters: Optional[Sequence[np.ndarray]] = None,
    oracle_kappa: Optional[Sequence[np.ndarray]] = None,
    planted_roots_dd: Optional[Sequence[np.ndarray]] = None,
    mp_roots_str: Optional[Sequence[Sequence[str]]] = None,
) -> bytes:
    n = len(coeffs_list)
    if lane_offsets is None:
        lane_offsets_arr = np.arange(n + 1, dtype=np.uint32)
    else:
        lane_offsets_arr = np.asarray(lane_offsets, dtype=np.uint32)
    num_lanes = max(0, len(lane_offsets_arr) - 1)
    steps_per_lane = [int(lane_offsets_arr[m + 1] - lane_offsets_arr[m]) for m in range(num_lanes)]
    uniform_steps = steps_per_lane[0] if (steps_per_lane and all(s == steps_per_lane[0] for s in steps_per_lane)) else 0

    flags = 0
    if uniform_steps >= 1:
        flags |= int(HeaderFlags.UNIFORM_STEPS)
    if case_names is not None:
        flags |= int(HeaderFlags.HAS_CASE_NAMES)
    if oracle_radii is not None:
        flags |= int(HeaderFlags.HAS_ORACLE_RADII)
    if oracle_clusters is not None:
        flags |= int(HeaderFlags.HAS_CLUSTERS)
    if oracle_kappa is not None:
        flags |= int(HeaderFlags.HAS_KAPPA)
    if exact_nreal is not None:
        flags |= int(HeaderFlags.HAS_EXACT_NREAL)
    if step_deltas is not None:
        flags |= int(HeaderFlags.HAS_STEP_DELTAS)
    if planted_roots_dd is not None:
        flags |= int(HeaderFlags.HAS_PLANTED)

    raw_coeff_chunks: List[bytes] = []
    raw_root_chunks: List[bytes] = []
    str_chunks: List[bytes] = []
    poly_recs: List[bytes] = []

    c_off = 0
    r_off = 0
    s_off = 0
    total_coeffs = 0
    total_roots = 0
    dmin = 10**9
    dmax = 0

    for i in range(n):
        c_item = coeffs_list[i]
        deg = len(c_item) - 1
        dmin = min(dmin, deg)
        dmax = max(dmax, deg)
        total_coeffs += deg + 1
        total_roots += deg

        if coeff_encoding == NumericType.FP32:
            if not is_complex_coeffs:
                cb = np.asarray(c_item, dtype="<f4").tobytes()
            else:
                arr = np.asarray(c_item, dtype=np.complex64)
                inter = np.empty(2 * len(arr), dtype="<f4")
                inter[0::2] = arr.real
                inter[1::2] = arr.imag
                cb = inter.tobytes()
        elif coeff_encoding == NumericType.FP64:
            if not is_complex_coeffs:
                cb = np.asarray(c_item, dtype="<f8").tobytes()
            else:
                arr = np.asarray(c_item, dtype=np.complex128)
                inter = np.empty(2 * len(arr), dtype="<f8")
                inter[0::2] = arr.real
                inter[1::2] = arr.imag
                cb = inter.tobytes()
        elif coeff_encoding in (NumericType.MP_DYADIC, NumericType.MP_RATIONAL):
            parts = []
            for cs in c_item:
                b = str(cs).encode("utf-8")
                parts.append(struct.pack("<I", len(b)) + b)
            cb = b"".join(parts)
        else:
            cb = np.asarray(c_item, dtype="<f8").tobytes()

        chash = compute_coeff_hash(deg, is_complex_coeffs, coeff_encoding, cb)

        if root_encoding == NumericType.DD106:
            rdd = np.asarray(roots_dd_list[i], dtype="<f8").reshape(deg, 4)
            rb = rdd.tobytes()
        elif root_encoding == NumericType.MP_DYADIC:
            assert mp_roots_str is not None
            parts = []
            for rs in mp_roots_str[i]:
                b = str(rs).encode("utf-8")
                parts.append(struct.pack("<I", len(b)) + b)
            rb = b"".join(parts)
        else:
            rb = np.asarray(roots_dd_list[i], dtype="<f8").tobytes()

        name_off, name_len = 0, 0
        if case_names is not None:
            nb = str(case_names[i]).encode("utf-8")
            name_off = s_off
            name_len = len(nb)
            str_chunks.append(nb)
            s_off += name_len

        nreal_i = int(exact_nreal[i]) if exact_nreal is not None else -1
        poly_recs.append(POLY_REC_STRUCT.pack(deg, nreal_i, c_off, r_off, chash, name_off, name_len))
        raw_coeff_chunks.append(cb)
        raw_root_chunks.append(rb)
        c_off += len(cb)
        r_off += len(rb)

    full_meta = dict(meta)
    full_meta["dataset_id"] = dataset_id
    sections: List[Tuple[int, bytes]] = [
        (int(SectionId.METADATA_JSON), json.dumps(full_meta, separators=(",", ":")).encode("utf-8")),
        (int(SectionId.POLY_INDEX), b"".join(poly_recs)),
    ]
    if str_chunks:
        sections.append((int(SectionId.STRING_TABLE), b"".join(str_chunks)))
    if dataset_kind == DatasetKind.SEQUENCE:
        sections.append((int(SectionId.LANE_OFFSETS), lane_offsets_arr.astype("<u4").tobytes()))
    if step_deltas is not None:
        sections.append((int(SectionId.STEP_DELTAS), np.asarray(step_deltas, dtype="<f8").tobytes()))
    sections.append((int(SectionId.COEFFS), b"".join(raw_coeff_chunks)))
    sections.append((int(SectionId.ROOTS), b"".join(raw_root_chunks)))
    if oracle_radii is not None:
        sections.append((int(SectionId.ORACLE_RADII), np.concatenate([np.asarray(x, dtype="<f8") for x in oracle_radii]).tobytes()))
    if oracle_clusters is not None:
        sections.append((int(SectionId.ORACLE_CLUSTERS), np.concatenate([np.asarray(x, dtype="<i4") for x in oracle_clusters]).tobytes()))
    if oracle_kappa is not None:
        sections.append((int(SectionId.ORACLE_KAPPA), np.concatenate([np.asarray(x, dtype="<f8") for x in oracle_kappa]).tobytes()))
    if planted_roots_dd is not None:
        sections.append((int(SectionId.PLANTED_ROOTS), np.vstack([np.asarray(x, dtype="<f8").reshape(-1, 4) for x in planted_roots_dd]).tobytes()))

    data_off = 128 + len(sections) * SECTION_STRUCT.size
    hdr_prefix = struct.pack(
        "<8sIBBBBHHIIIIIIIQQQ52s",
        PBENCH_MAGIC,
        PBENCH_FORMAT_VERSION,
        int(dataset_kind),
        int(coeff_encoding),
        int(root_encoding),
        1 if is_complex_coeffs else 0,
        int(coeff_exact_bits),
        int(oracle_bits),
        int(flags),
        n,
        num_lanes,
        uniform_steps,
        dmin if n > 0 else 0,
        dmax if n > 0 else 0,
        len(sections),
        total_coeffs,
        total_roots,
        128,
        b"\x00" * 52,
    )
    crc = crc32_ieee(hdr_prefix)
    header_bytes = hdr_prefix + struct.pack("<I", crc)

    sec_table_parts: List[bytes] = []
    cur = data_off
    for sid, payload in sections:
        sec_table_parts.append(SECTION_STRUCT.pack(sid, 0, cur, len(payload)))
        cur += len(payload)

    return header_bytes + b"".join(sec_table_parts) + b"".join(p for _, p in sections)


def write_pbench_file(path: Union[str, Path], **kwargs: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = write_pbench_bytes(**kwargs)
    if p.suffix == ".gz":
        p.write_bytes(gzip.compress(blob, compresslevel=6))
    else:
        p.write_bytes(blob)
    return p


def write_loaded_dataset(path: Union[str, Path], ds: LoadedDataset) -> Path:
    """Serialize an existing LoadedDataset (e.g. 1-lane repro subset) losslessly."""
    sections: List[Tuple[int, bytes]] = []
    full_meta = dict(ds.meta)
    full_meta["dataset_id"] = ds.dataset_id
    sections.append((int(SectionId.METADATA_JSON), json.dumps(full_meta, separators=(",", ":")).encode("utf-8")))

    str_chunks: List[bytes] = []
    s_off = 0
    recs_out: List[bytes] = []
    for i, rec in enumerate(ds.records):
        nm = ds.case_ids[i] if "/" in ds.case_ids[i] else ds.local_ids[i]
        nb = nm.encode("utf-8")
        recs_out.append(POLY_REC_STRUCT.pack(
            rec.degree, rec.exact_nreal, rec.coeff_byte_offset, rec.root_byte_offset,
            rec.coeff_hash, s_off, len(nb)
        ))
        str_chunks.append(nb)
        s_off += len(nb)

    sections.append((int(SectionId.POLY_INDEX), b"".join(recs_out)))
    if str_chunks:
        sections.append((int(SectionId.STRING_TABLE), b"".join(str_chunks)))
    if ds.header.dataset_kind == DatasetKind.SEQUENCE:
        sections.append((int(SectionId.LANE_OFFSETS), ds.lane_offsets.astype("<u4").tobytes()))
    if ds.step_deltas is not None:
        sections.append((int(SectionId.STEP_DELTAS), ds.step_deltas.astype("<f8").tobytes()))
    sections.append((int(SectionId.COEFFS), ds.raw_coeffs))
    sections.append((int(SectionId.ROOTS), ds.raw_roots))
    if ds.oracle_radii is not None:
        sections.append((int(SectionId.ORACLE_RADII), ds.oracle_radii.astype("<f8").tobytes()))
    if ds.oracle_clusters is not None:
        sections.append((int(SectionId.ORACLE_CLUSTERS), ds.oracle_clusters.astype("<i4").tobytes()))
    if ds.oracle_kappa is not None:
        sections.append((int(SectionId.ORACLE_KAPPA), ds.oracle_kappa.astype("<f8").tobytes()))
    if ds.planted_roots_dd is not None:
        sections.append((int(SectionId.PLANTED_ROOTS), ds.planted_roots_dd.astype("<f8").tobytes()))

    h = ds.header
    data_off = 128 + len(sections) * SECTION_STRUCT.size
    hdr_prefix = struct.pack(
        "<8sIBBBBHHIIIIIIIQQQ52s",
        PBENCH_MAGIC, PBENCH_FORMAT_VERSION,
        int(h.dataset_kind), int(h.coeff_encoding), int(h.root_encoding),
        1 if h.is_complex_coeffs else 0, h.coeff_exact_bits, h.oracle_bits,
        int(h.flags) | int(HeaderFlags.HAS_CASE_NAMES),
        h.num_polys, h.num_lanes, h.uniform_steps, h.degree_min, h.degree_max,
        len(sections), h.total_coeffs, h.total_roots, 128, b"\x00" * 52,
    )
    crc = crc32_ieee(hdr_prefix)
    sec_tbl = []
    cur = data_off
    for sid, payload in sections:
        sec_tbl.append(SECTION_STRUCT.pack(sid, 0, cur, len(payload)))
        cur += len(payload)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(hdr_prefix + struct.pack("<I", crc) + b"".join(sec_tbl) + b"".join(b for _, b in sections))
    return p
