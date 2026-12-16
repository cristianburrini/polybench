# SPDX-License-Identifier: MIT
"""Arbitrary-precision mathematical shard certifier & tamper-evident cert_hash attestation.

Verifies pregenerated static `.pbench` / `.pbench.gz` oracle shards once offline against
exact polynomial definitions using arbitrary-precision arithmetic (default >= 256 bits):
  1. Binary header CRC-32 & section bounds (via read_pbench_bytes)
  2. Exact dyadic / rational coefficient reconstruction (zero decimal truncation)
  3. High-precision overflow-safe normwise backward residual eta_cert(z_j)
  4. Fundamental Theorem of Algebra exact scale-invariant Vieta factor-expansion proof
     P_hat(z) = c_D * prod_j (z - z_j) == P(z), mathematically proving zero missing,
     duplicated, or spurious roots (including exact algebraic multiplicities)
  5. Complex conjugate symmetry and exact_nreal consistency for real-coefficient shards
  6. Tamper-evident SHA-256 `cert_hash` binding raw/wire shard hashes + bounds into
     manifest.json for O(1) runtime/CI verification without re-running multiprecision math.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import datetime as _dt
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .format import (
    HeaderFlags,
    LoadedDataset,
    NumericType,
    read_pbench_bytes,
)

CERTIFIER_VERSION = "polybench-cert-v1"


def _parse_hex_float_to_mpf(s: str, mp: Any) -> Any:
    """Exact lossless conversion of C99 hex-float ('0x1.abc...p+12') or decimal/rational to mpf."""
    t = s.strip()
    if "/" in t:
        num, den = t.split("/", 1)
        return mp.mpf(int(num)) / mp.mpf(int(den))
    if t.lower().startswith(("0x", "+0x", "-0x")):
        sign = -1 if t.startswith("-") else 1
        body = t.lstrip("+-")[2:]
        if "p" in body or "P" in body:
            mant_str, exp_str = body.lower().split("p", 1)
            exp2 = int(exp_str)
        else:
            mant_str, exp2 = body, 0
        if "." in mant_str:
            int_part, frac_part = mant_str.split(".", 1)
            hex_digits = (int_part or "0") + frac_part
            exp2 -= 4 * len(frac_part)
        else:
            hex_digits = mant_str or "0"
        mant_int = int(hex_digits, 16)
        if mant_int == 0:
            return mp.mpf(0)
        val = mp.ldexp(mp.mpf(mant_int), exp2)
        return -val if sign < 0 else val
    return mp.mpf(t)


def _parse_mp_complex(s: str, mp: Any) -> Any:
    t = s.strip()
    if "," in t:
        r_s, i_s = t.split(",", 1)
        return mp.mpc(_parse_hex_float_to_mpf(r_s, mp), _parse_hex_float_to_mpf(i_s, mp))
    return mp.mpc(_parse_hex_float_to_mpf(t, mp), mp.mpf(0))


def _float_to_exact_mpf(x: float, mp: Any) -> Any:
    """Bit-exact binary64 -> mpf conversion via exact dyadic Fraction."""
    if x == 0.0:
        return mp.mpf(0)
    fr = Fraction(float(x))
    return mp.mpf(fr.numerator) / mp.mpf(fr.denominator)


def _eval_poly_bwd_hp(coeffs_mp: Sequence[Any], z: Any, mp: Any) -> float:
    """Overflow-safe normwise backward error |P(z)| / sum_k |c_k| |z|^k at arbitrary precision."""
    deg = len(coeffs_mp) - 1
    az = abs(z)
    if az <= 1:
        p = coeffs_mp[deg]
        s = abs(coeffs_mp[deg])
        for k in range(deg - 1, -1, -1):
            p = p * z + coeffs_mp[k]
            s = s * az + abs(coeffs_mp[k])
    else:
        inv_z = mp.mpc(1) / z
        inv_az = mp.mpf(1) / az
        p = coeffs_mp[0]
        s = abs(coeffs_mp[0])
        for k in range(1, deg + 1):
            p = p * inv_z + coeffs_mp[k]
            s = s * inv_az + abs(coeffs_mp[k])
    if s == 0:
        return 0.0
    return float(abs(p) / s)


def _vieta_rel_err_hp(coeffs_mp: Sequence[Any], roots_mp: Sequence[Any], mp: Any) -> float:
    """Scale-invariant componentwise Vieta factor-expansion error.

    Computes P_hat(z) = c_D * prod_j (z - z_j) and magnitude envelope
    M_k = |c_D| * [x^k] prod_j (x + |z_j|) at arbitrary precision, returning:
        max_k |c_hat_k - c_k| / max(|c_k|, M_k)
    Proves all D roots (with multiplicities) match P(z) across arbitrary scales.
    """
    deg = len(roots_mp)
    if deg == 0:
        return 0.0
    c_lead = coeffs_mp[deg]
    ac_lead = abs(c_lead)
    if ac_lead == 0:
        return 0.0

    # Expand monic prod_j (z - z_j) and prod_j (x + |z_j|) in ascending order
    hat = [mp.mpc(0)] * (deg + 1)
    mag = [mp.mpf(0)] * (deg + 1)
    hat[0] = mp.mpc(1)
    mag[0] = mp.mpf(1)
    for i, r in enumerate(roots_mp):
        ar = abs(r)
        for k in range(i + 1, 0, -1):
            hat[k] = hat[k - 1] - r * hat[k]
            mag[k] = mag[k - 1] + ar * mag[k]
        hat[0] = -r * hat[0]
        mag[0] = ar * mag[0]

    max_err = mp.mpf(0)
    for k in range(deg + 1):
        c_hat_k = c_lead * hat[k]
        diff = abs(c_hat_k - coeffs_mp[k])
        denom = max(abs(coeffs_mp[k]), ac_lead * mag[k])
        if denom > 0:
            rel = diff / denom
            if rel > max_err:
                max_err = rel
    return float(max_err)


def _conj_and_nreal_check(
    roots_mp: Sequence[Any],
    expected_nreal: int,
    has_exact_nreal: bool,
    mp: Any,
    real_tol_val: Any = None,
) -> Tuple[float, bool]:
    """Check conjugate pairing and real-root count for real-coefficient polynomials."""
    real_tol = real_tol_val if real_tol_val is not None else mp.mpf("1e-20")
    reals = 0
    non_reals = []
    for z in roots_mp:
        az = abs(z)
        if z.imag == 0 or (az > 0 and abs(z.imag) <= real_tol * az):
            reals += 1
        else:
            non_reals.append(z)

    used = [False] * len(non_reals)
    max_conj_err = mp.mpf(0)
    for i, zi in enumerate(non_reals):
        if used[i]:
            continue
        conj_zi = mp.conj(zi)
        best_j = -1
        best_d = None
        for j in range(i + 1, len(non_reals)):
            if used[j]:
                continue
            denom = abs(zi)
            d = abs(non_reals[j] - conj_zi) / (denom if denom > 0 else mp.mpf(1))
            if best_d is None or d < best_d:
                best_d = d
                best_j = j
        if best_j < 0:
            # Unpaired non-real root
            return float("inf"), (not has_exact_nreal or reals == expected_nreal)
        used[i] = True
        used[best_j] = True
        if best_d > max_conj_err:
            max_conj_err = best_d

    nreal_ok = (not has_exact_nreal) or (reals == expected_nreal)
    return float(max_conj_err), nreal_ok


def _certify_chunk_worker(args: Tuple[Any, ...]) -> Dict[str, Any]:
    """Worker process certifying a slice of polynomials in a shard."""
    import mpmath as mp

    (
        indices,
        is_complex,
        coeff_enc_val,
        root_enc_val,
        has_exact_nreal,
        verify_bits,
        vieta_tol,
        bwd_tol,
        conj_tol,
        chunk_coeffs,
        chunk_roots,
        chunk_nreal,
        chunk_case_ids,
        chunk_radii,
    ) = args

    mp.mp.prec = int(verify_bits)
    coeff_enc = NumericType(coeff_enc_val)
    root_enc = NumericType(root_enc_val)

    max_vieta = 0.0
    max_bwd = 0.0
    max_conj = 0.0
    nreal_mismatches = 0
    roots_verified = 0
    failures: List[str] = []

    for pos, idx in enumerate(indices):
        cid = chunk_case_ids[pos]
        raw_c = chunk_coeffs[pos]
        raw_r = chunk_roots[pos]

        # 1. Exact coefficient reconstruction
        if coeff_enc in (NumericType.MP_DYADIC, NumericType.MP_RATIONAL):
            coeffs_mp = [_parse_mp_complex(s, mp) for s in raw_c]
        else:
            if is_complex:
                coeffs_mp = [
                    mp.mpc(_float_to_exact_mpf(float(c.real), mp), _float_to_exact_mpf(float(c.imag), mp))
                    for c in raw_c
                ]
            else:
                coeffs_mp = [mp.mpc(_float_to_exact_mpf(float(c), mp), mp.mpf(0)) for c in raw_c]

        # 2. Exact stored oracle root reconstruction
        if root_enc == NumericType.MP_DYADIC:
            roots_mp = [_parse_mp_complex(s, mp) for s in raw_r]
        else:
            # DD106 rows: (re_hi, re_lo, im_hi, im_lo)
            roots_mp = [
                mp.mpc(
                    _float_to_exact_mpf(float(row[0]), mp) + _float_to_exact_mpf(float(row[1]), mp),
                    _float_to_exact_mpf(float(row[2]), mp) + _float_to_exact_mpf(float(row[3]), mp),
                )
                for row in raw_r
            ]

        deg = len(coeffs_mp) - 1
        if len(roots_mp) != deg:
            failures.append(f"{cid}: root count {len(roots_mp)} != degree {deg}")
            continue
        roots_verified += deg

        # Scale tolerance if oracle itself reported a finite radius > storage precision
        ora_r_max = 0.0
        if chunk_radii is not None:
            ora_r_max = max((float(x) for x in chunk_radii[pos] if float(x) == float(x)), default=0.0)
        eff_bwd_tol = max(bwd_tol, 100.0 * max(1, deg) * ora_r_max)
        eff_vieta_tol = max(vieta_tol, 100.0 * max(1, deg) * ora_r_max)

        # 3. High-precision residual for every root
        poly_bwd = 0.0
        for z in roots_mp:
            b = _eval_poly_bwd_hp(coeffs_mp, z, mp)
            if b > poly_bwd:
                poly_bwd = b
        if poly_bwd > max_bwd:
            max_bwd = poly_bwd
        if poly_bwd > eff_bwd_tol:
            if len(failures) < 20:
                failures.append(f"{cid}: hp backward error {poly_bwd:.3e} > {eff_bwd_tol:.3e}")

        # 4. Exact scale-invariant Vieta factor-expansion proof
        v_err = _vieta_rel_err_hp(coeffs_mp, roots_mp, mp)
        if v_err > max_vieta:
            max_vieta = v_err
        if v_err > eff_vieta_tol:
            if len(failures) < 20:
                failures.append(f"{cid}: hp Vieta factor error {v_err:.3e} > {eff_vieta_tol:.3e}")

        # 5. Conjugate symmetry & exact_nreal (real-coeff polynomials)
        if not is_complex:
            if root_enc == NumericType.MP_DYADIC:
                # High-precision oracle: distinguish genuine ultra-tight conjugate pairs (Im ~ 1e-36)
                # from real roots (Im == 0 or <= 1000 * oracle_radius).
                r_tol = max(mp.mpf("1e-80"), mp.mpf(1000) * mp.mpf(ora_r_max))
            else:
                r_tol = mp.mpf("1e-20")
            c_err, nr_ok = _conj_and_nreal_check(
                roots_mp, int(chunk_nreal[pos]), has_exact_nreal, mp, real_tol_val=r_tol
            )
            if c_err > max_conj:
                max_conj = c_err
            if c_err > max(conj_tol, 100.0 * ora_r_max):
                if len(failures) < 20:
                    failures.append(f"{cid}: conjugate symmetry error {c_err:.3e} > {conj_tol:.3e}")
            if not nr_ok:
                nreal_mismatches += 1
                if len(failures) < 20:
                    failures.append(f"{cid}: exact_nreal={chunk_nreal[pos]} disagrees with oracle roots")

    return {
        "polys_verified": len(indices),
        "roots_verified": roots_verified,
        "max_vieta_rel_err": max_vieta,
        "max_bwd_err_hp": max_bwd,
        "max_conj_err_hp": max_conj,
        "nreal_mismatches": nreal_mismatches,
        "failures": failures,
    }


def compute_certification_hash(payload: Dict[str, Any]) -> str:
    """Deterministic SHA-256 over canonical JSON of the certification record (excluding cert_hash)."""
    body = {k: v for k, v in payload.items() if k != "cert_hash"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


@dataclass
class CertificationResult:
    dataset_id: str
    passed: bool
    certifier_version: str = CERTIFIER_VERSION
    verify_bits: int = 256
    polys_verified: int = 0
    roots_verified: int = 0
    max_vieta_rel_err: float = 0.0
    max_bwd_err_hp: float = 0.0
    max_conj_err_hp: float = 0.0
    nreal_mismatches: int = 0
    raw_pbench_sha256: str = ""
    wire_sha256: str = ""
    certified_utc: str = ""
    cert_hash: str = ""
    failures: List[str] = field(default_factory=list)

    def to_manifest_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "certifier_version": self.certifier_version,
            "status": "certified" if self.passed else "failed",
            "verify_bits": int(self.verify_bits),
            "polys_verified": int(self.polys_verified),
            "roots_verified": int(self.roots_verified),
            "max_vieta_rel_err": float(self.max_vieta_rel_err),
            "max_bwd_err_hp": float(self.max_bwd_err_hp),
            "max_conj_err_hp": float(self.max_conj_err_hp),
            "nreal_mismatches": int(self.nreal_mismatches),
            "raw_pbench_sha256": self.raw_pbench_sha256,
            "wire_sha256": self.wire_sha256,
            "certified_utc": self.certified_utc,
        }
        payload["cert_hash"] = compute_certification_hash(payload)
        return payload


def certify_shard(
    path: Union[str, Path],
    *,
    verify_bits: Optional[int] = None,
    vieta_tol: Optional[float] = None,
    bwd_tol: Optional[float] = None,
    conj_tol: Optional[float] = None,
    workers: int = 1,
) -> CertificationResult:
    """Mathematically certify every polynomial and stored oracle root in a .pbench(.gz) shard."""
    p = Path(path)
    wire_bytes = p.read_bytes()
    wire_sha = hashlib.sha256(wire_bytes).hexdigest()
    is_gz = len(wire_bytes) >= 2 and wire_bytes[0] == 0x1F and wire_bytes[1] == 0x8B
    raw_bytes = gzip.decompress(wire_bytes) if is_gz else wire_bytes
    raw_sha = hashlib.sha256(raw_bytes).hexdigest() if is_gz else wire_sha

    ds: LoadedDataset = read_pbench_bytes(raw_bytes)
    h = ds.header
    n = ds.num_polys

    if h.oracle_bits == 0:
        return CertificationResult(
            dataset_id=ds.dataset_id,
            passed=False,
            verify_bits=verify_bits or 256,
            raw_pbench_sha256=raw_sha,
            wire_sha256=wire_sha,
            certified_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            failures=["Shard has oracle_bits=0 (procedural / uncertified dataset cannot be certified)"],
        )

    vbits = int(verify_bits) if verify_bits is not None else max(256, int(h.oracle_bits) + 64)
    # Default tolerances aligned with stored root precision (DD106 ~ 1e-31.9, MP_DYADIC ~ 2^-oracle_bits)
    if h.root_encoding == NumericType.MP_DYADIC:
        default_tol = 1e-25 if h.oracle_bits < 256 else 1e-45
    else:
        default_tol = 1e-24  # DD106 (106-bit ~ 1.2e-32; generous margin for high-degree accumulation)

    v_tol = float(vieta_tol) if vieta_tol is not None else default_tol
    b_tol = float(bwd_tol) if bwd_tol is not None else default_tol
    c_tol = float(conj_tol) if conj_tol is not None else 1e-20

    has_exact_nreal = bool(h.flags & HeaderFlags.HAS_EXACT_NREAL)
    use_mp_c = h.coeff_encoding in (NumericType.MP_DYADIC, NumericType.MP_RATIONAL)
    use_mp_r = h.root_encoding == NumericType.MP_DYADIC

    num_workers = max(1, int(workers))
    if n < 256:
        num_workers = 1
    chunk_size = max(1, (n + num_workers - 1) // num_workers)

    tasks = []
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        idxs = list(range(start, end))
        c_slice = [ds.mp_coeffs_str[i] if (use_mp_c and ds.mp_coeffs_str is not None) else ds.coeffs_f64[i] for i in idxs]
        r_slice = []
        rad_slice = [] if ds.oracle_radii is not None else None
        for i in idxs:
            r0, r1 = int(ds.poly_root_index[i]), int(ds.poly_root_index[i + 1])
            if use_mp_r and ds.mp_roots_str is not None:
                r_slice.append(ds.mp_roots_str[i])
            else:
                r_slice.append(ds.oracle_roots_dd[r0:r1])
            if rad_slice is not None and ds.oracle_radii is not None:
                rad_slice.append(ds.oracle_radii[r0:r1])
        nr_slice = [int(ds.records[i].exact_nreal) for i in idxs]
        cid_slice = [ds.case_ids[i] for i in idxs]
        tasks.append((
            idxs,
            bool(h.is_complex_coeffs),
            int(h.coeff_encoding),
            int(h.root_encoding),
            has_exact_nreal,
            vbits,
            v_tol,
            b_tol,
            c_tol,
            c_slice,
            r_slice,
            nr_slice,
            cid_slice,
            rad_slice,
        ))

    if num_workers == 1 or len(tasks) == 1:
        parts = [_certify_chunk_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            parts = list(pool.map(_certify_chunk_worker, tasks))

    total_polys = sum(pt["polys_verified"] for pt in parts)
    total_roots = sum(pt["roots_verified"] for pt in parts)
    max_vieta = max((pt["max_vieta_rel_err"] for pt in parts), default=0.0)
    max_bwd = max((pt["max_bwd_err_hp"] for pt in parts), default=0.0)
    max_conj = max((pt["max_conj_err_hp"] for pt in parts), default=0.0)
    nreal_mm = sum(pt["nreal_mismatches"] for pt in parts)
    all_fails: List[str] = []
    for pt in parts:
        all_fails.extend(pt["failures"])
        if len(all_fails) >= 50:
            break

    passed = (total_polys == n) and (nreal_mm == 0) and (len(all_fails) == 0)
    res = CertificationResult(
        dataset_id=ds.dataset_id,
        passed=passed,
        verify_bits=vbits,
        polys_verified=total_polys,
        roots_verified=total_roots,
        max_vieta_rel_err=max_vieta,
        max_bwd_err_hp=max_bwd,
        max_conj_err_hp=max_conj,
        nreal_mismatches=nreal_mm,
        raw_pbench_sha256=raw_sha,
        wire_sha256=wire_sha,
        certified_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        failures=all_fails[:50],
    )
    res.cert_hash = res.to_manifest_dict()["cert_hash"]
    return res


def verify_entry_certification(entry_dict: Dict[str, Any]) -> Tuple[bool, str]:
    """O(1) verification of a manifest dataset entry's certification block & cert_hash."""
    ds_id = str(entry_dict.get("id", "<unknown>"))
    cert = entry_dict.get("certification")
    if not isinstance(cert, dict):
        return False, f"{ds_id}: missing certification block"
    if cert.get("status") != "certified":
        return False, f"{ds_id}: certification status is {cert.get('status')!r}, expected 'certified'"
    expected_n = int(entry_dict.get("num_polys", entry_dict.get("cost_hint", {}).get("count", 0)))
    if int(cert.get("polys_verified", -1)) != expected_n:
        return False, f"{ds_id}: polys_verified={cert.get('polys_verified')} != num_polys={expected_n}"
    if int(cert.get("nreal_mismatches", 1)) != 0:
        return False, f"{ds_id}: nreal_mismatches={cert.get('nreal_mismatches')} != 0"

    wire_sha = str(entry_dict.get("sha256", ""))
    if wire_sha and cert.get("wire_sha256") != wire_sha:
        return False, f"{ds_id}: wire_sha256 mismatch vs manifest sha256"
    raw_sha = str(entry_dict.get("uncompressed_sha256", "")) or wire_sha
    if raw_sha and cert.get("raw_pbench_sha256") != raw_sha:
        return False, f"{ds_id}: raw_pbench_sha256 mismatch vs manifest uncompressed_sha256"

    claimed = str(cert.get("cert_hash", ""))
    recomputed = compute_certification_hash(cert)
    if not claimed or claimed != recomputed:
        return False, f"{ds_id}: cert_hash mismatch (claimed={claimed[:12]}, expected={recomputed[:12]})"
    return True, f"{ds_id}: CERTIFIED (hash={claimed[:12]}, vieta={cert.get('max_vieta_rel_err', 0.0):.2e})"


def verify_manifest_certifications(manifest_path: Union[str, Path]) -> Tuple[bool, List[str]]:
    """Verify O(1) cert_hash attestations across every dataset entry in a manifest JSON."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    errors: List[str] = []
    for item in data.get("datasets", []):
        ok, msg = verify_entry_certification(item)
        if not ok:
            errors.append(msg)
    return len(errors) == 0, errors
