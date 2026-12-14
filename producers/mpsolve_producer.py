# SPDX-License-Identifier: MIT
"""Offline MPSolve producer: exact binary dyadic Fraction() -> mpsolve CLI or libmps fast helper."""

from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np


def _f64_to_hex(x: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', float(x)))[0]:016x}"


def _hex_to_f64(h: str) -> float:
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def _f32_to_hex(x: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', float(x)))[0]:08x}"


def solve_batch_libmps(
    coeffs_list: Sequence[Sequence[Union[float, complex, str]]],
    *,
    kind: str = "R64",  # R64 | C64 | R32 | RAT | CRAT
    bits: int = 256,
    emit_mp_hex: bool = False,
    binary_path: Optional[Path] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int], Optional[List[List[str]]]]:
    """Invoke compiled mpsolve_fast_producer in batch mode over stdin/stdout."""
    if binary_path is None:
        binary_path = Path(__file__).resolve().parent / "mpsolve_fast_producer"
    if not binary_path.exists():
        raise FileNotFoundError(
            f"{binary_path} not built. Compile with: "
            "g++ -O3 -std=c++17 mpsolve_fast_producer.cpp -lmps -lgmp -lm -o mpsolve_fast_producer"
        )

    lines: List[str] = []
    for c in coeffs_list:
        deg = len(c) - 1
        if kind == "R64":
            toks = [_f64_to_hex(float(v)) for v in c]
        elif kind == "R32":
            toks = [_f32_to_hex(float(v)) for v in c]
        elif kind == "C64":
            toks = []
            for v in c:
                cv = complex(v)
                toks.append(_f64_to_hex(cv.real))
                toks.append(_f64_to_hex(cv.imag))
        elif kind == "RAT":
            toks = [str(v) for v in c]
        elif kind == "CRAT":
            toks = []
            for v in c:
                if isinstance(v, tuple):
                    toks.extend([str(v[0]), str(v[1])])
                elif isinstance(v, str) and "," in v:
                    a, b = v.split(",", 1)
                    toks.extend([a.strip(), b.strip()])
                else:
                    toks.extend([str(v), "0/1"])
        else:
            raise ValueError(f"Unknown kind: {kind}")
        lines.append(f"{kind} {deg} " + " ".join(toks))

    cmd = [str(binary_path), "--bits", str(bits)]
    if emit_mp_hex:
        cmd.append("--mp-hex")
    proc = subprocess.run(
        cmd,
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )

    roots_dd_list: List[np.ndarray] = []
    radii_list: List[np.ndarray] = []
    kappa_list: List[np.ndarray] = []
    nreal_list: List[int] = []
    mp_hex_list: Optional[List[List[str]]] = [] if emit_mp_hex else None

    out_lines = [l for l in proc.stdout.splitlines() if l.strip()]
    if len(out_lines) != len(coeffs_list):
        raise RuntimeError(f"libmps output count mismatch: {len(out_lines)} vs {len(coeffs_list)}")

    for line in out_lines:
        parts = line.split()
        if parts[0] != "OK":
            raise RuntimeError(f"libmps error line: {line}")
        nreal_list.append(int(parts[1]))
        deg = len(parts) - 2
        rdd = np.zeros((deg, 4), dtype=np.float64)
        rad = np.zeros(deg, dtype=np.float64)
        kap = np.zeros(deg, dtype=np.float64)
        mhs: List[str] = []
        for i, tok in enumerate(parts[2:]):
            f = tok.split(":")
            rdd[i, 0] = _hex_to_f64(f[0])
            rdd[i, 1] = _hex_to_f64(f[1])
            rdd[i, 2] = _hex_to_f64(f[2])
            rdd[i, 3] = _hex_to_f64(f[3])
            rad[i] = _hex_to_f64(f[4])
            kap[i] = _hex_to_f64(f[5])
            if emit_mp_hex:
                mhs.append(f[6])
        roots_dd_list.append(rdd)
        radii_list.append(rad)
        kappa_list.append(kap)
        if mp_hex_list is not None:
            mp_hex_list.append(mhs)

    return roots_dd_list, radii_list, kappa_list, nreal_list, mp_hex_list


def solve_one_mpsolve_cli(coeffs_asc: Sequence[float], digits: int = 80) -> np.ndarray:
    """Fallback single-poly oracle invoking the `mpsolve` CLI with exact Fraction() dyadics."""
    mps_bin = shutil.which("mpsolve")
    if not mps_bin:
        raise FileNotFoundError("mpsolve CLI not found in PATH")
    deg = len(coeffs_asc) - 1
    body = ["Degree=" + str(deg) + ";", "Real;", "Rational;", "Monomial;"]
    for c in coeffs_asc:
        fr = Fraction(float(c))
        body.append(f"{fr.numerator}/{fr.denominator}")
    with tempfile.NamedTemporaryFile("w", suffix=".pol", delete=False) as tf:
        tf.write("\n".join(body) + "\n")
        pol_path = tf.name
    try:
        proc = subprocess.run(
            [mps_bin, "-as", "-Gi", f"-o{digits}", pol_path],
            capture_output=True, text=True, check=True,
        )
        roots = []
        for ln in proc.stdout.splitlines():
            ln = ln.strip().strip("()")
            if not ln or "," not in ln:
                continue
            re_s, im_s = ln.split(",", 1)
            re_hi = float(re_s.strip())
            im_hi = float(im_s.strip())
            roots.append([re_hi, 0.0, im_hi, 0.0])
        return np.asarray(roots, dtype=np.float64)
    finally:
        Path(pol_path).unlink(missing_ok=True)
