# SPDX-License-Identifier: MIT
"""Secondary independent mpmath oracle producer for 2-oracle consensus cross-checking."""

from __future__ import annotations

from fractions import Fraction
from typing import Sequence, Union

import mpmath as mp
import numpy as np


def _to_mp_exact(val: Union[float, complex, str]) -> Union[mp.mpf, mp.mpc]:
    if isinstance(val, str):
        if "," in val:
            a, b = val.split(",", 1)
            return mp.mpc(_to_mp_exact(a.strip()), _to_mp_exact(b.strip()))
        if "/" in val:
            p, q = val.split("/", 1)
            return mp.mpf(int(p)) / mp.mpf(int(q))
        return mp.mpf(val)
    if isinstance(val, complex):
        fr = Fraction(val.real)
        fi = Fraction(val.imag)
        return mp.mpc(mp.mpf(fr.numerator) / mp.mpf(fr.denominator),
                      mp.mpf(fi.numerator) / mp.mpf(fi.denominator))
    fr = Fraction(float(val))
    return mp.mpf(fr.numerator) / mp.mpf(fr.denominator)


def solve_one_mpmath(coeffs_asc: Sequence[Union[float, complex, str]], dps: int = 80) -> np.ndarray:
    """Compute DD106 ground-truth roots using independent mpmath.polyroots at `dps` decimal digits."""
    with mp.workdps(dps):
        c_desc = [_to_mp_exact(c) for c in reversed(coeffs_asc)]
        # Strip leading zeros
        while len(c_desc) > 1 and c_desc[0] == 0:
            c_desc.pop(0)
        roots = mp.polyroots(c_desc, maxsteps=500, extraprec=40)
        out = np.zeros((len(roots), 4), dtype=np.float64)
        for i, z in enumerate(roots):
            re_hi = float(z.real)
            re_lo = float(z.real - mp.mpf(re_hi))
            im_hi = float(z.imag)
            im_lo = float(z.imag - mp.mpf(im_hi))
            out[i] = [re_hi, re_lo, im_hi, im_lo]
        return out
