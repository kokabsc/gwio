# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

r"""The dilogarithm in NumPy alone: its real part on the real line, and the function over
the complex plane.

The prior uniform, isotropic spins induce on :math:`\chi_{\rm eff}` is written with
:math:`\mathrm{Li}_2`, and that is the one special function the package needs; SciPy
would be a dependency for the sake of it. Every real argument is carried into :math:`[0,
1/2]` by the standard functional equations, where the defining series converges to
machine precision in sixty terms.
"""

import math

import numpy as np


_ZETA2 = math.pi**2 / 6.0
_TERMS = 60


def _series(x: np.ndarray) -> np.ndarray:
    r""":math:`\sum_{k \ge 1} x^k / k^2`, for :math:`|x| \le 1/2`."""
    total = np.zeros_like(x)
    for k in range(_TERMS, 0, -1):
        total = x * (1.0 / k**2 + total)
    return total


def _unit(x: np.ndarray) -> np.ndarray:
    r""":math:`\mathrm{Li}_2(x)` for :math:`-1 \le x < 1`."""
    # Landen: Li2(x) = -Li2(x / (x - 1)) - log(1 - x)^2 / 2, and x / (x - 1) is in
    # (0, 1/2] for x in [-1, 0).
    negative = np.clip(x, -1.0, 0.0)
    landen = -_series(negative / (negative - 1.0)) - 0.5 * np.log1p(-negative) ** 2
    small = _series(np.clip(x, 0.0, 0.5))
    # Euler: Li2(x) = zeta(2) - log(x) log(1 - x) - Li2(1 - x).
    upper = np.clip(x, 0.5, np.nextafter(1.0, 0.0))
    euler = _ZETA2 - np.log(upper) * np.log1p(-upper) - _series(1.0 - upper)
    return np.where(x < 0.0, landen, np.where(x <= 0.5, small, euler))


def dilog(x: np.ndarray) -> np.ndarray:
    r""":math:`\operatorname{Re}\,\mathrm{Li}_2(x)` for real ``x``, elementwise.

    For :math:`x \le 1` the dilogarithm is real and this is it; for :math:`x > 1` it has
    an imaginary part, :math:`-\pi \log x`, which is dropped. ``nan`` is returned for
    ``nan``.
    """
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(all="ignore"):
        below = np.minimum(x, -1.0)
        # Inversion: Li2(x) = -zeta(2) - log(-x)^2 / 2 - Li2(1 / x), for x < -1.
        far_negative = -_ZETA2 - 0.5 * np.log(-below) ** 2 - _unit(1.0 / below)
        inside = _unit(np.clip(x, -1.0, np.nextafter(1.0, 0.0)))
        # Euler again, with |1 - x| under the logarithm: 1 - x is in [-1, 0).
        near = np.clip(x, np.nextafter(1.0, 2.0), 2.0)
        just_above = _ZETA2 - np.log(near) * np.log(near - 1.0) - _unit(1.0 - near)
        # Inversion: Re Li2(x) = pi^2 / 3 - log(x)^2 / 2 - Li2(1 / x), for x > 1.
        above = np.maximum(x, 2.0)
        far_positive = 2.0 * _ZETA2 - 0.5 * np.log(above) ** 2 - _unit(1.0 / above)
        result = np.select(
            [x < -1.0, x < 1.0, x == 1.0, x <= 2.0, x > 2.0],
            [far_negative, inside, _ZETA2, just_above, far_positive],
            default=np.nan,
        )
    return result


def _bernoulli_coefficients(terms: int) -> tuple[float, ...]:
    r""":math:`B_{2k} / (2k+1)!` for :math:`k = 1, \dots,` ``terms``."""
    from fractions import Fraction

    bernoulli = [Fraction(1)]
    for m in range(1, 2 * terms + 1):
        total = sum(
            (Fraction(math.comb(m + 1, j)) * bernoulli[j] for j in range(m)),
            Fraction(0),
        )
        bernoulli.append(-total / (m + 1))
    return tuple(
        float(bernoulli[2 * k] / math.factorial(2 * k + 1)) for k in range(1, terms + 1)
    )


# |u| is at most 1.26 after the mappings, against a radius of convergence of 2 pi.
_BERNOULLI = _bernoulli_coefficients(12)


def dilog_complex(z: np.ndarray) -> np.ndarray:
    r""":math:`\mathrm{Li}_2(z)` for complex ``z``, elementwise, on the principal branch.

    The cut is the real axis above one, where the value is the limit from the side the
    sign of the imaginary zero names, as ``numpy.log`` has it. Every argument is carried
    by inversion or reflection to where :math:`u = -\log(1 - z)` is small, and there

    .. math::

        \mathrm{Li}_2(z) = u - \frac{u^2}{4}
            + \sum_{k \ge 1} \frac{B_{2k}}{(2k+1)!}\,u^{2k+1},

    which converges to machine precision in the twelve terms kept.
    """
    z = np.asarray(z, dtype=np.complex128)
    real, norm = z.real, z.real**2 + z.imag**2
    with np.errstate(all="ignore"):
        inside = (real <= 0.5) & (norm <= 1.0)
        reflect = (real > 0.5) & (norm <= 2.0 * real)
        # Reflection, Li2(z) = -Li2(1 - z) + zeta(2) - log(z) log(1 - z), near one,
        # and inversion, Li2(z) = -Li2(1/z) - zeta(2) - log(-z)^2 / 2, far out. One
        # logarithm gives u and a second the remainder, whichever case applies.
        u = -np.log(np.where(inside, 1.0 - z, np.where(reflect, z, 1.0 - 1.0 / z)))
        other = np.log(np.where(reflect, 1.0 - z, -z))
        rest = np.where(
            inside,
            0.0,
            np.where(reflect, u * other + _ZETA2, -0.5 * other * other - _ZETA2),
        )
        u2 = u * u
        total = np.zeros_like(u)
        for coefficient in reversed(_BERNOULLI):
            total = u2 * (coefficient + total)
        series = u * (1.0 + total) - 0.25 * u2
        result = np.where(inside, series, rest - series)
    result = np.where(z == 1.0, _ZETA2, result)
    return np.where(z == 0.0, 0.0, result)
