# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0
#
# The chi_eff prior is adapted from GWFlex and GWKokab, which took it from gwpopulation
# (Copyright (c) 2021 Colm Talbot, MIT) and effective-spin-priors (T. Callister). The
# joint (chi_eff, chi_p) prior is Iwaya et al.'s (arXiv:2312.08453), adapted from the
# same two packages.
#
# Copyright (c) 2021 Colm Talbot
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

r"""The densities that uniform, isotropic component spins induce on derived spins.

A parameter-estimation run draws spin magnitudes uniformly on :math:`[0, a_{\max}]`
and orientations isotropically, and so do the sensitivity campaigns. The aligned
component :math:`\chi_i = a_i\cos\theta_i`, the effective spin
:math:`\chi_{\rm eff}` and the precessing spin :math:`\chi_p` are not invertible
functions of those spins, so the density induced on them is a marginal and has to be
written in closed form. Every function returns a density, not its logarithm, that is zero
outside the support.
"""

import numpy as np

from ._dilog import dilog, dilog_complex


def aligned_spin_prior(chi: np.ndarray, amax: float = 1.0) -> np.ndarray:
    r"""The density of one aligned spin component under uniform, isotropic spins.

    .. math::

        p(\chi) = \frac{1}{2 a_{\max}} \log\frac{a_{\max}}{|\chi|},
        \qquad |\chi| < a_{\max}.

    Parameters
    ----------
    chi : numpy.ndarray
        The aligned component, :math:`a\cos\theta`.
    amax : float, optional
        The largest magnitude the spins were drawn up to.
    """
    chi = np.abs(np.asarray(chi, dtype=np.float64))
    with np.errstate(all="ignore"):
        density = np.log(amax / chi) / (2.0 * amax)
    return np.where(chi < amax, density, 0.0)


def chi_effective_prior(
    chi_eff: np.ndarray, q: np.ndarray, amax: float = 1.0
) -> np.ndarray:
    r"""The conditional prior :math:`p(\chi_{\rm eff} \mid q)` under uniform, isotropic
    component spins.

    Callister's closed form (`arXiv:2104.09508 <https://arxiv.org/abs/2104.09508>`__)
    as ``gwpopulation`` refactored it: the branching depends only on whether the two
    aligned components may have opposite signs at this :math:`\chi_{\rm eff}`, and the
    terms that diverge on the boundaries of the pieces are regularised by hand.

    Parameters
    ----------
    chi_eff : numpy.ndarray
        The effective spin.
    q : numpy.ndarray
        The mass ratio :math:`m_2/m_1 \in (0, 1]`, broadcastable to ``chi_eff``.
    amax : float, optional
        The largest magnitude the spins were drawn up to.
    """
    chi_eff = np.abs(np.asarray(chi_eff, dtype=np.float64))
    q = np.asarray(q, dtype=np.float64)
    max_primary = amax / (1 + q)
    max_secondary = q * amax / (1 + q)
    max_difference = amax * (1 - q) / (1 + q)
    # The pieces are applied consecutively, so the lower bounds are implicit.
    opposite_signs_allowed = chi_eff < max_difference
    same_sign_required = chi_eff < amax
    with np.errstate(all="ignore"):
        secondary_ratio = max_secondary / chi_eff
        primary_ratio = max_primary / chi_eff
        log_ratio = np.log(np.abs(1 - secondary_ratio) / (1 + secondary_ratio))
        log_difference = np.log(np.abs(1 / secondary_ratio**2 - 1))
        li2_difference = np.nan_to_num(dilog(-secondary_ratio) - dilog(secondary_ratio))
        # Where the secondary alone can just reach this effective spin the two
        # logarithms diverge together and cancel to -2 log 2.
        logarithms = np.where(
            secondary_ratio == 1.0,
            -2.0 * np.log(2.0),
            -log_difference + log_ratio / secondary_ratio,
        )
        lower = (4 - np.log(q**2) + logarithms + li2_difference / secondary_ratio) / (
            4 * max_primary
        )
        primary_term = np.log(np.abs(1 / primary_ratio - 1) + (primary_ratio == 1))
        secondary_term = np.log(
            np.abs(1 / secondary_ratio - 1) + (secondary_ratio == 1)
        )
        upper = (
            2 * (amax - chi_eff)
            + max_difference * np.log(q)
            + (chi_eff - max_secondary) * secondary_term
            + (chi_eff - max_primary) * primary_term
            + chi_eff * np.log(primary_ratio) * (primary_term - np.log(q))
            + chi_eff * (dilog(1 - primary_ratio) - dilog(secondary_ratio))
        ) / (4 * max_primary * max_secondary)
        # At exactly zero the lower piece is zero over zero, with a finite limit.
        at_zero = (4 - np.log(q**2)) / (4 * max_primary)
        density = np.select(
            [opposite_signs_allowed, same_sign_required], [lower, upper], 0.0
        )
        density = np.where(chi_eff == 0.0, at_zero, density)
    return np.where(np.isfinite(density) & (density > 0.0), density, 0.0)


def _g(x, alpha, beta):
    r"""The complex primitive ``_G`` takes the imaginary part of.

    Three branches, by where :math:`\beta` sits relative to the branch cut of the
    dilogarithm, selected after all three are evaluated; the point :math:`x = \beta = 0`
    is handled apart.
    """
    cond1 = np.abs(beta) < 1
    cond2 = (beta == 1) & (alpha <= 0)
    x_ = np.where((x == 0) & (beta == 0), 0.01, x)
    ret = np.nan_to_num(
        np.where(
            cond1,
            np.log(x_ - beta * 1j)
            * np.log((alpha - x_ + 1j) / (alpha + 1j - beta * 1j))
            + dilog_complex((x_ - beta * 1j) / (alpha + 1j - beta * 1j)),
            np.where(
                cond2,
                0.5 * (np.log(x_ - alpha - 1j)) ** 2
                + dilog_complex(-alpha / (x_ - alpha - 1j)),
                np.log(alpha + 1j - beta * 1j) * np.log(alpha - x_ + 1j)
                - dilog_complex((alpha - x_ + 1j) / (alpha + 1j - beta * 1j)),
            ),
        )
    )
    return np.where((x == 0) & (beta == 0), 0, ret)


def _G(x, alpha, beta):
    """The dilogarithmic kernel of ``_F``, valid for non-negative ``x``; a negative
    argument is reflected and the sign restored.
    """
    pre = np.where(x >= 0, 1, -1)
    alpha = np.where(x >= 0, alpha, -alpha)
    x = np.where(x >= 0, x, -x)
    g1 = _g(x, alpha, beta)
    g2 = _g(x, alpha, -beta)
    g3 = -_g(0, alpha, beta)
    g4 = -_g(0, alpha, -beta)
    return pre * np.imag(g1 + g2 + g3 + g4)


def _F(x, a, b, c, d):
    """The antiderivative the four integrals are differences of."""
    return _G(x / b, a / b, c / b) + np.log(b**2 / d**2) * (
        np.arctan((x - a) / b) + np.arctan(a / b)
    )


def _I1(chieff, chip, q):
    """The region bounded by the precessing spin of the primary."""
    x1max = np.minimum(
        np.sqrt(q**2 - ((4 + 3 * q) / (3 + 4 * q)) ** 2 * chip**2),
        (1 + q) * chieff + np.sqrt(1 - chip**2),
    )
    x1min = np.maximum(
        -np.sqrt(q**2 - ((4 + 3 * q) / (3 + 4 * q)) ** 2 * chip**2),
        (1 + q) * chieff - np.sqrt(1 - chip**2),
    )
    cond1 = chip > 0
    cond2 = q >= (4 + 3 * q) * chip / (3 + 4 * q)
    cond3 = x1max >= x1min
    Fterm = _F(x1max, (1 + q) * chieff, chip, (4 + 3 * q) / (3 + 4 * q) * chip, q) - _F(
        x1min, (1 + q) * chieff, chip, (4 + 3 * q) / (3 + 4 * q) * chip, q
    )
    return np.where(cond1 & cond2 & cond3, (1 + q) / (8 * q) * Fterm, 0)


def _I2(chieff, chip, q):
    """The region bounded by the primary spin magnitude alone."""
    x2max = np.minimum(q, (1 + q) * chieff + np.sqrt(1 - chip**2))
    x2min = np.maximum(-q, (1 + q) * chieff - np.sqrt(1 - chip**2))
    cond1 = chip > 0
    cond2 = chip < 1
    cond3 = x2max >= x2min
    Fterm = _F(x2max, (1 + q) * chieff, chip, 0, q) - _F(
        x2min, (1 + q) * chieff, chip, 0, q
    )
    return np.where(cond1 & cond2 & cond3, -(1 + q) / (8 * q) * Fterm, 0)


def _I3(chieff, chip, q):
    """The region bounded by the precessing spin of the secondary."""
    x3max = np.minimum(
        np.sqrt(1 - chip**2),
        (1 + q) * chieff + np.sqrt(q**2 - ((4 + 3 * q) / (3 + 4 * q)) ** 2 * chip**2),
    )
    x3min = np.maximum(
        -np.sqrt(1 - chip**2),
        (1 + q) * chieff - np.sqrt(q**2 - ((4 + 3 * q) / (3 + 4 * q)) ** 2 * chip**2),
    )
    cond1 = chip > 0
    cond2 = q >= (4 + 3 * q) * chip / (3 + 4 * q)
    cond3 = x3max > x3min
    Fterm = _F(x3max, (1 + q) * chieff, (4 + 3 * q) / (3 + 4 * q) * chip, chip, 1) - _F(
        x3min, (1 + q) * chieff, (4 + 3 * q) / (3 + 4 * q) * chip, chip, 1
    )
    return np.where(
        cond1 & cond2 & cond3, (1 + q) / (8 * q) * (4 + 3 * q) / (3 + 4 * q) * Fterm, 0
    )


def _I4(chieff, chip, q):
    """The region bounded by the secondary spin magnitude alone."""
    x4max = np.minimum(
        1,
        (1 + q) * chieff + np.sqrt(q**2 - ((4 + 3 * q) / (3 + 4 * q)) ** 2 * chip**2),
    )
    x4min = np.maximum(
        -1,
        (1 + q) * chieff - np.sqrt(q**2 - ((4 + 3 * q) / (3 + 4 * q)) ** 2 * chip**2),
    )
    cond1 = chip > 0
    cond2 = q >= (4 + 3 * q) * chip / (3 + 4 * q)
    cond3 = x4max > x4min
    Fterm = _F(x4max, (1 + q) * chieff, (4 + 3 * q) / (3 + 4 * q) * chip, 0, 1) - _F(
        x4min, (1 + q) * chieff, (4 + 3 * q) / (3 + 4 * q) * chip, 0, 1
    )
    return np.where(
        cond1 & cond2 & cond3, -(1 + q) / (8 * q) * (4 + 3 * q) / (3 + 4 * q) * Fterm, 0
    )


def chi_effective_chi_p_prior(
    chi_eff: np.ndarray, chi_p: np.ndarray, q: np.ndarray, amax: float = 1.0
) -> np.ndarray:
    r"""The joint conditional prior :math:`p(\chi_{\rm eff}, \chi_p \mid q)` under
    uniform, isotropic component spins.

    Iwaya et al.'s closed form: the sum of four integrals over the regions of the
    component-spin space, each region bounded by one of the two magnitudes or one of the
    two in-plane spins, evaluated as differences of a dilogarithmic antiderivative. With
    :math:`\chi_p = \max(a_1 \sin\theta_1,\; q\,\tfrac{3+4q}{4+3q}\, a_2 \sin\theta_2)`,
    which is the convention the regions are cut by.

    Parameters
    ----------
    chi_eff : numpy.ndarray
        Effective spin :math:`\chi_{\rm eff}`.
    chi_p : numpy.ndarray
        Precessing spin :math:`\chi_p`.
    q : numpy.ndarray
        Mass ratio :math:`q = m_2 / m_1 \in (0, 1]`.
    amax : float, optional
        The largest magnitude the spins were drawn up to. Defaults to one.

    Returns
    -------
    numpy.ndarray
        The density, zero where either spin lies outside what the draws can reach.
    """
    chi_eff = np.asarray(chi_eff, dtype=float) / amax
    chi_p = np.asarray(chi_p, dtype=float) / amax
    q = np.asarray(q, dtype=float)
    with np.errstate(all="ignore"):
        density = (
            _I1(chi_eff, chi_p, q)
            + _I2(chi_eff, chi_p, q)
            + _I3(chi_eff, chi_p, q)
            + _I4(chi_eff, chi_p, q)
        ) / amax**2
    # On the boundary between two regions the four pieces cancel to a rounding error of
    # zero, and a rounding error below zero is not a density; outside the support they
    # are zero or fail to be finite, and either is zero.
    return np.where(np.isfinite(density) & (density > 0.0), density, 0.0)
