# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0
#
# The chi_eff prior is adapted from GWFlex and GWKokab, which took it from gwpopulation
# (Copyright (c) 2021 Colm Talbot, MIT) and effective-spin-priors (T. Callister).

r"""The densities that uniform, isotropic component spins induce on derived spins.

A parameter-estimation run draws spin magnitudes uniformly on :math:`[0, a_{\max}]`
and orientations isotropically, and so do the sensitivity campaigns. The aligned
component :math:`\chi_i = a_i\cos\theta_i` and the effective spin
:math:`\chi_{\rm eff}` are not invertible functions of those spins, so the density
induced on them is a marginal and has to be written in closed form. Both functions
return a density, not its logarithm, that is zero outside the support.
"""

import numpy as np

from ._dilog import dilog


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
