# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

r"""The parameter-estimation prior, evaluated over the parameters being loaded.

The standard PE prior is flat in detector-frame component masses, Euclidean in
luminosity distance and uniform-isotropic in the spins. A population is written in other
coordinates, so the prior density *over those coordinates* is the stated prior times the
Jacobian of the change of variables. Everything here returns the logarithm of that
density, up to a constant.
"""

import math
from collections.abc import Callable, Sequence

import numpy as np

from ..cosmology import Cosmology, get_cosmology
from ..errors import ConfigurationError
from ..parameters import Parameters as P
from ._config import DistancePrior, MassPrior, PriorConfig
from ._coordinates import (
    CARTESIAN_SPINS,
    check_spin_names,
    chirp_mass_jacobian,
    linear_names,
    LOG_MASSES,
    mass_pair,
    MassPair,
    names_of,
    SPINS,
)
from ._spins import (
    aligned_spin_prior,
    chi_effective_chi_p_prior,
    chi_effective_prior,
)


Getter = Callable[[str], np.ndarray | None]


def _need(get: Getter, name: str) -> np.ndarray:
    """A parameter the caller has already found among the names."""
    values = get(name)
    if values is None:
        raise ConfigurationError(f"'{name}' is not among the parameters")
    return values


def _redshift(get: Getter, cosmology: Cosmology, why: str) -> np.ndarray:
    """The redshift of every sample, from the redshift or the distance."""
    z = get(P.REDSHIFT)
    if z is not None:
        return z
    d_l = get(P.LUMINOSITY_DISTANCE)
    if d_l is not None:
        return cosmology.redshift(d_l)
    raise ConfigurationError(
        f"{why} needs the redshift, and neither '{P.REDSHIFT}' nor"
        f" '{P.LUMINOSITY_DISTANCE}' is among the parameters"
    )


def _flat_detector_components(
    pair: MassPair, get: Getter, cosmology: Cosmology
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    r""":math:`\log|\partial(m_1^{\rm det}, m_2^{\rm det})/\partial(\text{pair})|`, with
    the detector-frame primary, the mass ratio and, for a source-frame pair,
    :math:`\log(1+z)`.
    """
    log1pz = None
    if pair.frame == "source":
        log1pz = np.log1p(_redshift(get, cosmology, "a source-frame mass pair"))
    first, second = _need(get, pair.first), _need(get, pair.second)
    if pair.kind == "components":
        m1, q = first, second / first
        log_det = np.zeros_like(m1)
    elif pair.kind == "primary-ratio":
        m1, q = first, second
        log_det = np.log(m1)
    else:
        q = second
        jacobian = chirp_mass_jacobian(q)
        m1 = first * jacobian
        log_det = np.log(jacobian) + np.log(m1)
    if log1pz is not None:
        # Each source-frame component is scaled by 1+z on the way to the detector
        # frame, so every source-frame pair picks up (1+z)^2.
        log_det = log_det + 2.0 * log1pz
        m1 = m1 * np.exp(log1pz)
    return log_det, m1, q, log1pz


def _log_mass_prior(
    prior: MassPrior, get: Getter, names: tuple[str, ...], cosmology: Cosmology
) -> np.ndarray:
    pair = mass_pair(names)
    if pair is None:
        raise ConfigurationError(
            f"a mass prior of '{prior}' is configured and no mass is among the"
            " parameters"
        )
    log_det, m1_det, q, log1pz = _flat_detector_components(pair, get, cosmology)
    if prior == "flat-detector-components":
        return log_det
    if prior == "flat-source-components":
        if log1pz is None:
            log1pz = np.log1p(
                _redshift(get, cosmology, "a prior flat in the source frame")
            )
        return log_det - 2.0 * log1pz
    # Flat in the detector-frame chirp mass and mass ratio: over (m1, m2) in the
    # detector frame that is 1 / (J m1).
    return log_det - np.log(chirp_mass_jacobian(q)) - np.log(m1_det)


def _log_distance_prior(
    prior: DistancePrior, get: Getter, cosmology: Cosmology
) -> np.ndarray:
    z, d_l = get(P.REDSHIFT), get(P.LUMINOSITY_DISTANCE)
    if z is not None and d_l is not None:
        raise ConfigurationError(
            "the redshift and the luminosity distance are one coordinate written two"
            " ways; a prior density is over one of them"
        )
    with np.errstate(divide="ignore"):
        if prior == "euclidean":
            # p(d_L) ~ d_L^2, and over the redshift that is times dd_L/dz.
            if d_l is not None:
                return 2.0 * np.log(d_l)
            if z is not None:
                return 2.0 * np.log(cosmology.luminosity_distance(z)) + np.log(
                    cosmology.dDLdz(z)
                )
        # Uniform in comoving volume and source-frame time: dV_c/dz / (1+z) over the
        # redshift, and over the distance that is divided by dd_L/dz.
        elif z is not None:
            return cosmology.log_dVc_dz(z) - np.log1p(z)
        elif d_l is not None:
            z = cosmology.redshift(d_l)
            return cosmology.log_dVc_dz(z) - np.log1p(z) - np.log(cosmology.dDLdz(z))
    raise ConfigurationError(
        f"a distance prior of '{prior}' is configured and neither"
        f" '{P.REDSHIFT}' nor '{P.LUMINOSITY_DISTANCE}' is among the parameters"
    )


def _log_spin_prior(
    get: Getter, names: tuple[str, ...], n_samples: int, amax: float
) -> np.ndarray:
    r"""Uniform magnitudes and isotropic orientations, over whichever spin parameters
    are loaded: :math:`1/(2a_{\max})` per spin over :math:`(a, \cos\theta)`, the
    marginal over an aligned component alone, the conditional
    :math:`p(\chi_{\rm eff}\mid q)`, and nothing over a spin that is not loaded.
    """
    has_eff = check_spin_names(names)
    with np.errstate(divide="ignore"):
        if has_eff:
            pair = mass_pair(names)
            if pair is None:
                raise ConfigurationError(
                    f"the prior on '{P.EFFECTIVE_SPIN}' is conditional on the mass"
                    " ratio, and no mass pair is among the parameters"
                )
            first, second = _need(get, pair.first), _need(get, pair.second)
            q = second / first if pair.kind == "components" else second
            chi_eff = _need(get, P.EFFECTIVE_SPIN)
            if P.PRECESSING_SPIN in names:
                chi_p = _need(get, P.PRECESSING_SPIN)
                return np.log(chi_effective_chi_p_prior(chi_eff, chi_p, q, amax))
            return np.log(chi_effective_prior(chi_eff, q, amax))
        cartesian = sorted(set(names) & CARTESIAN_SPINS)
        if cartesian:
            raise ConfigurationError(
                "the component spin prior is stated over magnitudes and tilts, and"
                f" the parameters include the Cartesian components {cartesian}"
            )
        log_prior = np.zeros(n_samples)
        for spin in SPINS:
            has_magnitude = spin.magnitude in names
            has_tilt = spin.cos_tilt in names
            if has_magnitude and has_tilt:
                log_prior = log_prior - math.log(2.0 * amax)
            elif has_tilt:
                # cos(tilt) alone is uniform on [-1, 1]; the magnitude integrates out.
                log_prior = log_prior - math.log(2.0)
            elif has_magnitude:
                log_prior = log_prior - math.log(amax)
            elif spin.aligned in names:
                log_prior = log_prior + np.log(
                    aligned_spin_prior(_need(get, spin.aligned), amax)
                )
        return log_prior


def log_pe_prior(
    prior: PriorConfig,
    samples: np.ndarray,
    parameters: Sequence[str],
    *,
    column: Callable[[str], np.ndarray] | None = None,
) -> np.ndarray:
    r"""The log prior density of every sample over ``parameters``, by the route ``prior``
    names.

    Parameters
    ----------
    prior : PriorConfig
        Which route, and which priors along the named one.
    samples : numpy.ndarray
        ``(n_samples, n_parameters)``, in the order of ``parameters``.
    parameters : Sequence[str]
        The names of the columns of ``samples``.
    column : Callable[[str], numpy.ndarray] | None, optional
        Reads a column of the posterior table by name, row-aligned with ``samples``;
        needed by the ``column`` route only.

    Returns
    -------
    numpy.ndarray
        :math:`\log\pi` at every sample, ``(n_samples,)``, up to a constant. It is
        ``-inf`` where the prior has no support.

    Raises
    ------
    ConfigurationError
        If the route needs a parameter that is not loaded, or the parameters are ones
        the prior is not defined over.
    """
    names = names_of(parameters)
    samples = np.asarray(samples, dtype=np.float64)
    n_samples = samples.shape[0]
    if prior.column is not None:
        if column is None:
            raise ConfigurationError(
                f"the prior is the column '{prior.column}', and nothing was given to"
                " read a column with"
            )
        values = np.asarray(column(prior.column), dtype=np.float64)
        if prior.column_is_log:
            return values
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(values)
    if prior.flat:
        return np.zeros(n_samples)

    # A logarithmic mass is worked with as the mass, and the density carried back at
    # the end: over log m it is m times what it is over m.
    asked, names = names, linear_names(names)
    logged = [index for index, name in enumerate(asked) if name in LOG_MASSES]
    log_masses = samples[:, logged].sum(axis=1)
    if logged:
        samples = samples.copy()
        samples[:, logged] = np.exp(samples[:, logged])

    def get(name: str) -> np.ndarray | None:
        return samples[:, names.index(name)] if name in names else None

    cosmology = get_cosmology(prior.cosmology)
    log_prior = np.zeros(n_samples)
    if prior.distance is not None:
        log_prior = log_prior + _log_distance_prior(prior.distance, get, cosmology)
    if prior.mass is not None:
        log_prior = log_prior + _log_mass_prior(prior.mass, get, names, cosmology)
    if prior.spin is not None:
        log_prior = log_prior + _log_spin_prior(get, names, n_samples, prior.spin_amax)
    return log_prior + log_masses
