# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

r"""Injections in the parameters asked for, and their draw density carried there.

A sensitivity campaign states source-frame component masses, the redshift and Cartesian
spins -- the *native* coordinates -- and the density it drew from over exactly those.
:func:`derive_injections` computes any other supported parameter from them and, when the
density is wanted, the logarithm of the factor that carries it onto the parameters asked
for.
"""

import functools
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from ..cosmology import Cosmology
from ..errors import ConfigurationError
from ..parameters import Parameters as P
from ._coordinates import (
    check_spin_names,
    chirp_mass_jacobian,
    DENSITY_NAMES,
    DISTANCE_NAMES,
    linear_names,
    LOG_MASSES,
    mass_pair,
    names_of,
    SPINS,
)
from ._spins import (
    aligned_spin_prior,
    chi_effective_chi_p_prior,
    chi_effective_prior,
)


#: The coordinates a campaign's draw density is stated over.
NATIVE_PARAMETERS: tuple[str, ...] = (
    P.PRIMARY_MASS_SOURCE,
    P.SECONDARY_MASS_SOURCE,
    P.REDSHIFT,
    *SPINS[0].cartesian,
    *SPINS[1].cartesian,
)


class DerivedInjections(NamedTuple):
    """What :func:`derive_injections` returns."""

    #: ``(n_injections, n_parameters)``, in the order asked for.
    samples: np.ndarray
    #: What is added to the native log draw density to have it over
    #: ``density_parameters``; ``None`` when the density was not asked for.
    log_jacobian: np.ndarray | None
    #: The parameters the carried density is over: those asked for that are masses,
    #: distances or spins. Any other is a plain column the density says nothing of.
    density_parameters: tuple[str, ...]
    #: Every assumption made on the way, in words.
    notes: tuple[str, ...]


def derive_injections(
    native: Callable[[str], np.ndarray],
    parameters: Sequence[str],
    *,
    cosmology: Cosmology,
    with_density: bool = True,
    spin_amax: float = 1.0,
) -> DerivedInjections:
    r"""The injections in ``parameters``, and the Jacobian that carries their density.

    The masses and the distance are changes of variables: detector-frame components
    divide the density by :math:`(1+z)^2`, the pair :math:`(m_1, q)` multiplies it by
    :math:`m_1`, the pair :math:`(\mathcal{M}, q)` by :math:`J(q)\,m_1`, and the
    luminosity distance divides it by :math:`\mathrm{d}d_L/\mathrm{d}z`.

    A logarithmic component mass, ``log_mass_1_source`` and its like, is the mass's
    logarithm, and multiplies the density by the mass.

    The spins are where an assumption enters, and each use of it is recorded in
    ``notes``. Magnitude and tilt are a change of variables from the Cartesian
    components, :math:`2\pi a^2` per spin with the azimuth integrated out. The
    aligned component, :math:`\chi_{\rm eff}` and the pair
    :math:`(\chi_{\rm eff}, \chi_p)` are marginals: the draws' spin
    density is taken to be uniform in magnitude up to ``spin_amax`` and isotropic,
    divided out, and replaced by the closed-form marginal. A spin that is not asked
    for at all is integrated out under the same assumption, so that a density over
    the masses and redshift alone is the marginal and not the joint.

    Parameters
    ----------
    native : Callable[[str], numpy.ndarray]
        Reads one column for every injection: a native coordinate by its
        :class:`~gwio.Parameters` name, or any other column by its own.
    parameters : Sequence[str]
        The parameters wanted, in order.
    cosmology : Cosmology
        What the luminosity distance is computed with.
    with_density : bool, optional
        Whether to compute ``log_jacobian``. Without it, only the columns the values
        themselves need are read.
    spin_amax : float, optional
        The largest magnitude the spins were drawn up to.

    Raises
    ------
    ConfigurationError
        If the masses are not a supported pair, both distance coordinates are asked
        for, or the spin parameters cannot sit beside one another.
    """
    asked = names_of(parameters)
    names = linear_names(asked)
    values: dict[str, np.ndarray] = {}
    notes: list[str] = []
    log_jacobian: np.ndarray | float = 0.0

    pair = mass_pair(names)
    if pair is not None:
        m1 = native(P.PRIMARY_MASS_SOURCE)
        m2 = native(P.SECONDARY_MASS_SOURCE)
        q = m2 / m1
        log1pz = 0.0 if pair.frame == "source" else np.log1p(native(P.REDSHIFT))
        scale = np.exp(log1pz)
        if pair.kind == "components":
            values[pair.first], values[pair.second] = m1 * scale, m2 * scale
            log_jacobian = log_jacobian - 2.0 * log1pz
        elif pair.kind == "primary-ratio":
            values[pair.first], values[pair.second] = m1 * scale, q
            log_jacobian = log_jacobian + np.log(m1) - log1pz
        else:
            jacobian = chirp_mass_jacobian(q)
            values[pair.first], values[pair.second] = m1 * scale / jacobian, q
            log_jacobian = log_jacobian + np.log(jacobian) + np.log(m1) - log1pz
    elif with_density:
        raise ConfigurationError(
            "a draw density is over the masses among other things, and no mass pair"
            " is among the parameters; ask for one, or load without `draw_prior`"
        )

    distances = [name for name in names if name in DISTANCE_NAMES]
    if len(distances) > 1:
        raise ConfigurationError(
            "the redshift and the luminosity distance are one coordinate written two"
            " ways; ask for one of them"
        )
    if with_density and not distances:
        raise ConfigurationError(
            "a draw density is over the redshift among other things, and neither"
            f" '{P.REDSHIFT}' nor '{P.LUMINOSITY_DISTANCE}' is among the parameters"
        )
    if P.LUMINOSITY_DISTANCE in names:
        z = native(P.REDSHIFT)
        values[P.LUMINOSITY_DISTANCE] = cosmology.luminosity_distance(z)
        log_jacobian = log_jacobian - np.log(cosmology.dDLdz(z))

    has_eff = check_spin_names(names)

    def spherical(spin_index: int) -> tuple[np.ndarray, np.ndarray]:
        """One spin's magnitude and the cosine of its tilt, off its components."""
        x, y, z_ = (native(name) for name in SPINS[spin_index].cartesian)
        a = np.sqrt(x * x + y * y + z_ * z_)
        with np.errstate(invalid="ignore", divide="ignore"):
            return a, z_ / a

    assumed = (
        "spins assumed drawn uniform in magnitude up to"
        f" spin_amax={spin_amax:g} and isotropic"
    )
    # The uniform-isotropic density over (a, cos tilt) of one spin.
    log_uniform_isotropic = -math.log(2.0 * spin_amax)
    with np.errstate(divide="ignore"):
        if has_eff:
            (a1, cos1), (a2, cos2) = spherical(0), spherical(1)
            q = native(P.SECONDARY_MASS_SOURCE) / native(P.PRIMARY_MASS_SOURCE)
            chi_eff = (a1 * cos1 + q * a2 * cos2) / (1.0 + q)
            values[P.EFFECTIVE_SPIN] = chi_eff
            has_p = P.PRECESSING_SPIN in names
            marginal = functools.partial(chi_effective_prior, chi_eff, q, spin_amax)
            if has_p:
                # The in-plane spins, the secondary's weighted as chi_p weights it.
                in_plane_1 = a1 * np.sqrt(np.clip(1.0 - cos1 * cos1, 0.0, None))
                in_plane_2 = a2 * np.sqrt(np.clip(1.0 - cos2 * cos2, 0.0, None))
                chi_p = np.maximum(
                    in_plane_1, q * (3.0 + 4.0 * q) / (4.0 + 3.0 * q) * in_plane_2
                )
                values[P.PRECESSING_SPIN] = chi_p
                marginal = functools.partial(
                    chi_effective_chi_p_prior, chi_eff, chi_p, q, spin_amax
                )
            if with_density:
                # Cartesian -> (a, cos tilt) for both spins, the uniform-isotropic
                # density divided out, and the closed-form marginal multiplied in.
                log_jacobian = (
                    log_jacobian
                    + 2.0 * (math.log(2.0 * math.pi) - log_uniform_isotropic)
                    + 2.0 * (np.log(a1) + np.log(a2))
                    + np.log(marginal())
                )
                notes.append(
                    f"'{P.EFFECTIVE_SPIN}' and '{P.PRECESSING_SPIN}' density is the"
                    f" marginal p(chi_eff, chi_p | q): {assumed}"
                    if has_p
                    else f"'{P.EFFECTIVE_SPIN}' density is the marginal"
                    f" p(chi_eff | q): {assumed}"
                )
        for index, spin in enumerate(SPINS):
            wanted_cartesian = [name for name in spin.cartesian if name in names]
            has_magnitude = spin.magnitude in names
            has_tilt = spin.cos_tilt in names
            has_aligned = spin.aligned in names
            if not (has_magnitude or has_tilt or has_aligned):
                if has_eff or not with_density:
                    continue
                if len(wanted_cartesian) == 3:
                    continue  # native: the density already stands over it
                if wanted_cartesian:
                    raise ConfigurationError(
                        f"a draw density over {wanted_cartesian} alone is a marginal"
                        " with no closed form here; ask for all three components of"
                        " the spin, or for its magnitude and tilt"
                    )
                # Not asked for: integrated out, the density over the Cartesian
                # components being 1 / (4 pi a^2 amax) under the assumption.
                a, _ = spherical(index)
                log_jacobian = (
                    log_jacobian + 2.0 * np.log(a) + math.log(4.0 * math.pi * spin_amax)
                )
                notes.append(f"spin {index + 1} integrated out: {assumed}")
                continue
            if wanted_cartesian:
                raise ConfigurationError(
                    f"{wanted_cartesian} and the magnitude, tilt or aligned component"
                    " of the same spin are one spin written two ways"
                )
            a, cos_tilt = spherical(index)
            if has_aligned:
                values[spin.aligned] = a * cos_tilt
                if with_density:
                    log_jacobian = (
                        log_jacobian
                        + 2.0 * np.log(a)
                        + math.log(2.0 * math.pi)
                        - log_uniform_isotropic
                        + np.log(aligned_spin_prior(a * cos_tilt, spin_amax))
                    )
                    notes.append(
                        f"'{spin.aligned}' density is the marginal of the aligned"
                        f" component: {assumed}"
                    )
                continue
            if has_magnitude:
                values[spin.magnitude] = a
            if has_tilt:
                values[spin.cos_tilt] = cos_tilt
            if not with_density:
                continue
            if has_magnitude and has_tilt:
                # Exact: only the azimuth is integrated, and a^2 is the Jacobian.
                log_jacobian = log_jacobian + 2.0 * np.log(a) + math.log(2.0 * math.pi)
            elif has_magnitude:
                log_jacobian = log_jacobian + 2.0 * np.log(a) + math.log(4.0 * math.pi)
                notes.append(
                    f"'{spin.cos_tilt}' integrated out: spins assumed drawn"
                    " isotropically"
                )
            else:
                log_jacobian = (
                    log_jacobian + 2.0 * np.log(a) + math.log(2.0 * math.pi * spin_amax)
                )
                notes.append(f"'{spin.magnitude}' integrated out: {assumed}")

    columns = [values[name] if name in values else native(name) for name in names]
    samples = np.stack([np.asarray(c, dtype=np.float64) for c in columns], axis=-1)
    logged = [index for index, name in enumerate(asked) if name in LOG_MASSES]
    if logged:
        with np.errstate(divide="ignore", invalid="ignore"):
            samples[:, logged] = np.log(samples[:, logged])
        # Over log m the density is m times what it is over m.
        log_jacobian = log_jacobian + samples[:, logged].sum(axis=1)
    if not with_density:
        return DerivedInjections(samples, None, (), tuple(notes))
    log_jacobian = np.broadcast_to(
        np.asarray(log_jacobian, dtype=np.float64), samples.shape[:1]
    ).copy()
    over = tuple(name for name in asked if name in DENSITY_NAMES)
    return DerivedInjections(samples, log_jacobian, over, tuple(notes))
