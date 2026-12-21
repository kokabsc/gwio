# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

r"""Which parameters are masses, distances and spins, and how they pair up.

Shared by the two places a density is moved between coordinates: the
parameter-estimation prior of a posterior and the draw density of an injection set.

A population names two mass coordinates. The six pairs handled are the components,
the primary with the mass ratio, and the chirp mass with the mass ratio, each in the
source frame and in the detector frame. Everything is done through
:math:`(m_1, q)`: for the pair :math:`(\mathcal{M}, q)`,
:math:`m_1 = \mathcal{M}\,J(q)` with :math:`J(q) = (1+q)^{1/5} q^{-3/5}`, and the
determinant of :math:`(m_1, m_2) \to (\mathcal{M}, q)` is :math:`J\,m_1`, that of
:math:`(m_1, m_2) \to (m_1, q)` is :math:`m_1`. Detector-frame masses are source-frame
ones times :math:`1+z`.

A component mass may be asked for as its logarithm, ``log_mass_1_source`` for
``mass_1_source``. Everything is worked out over the mass itself and carried over at the
end: the value is the logarithm, and a density gains the factor :math:`m`, since
:math:`\mathrm{d}m = m\,\mathrm{d}\log m`.
"""

from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np

from ..errors import ConfigurationError
from ..parameters import Parameters as P


class MassPair(NamedTuple):
    """One of the six mass pairs: its frame, its kind and its two parameter names."""

    frame: Literal["source", "detector"]
    kind: Literal["components", "primary-ratio", "chirp-ratio"]
    first: str
    second: str


_PAIRS: tuple[MassPair, ...] = (
    MassPair("source", "components", P.PRIMARY_MASS_SOURCE, P.SECONDARY_MASS_SOURCE),
    MassPair(
        "detector", "components", P.PRIMARY_MASS_DETECTED, P.SECONDARY_MASS_DETECTED
    ),
    MassPair("source", "primary-ratio", P.PRIMARY_MASS_SOURCE, P.MASS_RATIO),
    MassPair("detector", "primary-ratio", P.PRIMARY_MASS_DETECTED, P.MASS_RATIO),
    MassPair("source", "chirp-ratio", P.CHIRP_MASS_SOURCE, P.MASS_RATIO),
    MassPair("detector", "chirp-ratio", P.CHIRP_MASS_DETECTED, P.MASS_RATIO),
)

MASS_NAMES: frozenset[str] = frozenset(
    str(name) for pair in _PAIRS for name in (pair.first, pair.second)
)

#: A logarithmic mass, and the mass it is the natural logarithm of.
LOG_MASSES: dict[str, str] = {
    str(P.LOG_PRIMARY_MASS_SOURCE): str(P.PRIMARY_MASS_SOURCE),
    str(P.LOG_SECONDARY_MASS_SOURCE): str(P.SECONDARY_MASS_SOURCE),
    str(P.LOG_PRIMARY_MASS_DETECTED): str(P.PRIMARY_MASS_DETECTED),
    str(P.LOG_SECONDARY_MASS_DETECTED): str(P.SECONDARY_MASS_DETECTED),
}
DISTANCE_NAMES: frozenset[str] = frozenset({P.REDSHIFT, P.LUMINOSITY_DISTANCE})


class Spin(NamedTuple):
    """One spin's names: magnitude, cosine of the tilt, aligned component, Cartesian."""

    magnitude: str
    cos_tilt: str
    aligned: str
    cartesian: tuple[str, str, str]


SPINS: tuple[Spin, Spin] = (
    Spin(
        P.PRIMARY_SPIN_MAGNITUDE,
        P.COS_TILT_1,
        P.CHI_1,
        (P.PRIMARY_SPIN_X, P.PRIMARY_SPIN_Y, P.PRIMARY_SPIN_Z),
    ),
    Spin(
        P.SECONDARY_SPIN_MAGNITUDE,
        P.COS_TILT_2,
        P.CHI_2,
        (P.SECONDARY_SPIN_X, P.SECONDARY_SPIN_Y, P.SECONDARY_SPIN_Z),
    ),
)
CARTESIAN_SPINS: frozenset[str] = frozenset(
    str(name) for spin in SPINS for name in spin.cartesian
)
COMPONENT_SPINS: frozenset[str] = CARTESIAN_SPINS | frozenset(
    str(name) for spin in SPINS for name in spin[:3]
)
SPIN_NAMES: frozenset[str] = COMPONENT_SPINS | {P.EFFECTIVE_SPIN, P.PRECESSING_SPIN}

#: Every parameter a density is carried over: the rest are plain columns.
DENSITY_NAMES: frozenset[str] = (
    MASS_NAMES | frozenset(LOG_MASSES) | DISTANCE_NAMES | SPIN_NAMES
)


def names_of(parameters: Sequence[str]) -> tuple[str, ...]:
    """The parameters as plain strings; a single string is refused."""
    if isinstance(parameters, str):
        raise ConfigurationError(
            f"parameters is a sequence of names, and '{parameters}' is one name"
        )
    return tuple(str(name) for name in parameters)


def linear_names(parameters: Sequence[str]) -> tuple[str, ...]:
    """The parameters with every logarithmic mass replaced by the mass itself.

    Raises
    ------
    ConfigurationError
        If a mass is asked for both as itself and as its logarithm.
    """
    names = names_of(parameters)
    linear = tuple(LOG_MASSES.get(name, name) for name in names)
    for name in names:
        if name in LOG_MASSES and LOG_MASSES[name] in names:
            raise ConfigurationError(
                f"'{name}' is the logarithm of '{LOG_MASSES[name]}', so the"
                " parameters name one mass twice; ask for one of them"
            )
    return linear


def mass_pair(parameters: Sequence[str]) -> MassPair | None:
    """Which mass pair is among ``parameters``, or ``None`` if no mass is.

    Raises
    ------
    ConfigurationError
        If the masses named are not one of the six pairs.
    """
    present = frozenset(names_of(parameters)) & MASS_NAMES
    if not present:
        return None
    for pair in _PAIRS:
        if present == {pair.first, pair.second}:
            return pair
    known = [f"({pair.first}, {pair.second})" for pair in _PAIRS]
    raise ConfigurationError(
        f"the masses among the parameters are {sorted(present)}, and a density is"
        f" only defined over one of the pairs {known}"
    )


def chirp_mass_jacobian(q: np.ndarray) -> np.ndarray:
    r""":math:`J(q) = \partial m_1/\partial\mathcal{M}` at fixed :math:`q`."""
    return (1.0 + q) ** 0.2 / q**0.6


def check_spin_names(names: tuple[str, ...]) -> bool:
    """Whether the effective spin is among ``names``, refusing what cannot be done.

    The precessing spin is allowed beside the effective spin only: the density
    isotropic spins induce is known in closed form for the pair, and not for
    :math:`\\chi_p` alone.

    Raises
    ------
    ConfigurationError
        For the precessing spin without the effective spin, or for either beside the
        component spins they are functions of.
    """
    has_eff = P.EFFECTIVE_SPIN in names
    if P.PRECESSING_SPIN in names and not has_eff:
        raise ConfigurationError(
            f"the density isotropic spins induce on '{P.PRECESSING_SPIN}' is"
            f" implemented jointly with '{P.EFFECTIVE_SPIN}' only; ask for both, state"
            " the prior through a `column`, or leave the parameter out"
        )
    if has_eff:
        effective = [
            str(name) for name in (P.EFFECTIVE_SPIN, P.PRECESSING_SPIN) if name in names
        ]
        components = sorted(set(names) & COMPONENT_SPINS)
        if components:
            raise ConfigurationError(
                f"{effective} are functions of the component spins, so a density is"
                f" over them or over {components}, not both"
            )
    for spin in SPINS:
        if spin.aligned in names and (
            spin.magnitude in names or spin.cos_tilt in names
        ):
            raise ConfigurationError(
                f"'{spin.aligned}' is '{spin.magnitude}' times '{spin.cos_tilt}', so"
                " a density is over it or over them, not both"
            )
    return has_eff
