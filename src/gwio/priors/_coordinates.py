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
DENSITY_NAMES: frozenset[str] = MASS_NAMES | DISTANCE_NAMES | SPIN_NAMES


def names_of(parameters: Sequence[str]) -> tuple[str, ...]:
    """The parameters as plain strings; a single string is refused."""
    if isinstance(parameters, str):
        raise ConfigurationError(
            f"parameters is a sequence of names, and '{parameters}' is one name"
        )
    return tuple(str(name) for name in parameters)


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

    Raises
    ------
    ConfigurationError
        For the precessing spin, whose induced density is not implemented, or for an
        effective spin beside the component spins it is a function of.
    """
    if P.PRECESSING_SPIN in names:
        raise ConfigurationError(
            f"the density isotropic spins induce on '{P.PRECESSING_SPIN}' is not"
            " implemented; state the prior through a `column`, or leave the"
            " parameter out"
        )
    has_eff = P.EFFECTIVE_SPIN in names
    if has_eff:
        components = sorted(set(names) & COMPONENT_SPINS)
        if components:
            raise ConfigurationError(
                f"'{P.EFFECTIVE_SPIN}' is a function of the component spins, so a"
                f" density is over it or over {components}, not both"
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
