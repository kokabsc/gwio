# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

r"""Flat :math:`\Lambda\mathrm{CDM}` distances in NumPy, by name.

A distance prior and a change between the source and detector frames need a cosmology,
and nothing else here does. This is the smallest one that serves: flat, radiation
neglected, tabulated once on a grid and interpolated, so that reading a catalogue costs
no dependency beyond NumPy. A configuration carries a cosmology's *name*, which is
writable to JSON; :func:`get_cosmology` turns it into the object.
"""

import functools
import math

import numpy as np

from .errors import ConfigurationError, InvalidDataError


#: The speed of light, in km/s.
SPEED_OF_LIGHT_KM_S = 299792.458


class Cosmology:
    r"""A flat :math:`\Lambda\mathrm{CDM}` cosmology, distances in Mpc.

    Parameters
    ----------
    H0 : float
        The Hubble constant, in km/s/Mpc.
    Om0 : float
        The matter density today; the dark-energy density is ``1 - Om0``.
    z_max : float, optional
        The largest redshift tabulated. A redshift beyond it is refused, not
        extrapolated.
    n_grid : int, optional
        How many points the table has, uniform in :math:`\log(1+z)`.
    """

    def __init__(
        self, H0: float, Om0: float, *, z_max: float = 100.0, n_grid: int = 20001
    ) -> None:
        if not (H0 > 0.0 and 0.0 < Om0 <= 1.0):
            raise ConfigurationError(
                f"a cosmology needs H0 > 0 and 0 < Om0 <= 1; got H0={H0}, Om0={Om0}"
            )
        self.H0 = float(H0)
        self.Om0 = float(Om0)
        self.z_max = float(z_max)
        self.hubble_distance = SPEED_OF_LIGHT_KM_S / self.H0
        # In u = log(1+z), dz = (1+z) du, so D_c = D_H * integral (1+z)/E du. The
        # integrand is smooth and the trapezoid rule on 2e4 points is good to ~1e-8.
        u = np.linspace(0.0, math.log1p(self.z_max), n_grid)
        z = np.expm1(u)
        integrand = (1.0 + z) / self.efunc(z)
        steps = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(u)
        self._u = u
        self._Dc = self.hubble_distance * np.concatenate([[0.0], np.cumsum(steps)])
        self._DL = self._Dc * (1.0 + z)

    def __repr__(self) -> str:
        return f"Cosmology(H0={self.H0}, Om0={self.Om0})"

    def _checked(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        bad = ~((z >= 0.0) & (z <= self.z_max))
        if bad.any():
            raise InvalidDataError(
                f"{int(bad.sum())} redshift(s) are outside [0, {self.z_max:g}] or not"
                " finite, where the cosmology is tabulated"
            )
        return z

    def efunc(self, z: np.ndarray) -> np.ndarray:
        r""":math:`E(z) = H(z)/H_0`."""
        z = np.asarray(z, dtype=np.float64)
        return np.sqrt(self.Om0 * (1.0 + z) ** 3 + (1.0 - self.Om0))

    def comoving_distance(self, z: np.ndarray) -> np.ndarray:
        r"""The comoving distance :math:`D_c(z)`, in Mpc."""
        z = self._checked(z)
        return np.interp(np.log1p(z), self._u, self._Dc)

    def luminosity_distance(self, z: np.ndarray) -> np.ndarray:
        r"""The luminosity distance :math:`D_L = (1+z) D_c`, in Mpc."""
        return (1.0 + np.asarray(z, dtype=np.float64)) * self.comoving_distance(z)

    def redshift(self, luminosity_distance: np.ndarray) -> np.ndarray:
        r"""The redshift at a luminosity distance in Mpc, :math:`D_L` being monotone."""
        d_l = np.asarray(luminosity_distance, dtype=np.float64)
        bad = ~((d_l >= 0.0) & (d_l <= self._DL[-1]))
        if bad.any():
            raise InvalidDataError(
                f"{int(bad.sum())} luminosity distance(s) are negative, not finite or"
                f" beyond z = {self.z_max:g}, where the cosmology is tabulated"
            )
        return np.expm1(np.interp(d_l, self._DL, self._u))

    def dDLdz(self, z: np.ndarray) -> np.ndarray:
        r""":math:`\mathrm{d}D_L/\mathrm{d}z = D_c + (1+z) D_H / E(z)`, in Mpc."""
        z = self._checked(z)
        return self.comoving_distance(z) + (
            1.0 + z
        ) * self.hubble_distance / self.efunc(z)

    def log_dVc_dz(self, z: np.ndarray) -> np.ndarray:
        r""":math:`\log(\mathrm{d}V_c/\mathrm{d}z)` over the whole sky, the volume in
        :math:`\mathrm{Gpc}^3`:
        :math:`\mathrm{d}V_c/\mathrm{d}z = 4\pi D_H D_c^2 / E(z)`.
        """
        z = self._checked(z)
        with np.errstate(divide="ignore"):
            return (
                math.log(4.0 * math.pi * self.hubble_distance)
                + 2.0 * np.log(self.comoving_distance(z))
                - np.log(self.efunc(z))
                - 9.0 * math.log(10.0)
            )


#: The cosmologies known by name: ``(H0 in km/s/Mpc, Om0)``. The Planck values are
#: astropy's, with radiation neglected.
_REGISTRY: dict[str, tuple[float, float]] = {
    "Planck13": (67.77, 0.30712),
    "Planck15": (67.74, 0.3075),
    "Planck18": (67.66, 0.30966),
}

#: The cosmology a configuration names when it names none: Planck 2015, which the
#: GWTC-2 and GWTC-3 releases and the LVK sensitivity campaigns use.
DEFAULT_COSMOLOGY = "Planck15"


def register_cosmology(name: str, *, H0: float, Om0: float) -> None:
    """Make a flat cosmology available to configurations under ``name``.

    Raises
    ------
    ConfigurationError
        If the name is taken by a different cosmology, or the values are not one.
    """
    Cosmology(H0, Om0, n_grid=3)  # validates the values
    values = (float(H0), float(Om0))
    if _REGISTRY.get(name, values) != values:
        raise ConfigurationError(
            f"cosmology '{name}' is already registered as H0, Om0 = {_REGISTRY[name]}"
        )
    _REGISTRY[name] = values


def available_cosmologies() -> tuple[str, ...]:
    """The names :func:`get_cosmology` knows."""
    return tuple(sorted(_REGISTRY))


def get_cosmology(name: str = DEFAULT_COSMOLOGY) -> Cosmology:
    """The cosmology registered under ``name``, tabulated once and handed out again.

    Raises
    ------
    ConfigurationError
        If no cosmology is registered under the name.
    """
    if name not in _REGISTRY:
        raise ConfigurationError(
            f"'{name}' is not a known cosmology; the choices are"
            f" {list(available_cosmologies())}"
        )
    return _build(name, *_REGISTRY[name])


@functools.cache
def _build(name: str, H0: float, Om0: float) -> Cosmology:
    return Cosmology(H0, Om0)
