# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Small synthetic files in the layouts the loaders read.

For trying the package, for its documentation's examples and for its tests, none of
which should need a download. The numbers are drawn from simple known densities -- which
is what makes them useful to test against -- and are not astrophysical.
"""

import os
from pathlib import Path
from typing import Literal

import h5py
import numpy as np

from .cosmology import DEFAULT_COSMOLOGY, get_cosmology
from .injections import SECONDS_PER_YEAR
from .priors import chirp_mass_jacobian


#: The box the synthetic injections are drawn in: source-frame masses in solar
#: masses with ``m_min <= m2 <= m1 <= m_max``, and redshift.
INJECTION_MASS_RANGE = (5.0, 100.0)
INJECTION_REDSHIFT_RANGE = (0.01, 1.5)


def _isotropic_spins(
    rng: np.random.Generator, n: int, amax: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Magnitude, cos tilt and Cartesian components of ``n`` uniform-isotropic spins."""
    a = rng.uniform(0.0, amax, n)
    cos_tilt = rng.uniform(-1.0, 1.0, n)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    in_plane = a * np.sqrt(1.0 - cos_tilt**2)
    return a, cos_tilt, in_plane * np.cos(phi), in_plane * np.sin(phi), a * cos_tilt


def write_lvk_injections(
    path: str | os.PathLike[str],
    n: int = 2000,
    *,
    seed: int = 0,
    spin_amax: float = 1.0,
    analysis_time_yr: float = 1.0,
    layout: Literal["o3", "mixture"] = "o3",
) -> Path:
    r"""Write a synthetic sensitivity-estimate file in an LVK layout.

    The injections are drawn uniformly in :math:`m_1`, uniformly in
    :math:`m_2 \le m_1`, uniformly in redshift and uniform-isotropically in the
    spins, and the density of exactly that draw is written beside them -- so the
    file's draw density is correct, and integrals against it can be checked. A toy
    signal-to-noise ratio decides the inverse false-alarm rates.

    Parameters
    ----------
    path : str | os.PathLike[str]
        Where to write.
    n : int, optional
        How many injections; all are written, and ``total_generated`` is ``n``.
    seed : int, optional
        The seed of the draw.
    spin_amax : float, optional
        The largest spin magnitude drawn.
    analysis_time_yr : float, optional
        The observing time stated, in years.
    layout : {"o3", "mixture"}, optional
        ``"o3"`` is a group ``injections`` of 1-D datasets with a linear
        ``sampling_pdf`` and the campaign's numbers as the group's attributes.
        ``"mixture"`` is a compound dataset ``events`` with the joint ``lnpdraw_*``
        column, a ``weights`` column of ones, and the numbers on the file's root.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    rng = np.random.default_rng(seed)
    m_min, m_max = INJECTION_MASS_RANGE
    z_min, z_max = INJECTION_REDSHIFT_RANGE
    m1 = rng.uniform(m_min, m_max, n)
    m2 = rng.uniform(m_min, m1)
    z = rng.uniform(z_min, z_max, n)
    a1, _, s1x, s1y, s1z = _isotropic_spins(rng, n, spin_amax)
    a2, _, s2x, s2y, s2z = _isotropic_spins(rng, n, spin_amax)
    log_pdf = (
        -np.log(m_max - m_min)
        - np.log(m1 - m_min)
        - np.log(z_max - z_min)
        - np.log(4.0 * np.pi * spin_amax * a1**2)
        - np.log(4.0 * np.pi * spin_amax * a2**2)
    )
    q = m2 / m1
    chirp_mass_det = m1 * (1.0 + z) / chirp_mass_jacobian(q)
    d_l = get_cosmology(DEFAULT_COSMOLOGY).luminosity_distance(z)
    optimal_snr = 9.0 * (chirp_mass_det / 30.0) ** (5.0 / 6.0) * (3000.0 / d_l)
    observed_snr = optimal_snr + rng.normal(0.0, 1.0, n)
    columns = {
        "mass1_source": m1,
        "mass2_source": m2,
        "redshift": z,
        "spin1x": s1x,
        "spin1y": s1y,
        "spin1z": s1z,
        "spin2x": s2x,
        "spin2y": s2y,
        "spin2z": s2z,
        "optimal_snr_net": optimal_snr,
        "ifar_gstlal": 10.0 ** np.clip(observed_snr - 9.0, -20.0, 20.0),
        "ifar_pycbc_bbh": 10.0
        ** np.clip(observed_snr - 9.5 + rng.normal(0.0, 0.3, n), -20.0, 20.0),
    }
    attrs = {
        "total_generated": n,
        "analysis_time_s": analysis_time_yr * SECONDS_PER_YEAR,
    }
    path = Path(path)
    with h5py.File(path, "w") as file:
        if layout == "o3":
            columns["sampling_pdf"] = np.exp(log_pdf)
            group = file.create_group("injections")
            for name, values in columns.items():
                group.create_dataset(name, data=values)
            group.attrs.update(attrs)
        elif layout == "mixture":
            columns[
                "lnpdraw_mass1_source_mass2_source_redshift_"
                "spin1x_spin1y_spin1z_spin2x_spin2y_spin2z"
            ] = log_pdf
            columns["weights"] = np.ones(n)
            table = np.empty(n, dtype=[(name, "f8") for name in columns])
            for name, values in columns.items():
                table[name] = values
            file.create_dataset("events", data=table)
            file.attrs.update(attrs)
        else:
            raise ValueError(f"layout is 'o3' or 'mixture'; got '{layout}'")
    return path


def write_gwtc_event(
    path: str | os.PathLike[str],
    n: int = 1000,
    *,
    seed: int = 0,
    dataset: str = "C01:Mixed/posterior_samples",
    layout: Literal["compound", "group"] = "compound",
    spin_amax: float = 1.0,
) -> Path:
    r"""Write a synthetic single-event file in the layout of a GWTC PE release.

    The "posterior" is a draw from the standard parameter-estimation prior itself:
    flat in detector-frame component masses on :math:`20 \le m_2 \le m_1 \le 80`,
    :math:`p(d_L) \propto d_L^2` on :math:`[500, 4000]` Mpc, and uniform-isotropic
    spins. Samples that *are* the prior are what a prior evaluation can be checked
    against. The table carries the columns a release does -- both mass frames, the
    mass ratio, the chirp masses, the distance and the redshift, the spin magnitudes
    and tilts, ``chi_eff``, ``chi_p`` -- and a ``log_prior`` column of the density over
    :math:`(m_1^{\rm det}, m_2^{\rm det}, d_L)`.

    Parameters
    ----------
    path : str | os.PathLike[str]
        Where to write.
    n : int, optional
        How many samples.
    seed : int, optional
        The seed of the draw.
    dataset : str, optional
        Where in the file the table is put.
    layout : {"compound", "group"}, optional
        One compound dataset, as the releases write, or a group of 1-D datasets.
    spin_amax : float, optional
        The largest spin magnitude drawn.

    Returns
    -------
    pathlib.Path
        ``path``.
    """
    rng = np.random.default_rng(seed)
    m1 = rng.uniform(20.0, 80.0, n)
    m2 = rng.uniform(20.0, 80.0, n)
    m1, m2 = np.maximum(m1, m2), np.minimum(m1, m2)
    d_l = (rng.uniform(500.0**3, 4000.0**3, n)) ** (1.0 / 3.0)
    z = get_cosmology(DEFAULT_COSMOLOGY).redshift(d_l)
    a1, cos1, *_ = _isotropic_spins(rng, n, spin_amax)
    a2, cos2, *_ = _isotropic_spins(rng, n, spin_amax)
    q = m2 / m1
    chirp_mass = m1 / chirp_mass_jacobian(q)
    columns = {
        "mass_1": m1,
        "mass_2": m2,
        "mass_1_source": m1 / (1.0 + z),
        "mass_2_source": m2 / (1.0 + z),
        "mass_ratio": q,
        "chirp_mass": chirp_mass,
        "chirp_mass_source": chirp_mass / (1.0 + z),
        "luminosity_distance": d_l,
        "redshift": z,
        "a_1": a1,
        "a_2": a2,
        "cos_tilt_1": cos1,
        "cos_tilt_2": cos2,
        "chi_eff": (a1 * cos1 + q * a2 * cos2) / (1.0 + q),
        "chi_p": np.maximum(
            a1 * np.sqrt(1.0 - cos1**2),
            q * (3.0 + 4.0 * q) / (4.0 + 3.0 * q) * a2 * np.sqrt(1.0 - cos2**2),
        ),
        "log_prior": 2.0 * np.log(d_l),
    }
    path = Path(path)
    with h5py.File(path, "w") as file:
        if layout == "compound":
            table = np.empty(n, dtype=[(name, "f8") for name in columns])
            for name, values in columns.items():
                table[name] = values
            file.create_dataset(dataset, data=table)
        elif layout == "group":
            group = file.create_group(dataset)
            for name, values in columns.items():
                group.create_dataset(name, data=values)
        else:
            raise ValueError(f"layout is 'compound' or 'group'; got '{layout}'")
    return path
