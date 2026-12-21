# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The loader of the LVK sensitivity-estimate releases."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import ClassVar

import numpy as np

from ..errors import DataError, InvalidDataError
from ..loader import LoaderKind, register_loader
from ..parameters import Parameters as P
from ..tables import open_hdf5_table, Table
from ._base import Campaign, InjectionLoader
from ._config import LVKInjectionConfig
from ._detection import lvk_found_injections


#: A Julian year in seconds.
SECONDS_PER_YEAR = 365.25 * 86400.0

#: How the releases spell the native coordinates. O3 (LIGO-T2100113) writes
#: ``mass1_source`` and ``redshift`` where the O4a-era files write ``mass_1_source``
#: and ``z``; the spins are spelled one way everywhere.
LVK_COLUMNS: Mapping[str, str | tuple[str, ...]] = {
    P.PRIMARY_MASS_SOURCE: ("mass1_source", "mass_1_source"),
    P.SECONDARY_MASS_SOURCE: ("mass2_source", "mass_2_source"),
    P.REDSHIFT: ("redshift", "z"),
    P.PRIMARY_SPIN_X: "spin1x",
    P.PRIMARY_SPIN_Y: "spin1y",
    P.PRIMARY_SPIN_Z: "spin1z",
    P.SECONDARY_SPIN_X: "spin2x",
    P.SECONDARY_SPIN_Y: "spin2y",
    P.SECONDARY_SPIN_Z: "spin2z",
}

#: The three ways the releases state the draw density: one linear column (O3), one
#: joint log column (the O4a-era mixture), or seven log factors (O4a).
LVK_O3_DENSITY_COLUMN = "sampling_pdf"
LVK_MIXTURE_DENSITY_COLUMN = (
    "lnpdraw_mass1_source_mass2_source_redshift_"
    "spin1x_spin1y_spin1z_spin2x_spin2y_spin2z"
)
LVK_O4A_DENSITY_COLUMNS: tuple[str, ...] = (
    "lnpdraw_mass1_source",
    "lnpdraw_mass2_source_GIVEN_mass1_source",
    "lnpdraw_z",
    "lnpdraw_spin1_magnitude",
    "lnpdraw_spin2_magnitude",
    "lnpdraw_spin1_polar_angle",
    "lnpdraw_spin2_polar_angle",
)


def lvk_log_draw_density(table: Table) -> tuple[np.ndarray, str]:
    r"""The log draw density of an LVK release over the native coordinates, by
    whichever of the releases' three ways the file states it, and which that was.

    The O4a factors are over :math:`(m_1, m_2, z, a_i, \theta_i)`; they are carried
    onto the Cartesian spins, where the other two already are, by
    :math:`\log p(s_x, s_y, s_z) = \log p(a, \theta) - \log(2\pi\,a\,
    \sqrt{s_x^2 + s_y^2})` per spin, the azimuth being uniform.

    Raises
    ------
    DataError
        If the table states its density in none of the three ways.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        if LVK_O3_DENSITY_COLUMN in table:
            return np.log(table.read(LVK_O3_DENSITY_COLUMN)), LVK_O3_DENSITY_COLUMN
        if LVK_MIXTURE_DENSITY_COLUMN in table:
            return table.read(LVK_MIXTURE_DENSITY_COLUMN), LVK_MIXTURE_DENSITY_COLUMN
        if all(name in table for name in LVK_O4A_DENSITY_COLUMNS):
            log_density = sum(table.read(name) for name in LVK_O4A_DENSITY_COLUMNS)
            for i in (1, 2):
                x, y, z = (table.read(f"spin{i}{axis}") for axis in "xyz")
                log_density = log_density - np.log(
                    2.0 * np.pi * np.sqrt(x * x + y * y + z * z) * np.hypot(x, y)
                )
            return log_density, "the seven O4a 'lnpdraw_*' factors"
    raise DataError(
        f"{table.where} states its draw density in none of the ways the LVK releases"
        f" do: no '{LVK_O3_DENSITY_COLUMN}', no '{LVK_MIXTURE_DENSITY_COLUMN}', and"
        f" not all of {list(LVK_O4A_DENSITY_COLUMNS)}; name the column in"
        " `draw_prior.column`"
    )


@register_loader(LoaderKind.LVK_INJECTIONS)
class LVKInjectionLoader(InjectionLoader[LVKInjectionConfig]):
    """Loads an LVK sensitivity-estimate HDF5 file.

    Beyond the base pipeline it knows three things about the releases: how they
    spell the native coordinates (:data:`~gwio.injections.LVK_COLUMNS`), their rule for which
    injections were found when no ``snr_column`` is named
    (:func:`~gwio.injections.lvk_found_injections`), and the three ways they state the draw density
    when no ``draw_prior.column`` is named (:func:`~gwio.injections.lvk_log_draw_density`).
    """

    config_class = LVKInjectionConfig
    default_columns: ClassVar[Mapping[str, str | tuple[str, ...]]] = LVK_COLUMNS

    @contextmanager
    def open_campaign(self) -> Generator[Campaign, None, None]:
        config = self.config
        with open_hdf5_table(config.file, config.group) as table:
            total = config.total_generated
            if total is None:
                total = table.attrs.get(config.total_generated_attr)
                if total is None:
                    raise DataError(
                        f"{table.where} has no '{config.total_generated_attr}'"
                        " attribute, so the file does not say how many injections"
                        " were drawn; state it as `total_generated`"
                    )
            years = config.analysis_time_yr
            if years is None:
                name = next(
                    (a for a in config.analysis_time_attrs if a in table.attrs), None
                )
                if name is None:
                    raise DataError(
                        f"{table.where} has none of the attributes"
                        f" {list(config.analysis_time_attrs)}, so the file does not"
                        " say how long was observed; state it as `analysis_time_yr`"
                    )
                seconds = float(table.attrs[name])
                if not seconds > 0.0:
                    raise InvalidDataError(
                        f"'{name}' of {table.where} is {seconds}, not a positive"
                        " observing time; state it as `analysis_time_yr`"
                    )
                years = seconds / SECONDS_PER_YEAR
            yield Campaign(table, int(total), float(years))

    def found(self, table: Table) -> tuple[np.ndarray, str]:
        assert self.config.detection is not None
        return lvk_found_injections(table, self.config.detection)

    def native_log_draw_density(self, table: Table) -> tuple[np.ndarray, str]:
        prior = self.config.draw_prior
        assert prior is not None
        if prior.column is not None:
            return super().native_log_draw_density(table)
        log_density, stated = lvk_log_draw_density(table)
        weights = self.config.mixture_weights
        if weights is not None and prior.weights_column is None and weights in table:
            with np.errstate(divide="ignore", invalid="ignore"):
                log_density = log_density - np.log(table.read(weights))
            stated += f", divided by the mixture weights '{weights}'"
        return log_density, stated
