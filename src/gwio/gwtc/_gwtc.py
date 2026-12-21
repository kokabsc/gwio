# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The loader of the GWTC parameter-estimation releases."""

from contextlib import AbstractContextManager

from ..loader import LoaderKind, register_loader
from ..tables import open_hdf5_table, Table
from ._base import CatalogLoader
from ._config import GWTCConfig


@register_loader(LoaderKind.GWTC)
class GWTCLoader(CatalogLoader[GWTCConfig]):
    """Loads GWTC posterior samples, one HDF5 file per event.

    An event's table is the compound ``posterior_samples`` dataset of a release, or a
    group of 1-D datasets, at the first of the configuration's ``datasets`` the file
    holds -- or at the event's own ``dataset`` override.
    """

    config_class = GWTCConfig

    def event_names(self) -> tuple[str, ...]:
        return tuple(self.config.event_files())

    def open_event(
        self, name: str, dataset: str | None
    ) -> AbstractContextManager[Table]:
        path = self.config.event_files()[name]
        return open_hdf5_table(path, dataset or self.config.datasets)
