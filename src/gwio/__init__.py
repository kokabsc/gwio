# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Loaders for gravitational-wave injection campaigns and GWTC posterior samples.

Everything a user needs is importable from here. A loader is a validated
configuration (a ``pydantic`` model, writable to JSON) and a ``load()`` that returns
NumPy arrays::

    import gwio

    injections = gwio.LVKInjectionLoader(
        file="o3_injections.hdf5",
        parameters=["mass_1_source", "mass_ratio", "redshift"],
    ).load()

    catalog = gwio.loader_from_json("catalog.json").load()
"""

from importlib.metadata import PackageNotFoundError, version as _version

from . import cosmology as cosmology, priors as priors
from .config import LoaderConfig as LoaderConfig, read_json as read_json
from .errors import (
    ConfigurationError as ConfigurationError,
    DataError as DataError,
    GWIOError as GWIOError,
    InvalidDataError as InvalidDataError,
    MissingColumnError as MissingColumnError,
)
from .gwtc import (
    Catalog as Catalog,
    CatalogConfig as CatalogConfig,
    CatalogLoader as CatalogLoader,
    EventLoader as EventLoader,
    EventOverride as EventOverride,
    EventPosterior as EventPosterior,
    GWTCConfig as GWTCConfig,
    GWTCEventConfig as GWTCEventConfig,
    GWTCEventLoader as GWTCEventLoader,
    GWTCLoader as GWTCLoader,
    PosteriorConfig as PosteriorConfig,
    StackedCatalog as StackedCatalog,
)
from .injections import (
    Campaign as Campaign,
    DetectionConfig as DetectionConfig,
    DrawPriorConfig as DrawPriorConfig,
    InjectionConfig as InjectionConfig,
    InjectionLoader as InjectionLoader,
    InjectionSet as InjectionSet,
    LVKInjectionConfig as LVKInjectionConfig,
    LVKInjectionLoader as LVKInjectionLoader,
)
from .loader import (
    available_loaders as available_loaders,
    get_loader_class as get_loader_class,
    Loader as Loader,
    loader_from_config as loader_from_config,
    loader_from_json as loader_from_json,
    LoaderKind as LoaderKind,
    register_loader as register_loader,
)
from .parameters import Parameters as Parameters
from .priors import PriorConfig as PriorConfig
from .tables import (
    hdf5_table as hdf5_table,
    open_hdf5_table as open_hdf5_table,
    Table as Table,
)


try:
    __version__ = _version("gwio")
except PackageNotFoundError:  # a source tree that was never installed
    __version__ = "0.0.0+unknown"
