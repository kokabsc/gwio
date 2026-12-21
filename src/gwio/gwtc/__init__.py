# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Catalogues of event posteriors: configuration, loaders and what they return."""

from ._base import CatalogLoader as CatalogLoader
from ._config import (
    GWTC_DATASETS as GWTC_DATASETS,
    GWTC_EVENT_NAME_REGEX as GWTC_EVENT_NAME_REGEX,
    CatalogConfig as CatalogConfig,
    EventOverride as EventOverride,
    GWTCConfig as GWTCConfig,
)
from ._data import (
    Catalog as Catalog,
    EventPosterior as EventPosterior,
    StackedCatalog as StackedCatalog,
)
from ._gwtc import GWTCLoader as GWTCLoader
