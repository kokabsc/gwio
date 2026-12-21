# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Injection campaigns: configuration, loaders and what they return."""

from ._base import Campaign as Campaign, InjectionLoader as InjectionLoader
from ._config import (
    LVK_ANALYSIS_TIME_ATTRS as LVK_ANALYSIS_TIME_ATTRS,
    LVK_GROUPS as LVK_GROUPS,
    DetectionConfig as DetectionConfig,
    DrawPriorConfig as DrawPriorConfig,
    InjectionConfig as InjectionConfig,
    LVKInjectionConfig as LVKInjectionConfig,
)
from ._data import InjectionSet as InjectionSet
from ._detection import (
    found_injections as found_injections,
    ifar_columns as ifar_columns,
    lvk_found_injections as lvk_found_injections,
)
from ._lvk import (
    LVK_COLUMNS as LVK_COLUMNS,
    SECONDS_PER_YEAR as SECONDS_PER_YEAR,
    LVKInjectionLoader as LVKInjectionLoader,
    lvk_log_draw_density as lvk_log_draw_density,
)
