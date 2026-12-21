# Injections

Injection campaigns: the loaders, their configuration and what they return. The classes are importable from `gwio`; the release-specific helpers and constants from `gwio.injections`.

```{eval-rst}
.. currentmodule:: gwio

.. autoclass:: LVKInjectionLoader

.. autoclass:: LVKInjectionConfig

.. autoclass:: InjectionLoader

.. autoclass:: InjectionConfig

.. autoclass:: DetectionConfig

.. autoclass:: DrawPriorConfig

.. autoclass:: InjectionSet

.. autoclass:: Campaign

```

```{eval-rst}
.. currentmodule:: gwio.injections

.. autofunction:: found_injections

.. autofunction:: lvk_found_injections

.. autofunction:: ifar_columns

.. autofunction:: lvk_log_draw_density

.. autodata:: LVK_COLUMNS

.. autodata:: LVK_GROUPS

.. autodata:: LVK_ANALYSIS_TIME_ATTRS

.. autodata:: SECONDS_PER_YEAR

```
