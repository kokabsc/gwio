# Loaders and the registry

The base classes every loader and configuration derives from, and the registry a loader is asked for by name through. All of it is importable from `gwio`.

```{eval-rst}
.. currentmodule:: gwio

.. autoclass:: Loader

.. autoclass:: LoaderConfig

.. autoclass:: LoaderKind
   :members:
   :undoc-members:

.. autofunction:: register_loader

.. autofunction:: loader_from_json

.. autofunction:: loader_from_config

.. autofunction:: available_loaders

.. autofunction:: get_loader_class

.. autofunction:: read_json

```
