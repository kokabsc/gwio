# GWIO

```{image} assets/gwio-logo-on-light.svg
:alt: GWIO
:class: gwio-logo
```

Extensible loaders for gravitational-wave injection campaigns and GWTC posterior
samples.

GWIO reads the two datasets a population analysis starts from, the
parameter-estimation samples of a catalogue of events and the injections of a
sensitivity campaign, into plain [NumPy](https://numpy.org) arrays. A loader is a
validated [Pydantic](https://docs.pydantic.dev) configuration, which can be written
to JSON and read back, and a `load()` that does the reading. Priors are handled when
the configuration says so and never otherwise.

```python
import gwio
from gwio.synthetic import write_gwtc_event, write_lvk_injections

write_lvk_injections("injections.hdf5")  # small synthetic stand-ins for the
write_gwtc_event("GW150914.h5")  # released files

injections = gwio.LVKInjectionLoader(
    file="injections.hdf5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
).load()

catalog = gwio.GWTCLoader(
    files=["GW150914.h5"],
    parameters=["mass_1_source", "mass_ratio", "redshift"],
).load()

print(injections.samples.shape, catalog["GW150914"].samples.shape)
```

## Where to start

- [Installation](installation.md): from [PyPI](https://pypi.org/project/gwio/), on Python
  3.11 and newer.
- [Getting started](getting_started.md): loading an injection campaign and a
  catalogue, and what comes back.
- [Configuration](configuration.md): the Pydantic models, JSON files, and what each
  setting does.
- [Priors](priors.md): what a configured prior is, exactly, and what is done with it.
- [Extending the loaders](extending.md): the architecture, a custom injection loader,
  a custom catalogue loader, and registering them.
- [Design notes](design.md): why the package is laid out as it is.
- [Development](development.md): working on GWIO itself, from the tests and the hooks
  to a release.
- The API Reference, the last group of the navigation: one page a module, the
  docstrings as they are written.

## The pieces

| Piece | What it is |
|---|---|
| [Loaders and the registry](api/loaders.md) | `Loader`, `LoaderConfig`, and the registry that names loaders. |
| [Injections](api/injections.md) | `LVKInjectionLoader` and the base every injection loader shares; `InjectionSet`, what they return. |
| [GWTC catalogues](api/gwtc.md) | `GWTCLoader` and the base every catalogue loader shares; `EventPosterior` and `Catalog`. |
| [Priors](api/priors.md) | `PriorConfig`, and the densities moved between coordinates. |
| [Tables](api/tables.md) | Named columns, however a file stores them. |
| [Cosmology](api/cosmology.md) | The flat cosmologies a distance prior is computed with. |
| [Parameters](api/parameters.md) | The names the package can derive or write a prior over. |
| [Errors](api/errors.md) | What is raised, and when. |
| [Synthetic data](api/synthetic.md) | Small files in the released layouts, for trying things and for tests. |

```{toctree}
:hidden:

installation
getting_started
configuration
priors
extending
design
development
```

```{toctree}
:hidden:
:caption: API Reference

api/loaders
api/injections
api/gwtc
api/priors
api/tables
api/cosmology
api/parameters
api/errors
api/synthetic
```
