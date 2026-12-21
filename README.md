# gwio

Extensible loaders for gravitational-wave injection campaigns and GWTC posterior
samples. A loader is a validated [Pydantic](https://docs.pydantic.dev) configuration,
writable to JSON, and a `load()` that returns NumPy arrays. Priors are handled when
the configuration says so and never otherwise.

```python
import gwio

injections = gwio.LVKInjectionLoader(
    file="o3_injections.hdf5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
    draw_prior={},
).load()

catalog = gwio.GWTCLoader(
    pattern="GWTC-3/*.h5",
    parameters=["mass_1_source", "mass_ratio", "redshift"],
    prior={"mass": "flat-detector-components", "distance": "euclidean"},
).load()

# or, from a JSON file of the same settings:
catalog = gwio.loader_from_json("catalog.json").load()
```

## Install

Python 3.11 and newer, with [uv](https://docs.astral.sh/uv/). The runtime
dependencies are `numpy`, `h5py` and `pydantic`.

```bash
uv sync
```

## Develop

```bash
uv run pytest
```

```bash
uv run ruff check
```

```bash
uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
```

## Documentation

Under [`docs/`](docs/index.md): [installation](docs/installation.md),
[getting started](docs/getting_started.md), [configuration](docs/configuration.md),
[priors](docs/priors.md), [extending the loaders](docs/extending.md), the
[design notes](docs/design.md) and the API reference.
