<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/kokabsc/gwio/main/docs/assets/gwio-logo-on-dark.svg">
    <img alt="gwio" src="https://raw.githubusercontent.com/kokabsc/gwio/main/docs/assets/gwio-logo-on-light.svg" width="360">
  </picture>
</p>

# gwio

Extensible loaders for gravitational-wave injection campaigns and GWTC posterior
samples. A loader is a validated [Pydantic](https://docs.pydantic.dev) configuration,
writable to JSON, and a `load()` that returns NumPy arrays. Priors are handled when
the configuration says so and never otherwise.

## Install

Python 3.11 and newer, from [PyPI](https://pypi.org/project/gwio/). The runtime
dependencies are `numpy`, `h5py` and `pydantic`.

```bash
pip install gwio
```

or, in a project managed by [uv](https://docs.astral.sh/uv/):

```bash
uv add gwio
```

More in the [installation page](https://gwio.readthedocs.io/en/latest/installation.html).

## Usage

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
catalog = gwio.GWTCLoader.from_json("catalog.json").load()
```

## Documentation

The documentation is at [gwio.readthedocs.io](https://gwio.readthedocs.io/en/latest/):

- [Installation](https://gwio.readthedocs.io/en/latest/installation.html)
- [Getting started](https://gwio.readthedocs.io/en/latest/getting_started.html)
- [Configuration](https://gwio.readthedocs.io/en/latest/configuration.html)
- [Priors](https://gwio.readthedocs.io/en/latest/priors.html)
- [Extending the loaders](https://gwio.readthedocs.io/en/latest/extending.html)
- [Design notes](https://gwio.readthedocs.io/en/latest/design.html)
- [API reference](https://gwio.readthedocs.io/en/latest/api/loaders.html)

## Contributing

Clone the [repository](https://github.com/kokabsc/gwio), run `uv sync` in the
checkout, then `make test`. The make targets, hooks, type checking, benchmarks,
building the documentation and releasing are covered in the
[developer documentation](https://gwio.readthedocs.io/en/latest/development.html).

## Citation

If gwio is used in work that is published, cite the software, with the version that
was used:

```bibtex
@software{gwio,
  author  = {Qazalbash, Meesum},
  title   = {gwio: Extensible loaders for gravitational-wave injection campaigns
             and GWTC posterior samples},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/kokabsc/gwio}
}
```

## License

[Apache-2.0](https://github.com/kokabsc/gwio/blob/main/LICENSE).
