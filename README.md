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

## Develop

In a checkout, uv creates the environment and installs gwio into it with the
development tools:

```bash
uv sync
```

The [`makefile`](https://github.com/kokabsc/gwio/blob/main/makefile) wraps the usual
commands; `make` alone lists them.

```bash
make test
```

```bash
make typecheck
```

```bash
make hooks
```

```bash
make docs
```

`make bench` runs the benchmarks under [`benchmarks/`](https://github.com/kokabsc/gwio/tree/main/benchmarks). On every pull
request, CI times them against the base branch, in interleaved rounds on one runner,
and posts the comparison as a comment.

`make hooks` runs the [prek](https://prek.j178.dev) hooks of [`prek.toml`](https://github.com/kokabsc/gwio/blob/main/prek.toml)
on every file: ruff, [ty](https://docs.astral.sh/ty/), docformatter, codespell and the
rest. To run them on each commit:

```bash
uv run prek install
```

### Releasing

A release is a tag. Set `version` in [`pyproject.toml`](https://github.com/kokabsc/gwio/blob/main/pyproject.toml) to the new
number, update the changelog, and merge that to `main`. Then tag the merged commit
and push the tag:

```bash
git tag v0.1.0
git push origin v0.1.0
```

The push starts [`release.yml`](https://github.com/kokabsc/gwio/blob/main/.github/workflows/release.yml), which builds the
distributions and uploads them to PyPI. It stops before building if the tag, without
its `v`, is not the version in `pyproject.toml`.

The workflow stores no PyPI token: it uses
[trusted publishing](https://docs.pypi.org/trusted-publishers/). For that, the `gwio`
project on PyPI must list this repository, the workflow `release.yml` and the
environment `pypi` as a trusted publisher, and the repository must have an
environment named `pypi`.

## Documentation

Under [`docs/`](https://github.com/kokabsc/gwio/blob/main/docs/index.md): [installation](https://github.com/kokabsc/gwio/blob/main/docs/installation.md),
[getting started](https://github.com/kokabsc/gwio/blob/main/docs/getting_started.md), [configuration](https://github.com/kokabsc/gwio/blob/main/docs/configuration.md),
[priors](https://github.com/kokabsc/gwio/blob/main/docs/priors.md), [extending the loaders](https://github.com/kokabsc/gwio/blob/main/docs/extending.md), the
[design notes](https://github.com/kokabsc/gwio/blob/main/docs/design.md) and the API reference.
