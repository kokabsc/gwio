<div align="center">
  <picture>
    <!-- Dark mode image -->
    <source srcset="https://raw.githubusercontent.com/kokabsc/gwio/main/docs/assets/gwio-logo-on-dark.svg" media="(prefers-color-scheme: dark)">
    <!-- Light mode image -->
    <source srcset="https://raw.githubusercontent.com/kokabsc/gwio/main/docs/assets/gwio-logo-on-light.svg" media="(prefers-color-scheme: light)">
    <!-- Fallback image -->
    <img src="https://raw.githubusercontent.com/kokabsc/gwio/main/docs/assets/gwio-logo-on-light.svg" alt="gwio logo" width="360">
  </picture>
</div>

<h2 align="center">
Extensible loaders for gravitational-wave injection campaigns and GWTC posterior samples
</h2>

<p align="center">
  <a href="https://gwio.readthedocs.io/en/latest/installation.html"><b>Installation</b></a> |
  <a href="https://gwio.readthedocs.io/"><b>Documentation</b></a> |
  <a href="https://gwio.readthedocs.io/en/latest/getting_started.html"><b>Getting started</b></a> |
  <a href="https://gwio.readthedocs.io/en/latest/configuration.html"><b>Configuration</b></a> |
  <a href="https://gwio.readthedocs.io/en/latest/extending.html"><b>Extending</b></a> |
  <a href="https://github.com/kokabsc/gwio#citing-gwio"><b>Citing gwio</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/github/license/kokabsc/gwio?logo=open-source-initiative&logoColor=white&color=blue" alt="License">
  <img src="https://img.shields.io/pypi/v/gwio" alt="PyPI Version">
  <a href="https://gwio.readthedocs.io/en/latest/?badge=latest">
    <img src="https://img.shields.io/readthedocs/gwio?logo=Read-the-Docs" alt="Documentation Status">
  </a>
  <a href="https://github.com/kokabsc/gwio/actions/workflows/ci.yml">
    <img src="https://github.com/kokabsc/gwio/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
</p>

## Overview

gwio reads the two kinds of data a **gravitational-wave population analysis** starts from: the injection campaigns that measure a search's sensitivity, and the posterior samples of the GWTC parameter-estimation releases. A loader is a validated **Pydantic** configuration, writable to JSON, and a `load()` that returns **NumPy** arrays, so the same settings can be kept beside a result and read by any framework.

Priors are handled when the configuration says so and never otherwise: the prior the samples were drawn under can be attached or divided out, and the draw density of an injection set is carried onto the parameters asked for. A new file format is a small subclass of an existing loader, and the runtime dependencies are `numpy`, `h5py` and `pydantic` alone.

## Contributing

Contributions are welcome. To contribute to gwio, see the [developer documentation](https://gwio.readthedocs.io/en/latest/development.html).

## Citing gwio

If you use gwio in your research, please cite the software:

```bibtex
@Misc{gwio2026github,
  author          = {{Qazalbash}, Meesum},
  title           = {{gwio}: Extensible loaders for gravitational-wave injection
                  campaigns and {GWTC} posterior samples},
  url             = {https://github.com/kokabsc/gwio},
  year            = 2026
}
```
