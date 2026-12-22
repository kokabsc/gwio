# Installation

gwio supports **Python 3.11 and newer** and is published on [PyPI][pypi]. Its runtime
dependencies are `numpy`, `h5py` and `pydantic`, and nothing else: the tools that
test and document the package are development dependency groups, which an
installation does not include.

## From PyPI

With `pip`, into the environment that is active:

```bash
pip install gwio
```

With [uv][uv], as a dependency of a project it manages:

```bash
uv add gwio
```

or into an environment that is not a uv project:

```bash
uv pip install gwio
```

To check what was installed:

```bash
python -c "import gwio; print(gwio.__version__)"
```

## The development version

What is on the repository's main branch and not yet released:

```bash
pip install git+https://github.com/kokabsc/gwio.git
```

## From a checkout

To work on gwio itself, clone the repository, and let [uv][uv] create the environment
and install the package into it:

```bash
git clone https://github.com/kokabsc/gwio.git
cd gwio
uv sync --group test
```

`uv sync` creates `.venv`, installs gwio in editable mode with the versions pinned in
`uv.lock`, and adds the default `dev` group (ruff, ty and prek) and the `test` group (pytest). Pick the
interpreter with `-p`:

```bash
uv sync --group test -p 3.11
```

Run anything inside the environment with `uv run`:

```bash
uv run python -c "import gwio; print(gwio.__version__)"
```

The tests, the hooks, the benchmarks and the build of this site are on the
[Development](development.md) page.

[pypi]: https://pypi.org/project/gwio/
[uv]: https://docs.astral.sh/uv/
