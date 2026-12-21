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
uv sync
```

`uv sync` creates `.venv`, installs gwio in editable mode with the versions pinned in
`uv.lock`, and adds the default `dev` group (pytest, ruff, ty and prek). Pick the interpreter
with `-p`:

```bash
uv sync -p 3.11
```

Run anything inside the environment with `uv run`:

```bash
uv run python -c "import gwio; print(gwio.__version__)"
```

## Dependency groups

The groups are [PEP 735](https://peps.python.org/pep-0735/) dependency groups. They
exist in a checkout only and are never installed with the package.

| Group | What it adds | Used for |
|---|---|---|
| `test` | `pytest` | running the test suite |
| `bench` | `test`, and `pytest-benchmark` | running the benchmarks |
| `dev` | `test`, `ruff`, `ty` and `prek` | development; `uv sync` includes it by default |
| `docs` | `sphinx`, `myst-parser`, the Read the Docs theme | building this site |

```bash
uv sync --no-default-groups              # the runtime dependencies alone
uv sync --no-default-groups --group test # what CI installs
uv sync --group docs                     # to build the documentation
```

## Running the tests

```bash
uv run pytest
```

The suite writes its own small synthetic files and touches no network.

## Building this site

```bash
uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
```

`-W` makes a warning, such as a reference that names nothing, an error.

[pypi]: https://pypi.org/project/gwio/
[uv]: https://docs.astral.sh/uv/
