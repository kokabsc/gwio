# Installation

gwio supports **Python 3.11 and newer** and is installed with [uv][uv]. Its runtime
dependencies are `numpy`, `h5py` and `pydantic`, and nothing else: the tools that
test and document the package are development dependency groups, which an
installation does not include.

## Into a project

To use gwio from a project of your own that uv manages, add it as a dependency,
from its repository or from a checkout:

```bash
uv add git+ssh://git@github.com/kokabsc/gwio.git
```

```bash
uv add /path/to/gwio
```

Into an environment that is not a uv project, the `pip` interface does the same:

```bash
uv pip install /path/to/gwio
```

## From a checkout

Clone the repository, and let uv create the environment and install the package into
it:

```bash
git clone git@github.com:kokabsc/gwio.git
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

[uv]: https://docs.astral.sh/uv/
