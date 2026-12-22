# Development

How to work on GWIO itself: the environment, the tests, the hooks, the benchmarks,
this site, and how a release is made. Everything here is run from a checkout of the
[repository][repo].

## Setting up

Clone the repository, and let [uv][uv] create the environment and install the
package into it:

```bash
git clone https://github.com/kokabsc/gwio.git
cd gwio
uv sync --group test
```

`uv sync` creates `.venv`, installs GWIO in editable mode with the versions pinned in
`uv.lock`, and adds the `dev` group, which uv includes by default (ruff, ty and prek),
and the `test` group, which is pytest. Pick the interpreter with `-p`; GWIO supports Python 3.11 and newer:

```bash
uv sync --group test -p 3.11
```

Run anything inside the environment with `uv run`:

```bash
uv run python -c "import gwio; print(gwio.__version__)"
```

### Dependency groups

The tools that test and document the package are
[PEP 735](https://peps.python.org/pep-0735/) dependency groups of `pyproject.toml`.
They exist in a checkout only and are never installed with the package.

| Group | What it adds | Used for |
|---|---|---|
| `test` | `pytest` | running the test suite |
| `bench` | `test`, and `pytest-benchmark` | running the benchmarks |
| `dev` | `ruff`, `ty` and `prek` | development; `uv sync` includes it by default |
| `docs` | `sphinx`, `myst-parser`, `sphinx-autobuild`, `sphinx-copybutton`, `sphinx-design` and the Read the Docs theme | building this site |

```bash
uv sync --no-default-groups              # the runtime dependencies alone
uv sync --no-default-groups --group test # what CI installs for the tests
uv sync --group docs                     # dev, and what builds the documentation
uv sync --group test                     # dev, and what runs the tests
```

## The make targets

The `makefile` wraps the usual commands, each of which is a `uv` command that can be
run by hand as well. `make` alone lists the targets.

| Target | What it does |
|---|---|
| `make help` | Lists the targets; the default. |
| `make install` | `uv sync --locked` with the groups of `GROUP`, which is `dev,docs,test` unless set, as in `make install GROUP=dev,docs,bench`. |
| `make uninstall` | Removes GWIO from the environment. |
| `make test` | Runs the test suite with pytest. |
| `make bench` | Adds the `bench` group to the environment and runs the benchmarks. |
| `make lint` | `ruff check` and `ruff format --check`. |
| `make typecheck` | `ty check`. |
| `make hooks` | Runs every prek hook on every file. |
| `make docs` | Builds this site into `docs/_build/html`, with a warning as an error. |
| `make docs-serve` | Builds this site, serves it locally and rebuilds it when a page changes. |
| `make build` | Builds the sdist and the wheel into `dist/`. |
| `make clean` | Removes `dist`, `docs/_build`, the pytest and ruff caches and every `__pycache__`. |
| `make cache_clean` | Clears uv's cache. |

## Tests

```bash
make test
```

or, to pass pytest its own arguments:

```bash
uv run pytest tests/test_priors.py -k chi_eff
```

The suite writes its own small synthetic files with `gwio.synthetic`, into pytest's
temporary directories, and touches no network: no released file is downloaded. The
fixtures that write them are in `tests/conftest.py`. pytest is configured in
`pyproject.toml`, where a warning raised during a test is an error.

The tests are under `tests/`, one module for each part of the package:

| Module | What it tests |
|---|---|
| `test_config.py` | Pydantic validation and JSON configuration. |
| `test_injections.py` | The injection loaders, on small synthetic campaigns. |
| `test_gwtc.py` | The GWTC loaders, on small synthetic event files. |
| `test_priors.py` | Prior evaluation: closed forms, Jacobians, and Monte Carlo checks. |
| `test_cosmology.py` | The cosmologies and their registry. |
| `test_tables.py` | Tables of named columns, and reading them from HDF5. |
| `test_extensibility.py` | That a new loader is a subclass and a decorator, and nothing else is edited. |
| `test_docs.py` | That the examples of this site run. |

### The examples of the documentation

`tests/test_docs.py` executes every block of a page of `docs/` that is fenced as
`python`: in order, in one namespace per page, and in an empty working directory. An
example in the documentation must therefore run as it is written, creating any file
it reads, which is what `gwio.synthetic` is for. A block that is illustration and
not meant to run is written as a `{code-block} python` directive, which is
highlighted the same and is not executed.

```bash
uv run pytest tests/test_docs.py
```

## Hooks and style

Formatting, linting and type checking are [prek][prek] hooks, configured in
`prek.toml`. prek runs pre-commit hooks, and comes with the `dev` group. To run every
hook on every file:

```bash
make hooks
```

To have them run on each commit, on the files of that commit:

```bash
uv run prek install
```

That installs a `pre-commit` and a `commit-msg` hook into the clone; the second runs
codespell on the commit message.

| Hook | What it does |
|---|---|
| `ruff-check`, `ruff-format` | [ruff][ruff] lints, sorts the imports and formats the Python, with the settings of `ruff.toml`; what it can fix it fixes. |
| `ty` | [ty][ty] checks the types of `src/gwio`, with the settings of `ty.toml`. |
| `docformatter` | Wraps docstrings at 88 columns, numpydoc style. |
| `codespell` | Checks the spelling of files, file names and the commit message. |
| `markdownlint` | Lints the Markdown. |
| `tombi-format`, `tombi-lint` | Format and lint the TOML, with the settings of `tombi.toml`. |
| `yamlfmt`, `check-yaml` | Format and check the YAML. |
| `gitleaks` | Looks for secrets. |
| `check-dependabot`, `check-github-workflows`, `check-readthedocs` | Validate `.github/dependabot.yml`, the workflows and `.readthedocs.yaml` against their schemas. |
| `validate-pyproject` | Validates `pyproject.toml`. |
| the `pre-commit-hooks` | Trailing whitespace, the final newline, line endings, merge-conflict markers, symlinks, large files, case conflicts, debug statements, new submodules, and test files named `test_*.py`. |
| `text-unicode-replacement-char` | Refuses the Unicode replacement character. |
| `no-bracket-links`, `no-http`, `no-repeated-whitespace` | This repository's own: a link whose text is wrapped in a second pair of brackets, a URL that is not HTTPS in Markdown or YAML, and repeated spaces in other text files. |

Several hooks rewrite the files they check. When one does, the run fails; stage what
it changed and run it again.

`yamlfmt` is built from source the first time it runs, which needs [Go](https://go.dev).

The linter and the type checker can also be run without prek:

```bash
make lint
```

```bash
make typecheck
```

`make lint` checks and changes nothing: it is `ruff check` and
`ruff format --check`.

## Benchmarks

```bash
make bench
```

The benchmarks are under `benchmarks/` and use
[pytest-benchmark](https://pytest-benchmark.readthedocs.io). They time what a user
waits for, on synthetic files written once a session and never timed:

| Module | What it times |
|---|---|
| `test_bench_injections.py` | Loading an injection campaign of 200,000 injections: alone, with the draw density, with a spin marginalised, and in the mixture layout. |
| `test_bench_gwtc.py` | Loading a catalogue of 8 events of 20,000 samples: alone, thinned, with the prior attached, with the prior resampled; and stacking it. |
| `test_bench_priors.py` | The prior densities and the cosmology, away from any file. |

`make bench` runs `benchmarks/run.sh` with the environment's Python and writes the
result to `.benchmarks/local.json`, which Git ignores. The script is there to make two
runs comparable on a noisy machine: it pins the run to one CPU where `taskset`
exists, holds the numerical libraries to one thread, puts the files the loaders read
in memory where `/dev/shm` exists, turns the garbage collector off, warms each
benchmark up, and runs at least 15 rounds of each.

### On a pull request

The workflow `.github/workflows/benchmark.yml` runs on every pull request and
compares the branch with its base:

1. It makes two environments with the same locked dependencies, which differ in the
   GWIO they hold: the pull request's, and the base branch's. Both run the pull
   request's benchmarks.
2. It runs `benchmarks/run.sh` on each, in three interleaved rounds on one runner.
   Which of the two goes first alternates, so that a runner that speeds up or slows
   down over the job does so for both.
3. `benchmarks/compare.py` takes, for each benchmark, the **fastest call** over all
   of a ref's rounds, noise only ever adding time, and writes a report.
4. The report is posted as a comment on the pull request, one comment that is
   rewritten on every push, and as the job's summary. A pull request from a fork
   gets the summary alone.

A benchmark is called faster or slower when its time moves by more than 5%, and is
at least 1 ms, below which a shared runner cannot resolve a change. A benchmark of
something the base branch does not have is reported as one that could not be
compared. The report is information for the review: the job does not fail on a
slowdown.

`compare.py` can be run by hand on two results of `run.sh`:

```bash
uv run python benchmarks/compare.py --base .benchmarks/base.json --head .benchmarks/local.json
```

## Building the documentation

The site is [Sphinx](https://www.sphinx-doc.org), with the pages written in Markdown
and read by [MyST](https://myst-parser.readthedocs.io). Its configuration is
`docs/conf.py`.

```bash
make docs
```

builds it into `docs/_build/html`; open `docs/_build/html/index.html`. The command
behind it is

```bash
uv run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html
```

`-W` makes a warning an error, and the configuration is nit-picky: a reference or a
link that names nothing fails the build. `--keep-going` reports every warning before
it does.

To serve the site locally and have it rebuilt whenever a page changes:

```bash
make docs-serve
```

The pages of the API Reference, under `docs/api/`, are written by hand and short:
each names the modules and classes of one part of the package in `automodule` and
`autoclass` directives, and autodoc fills them in from the docstrings, which are
numpydoc. The build imports the package to read them, so it needs the package's own
dependencies beside the `docs` group. A new public class is added to the page of its
part; a new module of functions gets a page, and a line in the toctree of
`docs/index.md`. The extensions under `docs/_ext/` are this repository's own.

### Read the Docs

[Read the Docs](https://about.readthedocs.com) builds the site from
`.readthedocs.yaml`: on Ubuntu 24.04 with Python 3.13, it installs uv, runs
`uv sync --locked --no-default-groups --group docs`, and builds `docs/conf.py` with
`fail_on_warning`, so a warning fails the build there as it does locally and in CI.
Only the HTML is built.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on every push to `main`.

| Job | What it does |
|---|---|
| tests | On Python 3.11, 3.12, 3.13 and 3.14: installs the locked dependencies with the `test` group alone, runs pytest, and builds the sdist and the wheel. |
| Hooks | Runs every prek hook on every file. |
| Documentation | Builds this site with `-W`, on Python 3.13. |

Beside it, `benchmark.yml` runs the [benchmarks](#on-a-pull-request) on every pull
request, and `release.yml` [uploads a release](#releasing) to PyPI when one is published on
GitHub. Dependabot opens pull requests for new versions of the dependencies and of
the GitHub Actions, monthly.

## Releasing

A release is a release published on GitHub.

1. Set `version` in `pyproject.toml` to the new number.
2. Update `CHANGELOG.md`: the changes under a heading of the new version.
3. Merge that to `main`.
4. Publish a GitHub release of the merged commit with the tag `vX.Y.Z`, on the
   repository's Releases page or with the GitHub CLI:

```bash
gh release create v0.2.0 --target main --title "GWIO 0.2.0" --generate-notes
```

The command creates the tag on `main` and lists the merged pull requests as the notes.
A draft, or a tag pushed alone, uploads nothing.

Publishing starts `.github/workflows/release.yml`, which has two jobs. The first stops
if the tag, without its `v`, is not the version in `pyproject.toml`; otherwise it
builds the sdist and the wheel with `uv build`. The second uploads them to
[PyPI][pypi] with `uv publish`.

The workflow stores no PyPI token: it uses
[trusted publishing](https://docs.pypi.org/trusted-publishers/), in which PyPI
accepts the token GitHub issues to the workflow. For that, the `gwio` project on
PyPI must list this repository, the workflow `release.yml` and the environment `pypi`
as a trusted publisher, and the repository must have an environment named `pypi`.

## Opening a pull request

Pull requests are opened against `main`. Before opening one:

- `make test` passes, and what was changed has a test.
- `make hooks` passes.
- `make docs` builds without a warning, if a page or a docstring changed.
- `CHANGELOG.md` has an entry, if the change is one a user would see.

The subjects of the history are written as
[Conventional Commits](https://www.conventionalcommits.org), such as
`feat: a loader for a single GWTC event` or `docs: install from PyPI`, with a `!`
after the type for a breaking change. Nothing enforces it.

[prek]: https://prek.j178.dev
[pypi]: https://pypi.org/project/gwio/
[repo]: https://github.com/kokabsc/gwio
[ruff]: https://docs.astral.sh/ruff/
[ty]: https://docs.astral.sh/ty/
[uv]: https://docs.astral.sh/uv/
