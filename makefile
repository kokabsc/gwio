UV      := uv
TARGET  := gwio
GROUP   ?= dev,docs,test

comma := ,
empty :=
space := $(empty) $(empty)

GROUP_FLAGS := $(addprefix --group ,$(subst $(comma),$(space),$(GROUP)))

.DEFAULT_GOAL := help
.PHONY: help install uninstall test bench lint typecheck hooks docs docs-serve build clean cache_clean check-uv

help:
	@echo "make install      sync the environment from uv.lock (GROUP=dev,docs,test)"
	@echo "make uninstall    remove $(TARGET) from the environment"
	@echo "make test         run the test suite"
	@echo "make bench        run the benchmarks"
	@echo "make lint         ruff check and ruff format --check"
	@echo "make typecheck    ty check"
	@echo "make hooks        run every prek hook on every file"
	@echo "make docs         build the documentation, warnings as errors"
	@echo "make docs-serve   build the documentation and rebuild it on change"
	@echo "make build        build the sdist and the wheel into dist/"
	@echo "make clean        remove build outputs and tool caches"
	@echo "make cache_clean  clear uv's cache"

install: check-uv
	$(UV) sync --locked $(GROUP_FLAGS)

uninstall: check-uv
	@$(UV) pip uninstall $(TARGET) 2>/dev/null || true

test: check-uv
	$(UV) run --group test pytest

bench: check-uv
	$(UV) sync --locked --inexact --group bench
	mkdir -p .benchmarks
	benchmarks/run.sh .venv/bin/python .benchmarks/local.json

lint: check-uv
	$(UV) run --group dev ruff check
	$(UV) run --group dev ruff format --check

typecheck: check-uv
	$(UV) run --group dev ty check

hooks: check-uv
	$(UV) run --group dev prek run --all-files

# autodoc imports the package to read its docstrings, so the build needs the
# package's own dependencies beside the `docs` group; `-W` makes a warning -- a
# reference that names nothing -- an error.
docs: check-uv
	$(UV) run --group docs sphinx-build -W --keep-going -b html docs docs/_build/html

docs-serve: check-uv
	$(UV) run --group docs sphinx-autobuild docs docs/_build/html

build: check-uv
	$(UV) build

clean:
	rm -rf dist docs/_build .pytest_cache .ruff_cache
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +

cache_clean: check-uv
	$(UV) cache clean

check-uv:
	@command -v $(UV) >/dev/null 2>&1 || { echo >&2 "Error: $(UV) is not installed."; exit 1; }
