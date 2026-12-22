# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic files for the benchmarks, written once a session and never timed."""

from importlib.metadata import version
from pathlib import Path

import pytest

from gwio.synthetic import write_gwtc_event, write_lvk_injections


N_INJECTIONS = 200_000
N_EVENTS = 8
N_SAMPLES = 20_000


def pytest_benchmark_update_machine_info(config, machine_info) -> None:
    """Record the versions that were timed, for the report to state."""
    machine_info["versions"] = {
        package: version(package) for package in ("gwio", "numpy", "h5py", "pydantic")
    }


@pytest.fixture(scope="session")
def injection_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("injections")
    return write_lvk_injections(directory / "o3.hdf5", n=N_INJECTIONS, seed=1)


@pytest.fixture(scope="session")
def mixture_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("mixture")
    return write_lvk_injections(
        directory / "mixture.hdf5", n=N_INJECTIONS, seed=1, layout="mixture"
    )


@pytest.fixture(scope="session")
def gwtc_pattern(tmp_path_factory: pytest.TempPathFactory) -> str:
    directory = tmp_path_factory.mktemp("gwtc")
    for i in range(N_EVENTS):
        write_gwtc_event(
            directory / f"GW1909{10 + i}_PEDataRelease.h5", n=N_SAMPLES, seed=10 + i
        )
    return str(directory / "*.h5")
