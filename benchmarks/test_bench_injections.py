# Copyright 2026 The gwio Authors
# SPDX-License-Identifier: Apache-2.0

"""How long an injection campaign takes to load."""

from pathlib import Path

import gwio


PARAMETERS = ["mass_1_source", "mass_ratio", "redshift"]


def test_load_found_injections(benchmark, injection_file: Path) -> None:
    loader = gwio.LVKInjectionLoader(file=injection_file, parameters=PARAMETERS)
    injections = benchmark(loader.load)
    assert injections.samples.shape[1] == len(PARAMETERS)


def test_load_with_draw_density(benchmark, injection_file: Path) -> None:
    loader = gwio.LVKInjectionLoader(
        file=injection_file, parameters=PARAMETERS, draw_prior={}
    )
    injections = benchmark(loader.load)
    assert injections.log_draw_prior is not None


def test_load_with_spin_marginalised(benchmark, injection_file: Path) -> None:
    loader = gwio.LVKInjectionLoader(
        file=injection_file, parameters=[*PARAMETERS, "chi_eff"], draw_prior={}
    )
    injections = benchmark(loader.load)
    assert injections.log_draw_prior is not None


def test_load_mixture_layout(benchmark, mixture_file: Path) -> None:
    loader = gwio.LVKInjectionLoader(
        file=mixture_file, parameters=PARAMETERS, draw_prior={}
    )
    injections = benchmark(loader.load)
    assert injections.log_draw_prior is not None
