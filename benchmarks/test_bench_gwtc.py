# Copyright 2026 The gwio Authors
# SPDX-License-Identifier: Apache-2.0

"""How long a catalogue of posterior samples takes to load."""

import gwio


PARAMETERS = ["mass_1_source", "mass_ratio", "redshift"]
PRIOR = {"mass": "flat-detector-components", "distance": "euclidean"}


def test_load_catalog(benchmark, gwtc_pattern: str) -> None:
    loader = gwio.GWTCLoader(pattern=gwtc_pattern, parameters=PARAMETERS)
    catalog = benchmark(loader.load)
    assert len(catalog) > 0


def test_load_catalog_thinned(benchmark, gwtc_pattern: str) -> None:
    loader = gwio.GWTCLoader(
        pattern=gwtc_pattern, parameters=PARAMETERS, max_samples=2000
    )
    catalog = benchmark(loader.load)
    assert len(catalog) > 0


def test_load_catalog_prior_attached(benchmark, gwtc_pattern: str) -> None:
    loader = gwio.GWTCLoader(pattern=gwtc_pattern, parameters=PARAMETERS, prior=PRIOR)
    catalog = benchmark(loader.load)
    assert len(catalog) > 0


def test_load_catalog_prior_resampled(benchmark, gwtc_pattern: str) -> None:
    loader = gwio.GWTCLoader(
        pattern=gwtc_pattern,
        parameters=PARAMETERS,
        prior=PRIOR,
        prior_handling="resample",
        max_samples=2000,
    )
    catalog = benchmark(loader.load)
    assert len(catalog) > 0


def test_stack_catalog(benchmark, gwtc_pattern: str) -> None:
    catalog = gwio.GWTCLoader(
        pattern=gwtc_pattern, parameters=PARAMETERS, prior=PRIOR
    ).load()
    stacked = benchmark(catalog.stack)
    assert stacked.samples.ndim == 3
