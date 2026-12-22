# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""How long the densities and the cosmology take, away from any file."""

import numpy as np

from gwio import cosmology, priors


N = 200_000


def test_chi_effective_prior(benchmark) -> None:
    rng = np.random.default_rng(0)
    # The dilogarithm makes this the slowest density by far, so it gets fewer points.
    n = N // 10
    chi_eff = rng.uniform(-0.95, 0.95, n)
    q = rng.uniform(0.05, 1.0, n)
    density = benchmark(priors.chi_effective_prior, chi_eff, q)
    assert density.shape == (n,)


def test_aligned_spin_prior(benchmark) -> None:
    chi = np.random.default_rng(0).uniform(-0.95, 0.95, N)
    density = benchmark(priors.aligned_spin_prior, chi)
    assert density.shape == (N,)


def test_log_pe_prior(benchmark) -> None:
    rng = np.random.default_rng(0)
    samples = np.column_stack([
        rng.uniform(5.0, 80.0, N),
        rng.uniform(0.05, 1.0, N),
        rng.uniform(0.01, 1.5, N),
    ])
    prior = priors.PriorConfig(mass="flat-detector-components", distance="comoving")
    log_prior = benchmark(
        priors.log_pe_prior, prior, samples, ["mass_1_source", "mass_ratio", "redshift"]
    )
    assert log_prior.shape == (N,)


def test_redshift_from_distance(benchmark) -> None:
    planck = cosmology.get_cosmology("Planck15")
    distance = np.random.default_rng(0).uniform(100.0, 20_000.0, N)
    z = benchmark(planck.redshift, distance)
    assert z.shape == (N,)
