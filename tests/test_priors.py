"""Prior evaluation: closed forms, Jacobians, and Monte Carlo checks.

The Monte Carlo checks rest on one identity: for samples drawn from a density ``pi``
over coordinates ``theta``, the mean of ``1_B(theta) / pi(theta)`` is the volume of the
box ``B``, provided ``B`` lies inside the support. With an unnormalised density, the
ratio of two boxes' estimates is the ratio of their volumes.
"""

import math

import numpy as np
import pytest

from gwio import ConfigurationError, PriorConfig
from gwio.cosmology import get_cosmology
from gwio.priors import (
    aligned_spin_prior,
    chi_effective_chi_p_prior,
    chi_effective_prior,
    chirp_mass_jacobian,
    dilog,
    dilog_complex,
    log_pe_prior,
    mass_pair,
)


# NumPy 2 renamed `trapz`; the package supports both.
trapezoid = getattr(np, "trapezoid", None) or np.trapz


N = 400_000


def test_dilog_special_values():
    pi2 = math.pi**2
    x = np.array([0.0, 1.0, -1.0, 0.5, 2.0, -3.0, 5.0])
    expected = [
        0.0,
        pi2 / 6,
        -pi2 / 12,
        pi2 / 12 - math.log(2) ** 2 / 2,
        pi2 / 4,
        -1.9393754207667089,
        1.7837191612666306,
    ]
    np.testing.assert_allclose(dilog(x), expected, rtol=1e-13, atol=1e-15)
    assert np.isnan(dilog(np.array([np.nan]))[0])


def test_dilog_is_continuous_across_its_pieces():
    for edge in (-1.0, 0.0, 0.5, 1.0, 2.0):
        left, right = dilog(np.array([edge - 1e-9, edge + 1e-9]))
        assert left == pytest.approx(right, abs=1e-6)


@pytest.mark.parametrize("amax", [1.0, 0.7])
def test_aligned_spin_prior_is_normalised_and_matches_draws(amax):
    chi = np.linspace(-amax, amax, 400_000)  # even, so zero is not on the grid
    assert trapezoid(aligned_spin_prior(chi, amax), chi) == pytest.approx(1, abs=1e-3)
    assert aligned_spin_prior(np.array([amax * 1.1]), amax)[0] == 0.0
    rng = np.random.default_rng(0)
    draws = rng.uniform(0, amax, N) * rng.uniform(-1, 1, N)
    inside = np.abs(draws - 0.3 * amax) < 0.1 * amax
    grid = np.linspace(0.2 * amax, 0.4 * amax, 2001)
    assert inside.mean() == pytest.approx(
        trapezoid(aligned_spin_prior(grid, amax), grid), rel=0.02
    )


@pytest.mark.parametrize(("q", "amax"), [(1.0, 1.0), (0.4, 1.0), (0.7, 0.8)])
def test_chi_effective_prior_is_normalised_and_matches_draws(q, amax):
    grid = np.linspace(-amax, amax, 200_001)
    density = chi_effective_prior(grid, q, amax)
    assert np.all(density >= 0) and np.all(np.isfinite(density))
    assert trapezoid(density, grid) == pytest.approx(1.0, abs=1e-6)
    assert chi_effective_prior(np.array([amax * 1.01]), q, amax)[0] == 0.0
    rng = np.random.default_rng(1)
    chi_1 = rng.uniform(0, amax, N) * rng.uniform(-1, 1, N)
    chi_2 = rng.uniform(0, amax, N) * rng.uniform(-1, 1, N)
    chi_eff = (chi_1 + q * chi_2) / (1 + q)
    for low, high in [(-0.05, 0.05), (0.1, 0.3), (-0.6, -0.3)]:
        low, high = low * amax, high * amax
        piece = np.linspace(low, high, 4001)
        expected = trapezoid(chi_effective_prior(piece, q, amax), piece)
        observed = ((chi_eff > low) & (chi_eff < high)).mean()
        assert observed == pytest.approx(expected, rel=0.03)


def test_mass_pair_detection():
    assert mass_pair(["redshift"]) is None
    pair = mass_pair(["redshift", "mass_ratio", "chirp_mass"])
    assert (pair.frame, pair.kind) == ("detector", "chirp-ratio")
    assert mass_pair(["mass_2_source", "mass_1_source"]).frame == "source"
    with pytest.raises(ConfigurationError, match="only defined over one of the pairs"):
        mass_pair(["mass_1", "mass_2_source"])
    with pytest.raises(ConfigurationError, match="is one name"):
        mass_pair("mass_1")


def _pe_prior_draws(rng, n):
    """Draws from the standard PE prior, as a dictionary of every derived column."""
    cosmology = get_cosmology()
    m1 = rng.uniform(20, 80, n)
    m2 = rng.uniform(20, 80, n)
    m1, m2 = np.maximum(m1, m2), np.minimum(m1, m2)
    d_l = rng.uniform(500.0**3, 4000.0**3, n) ** (1 / 3)
    z = cosmology.redshift(d_l)
    a1, a2 = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    c1, c2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    q = m2 / m1
    return {
        "mass_1": m1,
        "mass_2": m2,
        "mass_1_source": m1 / (1 + z),
        "mass_2_source": m2 / (1 + z),
        "mass_ratio": q,
        "chirp_mass": m1 / chirp_mass_jacobian(q),
        "chirp_mass_source": m1 / chirp_mass_jacobian(q) / (1 + z),
        "luminosity_distance": d_l,
        "redshift": z,
        "a_1": a1,
        "a_2": a2,
        "cos_tilt_1": c1,
        "cos_tilt_2": c2,
        "chi_1": a1 * c1,
        "chi_2": a2 * c2,
        "chi_eff": (a1 * c1 + q * a2 * c2) / (1 + q),
    }


STANDARD = PriorConfig(
    mass="flat-detector-components", distance="euclidean", spin="component"
)

# Each case: the parameters, and two boxes inside the prior's support in them.
BOX_CASES = {
    "detector components, distance": (
        {"mass_1": (50, 70), "mass_2": (25, 45), "luminosity_distance": (1000, 2000)},
        {"mass_1": (60, 75), "mass_2": (30, 40), "luminosity_distance": (2500, 3500)},
    ),
    "source components, redshift": (
        {"mass_1_source": (35, 45), "mass_2_source": (22, 30), "redshift": (0.2, 0.3)},
        {"mass_1_source": (30, 40), "mass_2_source": (18, 24), "redshift": (0.4, 0.5)},
    ),
    "source primary and ratio": (
        {"mass_1_source": (35, 45), "mass_ratio": (0.6, 0.8), "redshift": (0.2, 0.3)},
        {"mass_1_source": (30, 40), "mass_ratio": (0.7, 0.9), "redshift": (0.4, 0.5)},
    ),
    "detector chirp mass and ratio": (
        {"chirp_mass": (30, 35), "mass_ratio": (0.6, 0.8), "redshift": (0.2, 0.4)},
        {"chirp_mass": (35, 40), "mass_ratio": (0.7, 0.9), "redshift": (0.4, 0.6)},
    ),
    "source chirp mass, ratio, distance": (
        {
            "chirp_mass_source": (24, 28),
            "mass_ratio": (0.6, 0.8),
            "luminosity_distance": (1200, 1800),
        },
        {
            "chirp_mass_source": (22, 26),
            "mass_ratio": (0.7, 0.9),
            "luminosity_distance": (2000, 3000),
        },
    ),
    "magnitudes and tilts": (
        {
            "mass_1": (50, 70),
            "mass_2": (25, 45),
            "redshift": (0.2, 0.4),
            "a_1": (0.1, 0.5),
            "cos_tilt_1": (-0.5, 0.5),
            "a_2": (0.0, 1.0),
        },
        {
            "mass_1": (60, 75),
            "mass_2": (30, 40),
            "redshift": (0.3, 0.6),
            "a_1": (0.5, 0.9),
            "cos_tilt_1": (0.0, 1.0),
            "a_2": (0.2, 0.6),
        },
    ),
    "aligned components": (
        {
            "mass_1": (50, 70),
            "mass_2": (25, 45),
            "redshift": (0.2, 0.4),
            "chi_1": (0.1, 0.4),
            "chi_2": (-0.3, 0.2),
        },
        {
            "mass_1": (60, 75),
            "mass_2": (30, 40),
            "redshift": (0.3, 0.6),
            "chi_1": (-0.6, -0.2),
            "chi_2": (0.3, 0.7),
        },
    ),
    "effective spin": (
        {
            "mass_1_source": (35, 45),
            "mass_ratio": (0.6, 0.8),
            "redshift": (0.2, 0.3),
            "chi_eff": (-0.1, 0.1),
        },
        {
            "mass_1_source": (30, 40),
            "mass_ratio": (0.7, 0.9),
            "redshift": (0.4, 0.5),
            "chi_eff": (0.2, 0.5),
        },
    ),
}


@pytest.mark.parametrize("case", BOX_CASES)
def test_standard_prior_over_other_coordinates_by_monte_carlo(case):
    boxes = BOX_CASES[case]
    parameters = tuple(boxes[0])
    draws = _pe_prior_draws(np.random.default_rng(42), N)
    samples = np.stack([draws[name] for name in parameters], axis=-1)
    log_prior = log_pe_prior(STANDARD, samples, parameters)
    assert log_prior.shape == (N,) and log_prior.dtype == np.float64
    estimates, volumes = [], []
    for box in boxes:
        inside = np.ones(N, dtype=bool)
        for i, (low, high) in enumerate(box.values()):
            inside &= (samples[:, i] > low) & (samples[:, i] < high)
        assert inside.sum() > 300, "the box has to hold enough draws to test with"
        estimates.append(np.sum(np.exp(-log_prior[inside])))
        volumes.append(np.prod([high - low for low, high in box.values()]))
    assert estimates[0] / estimates[1] == pytest.approx(
        volumes[0] / volumes[1], rel=0.12
    )


def test_known_jacobians_exactly():
    samples = np.array([[30.0, 0.5, 0.2], [40.0, 0.9, 0.5]])
    parameters = ("mass_1_source", "mass_ratio", "redshift")
    flat_detector = log_pe_prior(
        PriorConfig(mass="flat-detector-components"), samples, parameters
    )
    z = samples[:, 2]
    np.testing.assert_allclose(flat_detector, np.log(samples[:, 0] * (1 + z) ** 2))
    flat_source = log_pe_prior(
        PriorConfig(mass="flat-source-components"), samples, parameters
    )
    np.testing.assert_allclose(flat_source, np.log(samples[:, 0]))
    flat_chirp = log_pe_prior(
        PriorConfig(mass="flat-detector-chirp-mass-ratio"),
        np.array([[30.0, 0.5], [25.0, 0.8]]),
        ("chirp_mass", "mass_ratio"),
    )
    np.testing.assert_allclose(flat_chirp, 0.0, atol=1e-12)


def test_distance_priors_agree_between_redshift_and_distance():
    cosmology = get_cosmology()
    z = np.array([0.1, 0.5, 1.2])
    d_l = cosmology.luminosity_distance(z)
    for name in ("euclidean", "comoving"):
        prior = PriorConfig(distance=name)
        over_z = log_pe_prior(prior, z[:, None], ("redshift",))
        over_d = log_pe_prior(prior, d_l[:, None], ("luminosity_distance",))
        np.testing.assert_allclose(
            over_z - over_d, np.log(cosmology.dDLdz(z)), rtol=1e-6
        )
    np.testing.assert_allclose(
        log_pe_prior(
            PriorConfig(distance="euclidean"), d_l[:, None], ("luminosity_distance",)
        ),
        2 * np.log(d_l),
    )


def test_flat_and_column_routes():
    samples = np.ones((4, 2))
    np.testing.assert_array_equal(
        log_pe_prior(PriorConfig(flat=True), samples, ("a", "b")), np.zeros(4)
    )
    stored = np.array([0.5, 1.0, 2.0, 4.0])
    by_log = log_pe_prior(
        PriorConfig(column="lp"), samples, ("a", "b"), column=lambda name: stored
    )
    np.testing.assert_array_equal(by_log, stored)
    linear = log_pe_prior(
        PriorConfig(column="p", column_is_log=False),
        samples,
        ("a", "b"),
        column=lambda name: stored,
    )
    np.testing.assert_allclose(linear, np.log(stored))
    with pytest.raises(ConfigurationError, match="nothing was given to read"):
        log_pe_prior(PriorConfig(column="lp"), samples, ("a", "b"))


@pytest.mark.parametrize(
    ("prior", "parameters", "message"),
    [
        ({"mass": "flat-detector-components"}, ("redshift",), "no mass is among"),
        (
            {"mass": "flat-detector-components"},
            ("mass_1_source", "mass_2_source"),
            "needs the redshift",
        ),
        ({"distance": "euclidean"}, ("mass_1", "mass_2"), "neither 'redshift' nor"),
        (
            {"distance": "comoving"},
            ("redshift", "luminosity_distance"),
            "one coordinate written two ways",
        ),
        ({"spin": "component"}, ("chi_eff",), "conditional on the mass ratio"),
        ({"spin": "component"}, ("chi_eff", "a_1"), "not both"),
        ({"spin": "component"}, ("chi_1", "a_1"), "not both"),
        ({"spin": "component"}, ("chi_p",), "jointly with 'chi_eff' only"),
        (
            {"spin": "component"},
            ("mass_1", "mass_ratio", "chi_eff", "chi_p", "a_1"),
            "not both",
        ),
        (
            {"mass": "flat-detector-components"},
            ("mass_1", "log_mass_1", "mass_2"),
            "one mass twice",
        ),
        ({"spin": "component"}, ("spin_1x",), "Cartesian"),
    ],
)
def test_prior_refuses_what_is_not_well_defined(prior, parameters, message):
    samples = np.full((3, len(parameters)), 0.5)
    with pytest.raises(ConfigurationError, match=message):
        log_pe_prior(PriorConfig(**prior), samples, parameters)


def test_prior_is_minus_infinity_outside_its_support():
    samples = np.array([[0.5], [1.5]])
    log_prior = log_pe_prior(PriorConfig(spin="component"), samples, ("chi_1",))
    assert np.isfinite(log_prior[0]) and log_prior[1] == -np.inf


def test_dilog_complex_special_values_and_identities():
    zeta2 = np.pi**2 / 6
    special = dilog_complex(np.array([0.0, 1.0, -1.0, 0.5]))
    expected = [0.0, zeta2, -zeta2 / 2, zeta2 / 2 - np.log(2) ** 2 / 2]
    np.testing.assert_allclose(special, expected, atol=1e-14)
    # Li2(i) = -pi^2/48 + i G, with G Catalan's constant.
    assert dilog_complex(np.array(1j))[()] == pytest.approx(
        -(np.pi**2) / 48 + 0.915965594177219j, abs=1e-14
    )
    rng = np.random.default_rng(0)
    scale = 10.0 ** rng.uniform(-2, 2, 20_000)
    z = (rng.normal(size=20_000) + 1j * rng.normal(size=20_000)) * scale
    # Reflection and inversion, each mapping one region of the plane onto another.
    np.testing.assert_allclose(
        dilog_complex(z) + dilog_complex(1 - z),
        zeta2 - np.log(z) * np.log(1 - z),
        atol=1e-11,
    )
    np.testing.assert_allclose(
        dilog_complex(z) + dilog_complex(1 / z),
        -zeta2 - 0.5 * np.log(-z) ** 2,
        atol=1e-11,
    )
    x = np.linspace(-30, 0.99, 2001)
    np.testing.assert_allclose(dilog_complex(x).real, dilog(x), atol=1e-12)
    np.testing.assert_allclose(dilog_complex(x).imag, 0.0, atol=1e-12)


def _chi_p(a1, cos1, a2, cos2, q):
    return np.maximum(
        a1 * np.sqrt(1 - cos1**2),
        q * (3 + 4 * q) / (4 + 3 * q) * a2 * np.sqrt(1 - cos2**2),
    )


@pytest.mark.parametrize(("q", "amax"), [(1.0, 1.0), (0.4, 1.0), (0.7, 0.8)])
def test_joint_effective_precessing_prior_matches_draws(q, amax):
    rng = np.random.default_rng(2)
    n = N // 4
    a1, a2 = rng.uniform(0, amax, n), rng.uniform(0, amax, n)
    cos1, cos2 = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    chi_eff = (a1 * cos1 + q * a2 * cos2) / (1 + q)
    chi_p = _chi_p(a1, cos1, a2, cos2, q)
    density = chi_effective_chi_p_prior(chi_eff, chi_p, q, amax)
    assert np.all(np.isfinite(density)) and np.all(density >= 0)
    assert (density > 0).mean() > 0.999
    # The density is normalised, so the mean of 1_B / p over its own draws is vol(B).
    for (e_low, e_high), (p_low, p_high) in [
        ((-0.2, 0.2), (0.2, 0.6)),
        ((0.05, 0.35), (0.3, 0.8)),
        ((-0.4, -0.1), (0.1, 0.5)),
    ]:
        box = [amax * v for v in (e_low, e_high, p_low, p_high)]
        inside = (
            (chi_eff > box[0])
            & (chi_eff < box[1])
            & (chi_p > box[2])
            & (chi_p < box[3])
            & (density > 0)
        )
        assert inside.sum() > 300
        estimate = np.where(inside, 1.0 / np.where(inside, density, 1.0), 0.0).mean()
        volume = (box[1] - box[0]) * (box[3] - box[2])
        assert estimate == pytest.approx(volume, rel=0.05)
    outside = chi_effective_chi_p_prior(
        np.array([0.0, 1.01 * amax]), np.array([1.01 * amax, 0.2]), q, amax
    )
    assert np.all(outside == 0.0)


def test_joint_prior_marginalises_to_the_effective_spin_prior():
    q = 0.6
    chi_p = np.linspace(0.0, 1.0, 20_001)[1:-1]
    for chi_eff in (-0.3, 0.05, 0.4):
        joint = chi_effective_chi_p_prior(np.full_like(chi_p, chi_eff), chi_p, q)
        marginal = chi_effective_prior(np.array([chi_eff]), q)[0]
        assert trapezoid(joint, chi_p) == pytest.approx(marginal, rel=2e-3)


def test_effective_and_precessing_spin_prior_in_the_pe_route():
    rng = np.random.default_rng(3)
    n = 500
    q = rng.uniform(0.2, 1.0, n)
    chi_eff, chi_p = rng.uniform(-0.3, 0.3, n), rng.uniform(0.1, 0.6, n)
    samples = np.column_stack([rng.uniform(20, 60, n), q, chi_eff, chi_p])
    log_prior = log_pe_prior(
        PriorConfig(spin="component", spin_amax=0.9),
        samples,
        ("mass_1", "mass_ratio", "chi_eff", "chi_p"),
    )
    np.testing.assert_allclose(
        log_prior, np.log(chi_effective_chi_p_prior(chi_eff, chi_p, q, 0.9))
    )


@pytest.mark.parametrize(
    ("linear", "logged"),
    [
        (("mass_1_source", "mass_ratio", "redshift"), ("log_mass_1_source",)),
        (("mass_1", "mass_2", "redshift"), ("log_mass_1", "log_mass_2")),
        (("mass_1_source", "mass_2_source", "redshift"), ("log_mass_2_source",)),
    ],
)
def test_logarithmic_masses_carry_the_factor_of_the_mass(linear, logged):
    rng = np.random.default_rng(4)
    n = 200
    m1 = rng.uniform(20, 60, n)
    second = rng.uniform(0.2, 1.0, n)
    if "mass_ratio" not in linear:
        second = second * m1
    samples = np.column_stack([m1, second, rng.uniform(0.05, 0.8, n)])
    prior = PriorConfig(mass="flat-detector-components", distance="comoving")
    reference = log_pe_prior(prior, samples, linear)
    names = [f"log_{name}" if f"log_{name}" in logged else name for name in linear]
    columns = [i for i, name in enumerate(names) if name.startswith("log_")]
    in_logs = samples.copy()
    in_logs[:, columns] = np.log(samples[:, columns])
    np.testing.assert_allclose(
        log_pe_prior(prior, in_logs, names),
        reference + np.log(samples[:, columns]).sum(axis=1),
    )
    # Stated flat, a prior is flat over the parameters as they are named.
    assert np.all(log_pe_prior(PriorConfig(flat=True), in_logs, names) == 0.0)
