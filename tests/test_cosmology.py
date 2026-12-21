import numpy as np
import pytest

from gwio import ConfigurationError, InvalidDataError
from gwio.cosmology import (
    available_cosmologies,
    Cosmology,
    get_cosmology,
    register_cosmology,
    SPEED_OF_LIGHT_KM_S,
)


# NumPy 2 renamed `trapz`; the package supports both.
trapezoid = getattr(np, "trapezoid", None) or np.trapz


def _quadrature_dc(cosmology: Cosmology, z: float) -> float:
    grid = np.linspace(0.0, z, 200001)
    return cosmology.hubble_distance * trapezoid(1.0 / cosmology.efunc(grid), grid)


@pytest.mark.parametrize("z", [0.01, 0.3, 1.0, 3.0, 10.0])
def test_comoving_distance_matches_direct_quadrature(z):
    cosmology = get_cosmology("Planck15")
    assert cosmology.comoving_distance(z) == pytest.approx(
        _quadrature_dc(cosmology, z), rel=1e-6
    )


def test_low_redshift_is_hubble_law():
    cosmology = get_cosmology()
    z = 1e-4
    assert cosmology.luminosity_distance(z) == pytest.approx(
        SPEED_OF_LIGHT_KM_S * z / cosmology.H0, rel=1e-3
    )


def test_redshift_inverts_luminosity_distance():
    cosmology = get_cosmology()
    z = np.array([0.0, 0.05, 0.5, 2.0, 20.0])
    np.testing.assert_allclose(
        cosmology.redshift(cosmology.luminosity_distance(z)), z, atol=1e-7
    )


def test_derivatives_match_finite_differences():
    cosmology = get_cosmology()
    z, h = np.array([0.1, 0.7, 2.0]), 1e-4
    numeric = (
        cosmology.luminosity_distance(z + h) - cosmology.luminosity_distance(z - h)
    ) / (2 * h)
    np.testing.assert_allclose(cosmology.dDLdz(z), numeric, rtol=1e-5)
    # dVc/dz = 4 pi Dc^2 dDc/dz, in Gpc^3.
    dc = cosmology.comoving_distance(z)
    expected = 4 * np.pi * dc**2 * cosmology.hubble_distance / cosmology.efunc(z) / 1e9
    np.testing.assert_allclose(np.exp(cosmology.log_dVc_dz(z)), expected, rtol=1e-12)


def test_out_of_range_is_refused_not_extrapolated():
    cosmology = get_cosmology()
    with pytest.raises(InvalidDataError, match="redshift"):
        cosmology.comoving_distance(np.array([0.1, -0.1]))
    with pytest.raises(InvalidDataError, match="redshift"):
        cosmology.dDLdz(np.array([np.nan]))
    with pytest.raises(InvalidDataError, match="luminosity distance"):
        cosmology.redshift(np.array([-1.0]))


def test_registry():
    assert {"Planck13", "Planck15", "Planck18"} <= set(available_cosmologies())
    assert get_cosmology("Planck18") is get_cosmology("Planck18")
    with pytest.raises(ConfigurationError, match="not a known cosmology"):
        get_cosmology("WMAP1")
    register_cosmology("test-flat", H0=70.0, Om0=0.3)
    register_cosmology("test-flat", H0=70.0, Om0=0.3)  # the same again is fine
    assert get_cosmology("test-flat").H0 == 70.0
    with pytest.raises(ConfigurationError, match="already registered"):
        register_cosmology("test-flat", H0=71.0, Om0=0.3)
    with pytest.raises(ConfigurationError, match="H0 > 0"):
        register_cosmology("bad", H0=-1.0, Om0=0.3)
