"""The injection loaders, on small synthetic campaigns."""

import h5py
import numpy as np
import pytest

import gwio
from gwio import (
    ConfigurationError,
    DataError,
    InvalidDataError,
    LVKInjectionLoader,
    MissingColumnError,
)
from gwio.cosmology import get_cosmology
from gwio.injections import ifar_columns, SECONDS_PER_YEAR
from gwio.priors import NATIVE_PARAMETERS
from gwio.synthetic import write_lvk_injections


NATIVE = ["mass_1_source", "mass_2_source", "redshift"]


def _raw(path, name, group="injections"):
    with h5py.File(path, "r") as f:
        return f[group][name][()]


def test_minimal_load_shapes_types_and_metadata(injection_file):
    injections = LVKInjectionLoader(file=injection_file, parameters=NATIVE).load()
    assert isinstance(injections, gwio.InjectionSet)
    assert injections.parameters == tuple(NATIVE)
    assert injections.samples.ndim == 2 and injections.samples.shape[1] == 3
    assert injections.samples.dtype == np.float64
    assert len(injections) == injections.samples.shape[0]
    assert injections.total_generated == 3000
    assert injections.analysis_time_yr == pytest.approx(1.0)
    # No draw prior was configured, so none is loaded.
    assert injections.log_draw_prior is None
    assert injections.draw_prior_parameters == ()
    assert injections.metadata["n_found"] == len(injections)
    assert "IFAR > 1 yr" in injections.metadata["detection"]
    assert "3000" in repr(injections)


def test_found_is_the_union_of_the_pipelines(injection_file):
    injections = LVKInjectionLoader(file=injection_file, parameters=NATIVE).load()
    found = (_raw(injection_file, "ifar_gstlal") > 1) | (
        _raw(injection_file, "ifar_pycbc_bbh") > 1
    )
    assert 0 < found.sum() < found.size
    np.testing.assert_array_equal(
        injections["mass_1_source"], _raw(injection_file, "mass1_source")[found]
    )
    stricter = LVKInjectionLoader(
        file=injection_file,
        parameters=NATIVE,
        detection={"ifar_threshold_yr": 100.0, "ifar_columns": ["ifar_gstlal"]},
    ).load()
    assert len(stricter) == (_raw(injection_file, "ifar_gstlal") > 100).sum()


def test_detection_none_keeps_every_row(injection_file):
    everything = LVKInjectionLoader(
        file=injection_file, parameters=NATIVE, detection=None
    ).load()
    assert len(everything) == 3000
    assert "no detection criterion" in everything.metadata["detection"]


def test_snr_criteria(injection_file):
    snr = _raw(injection_file, "optimal_snr_net")
    by_snr = LVKInjectionLoader(
        file=injection_file,
        parameters=NATIVE,
        detection={
            "ifar_threshold_yr": None,
            "snr_threshold": 11.0,
            "snr_column": "optimal_snr_net",
        },
    ).load()
    assert len(by_snr) == (snr > 11).sum()
    with pytest.raises(MissingColumnError, match="no column 'snr'"):
        LVKInjectionLoader(
            file=injection_file,
            parameters=NATIVE,
            detection={"snr_threshold": 11.0, "snr_column": "snr"},
        ).load()


def test_far_columns_are_inverted_and_lvk_rule_falls_back_to_snr(tmp_path):
    table = gwio.Table.from_columns(
        {"far_gstlal": [0.0, 0.5, 4.0], "x": [1.0, 2.0, 3.0]}, where="t"
    )
    np.testing.assert_array_equal(ifar_columns(table)["far_gstlal"], [np.inf, 2, 0.25])
    # A file with no rates at all: the releases' rule cuts on the observed SNR.
    path = tmp_path / "semianalytic.h5"
    with h5py.File(path, "w") as f:
        group = f.create_group("injections")
        for name, values in {
            "mass1_source": [30.0, 40.0, 50.0],
            "mass2_source": [20.0, 30.0, 40.0],
            "redshift": [0.1, 0.2, 0.3],
            "observed_snr_net": [8.0, 12.0, 20.0],
        }.items():
            group.create_dataset(name, data=np.array(values))
        group.attrs.update(total_generated=10, analysis_time_s=SECONDS_PER_YEAR)
    loader = LVKInjectionLoader(
        file=path, parameters=NATIVE, detection={"snr_threshold": 10.0}
    )
    np.testing.assert_array_equal(loader.load()["redshift"], [0.2, 0.3])
    with pytest.raises(DataError, match="nothing says which injections"):
        LVKInjectionLoader(file=path, parameters=NATIVE).load()
    with pytest.raises(InvalidDataError, match="none of the 3 injections"):
        LVKInjectionLoader(
            file=path, parameters=NATIVE, detection={"snr_threshold": 100.0}
        ).load()


def test_lvk_rule_cuts_runs_without_rates_on_snr(tmp_path):
    path = tmp_path / "mixture.h5"
    rows = np.array(
        [
            (b"o1", 30.0, 20.0, 0.1, 0.0, 12.0),
            (b"o1", 30.0, 20.0, 0.1, 0.0, 8.0),
            (b"o3", 30.0, 20.0, 0.1, 5.0, 2.0),
            (b"o3", 30.0, 20.0, 0.1, 0.5, 50.0),
        ],
        dtype=[
            ("name", "S4"),
            ("mass_1_source", "f8"),
            ("mass_2_source", "f8"),
            ("z", "f8"),
            ("ifar_cwb", "f8"),
            ("optimal_snr_net", "f8"),
        ],
    )
    with h5py.File(path, "w") as f:
        f.create_dataset("events", data=rows)
        f.attrs.update(total_generated=4, total_analysis_time=2 * SECONDS_PER_YEAR)
    injections = LVKInjectionLoader(
        file=path,
        parameters=NATIVE,
        detection={"snr_threshold": 10.0},
        extra_columns=["optimal_snr_net", "name"],
    ).load()
    # The O1 row above threshold and the O3 row with IFAR > 1; not the loud O3 row,
    # whose pipeline reported a rate.
    np.testing.assert_array_equal(injections.extras["optimal_snr_net"], [12.0, 2.0])
    assert injections.extras["name"].tolist() == [b"o1", b"o3"]
    assert injections.analysis_time_yr == pytest.approx(2.0)
    assert "for runs ['o1', 'o2']" in injections.metadata["detection"]


def test_derived_parameters_match_their_definitions(injection_file):
    parameters = [
        "mass_1",
        "mass_ratio",
        "luminosity_distance",
        "a_1",
        "cos_tilt_1",
        "chi_2",
    ]
    injections = LVKInjectionLoader(
        file=injection_file, parameters=parameters, detection=None
    ).load()
    m1, m2, z = (
        _raw(injection_file, n) for n in ("mass1_source", "mass2_source", "redshift")
    )
    np.testing.assert_allclose(injections["mass_1"], m1 * (1 + z))
    np.testing.assert_allclose(injections["mass_ratio"], m2 / m1)
    np.testing.assert_allclose(
        injections["luminosity_distance"], get_cosmology().luminosity_distance(z)
    )
    s1 = np.stack([_raw(injection_file, f"spin1{a}") for a in "xyz"])
    np.testing.assert_allclose(injections["a_1"], np.linalg.norm(s1, axis=0))
    np.testing.assert_allclose(
        injections["cos_tilt_1"], s1[2] / np.linalg.norm(s1, axis=0)
    )
    np.testing.assert_allclose(injections["chi_2"], _raw(injection_file, "spin2z"))
    chirp = LVKInjectionLoader(
        file=injection_file,
        parameters=["chirp_mass_source", "mass_ratio", "chi_eff"],
        detection=None,
    ).load()
    np.testing.assert_allclose(
        chirp["chirp_mass_source"], (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    )
    q = m2 / m1
    np.testing.assert_allclose(
        chirp["chi_eff"],
        (_raw(injection_file, "spin1z") + q * _raw(injection_file, "spin2z")) / (1 + q),
    )
    s2 = np.stack([_raw(injection_file, f"spin2{a}") for a in "xyz"])
    logged = LVKInjectionLoader(
        file=injection_file,
        parameters=["log_mass_1_source", "log_mass_2_source", "chi_eff", "chi_p"],
        detection=None,
    ).load()
    np.testing.assert_allclose(logged["log_mass_1_source"], np.log(m1))
    np.testing.assert_allclose(logged["log_mass_2_source"], np.log(m2))
    np.testing.assert_allclose(
        logged["chi_p"],
        np.maximum(
            np.hypot(s1[0], s1[1]),
            q * (3 + 4 * q) / (4 + 3 * q) * np.hypot(s2[0], s2[1]),
        ),
    )


def test_native_draw_prior_is_the_file_s_density(injection_file):
    injections = LVKInjectionLoader(
        file=injection_file,
        parameters=NATIVE,
        detection=None,
        draw_prior={"coordinates": "native"},
    ).load()
    np.testing.assert_allclose(
        injections.log_draw_prior, np.log(_raw(injection_file, "sampling_pdf"))
    )
    assert injections.draw_prior_parameters == tuple(NATIVE_PARAMETERS)
    assert injections.log_draw_prior.shape == (3000,)
    assert any("sampling_pdf" in note for note in injections.metadata["notes"])


# Each case: a box inside the support of the synthetic draw, in the parameters named.
VOLUME_CASES = {
    "masses and redshift, spins integrated out": {
        "mass_1_source": (30, 60),
        "mass_2_source": (10, 25),
        "redshift": (0.2, 0.8),
    },
    "primary and ratio": {
        "mass_1_source": (30, 60),
        "mass_ratio": (0.5, 0.8),
        "redshift": (0.2, 0.8),
    },
    "detector chirp mass, ratio, distance": {
        "chirp_mass": (30, 40),
        "mass_ratio": (0.6, 0.9),
        "luminosity_distance": (2000, 4000),
    },
    "detector components": {
        "mass_1": (60, 80),
        "mass_2": (30, 45),
        "redshift": (0.3, 0.5),
    },
    "magnitude and tilt of one spin": {
        "mass_1_source": (30, 60),
        "mass_ratio": (0.5, 0.8),
        "redshift": (0.2, 0.8),
        "a_1": (0.2, 0.7),
        "cos_tilt_1": (-0.5, 0.5),
    },
    "magnitudes alone": {
        "mass_1_source": (30, 60),
        "mass_ratio": (0.5, 0.8),
        "redshift": (0.2, 0.8),
        "a_1": (0.2, 0.7),
        "a_2": (0.1, 0.9),
    },
    "aligned components": {
        "mass_1_source": (30, 60),
        "mass_ratio": (0.5, 0.8),
        "redshift": (0.2, 0.8),
        "chi_1": (0.1, 0.5),
        "chi_2": (-0.4, 0.2),
    },
    "effective spin": {
        "mass_1_source": (30, 60),
        "mass_ratio": (0.5, 0.8),
        "redshift": (0.2, 0.8),
        "chi_eff": (-0.2, 0.3),
    },
    "effective and precessing spin": {
        "mass_1_source": (30, 60),
        "mass_ratio": (0.5, 0.8),
        "redshift": (0.2, 0.8),
        "chi_eff": (-0.2, 0.3),
        "chi_p": (0.2, 0.7),
    },
    "logarithmic primary mass": {
        "log_mass_1_source": (3.4, 4.1),
        "mass_ratio": (0.5, 0.8),
        "redshift": (0.2, 0.8),
    },
    "logarithmic detector components": {
        "log_mass_1": (4.1, 4.4),
        "log_mass_2": (3.4, 3.8),
        "redshift": (0.3, 0.5),
    },
}


@pytest.fixture(scope="module")
def big_campaigns(tmp_path_factory):
    directory = tmp_path_factory.mktemp("campaigns")
    return {
        layout: write_lvk_injections(
            directory / f"{layout}.hdf5",
            n=300_000,
            seed=7,
            layout=layout,
            spin_amax=0.9,
        )
        for layout in ("o3", "mixture")
    }


@pytest.mark.parametrize("layout", ["o3", "mixture"])
@pytest.mark.parametrize("case", VOLUME_CASES)
def test_carried_draw_density_integrates_to_the_volume(big_campaigns, case, layout):
    """The mean of 1_B / p_draw over all draws is the volume of B: an absolute check of
    the density, its Jacobians and the spin marginals at once.
    """
    box = VOLUME_CASES[case]
    injections = LVKInjectionLoader(
        file=big_campaigns[layout],
        parameters=list(box),
        detection=None,
        draw_prior={"spin_amax": 0.9},
        cuts=box,
        nonfinite="drop",
    ).load()
    assert injections.draw_prior_parameters == tuple(box)
    assert len(injections) > 300
    estimate = np.sum(np.exp(-injections.log_draw_prior)) / injections.total_generated
    volume = np.prod([high - low for low, high in box.values()])
    assert estimate == pytest.approx(volume, rel=0.1)


def test_o4a_factorised_density_agrees_with_the_joint(tmp_path, injection_file):
    """The seven lnpdraw factors, over magnitudes and polar angles, are carried onto
    the Cartesian spins: the result has to be the O3 file's own density.
    """
    path = tmp_path / "o4a.hdf5"
    with h5py.File(injection_file, "r") as source, h5py.File(path, "w") as target:
        group = target.create_group("injections")
        old = source["injections"]
        for name in old:
            if name != "sampling_pdf":
                group.create_dataset(name, data=old[name][()])
        group.attrs.update(dict(old.attrs))
        m1 = old["mass1_source"][()]
        n = m1.size
        factors = {
            "lnpdraw_mass1_source": np.full(n, -np.log(95.0)),
            "lnpdraw_mass2_source_GIVEN_mass1_source": -np.log(m1 - 5.0),
            "lnpdraw_z": np.full(n, -np.log(1.49)),
        }
        for i in (1, 2):
            x, y, z = (old[f"spin{i}{axis}"][()] for axis in "xyz")
            a = np.sqrt(x**2 + y**2 + z**2)
            # Isotropic in the polar angle theta: p(theta) = sin(theta) / 2.
            factors[f"lnpdraw_spin{i}_magnitude"] = np.zeros(n)
            factors[f"lnpdraw_spin{i}_polar_angle"] = np.log(np.hypot(x, y) / a / 2)
        for name, values in factors.items():
            group.create_dataset(name, data=values)

    def load(file):
        return LVKInjectionLoader(
            file=file,
            parameters=NATIVE,
            detection=None,
            draw_prior={"coordinates": "native"},
        ).load()

    np.testing.assert_allclose(
        load(path).log_draw_prior, load(injection_file).log_draw_prior, rtol=1e-10
    )
    assert "O4a" in load(path).metadata["notes"][0]


def test_explicit_density_column_and_weights(mixture_file):
    column = (
        "lnpdraw_mass1_source_mass2_source_redshift_"
        "spin1x_spin1y_spin1z_spin2x_spin2y_spin2z"
    )
    auto = LVKInjectionLoader(
        file=mixture_file, parameters=NATIVE, draw_prior={"coordinates": "native"}
    ).load()
    assert "mixture weights 'weights'" in auto.metadata["notes"][0]
    explicit = LVKInjectionLoader(
        file=mixture_file,
        parameters=NATIVE,
        draw_prior={
            "coordinates": "native",
            "column": column,
            "column_is_log": True,
            "weights_column": "weights",
        },
    ).load()
    np.testing.assert_allclose(auto.log_draw_prior, explicit.log_draw_prior)
    with pytest.raises(MissingColumnError, match="no column 'pdf'"):
        LVKInjectionLoader(
            file=mixture_file, parameters=NATIVE, draw_prior={"column": "pdf"}
        ).load()


def test_density_needs_parameters_it_is_defined_over(injection_file):
    def load(parameters, **fields):
        return LVKInjectionLoader(
            file=injection_file, parameters=parameters, draw_prior={}, **fields
        ).load()

    with pytest.raises(ConfigurationError, match="no mass pair"):
        load(["redshift"])
    with pytest.raises(ConfigurationError, match="neither 'redshift' nor"):
        load(["mass_1_source", "mass_2_source"])
    with pytest.raises(ConfigurationError, match="only defined over one of the pairs"):
        load(["mass_1_source", "redshift"])
    with pytest.raises(ConfigurationError, match="no closed form"):
        load(NATIVE + ["spin_1z"])
    with pytest.raises(ConfigurationError, match="jointly with 'chi_eff' only"):
        load(["mass_1_source", "mass_ratio", "redshift", "chi_p"])
    with pytest.raises(ConfigurationError, match="one mass twice"):
        load(["mass_1_source", "log_mass_1_source", "mass_ratio", "redshift"])
    # Without a density, a single mass is just a column.
    alone = LVKInjectionLoader(file=injection_file, parameters=["redshift"]).load()
    assert alone.samples.shape[1] == 1


def test_cuts_and_extra_columns_stay_aligned(injection_file):
    injections = LVKInjectionLoader(
        file=injection_file,
        parameters=NATIVE,
        cuts={"redshift": [0.2, 0.6], "mass_1_source": [None, 60.0]},
        extra_columns=["optimal_snr_net", "redshift"],
        draw_prior={},
    ).load()
    assert injections["redshift"].min() >= 0.2 and injections["redshift"].max() <= 0.6
    assert injections["mass_1_source"].max() <= 60.0
    np.testing.assert_array_equal(injections.extras["redshift"], injections["redshift"])
    assert injections.log_draw_prior.shape == (len(injections),)
    assert (
        injections.metadata["n_kept"]
        == len(injections)
        < injections.metadata["n_found"]
    )
    assert injections.total_generated == 3000  # a cut does not change what was drawn
    with pytest.raises(InvalidDataError, match="inside the cuts"):
        LVKInjectionLoader(
            file=injection_file, parameters=NATIVE, cuts={"redshift": [5.0, 6.0]}
        ).load()


def test_overrides_of_the_campaign_numbers(injection_file):
    injections = LVKInjectionLoader(
        file=injection_file,
        parameters=NATIVE,
        total_generated=123456,
        analysis_time_yr=0.5,
    ).load()
    assert injections.total_generated == 123456
    assert injections.analysis_time_yr == 0.5


def test_column_aliases(tmp_path):
    path = tmp_path / "custom.h5"
    with h5py.File(path, "w") as f:
        group = f.create_group("found")
        group.create_dataset("m1", data=np.array([30.0, 40.0]))
        group.create_dataset("m2", data=np.array([20.0, 10.0]))
        group.create_dataset("z", data=np.array([0.1, 0.2]))
        group.attrs.update(total_generated=5, analysis_time_s=SECONDS_PER_YEAR)
    injections = LVKInjectionLoader(
        file=path,
        group=["found"],
        parameters=["mass_1_source", "mass_ratio", "redshift"],
        columns={"mass_1_source": "m1", "mass_2_source": ["mass2", "m2"]},
        detection=None,
    ).load()
    np.testing.assert_allclose(injections["mass_ratio"], [2 / 3, 0.25])


def _write_group(path, columns, attrs=None, group="injections"):
    with h5py.File(path, "w") as f:
        node = f.create_group(group)
        for name, values in columns.items():
            node.create_dataset(name, data=np.asarray(values))
        node.attrs.update(attrs or {})
    return path


GOOD_ATTRS = {"total_generated": 10, "analysis_time_s": SECONDS_PER_YEAR}
GOOD_COLUMNS = {
    "mass1_source": [30.0, 40.0, 50.0],
    "mass2_source": [20.0, 30.0, 40.0],
    "redshift": [0.1, 0.2, 0.3],
}


def test_malformed_files(tmp_path):
    def loader(path, **fields):
        fields.setdefault("detection", None)
        return LVKInjectionLoader(file=path, parameters=NATIVE, **fields)

    text = tmp_path / "text.hdf5"
    text.write_text("not hdf5")
    with pytest.raises(DataError, match="not an HDF5 file"):
        loader(text).load()
    wrong_group = _write_group(tmp_path / "a.h5", GOOD_COLUMNS, GOOD_ATTRS, "other")
    with pytest.raises(DataError, match="none of the dataset paths"):
        loader(wrong_group).load()
    no_total = _write_group(
        tmp_path / "b.h5", GOOD_COLUMNS, {"analysis_time_s": SECONDS_PER_YEAR}
    )
    with pytest.raises(DataError, match="how many injections were drawn"):
        loader(no_total).load()
    assert loader(no_total, total_generated=10).load().total_generated == 10
    no_time = _write_group(tmp_path / "c.h5", GOOD_COLUMNS, {"total_generated": 10})
    with pytest.raises(DataError, match="how long was observed"):
        loader(no_time).load()
    zero_time = _write_group(
        tmp_path / "d.h5", GOOD_COLUMNS, {"total_generated": 10, "analysis_time_s": 0.0}
    )
    with pytest.raises(InvalidDataError, match="not a positive observing time"):
        loader(zero_time).load()
    missing = _write_group(
        tmp_path / "e.h5",
        {k: v for k, v in GOOD_COLUMNS.items() if k != "redshift"},
        GOOD_ATTRS,
    )
    with pytest.raises(
        MissingColumnError,
        match=r"no column for 'redshift' \(tried \['redshift', 'z'\]\)",
    ):
        loader(missing).load()
    no_rates = _write_group(tmp_path / "f.h5", GOOD_COLUMNS, GOOD_ATTRS)
    with pytest.raises(DataError, match="no column naming an inverse false-alarm"):
        loader(no_rates, detection={}).load()
    no_density = _write_group(tmp_path / "g.h5", GOOD_COLUMNS, GOOD_ATTRS)
    with pytest.raises(DataError, match="none of the ways the LVK releases do"):
        loader(no_density, draw_prior={"coordinates": "native"}).load()
    ragged = _write_group(
        tmp_path / "h.h5", {**GOOD_COLUMNS, "redshift": [0.1, 0.2]}, GOOD_ATTRS
    )
    with pytest.raises(InvalidDataError, match="has 2 rows, and the table has 3"):
        loader(ragged).load()


def test_nonfinite_values_are_refused_or_dropped_never_kept(tmp_path):
    columns = {
        **GOOD_COLUMNS,
        "redshift": [0.1, np.nan, 0.3],
        "sampling_pdf": [1.0, 1.0, 0.0],
    }
    path = _write_group(tmp_path / "nan.h5", columns, GOOD_ATTRS)
    with pytest.raises(InvalidDataError, match="non-finite"):
        LVKInjectionLoader(file=path, parameters=NATIVE, detection=None).load()
    dropped = LVKInjectionLoader(
        file=path, parameters=NATIVE, detection=None, nonfinite="drop"
    ).load()
    np.testing.assert_array_equal(dropped["redshift"], [0.1, 0.3])
    # A draw density of zero says the injection could not have been drawn.
    with_density = LVKInjectionLoader(
        file=path,
        parameters=NATIVE,
        detection=None,
        nonfinite="drop",
        draw_prior={"coordinates": "native"},
    ).load()
    np.testing.assert_array_equal(with_density["redshift"], [0.1])
    assert np.all(np.isfinite(with_density.log_draw_prior))


def test_missing_parameter_lookup(injection_file):
    injections = LVKInjectionLoader(file=injection_file, parameters=NATIVE).load()
    with pytest.raises(MissingColumnError, match="not among the loaded parameters"):
        injections["chi_eff"]
