"""The GWTC loader, on small synthetic event files."""

import h5py
import numpy as np
import pytest

import gwio
from gwio import (
    Catalog,
    ConfigurationError,
    DataError,
    EventPosterior,
    GWTCLoader,
    InvalidDataError,
    MissingColumnError,
)
from gwio.synthetic import write_gwtc_event

from .conftest import EVENTS


PARAMETERS = ["mass_1_source", "mass_ratio", "redshift"]
STANDARD = {"mass": "flat-detector-components", "distance": "euclidean"}


def _raw(gwtc_dir, event, name):
    (path,) = gwtc_dir.glob(f"*{event}*")
    with h5py.File(path, "r") as f:
        return f["C01:Mixed/posterior_samples"][name]


def test_catalog_shapes_types_and_order(gwtc_pattern):
    catalog = GWTCLoader(pattern=gwtc_pattern, parameters=PARAMETERS).load()
    assert isinstance(catalog, Catalog)
    assert catalog.names == EVENTS and len(catalog) == 3
    assert catalog.parameters == tuple(PARAMETERS)
    assert [len(event) for event in catalog] == [300, 400, 500]
    for event in catalog:
        assert isinstance(event, EventPosterior)
        assert event.samples.dtype == np.float64
        assert event.samples.shape == (len(event), 3)
        # No prior was configured: none is evaluated and none is assumed.
        assert event.log_prior is None and event.reweighted is False
        assert event.metadata["n_available"] == len(event)
    assert "GW150914" in catalog and "GW000000" not in catalog
    assert "3 events" in repr(catalog) and "300 samples" in repr(catalog[0])


def test_samples_are_the_file_s_columns_in_the_order_asked(gwtc_dir, gwtc_pattern):
    event = GWTCLoader(
        pattern=gwtc_pattern, parameters=["redshift", "mass_1_source"]
    ).load_event("GW150914")
    np.testing.assert_array_equal(
        event["redshift"], _raw(gwtc_dir, "GW150914", "redshift")
    )
    np.testing.assert_array_equal(
        event.samples[:, 1], _raw(gwtc_dir, "GW150914", "mass_1_source")
    )
    with pytest.raises(MissingColumnError, match="not among the parameters"):
        event["chi_eff"]


def test_single_events_and_subsets(gwtc_pattern):
    loader = GWTCLoader(pattern=gwtc_pattern, parameters=PARAMETERS)
    assert loader.event_names() == EVENTS
    subset = loader.load(["GW200115_042309", "GW150914"])
    assert subset.names == ("GW200115_042309", "GW150914")
    with pytest.raises(ConfigurationError, match="no event named 'GW000000'"):
        loader.load_event("GW000000")
    with pytest.raises(ConfigurationError, match="use load_event"):
        loader.load("GW150914")


def test_catalog_indexing(gwtc_pattern):
    catalog = GWTCLoader(pattern=gwtc_pattern, parameters=PARAMETERS).load()
    assert catalog["GW150914"] is catalog[0]
    assert catalog[-1].name == EVENTS[-1]
    assert catalog[1:].names == EVENTS[1:]
    assert catalog[["GW200115_042309", "GW150914"]].names == (EVENTS[2], EVENTS[0])
    with pytest.raises(KeyError, match="no event named"):
        catalog["GW000000"]


def test_stack_pads_ragged_events_and_says_where(gwtc_pattern):
    catalog = GWTCLoader(pattern=gwtc_pattern, parameters=PARAMETERS).load()
    stacked = catalog.stack()
    assert stacked.samples.shape == (3, 500, 3)
    assert stacked.mask.shape == (3, 500) and stacked.mask.dtype == bool
    assert stacked.mask.sum(axis=1).tolist() == [300, 400, 500]
    assert stacked.log_prior is None
    assert stacked.names == EVENTS and stacked.parameters == tuple(PARAMETERS)
    # Padding is NaN, never a number that looks like a measurement.
    assert np.isnan(stacked.samples[~stacked.mask]).all()
    assert np.isfinite(stacked.samples[stacked.mask]).all()
    np.testing.assert_array_equal(stacked.samples[0, :300], catalog[0].samples)


def test_attached_prior_leaves_the_samples_alone(gwtc_pattern):
    bare = GWTCLoader(pattern=gwtc_pattern, parameters=PARAMETERS).load()
    with_prior = GWTCLoader(
        pattern=gwtc_pattern, parameters=PARAMETERS, prior=STANDARD
    ).load()
    for before, after in zip(bare, with_prior, strict=True):
        np.testing.assert_array_equal(before.samples, after.samples)
        assert after.log_prior.shape == (len(after),)
        assert after.log_prior.dtype == np.float64
        assert np.isfinite(after.log_prior).all()
        assert after.reweighted is False
    stacked = with_prior.stack()
    assert stacked.log_prior.shape == (3, 500)
    assert np.isnan(stacked.log_prior[~stacked.mask]).all()
    event = with_prior[0]
    z, m1 = event["redshift"], event["mass_1_source"]
    cosmology = gwio.cosmology.get_cosmology()
    expected = (
        np.log(m1)
        + 2 * np.log1p(z)
        + 2 * np.log(cosmology.luminosity_distance(z))
        + np.log(cosmology.dDLdz(z))
    )
    np.testing.assert_allclose(event.log_prior, expected)


def test_prior_from_a_column_and_flat(gwtc_dir, gwtc_pattern):
    loader = GWTCLoader(
        pattern=gwtc_pattern,
        parameters=["mass_1", "mass_2", "luminosity_distance"],
        prior={"column": "log_prior"},
        max_samples=50,
    )
    event = loader.load_event("GW150914")
    # The thinned prior column stays aligned with the thinned samples.
    np.testing.assert_allclose(
        event.log_prior, 2 * np.log(event["luminosity_distance"])
    )
    flat = GWTCLoader(
        pattern=gwtc_pattern, parameters=PARAMETERS, prior={"flat": True}
    ).load_event("GW150914")
    np.testing.assert_array_equal(flat.log_prior, np.zeros(300))
    with pytest.raises(MissingColumnError, match="no column 'ln_prior'"):
        GWTCLoader(
            pattern=gwtc_pattern, parameters=PARAMETERS, prior={"column": "ln_prior"}
        ).load()


def test_thinning_is_reproducible_ordered_and_per_event(gwtc_dir, gwtc_pattern):
    def load(seed, events=None):
        return GWTCLoader(
            pattern=gwtc_pattern, parameters=PARAMETERS, max_samples=350, seed=seed
        ).load(events)

    first, again, other = load(0), load(0), load(1)
    assert [len(event) for event in first] == [300, 350, 350]
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a.samples, b.samples)
    assert not np.array_equal(first[1].samples, other[1].samples)
    # An event keeps the same samples whatever else is loaded beside it.
    alone = load(0, ["GW190521_074359"])[0]
    np.testing.assert_array_equal(alone.samples, first["GW190521_074359"].samples)
    # Kept in the order they had, and without replacement.
    raw = _raw(gwtc_dir, "GW190521_074359", "redshift")
    positions = np.searchsorted(np.sort(raw), alone["redshift"])
    order = np.argsort(raw)[positions]
    assert np.all(np.diff(order) > 0)
    assert alone.metadata["n_available"] == 400


def test_resampling_divides_the_prior_out(tmp_path):
    """The synthetic posterior is a draw from the PE prior, so with the prior divided
    out the samples are flat over the parameters loaded.
    """
    path = write_gwtc_event(tmp_path / "GW150914.h5", n=200_000, seed=3)
    parameters = ["mass_1", "mass_2", "luminosity_distance"]
    loader = GWTCLoader(
        files=[path],
        parameters=parameters,
        prior=STANDARD,
        prior_handling="resample",
        max_samples=50_000,
    )
    event = loader.load_event("GW150914")
    assert event.reweighted is True and len(event) == 50_000
    np.testing.assert_array_equal(event.log_prior, np.zeros(50_000))
    assert 0 < event.metadata["effective_sample_size"] < 200_000
    assert event.metadata["n_before_resampling"] == 200_000
    # Before: p(d_L) ~ d_L^2, so the mean is 3/4 of the way out. After: flat.
    raw = GWTCLoader(files=[path], parameters=parameters).load_event("GW150914")
    low, high = 500.0, 4000.0
    assert raw["luminosity_distance"].mean() == pytest.approx(
        0.75 * (high**4 - low**4) / (high**3 - low**3), rel=0.01
    )
    assert event["luminosity_distance"].mean() == pytest.approx(
        (low + high) / 2, rel=0.02
    )
    again = loader.load_event("GW150914")
    np.testing.assert_array_equal(event.samples, again.samples)
    with pytest.raises(ConfigurationError, match="already reweighted"):
        event.resample()


def test_event_posterior_weights_and_resample():
    samples = np.array([[1.0], [2.0], [3.0]])
    event = EventPosterior("e", ("x",), samples, np.log([1.0, 2.0, 4.0]))
    np.testing.assert_allclose(event.importance_weights(), np.array([4, 2, 1]) / 7)
    assert event.effective_sample_size() == pytest.approx(49 / 21)
    redrawn = event.resample(1000, rng=0)
    assert redrawn.samples.shape == (1000, 1) and redrawn.reweighted
    assert event.reweighted is False and len(event) == 3  # the original is untouched
    assert (redrawn["x"] == 1.0).mean() == pytest.approx(4 / 7, abs=0.05)
    without = EventPosterior("e", ("x",), samples)
    with pytest.raises(ConfigurationError, match="none was configured"):
        without.importance_weights()
    with pytest.raises(ConfigurationError, match="none was configured"):
        without.resample()
    with pytest.raises(ConfigurationError, match="at least one"):
        event.resample(0)
    unusable = EventPosterior("e", ("x",), samples, np.full(3, -np.inf))
    with pytest.raises(InvalidDataError, match="zero or not finite at every sample"):
        unusable.importance_weights()


def test_event_posterior_and_catalog_validate_their_shapes():
    with pytest.raises(InvalidDataError, match=r"shape \(3,\)"):
        EventPosterior("e", ("x",), np.zeros(3))
    with pytest.raises(InvalidDataError, match="has no samples"):
        EventPosterior("e", ("x",), np.zeros((0, 1)))
    with pytest.raises(InvalidDataError, match="one per sample"):
        EventPosterior("e", ("x",), np.zeros((3, 1)), np.zeros(2))
    one = EventPosterior("a", ("x",), np.zeros((3, 1)), np.zeros(3))
    with pytest.raises(InvalidDataError, match="at least one event"):
        Catalog(())
    with pytest.raises(InvalidDataError, match="share their parameters"):
        Catalog((one, EventPosterior("b", ("y",), np.zeros((3, 1)))))
    with pytest.raises(InvalidDataError, match="unique"):
        Catalog((one, one))
    mixed = Catalog((one, EventPosterior("b", ("x",), np.zeros((2, 1)))))
    with pytest.raises(InvalidDataError, match=r"events \['b'\] have no prior"):
        mixed.stack()


def test_per_event_overrides(tmp_path):
    usual = write_gwtc_event(tmp_path / "GW150914.h5", n=50, seed=0)
    elsewhere = write_gwtc_event(
        tmp_path / "GW170817.h5",
        n=60,
        seed=1,
        dataset="C01:IMRPhenomPv2_NRTidal/posterior_samples",
        layout="group",
    )
    files = [usual, elsewhere]
    with pytest.raises(DataError, match="none of the dataset paths"):
        GWTCLoader(files=files, parameters=PARAMETERS).load()
    catalog = GWTCLoader(
        files=files,
        parameters=PARAMETERS,
        prior=STANDARD,
        events={
            "GW170817": {
                "dataset": "C01:IMRPhenomPv2_NRTidal/posterior_samples",
                "prior": {"flat": True},
            }
        },
    ).load()
    assert [len(event) for event in catalog] == [50, 60]
    assert np.any(catalog["GW150914"].log_prior != 0)
    np.testing.assert_array_equal(catalog["GW170817"].log_prior, np.zeros(60))
    assert "IMRPhenomPv2_NRTidal" in catalog["GW170817"].metadata["source"]
    # An event overridden to have no prior, in a catalogue that resamples.
    with pytest.raises(ConfigurationError, match="no prior to divide out"):
        GWTCLoader(
            files=[usual],
            parameters=PARAMETERS,
            prior=STANDARD,
            prior_handling="resample",
            events={"GW150914": {"prior": None}},
        ).load()


def test_dataset_candidates_and_column_aliases(tmp_path):
    path = write_gwtc_event(
        tmp_path / "GW230529_181500.h5", n=40, dataset="C00:Mixed/posterior_samples"
    )
    event = GWTCLoader(
        files=[path],
        parameters=["mass_1_source", "q", "redshift"],
        columns={"q": ["mass_ratio_alt", "mass_ratio"]},
    ).load_event("GW230529_181500")
    assert event.parameters == ("mass_1_source", "q", "redshift")
    assert np.all((event["q"] > 0) & (event["q"] <= 1))
    assert "C00:Mixed" in event.metadata["source"]


def test_missing_and_malformed_inputs(tmp_path, gwtc_pattern):
    with pytest.raises(
        MissingColumnError, match=r"no column for 'tilt' .*, 'spin' \(tried"
    ):
        GWTCLoader(pattern=gwtc_pattern, parameters=["redshift", "tilt", "spin"]).load()
    text = tmp_path / "GW150914.h5"
    text.write_text("not hdf5")
    with pytest.raises(DataError, match="not an HDF5 file"):
        GWTCLoader(files=[text], parameters=PARAMETERS).load()
    plain = tmp_path / "GW151226.h5"
    with h5py.File(plain, "w") as f:
        f.create_dataset("posterior_samples", data=np.zeros((5, 3)))
    with pytest.raises(DataError, match="no named columns"):
        GWTCLoader(files=[plain], parameters=PARAMETERS).load()
    empty = tmp_path / "GW170104.h5"
    with h5py.File(empty, "w") as f:
        f.create_dataset(
            "posterior_samples", data=np.zeros(0, dtype=[(p, "f8") for p in PARAMETERS])
        )
    with pytest.raises(InvalidDataError, match="has no samples"):
        GWTCLoader(files=[empty], parameters=PARAMETERS).load()
    deleted = write_gwtc_event(tmp_path / "GW170608.h5", n=10)
    loader = GWTCLoader(files=[deleted], parameters=PARAMETERS)
    deleted.unlink()  # there when configured, gone when read
    with pytest.raises(DataError, match="does not exist"):
        loader.load()


def test_nonfinite_samples_and_priors(tmp_path):
    path = tmp_path / "GW150914.h5"
    table = np.zeros(4, dtype=[("mass_1", "f8"), ("chi_1", "f8"), ("log_prior", "f8")])
    table["mass_1"] = [30.0, np.nan, 32.0, 33.0]
    table["chi_1"] = [0.1, 0.2, 1.5, 0.3]  # 1.5 is outside the spin prior's support
    table["log_prior"] = [0.0, 0.0, 0.0, np.inf]
    with h5py.File(path, "w") as f:
        f.create_dataset("posterior_samples", data=table)
    fields = {"files": [path], "parameters": ["mass_1", "chi_1"]}
    with pytest.raises(
        InvalidDataError, match=r"non-finite values \(\{'samples': 1\}\)"
    ):
        GWTCLoader(**fields).load()
    dropped = GWTCLoader(**fields, nonfinite="drop").load()[0]
    np.testing.assert_array_equal(dropped["mass_1"], [30.0, 32.0, 33.0])
    assert dropped.metadata["n_available"] == 4
    # A sample where the prior has no support could not have been drawn under it.
    with pytest.raises(InvalidDataError, match="'log_prior': 1"):
        GWTCLoader(
            files=[path], parameters=["chi_1"], prior={"spin": "component"}
        ).load()
    kept = GWTCLoader(**fields, nonfinite="drop", prior={"spin": "component"}).load()[0]
    np.testing.assert_array_equal(kept["chi_1"], [0.1, 0.3])
    by_column = GWTCLoader(
        **fields, nonfinite="drop", prior={"column": "log_prior"}
    ).load()[0]
    np.testing.assert_array_equal(by_column["mass_1"], [30.0, 32.0])


def test_prior_not_defined_over_the_parameters_is_refused(gwtc_pattern):
    with pytest.raises(ConfigurationError, match="needs the redshift"):
        GWTCLoader(
            pattern=gwtc_pattern,
            parameters=["mass_1_source", "mass_ratio"],
            prior={"mass": "flat-detector-components"},
        ).load()


def test_logarithmic_mass_and_precessing_spin(gwtc_pattern):
    prior = {"mass": "flat-detector-components", "spin": "component"}
    spins = ["mass_ratio", "chi_eff", "chi_p", "redshift"]
    linear = GWTCLoader(
        pattern=gwtc_pattern, parameters=["mass_1_source", *spins], prior=prior
    ).load()
    logged = GWTCLoader(
        pattern=gwtc_pattern, parameters=["log_mass_1_source", *spins], prior=prior
    ).load()
    for a, b in zip(linear, logged, strict=True):
        assert b.parameters[0] == "log_mass_1_source"
        np.testing.assert_allclose(b.samples[:, 0], np.log(a.samples[:, 0]))
        np.testing.assert_allclose(b.samples[:, 1:], a.samples[:, 1:])
        assert np.all(np.isfinite(a.log_prior))
        # Over log m the density is m times what it is over m.
        np.testing.assert_allclose(b.log_prior, a.log_prior + b.samples[:, 0])


# ---------------------------------------------------------------- one event


def _file(gwtc_dir, event="GW190521_074359"):
    (path,) = gwtc_dir.glob(f"*{event}*")
    return path


def test_single_event_is_the_catalogue_s_event(gwtc_dir, gwtc_pattern):
    settings = {"parameters": PARAMETERS, "prior": STANDARD, "max_samples": 100}
    event = gwio.GWTCEventLoader(file=_file(gwtc_dir), **settings).load()
    assert isinstance(event, EventPosterior)
    assert event.name == "GW190521_074359" and len(event) == 100
    assert event.parameters == tuple(PARAMETERS)
    assert event.metadata["n_available"] == 400
    # Sample for sample what the catalogue loader keeps of the same file.
    same = GWTCLoader(pattern=gwtc_pattern, **settings).load_event(event.name)
    np.testing.assert_array_equal(event.samples, same.samples)
    np.testing.assert_array_equal(event.log_prior, same.log_prior)


def test_single_event_name_and_dataset(gwtc_dir, tmp_path):
    path = _file(gwtc_dir)
    loader = gwio.GWTCEventLoader(file=path, parameters=["redshift"])
    assert loader.event_name() == "GW190521_074359"
    plain = gwio.GWTCEventLoader(
        file=path, parameters=["redshift"], event_name_regex=None
    )
    assert plain.event_name() == path.stem
    named = gwio.GWTCEventLoader(file=path, parameters=["redshift"], name="mine")
    event = named.load()
    assert event.name == "mine" and event.log_prior is None
    np.testing.assert_array_equal(
        event["redshift"], _raw(gwtc_dir, "GW1905", "redshift")
    )
    # The name is part of what the samples kept are drawn with.
    thinned = {"file": path, "parameters": ["redshift"], "max_samples": 50}
    a = gwio.GWTCEventLoader(**thinned).load()
    b = gwio.GWTCEventLoader(**thinned, name="mine").load()
    assert not np.array_equal(a.samples, b.samples)
    with pytest.raises(DataError):
        gwio.GWTCEventLoader(
            file=path, parameters=["redshift"], datasets=["nowhere/posterior_samples"]
        ).load()


def test_single_event_configuration(gwtc_dir, tmp_path):
    path = _file(gwtc_dir)
    with pytest.raises(ValueError, match="file"):
        gwio.GWTCEventLoader(file=tmp_path / "absent.h5", parameters=["redshift"])
    with pytest.raises(ValueError, match="events"):
        gwio.GWTCEventLoader(file=path, parameters=["redshift"], events={})
    with pytest.raises(ValueError, match="no `prior` is configured"):
        gwio.GWTCEventLoader(
            file=path, parameters=["redshift"], prior_handling="resample"
        )
    loader = gwio.GWTCEventLoader(
        file=path, parameters=PARAMETERS, prior=STANDARD, prior_handling="resample"
    )
    event = loader.load()
    assert event.reweighted and np.all(event.log_prior == 0)
    # JSON, by class and by name.
    loader.config.to_json(tmp_path / "event.json")
    again = gwio.GWTCEventLoader.from_json(tmp_path / "event.json")
    assert again.config == loader.config
    by_name = gwio.loader_from_json(tmp_path / "event.json", gwio.LoaderKind.GWTC_EVENT)
    assert isinstance(by_name, gwio.GWTCEventLoader)
    np.testing.assert_array_equal(by_name.load().samples, event.samples)


def test_event_loader_of_another_format():
    from contextlib import contextmanager

    class Config(gwio.PosteriorConfig):
        n: int

    class InMemory(gwio.EventLoader[Config]):
        config_class = Config

        def event_name(self):
            return "GW-A"

        @contextmanager
        def open_event(self):
            x = np.linspace(1.0, 2.0, self.config.n)
            yield gwio.Table.from_columns({"mass": x}, where="memory")

    event = InMemory(n=40, parameters=["mass"], prior={"flat": True}).load()
    assert event.name == "GW-A" and event.samples.shape == (40, 1)
    np.testing.assert_array_equal(event.log_prior, np.zeros(40))
