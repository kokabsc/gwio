"""A new loader is a subclass and a decorator, and nothing else is edited."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from pydantic import FilePath, ValidationError

import gwio
from gwio import (
    Campaign,
    CatalogConfig,
    CatalogLoader,
    ConfigurationError,
    InjectionConfig,
    InjectionLoader,
    Loader,
    LoaderConfig,
    PriorConfig,
    Table,
    register_loader,
)
from gwio.loader import _LOADERS


@pytest.fixture(autouse=True)
def _restore_registry():
    before = dict(_LOADERS)
    yield
    _LOADERS.clear()
    _LOADERS.update(before)


# -- a custom injection loader: a CSV of found injections ---------------------------


class CsvInjectionConfig(InjectionConfig):
    kind: Literal["csv-injections"] = "csv-injections"
    file: FilePath
    delimiter: str = ","


class CsvInjectionLoader(InjectionLoader[CsvInjectionConfig]):
    config_class = CsvInjectionConfig
    default_columns = {"mass_1_source": "m1", "mass_2_source": "m2", "redshift": "z"}

    @contextmanager
    def open_campaign(self) -> Iterator[Campaign]:
        data = np.genfromtxt(
            self.config.file, delimiter=self.config.delimiter, names=True
        )
        yield Campaign(Table.from_structured(data, where=f"'{self.config.file}'"))


@pytest.fixture
def csv_file(tmp_path: Path) -> Path:
    path = tmp_path / "found.csv"
    path.write_text(
        "m1,m2,z,pdraw,snr\n30,20,0.1,0.5,12\n40,10,0.2,0.25,9\n50,25,0.3,0.1,15\n"
    )
    return path


def test_custom_injection_loader_inherits_the_pipeline(csv_file):
    injections = CsvInjectionLoader(
        file=csv_file,
        parameters=["mass_1_source", "mass_ratio", "redshift"],
        detection={"ifar_threshold_yr": None, "snr_threshold": 10, "snr_column": "snr"},
        draw_prior={"column": "pdraw", "coordinates": "native"},
        total_generated=100,
    ).load()
    np.testing.assert_allclose(injections["mass_ratio"], [2 / 3, 0.5])
    np.testing.assert_allclose(injections.log_draw_prior, np.log([0.5, 0.1]))
    assert injections.total_generated == 100
    assert injections.analysis_time_yr is None  # the file states none, and says so


def test_custom_loader_without_format_rules_asks_for_them(csv_file):
    fields = {"file": csv_file, "parameters": ["redshift"]}
    with pytest.raises(ConfigurationError, match="name it in `detection.snr_column`"):
        CsvInjectionLoader(
            **fields, detection={"ifar_threshold_yr": None, "snr_threshold": 10}
        ).load()
    with pytest.raises(
        ConfigurationError, match="name its column in `draw_prior.column`"
    ):
        CsvInjectionLoader(
            **fields, detection=None, draw_prior={"coordinates": "native"}
        ).load()
    with pytest.raises(gwio.DataError, match="name them in `detection.ifar_columns`"):
        CsvInjectionLoader(**fields).load()


def test_registering_makes_a_loader_available_to_json(csv_file, tmp_path):
    assert "csv-injections" not in gwio.available_loaders()
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "kind": "csv-injections",
                "file": str(csv_file),
                "parameters": ["redshift"],
                "detection": None,
            }
        )
    )
    with pytest.raises(ConfigurationError, match="no loader is registered under kind"):
        gwio.loader_from_json(path)
    assert register_loader(CsvInjectionLoader) is CsvInjectionLoader
    assert "csv-injections" in gwio.available_loaders()
    assert gwio.get_loader_class("csv-injections") is CsvInjectionLoader
    loader = gwio.loader_from_json(path)
    assert isinstance(loader, CsvInjectionLoader)
    np.testing.assert_array_equal(loader.load()["redshift"], [0.1, 0.2, 0.3])
    # The built-in loaders were not touched by any of it.
    assert {"gwtc", "lvk-injections"} <= set(gwio.available_loaders())


# -- a custom catalogue loader: one .npz of every event -----------------------------


class NpzCatalogConfig(CatalogConfig):
    kind: Literal["npz-catalog"] = "npz-catalog"
    file: FilePath


class NpzCatalogLoader(CatalogLoader[NpzCatalogConfig]):
    """Events stored as ``<event>/<column>`` arrays of one ``.npz`` archive."""

    config_class = NpzCatalogConfig

    def event_names(self) -> tuple[str, ...]:
        with np.load(self.config.file) as archive:
            return tuple(sorted({key.split("/")[0] for key in archive.files}))

    @contextmanager
    def open_event(self, name: str, dataset: str | None) -> Iterator[Table]:
        with np.load(self.config.file) as archive:
            columns = {
                key.split("/")[1]: archive[key]
                for key in archive.files
                if key.startswith(f"{name}/")
            }
        yield Table.from_columns(
            columns, where=f"event '{name}' of '{self.config.file}'"
        )

    def log_prior(self, prior, samples, column):
        # A prior the configuration cannot name: flat in log(mass), say.
        if prior.flat:
            return -np.log(samples[:, self.config.parameters.index("mass")])
        return super().log_prior(prior, samples, column)


@pytest.fixture
def npz_file(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    path = tmp_path / "catalog.npz"
    np.savez(
        path,
        **{
            f"{event}/{column}": rng.uniform(1, 2, n)
            for event, n in (("B", 20), ("A", 30))
            for column in ("mass", "redshift")
        },
    )
    return path


def test_custom_catalog_loader_inherits_the_pipeline(npz_file):
    loader = NpzCatalogLoader(
        file=npz_file,
        parameters=["mass", "redshift"],
        max_samples=25,
        prior={"flat": True},
    )
    catalog = loader.load()
    assert catalog.names == ("A", "B")
    assert [len(event) for event in catalog] == [25, 20]
    np.testing.assert_allclose(catalog["A"].log_prior, -np.log(catalog["A"]["mass"]))
    assert catalog.stack().samples.shape == (2, 25, 2)
    assert loader.load_event("B").metadata["n_available"] == 20
    with pytest.raises(ConfigurationError, match=r"overrides name \['C'\]"):
        NpzCatalogLoader(
            file=npz_file, parameters=["mass"], events={"C": {"prior": None}}
        ).load()


def test_custom_catalog_loader_from_json(npz_file, tmp_path):
    register_loader(NpzCatalogLoader)
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"kind": "npz-catalog", "file": str(npz_file)}))
    loader = gwio.loader_from_json(path, parameters=["redshift"])
    assert isinstance(loader, NpzCatalogLoader)
    assert loader.load().parameters == ("redshift",)
    assert (
        NpzCatalogLoader.from_json(path, parameters=["mass"]).config.kind
        == "npz-catalog"
    )


# -- the registry and the base class ------------------------------------------------


def test_a_loader_from_scratch_needs_only_a_config_and_a_load():
    class ConstantConfig(LoaderConfig):
        kind: Literal["constant"] = "constant"
        value: float = 1.0

    @register_loader
    class ConstantLoader(Loader[ConstantConfig, np.ndarray]):
        config_class = ConstantConfig

        def load(self) -> np.ndarray:
            return np.full((2, len(self.config.parameters)), self.config.value)

    loader = gwio.loader_from_config({"kind": "constant", "parameters": ["a", "b"]})
    assert isinstance(loader, ConstantLoader) and ConstantLoader.kind() == "constant"
    np.testing.assert_array_equal(loader.load(), np.ones((2, 2)))
    assert gwio.loader_from_config(loader.config).config == loader.config


def test_registry_refuses_collisions_and_malformed_loaders():
    class OtherConfig(LoaderConfig):
        kind: Literal["gwtc"] = "gwtc"

    class Impostor(Loader[OtherConfig, None]):
        config_class = OtherConfig

        def load(self) -> None:
            return None

    with pytest.raises(ConfigurationError, match="already registered to GWTCLoader"):
        register_loader(Impostor)
    assert register_loader(gwio.GWTCLoader) is gwio.GWTCLoader  # the same again is fine

    class NoConfig(Loader):
        def load(self) -> None:
            return None

    with pytest.raises(ConfigurationError, match="must set `config_class`"):
        register_loader(NoConfig)

    class NoDefault(LoaderConfig):
        pass

    class Unnamed(Loader[NoDefault, None]):
        config_class = NoDefault

        def load(self) -> None:
            return None

    with pytest.raises(ConfigurationError, match="kind has no default"):
        register_loader(Unnamed)


def test_dispatch_errors(tmp_path):
    with pytest.raises(ConfigurationError, match="this one has none"):
        gwio.loader_from_config({"parameters": ["a"]})
    with pytest.raises(ConfigurationError, match="registered kinds are"):
        gwio.get_loader_class("nope")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"kind": "nope"}))
    with pytest.raises(ConfigurationError, match="config.json': no loader"):
        gwio.loader_from_json(path)
    with pytest.raises(ConfigurationError, match=r"holds \['kind'\]"):
        gwio.loader_from_json(path, kind="gwtc")


def test_loader_construction(injection_file, gwtc_pattern):
    fields = {"file": injection_file, "parameters": ["redshift"]}
    config = gwio.LVKInjectionConfig(**fields)
    by_config = gwio.LVKInjectionLoader(config)
    assert by_config.config is config
    assert gwio.LVKInjectionLoader(fields).config == config
    assert gwio.LVKInjectionLoader(**fields).config == config
    assert "LVKInjectionLoader(LVKInjectionConfig(" in repr(by_config)
    with pytest.raises(ConfigurationError, match="not both"):
        gwio.LVKInjectionLoader(config, nonfinite="drop")
    wrong = gwio.GWTCConfig(pattern=gwtc_pattern, parameters=["redshift"])
    with pytest.raises(ConfigurationError, match="is configured by LVKInjectionConfig"):
        gwio.LVKInjectionLoader(wrong)
    with pytest.raises(ValidationError):
        gwio.LVKInjectionLoader()
    with pytest.raises(TypeError, match="abstract"):
        InjectionLoader(**fields)


def test_public_api_is_importable_and_minimal_at_run_time():
    for name in (
        "Parameters",
        "PriorConfig",
        "LVKInjectionLoader",
        "GWTCLoader",
        "InjectionSet",
        "Catalog",
        "EventPosterior",
        "loader_from_json",
        "register_loader",
    ):
        assert hasattr(gwio, name), name
    assert (
        gwio.Parameters.REDSHIFT == "redshift"
        and f"{gwio.Parameters.MASS_RATIO}" == "mass_ratio"
    )
    assert isinstance(gwio.__version__, str)
    assert PriorConfig(flat=True).model_dump()["flat"] is True
    for error in (gwio.ConfigurationError, gwio.DataError, gwio.MissingColumnError):
        assert issubclass(error, gwio.GWIOError) and issubclass(error, ValueError)


def test_runtime_dependencies_exclude_test_and_documentation_tools():
    import tomllib

    pyproject = tomllib.loads(
        (Path(__file__).parent.parent / "pyproject.toml").read_text()
    )
    runtime = {
        requirement.split(">")[0].split("=")[0].strip()
        for requirement in pyproject["project"]["dependencies"]
    }
    assert runtime == {"h5py", "numpy", "pydantic"}
    assert "optional-dependencies" not in pyproject["project"]
    assert {"test", "docs", "dev"} <= set(pyproject["dependency-groups"])
    assert pyproject["project"]["requires-python"] == ">=3.11"
