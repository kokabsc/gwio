"""Pydantic validation and JSON configuration."""

import json

import pytest
from pydantic import ValidationError

import gwio
from gwio import (
    ConfigurationError,
    DetectionConfig,
    DrawPriorConfig,
    GWTCConfig,
    LVKInjectionConfig,
    PriorConfig,
)
from gwio.config import read_json


PARAMETERS = ["mass_1_source", "mass_ratio", "redshift"]


def test_read_json_errors(tmp_path):
    with pytest.raises(ConfigurationError, match="cannot be read"):
        read_json(tmp_path / "absent.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ConfigurationError, match="not valid JSON"):
        read_json(bad)
    bad.write_text("[1, 2]")
    with pytest.raises(ConfigurationError, match="holds a JSON list"):
        read_json(bad)


def test_unknown_field_is_refused_by_name(injection_file):
    with pytest.raises(ValidationError, match="paramters"):
        LVKInjectionConfig(file=injection_file, paramters=PARAMETERS)


def test_configuration_is_frozen(injection_file):
    config = LVKInjectionConfig(file=injection_file, parameters=PARAMETERS)
    with pytest.raises(ValidationError, match="frozen"):
        config.nonfinite = "drop"


@pytest.mark.parametrize(
    ("parameters", "message"),
    [([], "at least 1"), (["redshift", "redshift"], "repeated")],
)
def test_parameters_are_validated(injection_file, parameters, message):
    with pytest.raises(ValidationError, match=message):
        LVKInjectionConfig(file=injection_file, parameters=parameters)


def test_missing_file_fails_when_the_configuration_is_built(tmp_path):
    with pytest.raises(ValidationError, match="does not point to a file"):
        LVKInjectionConfig(file=tmp_path / "absent.hdf5", parameters=PARAMETERS)
    with pytest.raises(ValidationError, match="does not point to a file"):
        GWTCConfig(files=[tmp_path / "absent.h5"], parameters=PARAMETERS)
    with pytest.raises(ValidationError, match="no file matches"):
        GWTCConfig(pattern=str(tmp_path / "*.h5"), parameters=PARAMETERS)


def test_injection_config_validation(injection_file):
    def build(**fields):
        return LVKInjectionConfig(file=injection_file, parameters=PARAMETERS, **fields)

    with pytest.raises(ValidationError, match="not a known cosmology"):
        build(cosmology="WMAP1")
    with pytest.raises(ValidationError, match="cuts are on the loaded parameters"):
        build(cuts={"chi_eff": [0, 1]})
    with pytest.raises(ValidationError, match="is empty"):
        build(cuts={"redshift": [1.0, 0.5]})
    with pytest.raises(ValidationError, match="'raise' or 'drop'"):
        build(nonfinite="ignore")
    with pytest.raises(ValidationError, match="greater than 0"):
        build(total_generated=0)
    # A configuration does not name its loader: the name is the registry's.
    with pytest.raises(ValidationError, match="kind"):
        build(kind="lvk-injections")
    assert build(detection=None).detection is None
    assert build().detection == DetectionConfig(ifar_threshold_yr=1.0)
    assert build(cuts={"redshift": [None, 1.0]}).cuts == {"redshift": (None, 1.0)}


def test_detection_config_validation():
    with pytest.raises(ValidationError, match="neither ifar_threshold_yr nor"):
        DetectionConfig(ifar_threshold_yr=None)
    with pytest.raises(ValidationError, match="without an snr_threshold"):
        DetectionConfig(snr_column="snr")
    with pytest.raises(ValidationError, match="greater than 0"):
        DetectionConfig(ifar_threshold_yr=-1)
    assert DrawPriorConfig().coordinates == "parameters"
    with pytest.raises(ValidationError, match="'parameters' or 'native'"):
        DrawPriorConfig(coordinates="sampler")


def test_prior_config_is_one_route():
    with pytest.raises(ValidationError, match="a prior has to be stated"):
        PriorConfig()
    with pytest.raises(ValidationError, match="three routes"):
        PriorConfig(flat=True, mass="flat-detector-components")
    with pytest.raises(ValidationError, match="three routes"):
        PriorConfig(column="log_prior", flat=True)
    with pytest.raises(ValidationError, match="flat-detector-components"):
        PriorConfig(mass="flat")
    with pytest.raises(ValidationError, match="not a known cosmology"):
        PriorConfig(distance="euclidean", cosmology="WMAP1")
    assert PriorConfig(spin="component").spin_amax == 1.0


def test_gwtc_config_validation(gwtc_dir, gwtc_pattern):
    files = sorted(gwtc_dir.glob("*.h5"))
    with pytest.raises(ValidationError, match="give one"):
        GWTCConfig(files=files, pattern=gwtc_pattern, parameters=PARAMETERS)
    with pytest.raises(ValidationError, match="at least one event"):
        GWTCConfig(parameters=PARAMETERS)
    with pytest.raises(ValidationError, match="no `prior` is configured"):
        GWTCConfig(files=files, parameters=PARAMETERS, prior_handling="resample")
    with pytest.raises(ValidationError, match=r"overrides name \['GW999999'\]"):
        GWTCConfig(files=files, parameters=PARAMETERS, events={"GW999999": {}})
    with pytest.raises(ValidationError, match="not a regular expression"):
        GWTCConfig(files=files, parameters=PARAMETERS, event_name_regex="(")
    with pytest.raises(ValidationError, match="both named"):
        GWTCConfig(files=files, parameters=PARAMETERS, event_name_regex="GWTC")
    config = GWTCConfig(pattern=gwtc_pattern, parameters=PARAMETERS)
    assert list(config.event_files()) == [
        "GW150914",
        "GW190521_074359",
        "GW200115_042309",
    ]
    by_stem = GWTCConfig(files=files, parameters=PARAMETERS, event_name_regex=None)
    assert all(name.startswith("IGWN-") for name in by_stem.event_files())


def test_event_override_distinguishes_unset_from_null(gwtc_pattern):
    default = {"flat": True}
    config = GWTCConfig(
        pattern=gwtc_pattern,
        parameters=PARAMETERS,
        prior=default,
        events={
            "GW150914": {"prior": None},
            "GW190521_074359": {"prior": {"column": "log_prior"}},
            "GW200115_042309": {"dataset": "elsewhere"},
        },
    )
    assert config.prior_for("GW150914") is None
    assert config.prior_for("GW190521_074359").column == "log_prior"
    assert config.prior_for("GW200115_042309") == PriorConfig(flat=True)


def test_json_round_trip(tmp_path, injection_file):
    config = LVKInjectionConfig(
        file=injection_file,
        parameters=PARAMETERS,
        draw_prior={"spin_amax": 0.998},
        cuts={"redshift": [None, 1.0]},
        detection={"ifar_threshold_yr": 2.0},
    )
    path = tmp_path / "injections.json"
    config.to_json(path)
    assert "kind" not in json.loads(path.read_text())
    assert LVKInjectionConfig.from_json(path) == config
    assert gwio.LVKInjectionLoader.from_json(path).config == config
    loader = gwio.loader_from_json(path, gwio.LoaderKind.LVK_INJECTIONS)
    assert isinstance(loader, gwio.LVKInjectionLoader) and loader.config == config


def test_from_json_overrides_and_conflicts(tmp_path, injection_file):
    path = tmp_path / "injections.json"
    path.write_text(json.dumps({"file": str(injection_file)}))
    config = LVKInjectionConfig.from_json(path, parameters=PARAMETERS)
    assert config.parameters == tuple(PARAMETERS)
    with pytest.raises(ConfigurationError, match=r"holds \['file'\]"):
        LVKInjectionConfig.from_json(path, file=injection_file)
    with pytest.raises(ValidationError, match="parameters"):
        LVKInjectionConfig.from_json(path)  # still needs its parameters


def test_json_validation_error_names_the_field(tmp_path, injection_file):
    path = tmp_path / "injections.json"
    path.write_text(
        json.dumps({
            "file": str(injection_file),
            "parameters": PARAMETERS,
            "detection": {"ifar_threshold": 1.0},
        })
    )
    with pytest.raises(ValidationError, match="detection.ifar_threshold"):
        gwio.loader_from_json(path, "lvk-injections")
