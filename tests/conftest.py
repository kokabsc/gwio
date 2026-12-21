"""Small synthetic fixtures; nothing here touches the network."""

from pathlib import Path

import pytest

from gwio.synthetic import write_gwtc_event, write_lvk_injections


EVENTS = ("GW150914", "GW190521_074359", "GW200115_042309")


@pytest.fixture
def injection_file(tmp_path: Path) -> Path:
    return write_lvk_injections(tmp_path / "injections.hdf5", n=3000, seed=1)


@pytest.fixture
def mixture_file(tmp_path: Path) -> Path:
    return write_lvk_injections(
        tmp_path / "mixture.hdf5", n=3000, seed=1, layout="mixture"
    )


@pytest.fixture
def gwtc_dir(tmp_path: Path) -> Path:
    """Three event files with 300, 400 and 500 samples."""
    directory = tmp_path / "gwtc"
    directory.mkdir()
    for i, name in enumerate(EVENTS):
        write_gwtc_event(
            directory / f"IGWN-GWTC3p0-v1-{name}_PEDataRelease_mixed_cosmo.h5",
            n=300 + 100 * i,
            seed=10 + i,
        )
    return directory


@pytest.fixture
def gwtc_pattern(gwtc_dir: Path) -> str:
    return str(gwtc_dir / "*.h5")
