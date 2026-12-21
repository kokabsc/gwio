# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The configuration models of the catalogue loaders."""

import glob
import re
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    FilePath,
    model_validator,
    PositiveInt,
)

from ..config import LoaderConfig
from ..priors import PriorConfig


class EventOverride(BaseModel):
    """What one event does differently from the rest of its catalogue.

    A field that is not given is not overridden. ``"prior": null`` *is* given: it says
    this event has no prior evaluated, whatever the catalogue's default.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: The one dataset this event's table is read at, taken before the catalogue's
    #: candidates are tried.
    dataset: str | None = None
    #: The prior this event's samples were drawn under.
    prior: PriorConfig | None = None


class PosteriorConfig(LoaderConfig):
    """How an event's posterior samples are read: the settings a catalogue loader and a
    single-event loader share.
    """

    #: The column a parameter is read from, or several to try in order; a parameter
    #: not named here is the column of its own name.
    columns: dict[str, str | tuple[str, ...]] = Field(default_factory=dict)
    #: Keep at most this many samples per event. ``None`` keeps them all.
    max_samples: PositiveInt | None = None
    #: What the samples kept are drawn with. The same seed keeps the same samples,
    #: event by event, whatever else is in the catalogue.
    seed: int = 0
    #: The prior the samples were drawn under. ``None`` evaluates no prior: nothing
    #: is assumed, and ``EventPosterior.log_prior`` is ``None``.
    prior: PriorConfig | None = None
    #: What is done with a configured prior. ``"attach"`` evaluates it at every
    #: sample and returns it beside the untouched samples. ``"resample"`` also
    #: redraws the samples with weights proportional to one over it, so that they
    #: follow the likelihood over the loaded parameters, and marks the event as
    #: reweighted.
    prior_handling: Literal["attach", "resample"] = "attach"

    @model_validator(mode="after")
    def _resampling_needs_a_prior(self) -> Self:
        if self.prior_handling == "resample" and self.prior is None:
            raise ValueError(
                "prior_handling='resample' divides a prior out of the samples, and"
                " no `prior` is configured to divide out"
            )
        return self


class CatalogConfig(PosteriorConfig):
    """The settings every catalogue loader shares.

    A concrete loader's configuration subclasses this, and adds where its events are.
    """

    #: Per-event exceptions to the settings of the catalogue, by event name.
    events: dict[str, EventOverride] = Field(default_factory=dict)

    def prior_for(self, event: str) -> PriorConfig | None:
        """The prior that applies to ``event``: its override where one is given."""
        override = self.events.get(event)
        if override is not None and "prior" in override.model_fields_set:
            return override.prior
        return self.prior


#: Where the GWTC parameter-estimation releases keep an event's table, in the order
#: tried: the combined samples of GWTC-2.1 and GWTC-3, those of GWTC-4, and a bare
#: table at the root.
GWTC_DATASETS: tuple[str, ...] = (
    "C01:Mixed/posterior_samples",
    "C00:Mixed/posterior_samples",
    "posterior_samples",
)

#: How an event's name is found in its file's name: ``GW150914`` or
#: ``GW190521_074359``.
GWTC_EVENT_NAME_REGEX = r"GW\d{6}(?:_\d{6})?"


def _regex_compiles(pattern: str | None) -> str | None:
    if pattern is not None:
        try:
            re.compile(pattern)
        except re.error as error:
            raise ValueError(f"not a regular expression: {error}") from error
    return pattern


def gwtc_event_name(path: Path, regex: str | None) -> str:
    """The name of the event a file holds: the first match of ``regex`` in the file's
    name, or the file's name without its suffix where there is no match or no regex.
    """
    match = re.search(regex, path.name) if regex is not None else None
    return match.group(0) if match else path.stem


class GWTCConfig(CatalogConfig):
    """A catalogue of GWTC parameter-estimation files, one HDF5 file per event."""

    #: The event files. Each has to exist when the configuration is built.
    files: tuple[FilePath, ...] = ()
    #: A glob standing in for ``files``. Give one or the other.
    pattern: str | None = None
    #: The tables a file may hold, in order of preference; each file is read at the
    #: first of them it holds.
    datasets: Annotated[tuple[str, ...], Field(min_length=1)] = GWTC_DATASETS
    #: A regular expression whose first match in a file's name is the event's name.
    #: ``None``, or no match, names the event after the file without its suffix.
    event_name_regex: str | None = GWTC_EVENT_NAME_REGEX

    _compiles = field_validator("event_name_regex")(_regex_compiles)

    @model_validator(mode="after")
    def _names_its_events(self) -> Self:
        if self.pattern is not None and self.files:
            raise ValueError("files and pattern both name the event files; give one")
        if self.pattern is not None and not glob.glob(self.pattern):
            raise ValueError(f"no file matches the pattern '{self.pattern}'")
        if self.pattern is None and not self.files:
            raise ValueError(
                "a catalogue is at least one event; give files, or a pattern that"
                " matches some"
            )
        events = self.event_files()
        unknown = sorted(set(self.events) - set(events))
        if unknown:
            raise ValueError(
                f"the per-event overrides name {unknown}, and the catalogue's events"
                f" are {sorted(events)}"
            )
        return self

    def event_files(self) -> dict[str, Path]:
        """The file of each event by the event's name, sorted by name.

        Sorted because a glob returns files in whatever order the filesystem does,
        and the order of a catalogue is something results are later indexed by.

        Raises
        ------
        ValueError
            If two files give the same event name.
        """
        if self.pattern is not None:
            paths = [Path(name) for name in glob.glob(self.pattern)]
        else:
            paths = list(self.files)
        events: dict[str, Path] = {}
        for path in paths:
            name = gwtc_event_name(path, self.event_name_regex)
            if name in events:
                raise ValueError(
                    f"'{events[name]}' and '{path}' are both named '{name}'; an"
                    " event is one file, so drop one or change event_name_regex"
                )
            events[name] = path
        return dict(sorted(events.items()))


class GWTCEventConfig(PosteriorConfig):
    """One event of a GWTC parameter-estimation release: a single HDF5 file.

    The settings are those of :class:`GWTCConfig` for one file. There are no
    per-event overrides: with one event, its ``prior`` and ``datasets`` are stated
    directly.
    """

    #: The event's file. It has to exist when the configuration is built.
    file: FilePath
    #: The event's name. ``None`` takes it from the file's name, as
    #: ``event_name_regex`` says.
    name: Annotated[str, Field(min_length=1)] | None = None
    #: The tables the file may hold, in order of preference; it is read at the first
    #: of them it holds.
    datasets: Annotated[tuple[str, ...], Field(min_length=1)] = GWTC_DATASETS
    #: A regular expression whose first match in the file's name is the event's
    #: name, where ``name`` is not given. ``None``, or no match, names the event
    #: after the file without its suffix.
    event_name_regex: str | None = GWTC_EVENT_NAME_REGEX

    _compiles = field_validator("event_name_regex")(_regex_compiles)

    def event_name(self) -> str:
        """The event's name: ``name``, or what the file's name gives."""
        if self.name is not None:
            return self.name
        return gwtc_event_name(self.file, self.event_name_regex)
