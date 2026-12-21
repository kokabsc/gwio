# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The per-event pipeline every posterior loader runs, over a few hooks."""

import zlib
from abc import abstractmethod
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Generic, TypeVar

import numpy as np

from .._log import logger
from ..errors import ConfigurationError
from ..loader import Loader
from ..priors import linear_names, LOG_MASSES, log_pe_prior, PriorConfig
from ..tables import finite_rows, resolve_columns, stack_columns, Table
from ._config import CatalogConfig, PosteriorConfig
from ._data import Catalog, EventPosterior


ConfigT = TypeVar("ConfigT", bound=CatalogConfig)
EventConfigT = TypeVar("EventConfigT", bound=PosteriorConfig)

#: What evaluates a prior: the configured prior, the samples, and a reader of the
#: table's columns, row-aligned with the samples.
LogPrior = Callable[[PriorConfig, np.ndarray, Callable[[str], np.ndarray]], np.ndarray]


def read_posterior(
    name: str,
    opened: AbstractContextManager[Table],
    config: PosteriorConfig,
    prior: PriorConfig | None,
    log_prior_of: LogPrior,
) -> EventPosterior:
    """The pipeline one event goes through, whichever loader reads it: read the
    parameters from its table, drop or refuse non-finite rows, thin, evaluate ``prior``
    if there is one, and resample if the configuration asks.

    The samples kept are drawn with the configuration's seed and the event's name,
    so that an event keeps the same samples whatever else is loaded with it, and
    whichever loader loads it.

    Raises
    ------
    ConfigurationError
        If the configuration asks to resample and ``prior`` is ``None``, or the
        prior is not defined over the parameters loaded.
    DataError
        If the table cannot be read, lacks a column, or holds non-finite values
        under ``nonfinite="raise"``.
    """
    if config.prior_handling == "resample" and prior is None:
        raise ConfigurationError(
            f"prior_handling='resample' and event '{name}' has no prior to divide out"
        )
    with opened as table:
        where = table.where
        # A logarithmic mass is read from the mass's own column.
        asked = tuple(str(parameter) for parameter in config.parameters)
        resolved = resolve_columns(table, config.columns, linear_names(asked))
        columns = {}
        for parameter, column in zip(asked, resolved.values(), strict=True):
            columns[parameter] = table.read(column)
            if parameter in LOG_MASSES:
                with np.errstate(divide="ignore", invalid="ignore"):
                    columns[parameter] = np.log(columns[parameter])
        samples = stack_columns(columns, where)
        prior_column = (
            table.read(prior.column)
            if prior is not None and prior.column is not None
            else None
        )
    n_available = samples.shape[0]
    metadata = {"source": where, "n_available": n_available}

    def keep(rows: np.ndarray | None) -> None:
        nonlocal samples, prior_column
        if rows is not None:
            samples = samples[rows]
            if prior_column is not None:
                prior_column = prior_column[rows]

    keep(finite_rows({"samples": samples}, config.nonfinite, where))
    rng = np.random.default_rng([config.seed, zlib.crc32(name.encode())])
    resampling = config.prior_handling == "resample"
    if (
        config.max_samples is not None
        and not resampling
        and samples.shape[0] > config.max_samples
    ):
        # In the order the samples had, so that thinning is not also a shuffle.
        keep(np.sort(rng.choice(samples.shape[0], config.max_samples, replace=False)))

    def read_prior_column(column: str) -> np.ndarray:
        if prior_column is None:
            raise ConfigurationError(
                f"'{column}' was not read from {where}: the only column kept"
                " beside the samples is the one `prior.column` names"
            )
        return prior_column

    log_prior: np.ndarray | None = None
    if prior is not None:
        log_prior = np.asarray(
            log_prior_of(prior, samples, read_prior_column), dtype=np.float64
        )
        rows = finite_rows({"log_prior": log_prior}, config.nonfinite, where)
        if rows is not None:
            keep(rows)
            log_prior = log_prior[rows]
    event = EventPosterior(
        name=name,
        parameters=tuple(str(p) for p in config.parameters),
        samples=samples,
        log_prior=log_prior,
        metadata=metadata,
    )
    if resampling:
        event = event.resample(config.max_samples, rng=rng)
    logger.info("event '%s': %d of %d samples", name, len(event), n_available)
    return event


class CatalogLoader(Loader[ConfigT, Catalog], Generic[ConfigT]):
    """The base of every catalogue loader.

    :meth:`load_event` is a fixed pipeline, :func:`~gwio.gwtc.read_posterior` -- open the event's
    table, read the parameters, drop or refuse non-finite rows, thin, evaluate the
    prior if one is configured, resample if asked -- and :meth:`load` runs it over
    the events. A
    format is a subclass that says what its events are and how one is opened:

    * :meth:`event_names` (required) lists the events, in catalogue order.
    * :meth:`open_event` (required) yields one event's :class:`~gwio.Table`.
    * :meth:`log_prior` evaluates a configured prior; the default is
      :func:`~gwio.priors.log_pe_prior`.
    """

    @abstractmethod
    def event_names(self) -> tuple[str, ...]:
        """The names of the catalogue's events, in order."""

    @abstractmethod
    def open_event(
        self, name: str, dataset: str | None
    ) -> AbstractContextManager[Table]:
        """A context manager yielding the table of one event.

        ``dataset`` is the event's override from the configuration's ``events``, or
        ``None``; a format with no notion of datasets ignores it.
        """

    def log_prior(
        self,
        prior: PriorConfig,
        samples: np.ndarray,
        column: Callable[[str], np.ndarray],
    ) -> np.ndarray:
        """The log prior density of each sample over the loaded parameters.

        Called only when a prior applies to the event. ``column`` reads a column of the
        event's table, row-aligned with ``samples``. Override it to evaluate a prior the
        configuration cannot name.
        """
        return log_pe_prior(prior, samples, self.config.parameters, column=column)

    def _check_event(self, name: str) -> None:
        names = self.event_names()
        if name not in names:
            raise ConfigurationError(
                f"no event named '{name}'; the catalogue has {list(names)}"
            )

    def load_event(self, name: str) -> EventPosterior:
        """Read one event.

        Raises
        ------
        ConfigurationError
            If the catalogue has no such event, or the prior configured is not
            defined over the parameters loaded.
        DataError
            If the event's file cannot be read, lacks a column, or holds non-finite
            values under ``nonfinite="raise"``.
        """
        self._check_event(name)
        override = self.config.events.get(name)
        return read_posterior(
            name,
            self.open_event(name, override.dataset if override else None),
            self.config,
            self.config.prior_for(name),
            self.log_prior,
        )

    def load(self, events: Sequence[str] | None = None) -> Catalog:
        """Read the catalogue, or the named events of it, in the order named.

        Raises
        ------
        ConfigurationError
            If an event named, here or in the configuration's ``events``, is not in
            the catalogue.
        DataError
            For whatever :meth:`load_event` refuses.
        """
        names = self.event_names()
        unknown = sorted(set(self.config.events) - set(names))
        if unknown:
            raise ConfigurationError(
                f"the per-event overrides name {unknown}, and the catalogue's events"
                f" are {list(names)}"
            )
        if isinstance(events, str):
            raise ConfigurationError(
                f"events is a sequence of names; for one event use"
                f" load_event('{events}')"
            )
        chosen = names if events is None else tuple(events)
        return Catalog(tuple(self.load_event(name) for name in chosen))


class EventLoader(Loader[EventConfigT, EventPosterior], Generic[EventConfigT]):
    """The base of every loader of one event.

    :meth:`load` is the pipeline a catalogue loader runs per event,
    :func:`~gwio.gwtc.read_posterior`, run once, and what it returns is the
    :class:`~gwio.EventPosterior` itself, not a catalogue of one. A format is a
    subclass that says what the event is called and how it is opened:

    * :meth:`event_name` (required) names the event.
    * :meth:`open_event` (required) yields the event's :class:`~gwio.Table`.
    * :meth:`log_prior` evaluates a configured prior; the default is
      :func:`~gwio.priors.log_pe_prior`.
    """

    @abstractmethod
    def event_name(self) -> str:
        """The event's name."""

    @abstractmethod
    def open_event(self) -> AbstractContextManager[Table]:
        """A context manager yielding the event's table."""

    def log_prior(
        self,
        prior: PriorConfig,
        samples: np.ndarray,
        column: Callable[[str], np.ndarray],
    ) -> np.ndarray:
        """The log prior density of each sample over the loaded parameters; see
        :meth:`gwio.CatalogLoader.log_prior`.
        """
        return log_pe_prior(prior, samples, self.config.parameters, column=column)

    def load(self) -> EventPosterior:
        """Read the event.

        Raises
        ------
        ConfigurationError
            If the prior configured is not defined over the parameters loaded.
        DataError
            If the event's file cannot be read, lacks a column, or holds non-finite
            values under ``nonfinite="raise"``.
        """
        return read_posterior(
            self.event_name(),
            self.open_event(),
            self.config,
            self.config.prior,
            self.log_prior,
        )
