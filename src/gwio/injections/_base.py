# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The injection pipeline every injection loader runs, over a few hooks."""

from abc import abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar

import numpy as np

from .._log import logger
from ..cosmology import get_cosmology
from ..errors import ConfigurationError, InvalidDataError
from ..loader import Loader
from ..priors import derive_injections, NATIVE_PARAMETERS
from ..tables import finite_rows, resolve_columns, Table
from ._config import InjectionConfig
from ._data import InjectionSet
from ._detection import found_injections


@dataclass(frozen=True)
class Campaign:
    """An open injection campaign: its table and the two numbers beside it.

    What :meth:`InjectionLoader.open_campaign` yields. Either number may be ``None``
    where the source does not state it; the configuration's own ``total_generated`` and
    ``analysis_time_yr`` take precedence over both.
    """

    table: Table
    total_generated: int | None = None
    analysis_time_yr: float | None = None


ConfigT = TypeVar("ConfigT", bound=InjectionConfig)


class InjectionLoader(Loader[ConfigT, InjectionSet], Generic[ConfigT]):
    """The base of every injection loader.

    :meth:`load` is a fixed pipeline -- open the campaign, decide which rows were
    found, compute the parameters asked for, attach the draw density if configured,
    drop or refuse non-finite rows, apply the cuts -- and a format is a subclass that
    says how its file is opened:

    * :meth:`open_campaign` (required) yields a :class:`Campaign`.
    * :meth:`found` decides which rows were recovered; the default applies the
      configured thresholds by the format-independent rule.
    * :meth:`native_log_draw_density` returns the draw density over the native
      coordinates; the default reads ``draw_prior.column``.
    * ``default_columns`` maps parameter names to the file's spellings.
    """

    #: The file's spelling of each parameter: a column name, or several to try in
    #: order. The configuration's ``columns`` are laid over these.
    default_columns: ClassVar[Mapping[str, str | tuple[str, ...]]] = {}

    @abstractmethod
    def open_campaign(self) -> AbstractContextManager[Campaign]:
        """A context manager yielding the campaign; the table is read inside it."""

    def found(self, table: Table) -> tuple[np.ndarray, str]:
        """Which rows were recovered, and the criteria in words.

        Called only when the configuration has a ``detection``.
        """
        assert self.config.detection is not None
        return found_injections(table, self.config.detection)

    def native_log_draw_density(self, table: Table) -> tuple[np.ndarray, str]:
        """The log draw density of every row over the native coordinates, and where it
        was read from, in words.

        Called only when the configuration has a ``draw_prior``. The default reads
        ``draw_prior.column``; ``weights_column`` is applied by the pipeline.
        """
        prior = self.config.draw_prior
        assert prior is not None
        if prior.column is None:
            raise ConfigurationError(
                f"{type(self).__name__} has no rule for where the draw density is;"
                " name its column in `draw_prior.column`"
            )
        values = table.read(prior.column)
        if prior.column_is_log:
            return values, f"column '{prior.column}' (log)"
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(values), f"column '{prior.column}'"

    def load(self) -> InjectionSet:
        """Read the campaign into an :class:`InjectionSet`.

        Raises
        ------
        DataError
            If the file cannot be read as a campaign, lacks a column, records no
            found injection, or holds non-finite values under ``nonfinite="raise"``.
        ConfigurationError
            If the parameters asked for are not ones a draw density is defined over.
        """
        config = self.config
        notes: list[str] = []
        with self.open_campaign() as campaign:
            table = campaign.table
            if config.detection is None:
                keep: np.ndarray | slice = slice(None)
                criteria = "every row kept: no detection criterion configured"
            else:
                keep, criteria = self.found(table)
                if not keep.any():
                    raise InvalidDataError(
                        f"none of the {keep.shape[0]} injections in {table.where} is"
                        f" found by {criteria}"
                    )
            spellings = {**self.default_columns, **config.columns}
            cache: dict[str, np.ndarray] = {}
            lengths: dict[str, int] = {}
            if not isinstance(keep, slice):
                lengths["rows"] = keep.shape[0]

            def native(name: str) -> np.ndarray:
                name = str(name)
                if name not in cache:
                    column = resolve_columns(table, spellings, [name])[name]
                    values = table.read(column)
                    n_rows = lengths.setdefault("rows", values.shape[0])
                    if values.shape[0] != n_rows:
                        raise InvalidDataError(
                            f"column '{column}' of {table.where} has"
                            f" {values.shape[0]} rows, and the table has {n_rows}"
                        )
                    cache[name] = values[keep]
                return cache[name]

            prior = config.draw_prior
            carried = prior is not None and prior.coordinates == "parameters"
            derived = derive_injections(
                native,
                config.parameters,
                cosmology=get_cosmology(config.cosmology),
                with_density=carried,
                spin_amax=prior.spin_amax if prior is not None else 1.0,
            )
            samples = derived.samples
            log_draw_prior: np.ndarray | None = None
            over: tuple[str, ...] = ()
            if prior is not None:
                native_density, stated = self.native_log_draw_density(table)
                log_draw_prior = np.asarray(native_density, dtype=np.float64)[keep]
                notes.append(f"draw density read from {stated}")
                if prior.weights_column is not None:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        log_draw_prior = log_draw_prior - np.log(
                            table.read(prior.weights_column)[keep]
                        )
                    notes.append(f"draw density divided by '{prior.weights_column}'")
                if log_draw_prior.shape != samples.shape[:1]:
                    raise InvalidDataError(
                        f"the draw density of {table.where} has shape"
                        f" {log_draw_prior.shape}, and there is one per injection"
                    )
                if derived.log_jacobian is not None:
                    log_draw_prior = log_draw_prior + derived.log_jacobian
                    over = derived.density_parameters
                    notes.extend(derived.notes)
                else:
                    over = tuple(str(name) for name in NATIVE_PARAMETERS)
            extras = {name: table.raw(name)[keep] for name in config.extra_columns}
            where = table.where
            total_generated = config.total_generated or campaign.total_generated
            analysis_time_yr = config.analysis_time_yr or campaign.analysis_time_yr

        n_found = samples.shape[0]
        if n_found == 0:
            raise InvalidDataError(f"{where} holds no injection")
        rows = finite_rows(
            {"samples": samples, "log_draw_prior": log_draw_prior},
            config.nonfinite,
            where,
        )
        if config.cuts:
            inside = np.ones(n_found, dtype=bool)
            for name, (low, high) in config.cuts.items():
                column = samples[:, config.parameters.index(name)]
                if low is not None:
                    inside &= column >= low
                if high is not None:
                    inside &= column <= high
            rows = inside if rows is None else rows & inside
            if not rows.any():
                raise InvalidDataError(
                    f"no injection of {where} is inside the cuts {dict(config.cuts)}"
                )
        if rows is not None:
            samples = samples[rows]
            extras = {name: values[rows] for name, values in extras.items()}
            if log_draw_prior is not None:
                log_draw_prior = log_draw_prior[rows]
        logger.info(
            "%s: %d injections kept of %d found (%s)",
            where,
            samples.shape[0],
            n_found,
            criteria,
        )
        return InjectionSet(
            parameters=tuple(str(name) for name in config.parameters),
            samples=samples,
            log_draw_prior=log_draw_prior,
            draw_prior_parameters=over,
            total_generated=total_generated,
            analysis_time_yr=analysis_time_yr,
            extras=extras,
            metadata={
                "source": where,
                "detection": criteria,
                "n_found": n_found,
                "n_kept": int(samples.shape[0]),
                "notes": tuple(notes),
            },
        )
