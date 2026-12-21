# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""What a catalogue loader returns: an event's posterior, and a catalogue of them."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple, overload

import numpy as np

from ..errors import ConfigurationError, InvalidDataError, MissingColumnError


@dataclass(frozen=True, eq=False)
class EventPosterior:
    r"""One event's posterior samples, and the prior they were drawn under if stated.

    Three things are kept apart. ``samples`` are the posterior samples as released,
    unless ``reweighted`` says otherwise. ``log_prior`` is information about them:
    the log density of the prior they were drawn under, at each sample, over
    ``parameters`` -- or ``None`` if no prior was configured, in which case nothing
    is assumed about it. And a *reweighted* event is one whose samples have been
    redrawn with weights :math:`\propto 1/\pi`, so that they follow the likelihood
    over ``parameters``; its ``log_prior`` is zero, the prior left in the samples
    being flat.
    """

    #: The event's name.
    name: str
    #: The names of the columns of ``samples``, in order.
    parameters: tuple[str, ...]
    #: ``(n_samples, n_parameters)``, ``float64``.
    samples: np.ndarray
    #: ``(n_samples,)``, or ``None`` when no prior was configured.
    log_prior: np.ndarray | None = None
    #: Whether the prior has been divided out of ``samples`` by resampling.
    reweighted: bool = False
    #: What the read decided: the source, and the row counts at each step.
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples)
        if samples.ndim != 2 or samples.shape[1] != len(self.parameters):
            raise InvalidDataError(
                f"event '{self.name}': samples have shape {samples.shape}, and"
                f" {len(self.parameters)} parameters make them (n_samples,"
                f" {len(self.parameters)})"
            )
        if samples.shape[0] == 0:
            raise InvalidDataError(f"event '{self.name}' has no samples")
        if self.log_prior is not None and np.shape(self.log_prior) != (
            samples.shape[0],
        ):
            raise InvalidDataError(
                f"event '{self.name}': log_prior has shape"
                f" {np.shape(self.log_prior)}, and there is one per sample:"
                f" ({samples.shape[0]},)"
            )

    def __len__(self) -> int:
        return int(self.samples.shape[0])

    def __getitem__(self, parameter: str) -> np.ndarray:
        """One parameter's column of ``samples``, by name."""
        try:
            return self.samples[:, self.parameters.index(str(parameter))]
        except ValueError:
            raise MissingColumnError(
                f"'{parameter}' is not among the parameters of event '{self.name}':"
                f" {list(self.parameters)}"
            ) from None

    def __repr__(self) -> str:
        prior = "none" if self.log_prior is None else "attached"
        return (
            f"EventPosterior('{self.name}', {len(self)} samples,"
            f" parameters={list(self.parameters)}, prior={prior},"
            f" reweighted={self.reweighted})"
        )

    def _require_prior(self, what: str) -> np.ndarray:
        if self.log_prior is None:
            raise ConfigurationError(
                f"{what} of event '{self.name}' needs the prior its samples were"
                " drawn under, and none was configured; set the loader's `prior`"
            )
        return self.log_prior

    def importance_weights(self) -> np.ndarray:
        r"""The normalised weights :math:`w_i \propto 1/\pi(\theta_i)` that carry the
        posterior samples onto the likelihood over ``parameters``.

        Raises
        ------
        ConfigurationError
            If no prior was configured.
        InvalidDataError
            If no sample has a finite, positive prior density.
        """
        log_weights = -self._require_prior("the importance weights")
        usable = np.isfinite(log_weights)
        if not usable.any():
            raise InvalidDataError(
                f"event '{self.name}': the prior is zero or not finite at every sample"
            )
        weights = np.where(usable, np.exp(log_weights - log_weights[usable].max()), 0.0)
        return weights / weights.sum()

    def effective_sample_size(self) -> float:
        r"""Kish's :math:`(\sum w)^2/\sum w^2` of :meth:`importance_weights`: how many
        equally weighted samples the reweighted posterior is worth.
        """
        weights = self.importance_weights()
        return float(1.0 / np.sum(weights**2))

    def resample(
        self,
        n_samples: int | None = None,
        *,
        rng: np.random.Generator | int | None = None,
    ) -> "EventPosterior":
        r"""A new event whose samples are drawn from this one's, with replacement,
        with weights :math:`\propto 1/\pi`.

        The result follows the likelihood over ``parameters`` (the posterior under a
        flat prior), has ``reweighted=True`` and ``log_prior`` zero, and records the
        effective sample size it was drawn from. This event is not changed.

        Parameters
        ----------
        n_samples : int | None, optional
            How many to draw; by default as many as there are.
        rng : numpy.random.Generator | int | None, optional
            The generator, or a seed for one.

        Raises
        ------
        ConfigurationError
            If no prior was configured, or the event is already reweighted.
        """
        if self.reweighted:
            raise ConfigurationError(
                f"event '{self.name}' is already reweighted; its prior has been"
                " divided out once"
            )
        weights = self.importance_weights()
        n_samples = len(self) if n_samples is None else int(n_samples)
        if n_samples < 1:
            raise ConfigurationError(f"n_samples is at least one; got {n_samples}")
        chosen = np.random.default_rng(rng).choice(len(self), n_samples, p=weights)
        return replace(
            self,
            samples=self.samples[chosen],
            log_prior=np.zeros(n_samples),
            reweighted=True,
            metadata={
                **self.metadata,
                "effective_sample_size": float(1.0 / np.sum(weights**2)),
                "n_before_resampling": len(self),
            },
        )


class StackedCatalog(NamedTuple):
    """A catalogue as rectangular arrays, padded to the longest event.

    ``mask`` says which entries are real. Padding is ``nan`` in ``samples`` and
    ``log_prior``, so that an entry used without the mask shows.
    """

    #: ``(n_events, max_samples, n_parameters)``.
    samples: np.ndarray
    #: ``(n_events, max_samples)``, or ``None`` when no event has a prior.
    log_prior: np.ndarray | None
    #: ``(n_events, max_samples)``, boolean: ``True`` where a sample is real.
    mask: np.ndarray
    #: The events' names, along the first axis.
    names: tuple[str, ...]
    #: The parameters, along the last axis of ``samples``.
    parameters: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class Catalog:
    """A collection of events over one set of parameters.

    Indexed by position or by event name, and iterated in order. The events keep
    their own lengths; :meth:`stack` is the explicit step that makes them
    rectangular.
    """

    events: tuple[EventPosterior, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(self.events))
        if not self.events:
            raise InvalidDataError("a catalogue is at least one event")
        parameters = {event.parameters for event in self.events}
        if len(parameters) > 1:
            raise InvalidDataError(
                "the events of a catalogue share their parameters, and these do"
                f" not: {sorted(parameters)}"
            )
        names = [event.name for event in self.events]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise InvalidDataError(f"event names are unique; repeated: {repeated}")

    @property
    def parameters(self) -> tuple[str, ...]:
        """The parameters every event is over."""
        return self.events[0].parameters

    @property
    def names(self) -> tuple[str, ...]:
        """The events' names, in order."""
        return tuple(event.name for event in self.events)

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterator[EventPosterior]:
        return iter(self.events)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    @overload
    def __getitem__(self, key: int | str) -> EventPosterior: ...
    @overload
    def __getitem__(self, key: slice | Sequence[str]) -> "Catalog": ...
    def __getitem__(
        self, key: int | str | slice | Sequence[str]
    ) -> "EventPosterior | Catalog":
        """One event by position or name, or a sub-catalogue by slice or names."""
        if isinstance(key, str):
            for event in self.events:
                if event.name == key:
                    return event
            raise KeyError(
                f"no event named '{key}'; the catalogue has {list(self.names)}"
            )
        if isinstance(key, slice):
            return Catalog(self.events[key])
        if isinstance(key, Sequence):
            return Catalog(tuple(self[name] for name in key))
        return self.events[key]

    def __repr__(self) -> str:
        return (
            f"Catalog({len(self)} events, parameters={list(self.parameters)},"
            f" samples per event {min(map(len, self.events))}"
            f"-{max(map(len, self.events))})"
        )

    def stack(self) -> StackedCatalog:
        """The catalogue as padded arrays and the mask that says what is padding.

        Raises
        ------
        InvalidDataError
            If some events have a prior attached and others do not: a stacked
            ``log_prior`` is one array, and half of one would hide which events
            were left as they came.
        """
        counts = [len(event) for event in self.events]
        widest, n_events = max(counts), len(self.events)
        with_prior = [event.log_prior is not None for event in self.events]
        if any(with_prior) and not all(with_prior):
            without = [
                e.name
                for e, has in zip(self.events, with_prior, strict=True)
                if not has
            ]
            raise InvalidDataError(
                f"events {without} have no prior attached and the others do, so the"
                " catalogue cannot be stacked into one log_prior array"
            )
        samples = np.full((n_events, widest, len(self.parameters)), np.nan)
        mask = np.zeros((n_events, widest), dtype=bool)
        log_prior = np.full((n_events, widest), np.nan) if all(with_prior) else None
        for i, (event, count) in enumerate(zip(self.events, counts, strict=True)):
            samples[i, :count] = event.samples
            mask[i, :count] = True
            if log_prior is not None:
                log_prior[i, :count] = event.log_prior
        return StackedCatalog(samples, log_prior, mask, self.names, self.parameters)
