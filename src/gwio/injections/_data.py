# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""What an injection loader returns."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import MissingColumnError


@dataclass(frozen=True, eq=False)
class InjectionSet:
    """The kept injections of a campaign, as NumPy arrays, with the campaign's numbers.

    The injections are the ones that were found and passed the configured cuts; they
    are never reweighted. ``log_draw_prior`` is information *about* them -- the
    density they were drawn from -- and is ``None`` unless the configuration asked
    for it.
    """

    #: The names of the columns of ``samples``, in order.
    parameters: tuple[str, ...]
    #: ``(n_injections, n_parameters)``, ``float64``.
    samples: np.ndarray
    #: ``(n_injections,)``: the log density each injection was drawn from, over
    #: ``draw_prior_parameters``. ``None`` when no ``draw_prior`` was configured.
    log_draw_prior: np.ndarray | None
    #: The coordinates ``log_draw_prior`` is a density over; empty when it is ``None``.
    draw_prior_parameters: tuple[str, ...]
    #: How many injections the campaign drew, found or not; ``None`` if nothing says.
    total_generated: int | None
    #: The observing time the campaign covers, in years; ``None`` if nothing says.
    analysis_time_yr: float | None
    #: The columns named in ``extra_columns``, row-aligned with ``samples``.
    extras: Mapping[str, np.ndarray] = field(default_factory=dict)
    #: What the read decided: the source, the detection criteria in words, the row
    #: counts at each step, and under ``"notes"`` every assumption that went into
    #: ``log_draw_prior``.
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.samples.shape[0])

    def __getitem__(self, parameter: str) -> np.ndarray:
        """One parameter's column of ``samples``, by name."""
        try:
            return self.samples[:, self.parameters.index(str(parameter))]
        except ValueError:
            raise MissingColumnError(
                f"'{parameter}' is not among the loaded parameters"
                f" {list(self.parameters)}"
            ) from None

    def __repr__(self) -> str:
        return (
            f"InjectionSet({len(self)} injections, parameters={list(self.parameters)},"
            f" total_generated={self.total_generated},"
            f" analysis_time_yr={self.analysis_time_yr},"
            f" log_draw_prior={'yes' if self.log_draw_prior is not None else 'no'})"
        )
