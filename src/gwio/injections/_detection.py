# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Which injections a search recovered."""

from collections.abc import Sequence

import numpy as np

from .._log import logger
from ..errors import ConfigurationError, DataError
from ..tables import Table
from ._config import DetectionConfig


#: What the LVK releases' own rule reads: the column naming the observing run a row
#: of a mixture came from, the runs whose pipelines reported no false-alarm rate, the
#: SNR those rows are cut on, the semianalytic SNR a mixture may carry beside its
#: rates, and the observed SNRs a file with no rates at all is cut on.
LVK_RUN_COLUMN = "name"
LVK_RUNS_WITHOUT_RATES: tuple[str, ...] = ("o1", "o2")
LVK_OPTIMAL_SNR_COLUMN = "optimal_snr_net"
LVK_SEMIANALYTIC_SNR_COLUMN = "semianalytic_observed_phase_maximized_snr_net"
LVK_OBSERVED_SNR_COLUMNS: tuple[str, ...] = (
    "observed_phase_maximized_snr_net",
    "observed_snr_net",
)


def _names_a_far(name: str) -> bool:
    lower = name.lower()
    return lower.startswith("far_") or lower.endswith("_far") or "_far_" in lower


def ifar_columns(
    table: Table, columns: Sequence[str] | None = None
) -> dict[str, np.ndarray]:
    """Every inverse false-alarm rate the table states, in years, by column name.

    With ``columns`` given, exactly those, read as inverse rates. Otherwise found by
    name: a column with ``ifar`` in its lower-cased name states one, and only where
    there is none is a false-alarm-rate column (``far_*``, ``*_far``, ``*_far_*``)
    read and inverted -- never both, which would count a pipeline twice. A rate of
    zero inverts to infinity, which clears any threshold. Empty if the table states
    no rate.
    """
    if columns is not None:
        return {name: table.read(name) for name in columns}
    ifar = sorted(name for name in table.names if "ifar" in name.lower())
    if ifar:
        return {name: table.read(name) for name in ifar}
    far = sorted(name for name in table.names if _names_a_far(name))
    with np.errstate(divide="ignore"):
        return {name: 1.0 / table.read(name) for name in far}


def _no_rates(table: Table) -> str:
    return (
        f"{table.where} has no column naming an inverse false-alarm rate ('ifar' in"
        " the name) or a false-alarm rate ('far_', '_far')"
    )


def _any_above(rates: dict[str, np.ndarray], threshold: float) -> np.ndarray:
    return np.any(np.asarray([ifar > threshold for ifar in rates.values()]), axis=0)


def found_injections(
    table: Table, detection: DetectionConfig
) -> tuple[np.ndarray, str]:
    """The format-independent rule: a row is found if a pipeline's inverse false-alarm
    rate clears ``ifar_threshold_yr``, or ``snr_column`` clears ``snr_threshold``.

    Returns
    -------
    tuple[numpy.ndarray, str]
        One flag per row, and the criteria in words.

    Raises
    ------
    ConfigurationError
        If an SNR threshold is set and no column is named to apply it to.
    DataError
        If a rate threshold is set and the table states no rate.
    """
    masks: list[np.ndarray] = []
    criteria: list[str] = []
    if detection.ifar_threshold_yr is not None:
        rates = ifar_columns(table, detection.ifar_columns)
        if not rates:
            raise DataError(
                f"{_no_rates(table)}; name them in `detection.ifar_columns`, or set"
                " `detection.ifar_threshold_yr` to null"
            )
        masks.append(_any_above(rates, detection.ifar_threshold_yr))
        criteria.append(
            f"IFAR > {detection.ifar_threshold_yr:g} yr in any of {sorted(rates)}"
        )
    if detection.snr_threshold is not None:
        if detection.snr_column is None:
            raise ConfigurationError(
                "detection.snr_threshold is set and this loader has no rule for"
                " which column it applies to; name it in `detection.snr_column`"
            )
        masks.append(table.read(detection.snr_column) > detection.snr_threshold)
        criteria.append(f"'{detection.snr_column}' > {detection.snr_threshold:g}")
    return np.any(np.asarray(masks), axis=0), " or ".join(criteria)


def _runs(table: Table) -> np.ndarray:
    """The run each row came from, as text however the file stored it."""
    return np.char.decode(table.raw(LVK_RUN_COLUMN).astype("S"))


def lvk_found_injections(
    table: Table, detection: DetectionConfig
) -> tuple[np.ndarray, str]:
    """The LVK releases' own rule, for a configuration that names no ``snr_column``.

    Where the file states false-alarm rates, a row is found by any pipeline's inverse
    rate clearing ``ifar_threshold_yr``; with an ``snr_threshold`` set, the rows of a
    mixture from a run that reported no rate (O1, O2, by the ``name`` column) are
    found by their optimal network SNR instead, and a semianalytic SNR beside the
    rates counts on every row. Where the file states no rate, the observed network
    SNR is the whole selection. With ``snr_column`` named, this is
    :func:`found_injections`.

    Raises
    ------
    DataError
        If nothing in the file can decide which injections were found under the
        thresholds configured.
    """
    if detection.snr_column is not None:
        return found_injections(table, detection)
    snr_threshold = detection.snr_threshold
    rates = ifar_columns(table, detection.ifar_columns)
    if not rates:
        column = table.first_of(LVK_OBSERVED_SNR_COLUMNS)
        if snr_threshold is None or column is None:
            raise DataError(
                f"{_no_rates(table)}, and "
                + (
                    "no snr_threshold is set"
                    if snr_threshold is None
                    else f"none of {list(LVK_OBSERVED_SNR_COLUMNS)} either"
                )
                + ", so nothing says which injections a search recovered"
            )
        return table.read(column) > snr_threshold, f"'{column}' > {snr_threshold:g}"
    n_rows = next(iter(rates.values())).shape[0]
    found = np.zeros(n_rows, dtype=bool)
    criteria: list[str] = []
    if detection.ifar_threshold_yr is not None:
        found |= _any_above(rates, detection.ifar_threshold_yr)
        criteria.append(
            f"IFAR > {detection.ifar_threshold_yr:g} yr in any of {sorted(rates)}"
        )
    if snr_threshold is not None:
        if LVK_RUN_COLUMN in table:
            without_rates = np.isin(_runs(table), LVK_RUNS_WITHOUT_RATES)
            if without_rates.any():
                found |= without_rates & (
                    table.read(LVK_OPTIMAL_SNR_COLUMN) > snr_threshold
                )
                criteria.append(
                    f"'{LVK_OPTIMAL_SNR_COLUMN}' > {snr_threshold:g} for runs"
                    f" {list(LVK_RUNS_WITHOUT_RATES)}"
                )
        if LVK_SEMIANALYTIC_SNR_COLUMN in table:
            found |= table.read(LVK_SEMIANALYTIC_SNR_COLUMN) > snr_threshold
            criteria.append(f"'{LVK_SEMIANALYTIC_SNR_COLUMN}' > {snr_threshold:g}")
    if not criteria:
        raise DataError(
            f"{table.where} states false-alarm rates, no ifar_threshold_yr is set,"
            " and it has no SNR the releases' rule applies snr_threshold to; name"
            " one in `detection.snr_column`"
        )
    logger.debug("%s: found by %s", table.where, " or ".join(criteria))
    return found, " or ".join(criteria)
