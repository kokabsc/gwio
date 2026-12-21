# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The exceptions this package raises.

Every one is a :class:`GWIOError`, so a caller that wants to tell a problem with its
data from a bug catches one class. Each is also a :class:`ValueError`, which is what a
bad configuration or a bad file is to the code that passed it, and what
``pydantic.ValidationError`` already is: ``except ValueError`` covers a configuration
refused by its model and one refused by a loader alike.
"""

__all__ = [
    "ConfigurationError",
    "DataError",
    "GWIOError",
    "InvalidDataError",
    "MissingColumnError",
]


class GWIOError(ValueError):
    """Anything this package refuses."""


class ConfigurationError(GWIOError):
    """A configuration that is well-formed but cannot be acted on: a JSON file that is
    not an object, a ``kind`` no loader is registered under, two settings that
    contradict one another.
    """


class DataError(GWIOError):
    """A file that cannot be read as what the configuration says it is: not HDF5, no
    table at any of the paths named, a campaign that does not state how many injections
    were drawn.
    """


class MissingColumnError(DataError):
    """A table without a column that was asked for."""


class InvalidDataError(DataError):
    """Data that was read and is not usable: non-finite values, columns of different
    lengths, an empty table, a density that is not positive.
    """
