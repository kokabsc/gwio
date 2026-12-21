# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Named columns of one length, and the helpers every loader reads them with.

A posterior and an injection set are both tables, and both come stored two ways in HDF5:
as one compound dataset with a field per column, or as a group holding one 1-D dataset
per column. :class:`Table` is the one shape both are read into, and the one thing a
custom loader has to produce.
"""

import os
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import h5py
import numpy as np

from ._log import logger
from .errors import DataError, InvalidDataError, MissingColumnError


@dataclass(frozen=True)
class Table:
    """Named columns, read one at a time.

    Parameters
    ----------
    names : tuple[str, ...]
        The columns that are there.
    column : Callable[[str], numpy.ndarray]
        Reads one of them, raw, as the source stores it.
    where : str
        What the table is, for an error message to point at.
    attrs : Mapping[str, Any]
        Whatever metadata the source keeps beside the table; empty where it keeps none.
    """

    names: tuple[str, ...]
    column: Callable[[str], np.ndarray]
    where: str
    attrs: Mapping[str, Any]

    @classmethod
    def from_columns(
        cls,
        columns: Mapping[str, Any],
        *,
        where: str = "table",
        attrs: Mapping[str, Any] | None = None,
    ) -> "Table":
        """A table over arrays already in memory, one per name.

        The constructor a custom loader reaches for: read a file however it is read,
        and hand the columns over as a mapping.
        """
        held = {str(name): np.asarray(values) for name, values in columns.items()}
        return cls(tuple(held), held.__getitem__, where, dict(attrs or {}))

    @classmethod
    def from_structured(
        cls,
        array: np.ndarray,
        *,
        where: str = "table",
        attrs: Mapping[str, Any] | None = None,
    ) -> "Table":
        """A table over a NumPy structured array, one column per field."""
        array = np.atleast_1d(np.asarray(array))
        if array.dtype.names is None:
            raise DataError(
                f"{where} is an array of {array.dtype} with no named columns, so"
                " nothing says which number is which"
            )
        return cls(
            tuple(array.dtype.names), array.__getitem__, where, dict(attrs or {})
        )

    def __contains__(self, name: object) -> bool:
        return str(name) in self.names

    def raw(self, name: str) -> np.ndarray:
        """The named column as the source stores it, whatever its type."""
        name = str(name)
        if name not in self.names:
            raise MissingColumnError(
                f"{self.where} has no column '{name}'; it has {sorted(self.names)}"
            )
        return np.asarray(self.column(name))

    def read(self, name: str) -> np.ndarray:
        """The named column as a 1-D ``float64`` array.

        Raises
        ------
        MissingColumnError
            If the table has no such column.
        InvalidDataError
            If the column is not numeric or not one number per row.
        """
        values = self.raw(name)
        try:
            values = values.astype(np.float64)
        except (TypeError, ValueError) as error:
            raise InvalidDataError(
                f"column '{name}' of {self.where} is {values.dtype}, not numeric"
            ) from error
        if values.ndim != 1:
            raise InvalidDataError(
                f"column '{name}' of {self.where} has shape {values.shape}, and a"
                " column is one number per row"
            )
        return values

    def first_of(self, candidates: str | Sequence[str]) -> str | None:
        """The first of ``candidates`` the table has, or ``None``."""
        spelled = (candidates,) if isinstance(candidates, str) else tuple(candidates)
        return next((name for name in spelled if name in self.names), None)


def hdf5_table(node: h5py.Dataset | h5py.Group, *, where: str | None = None) -> Table:
    """An HDF5 node as a :class:`Table`, whichever of the two ways it is stored.

    A compound dataset is read whole, being one block on disk; a group's columns are
    read on demand, so a table of a million rows and forty columns costs only the
    columns asked for. Members of a group that are not 1-D datasets are not columns. The
    node's own attributes become the table's.
    """
    where = where or f"'{node.name}' of '{node.file.filename}'"
    attrs = {key: _scalar(value) for key, value in node.attrs.items()}
    if isinstance(node, h5py.Dataset):
        return Table.from_structured(node[()], where=where, attrs=attrs)
    columns = {
        name: item
        for name, item in node.items()
        if isinstance(item, h5py.Dataset) and item.ndim == 1
    }
    if not columns:
        raise DataError(f"{where} is a group holding no 1-D dataset, so no column")
    return Table(tuple(columns), lambda name: columns[name][()], where, attrs)


def _scalar(value: Any) -> Any:
    """An HDF5 attribute as a plain Python value where it is one."""
    if isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(()).item()
    return value.decode() if isinstance(value, bytes) else value


@contextmanager
def open_hdf5_table(
    path: str | os.PathLike[str], candidates: str | Sequence[str]
) -> Generator[Table, None, None]:
    """Open an HDF5 file and yield the table at the first of ``candidates`` it holds.

    Releases disagree on where the table sits -- the group is named after the waveform
    an event was analysed with, or after the kind of file -- so a loader names the
    paths it may meet in order of preference. Which one was read is logged. The file's
    root attributes are merged under the node's own, where a campaign keeps its
    numbers on the root rather than beside the table.

    Raises
    ------
    DataError
        If the file is missing or not HDF5, or holds none of the candidates.
    """
    spelled = (candidates,) if isinstance(candidates, str) else tuple(candidates)
    if not spelled:
        raise DataError("no dataset path was given to read a table at")
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise DataError(f"'{path}' does not exist or is not a file")
    if not h5py.is_hdf5(path):
        raise DataError(f"'{path}' is not an HDF5 file")
    with h5py.File(path, "r") as file:
        chosen = next((name for name in spelled if name in file), None)
        if chosen is None:
            raise DataError(
                f"'{path}' holds none of the dataset paths {list(spelled)}; its top"
                f" level holds {sorted(file.keys())}"
            )
        logger.info("'%s' read at '%s'", path, chosen)
        node = file[chosen]
        table = hdf5_table(node, where=f"'{chosen}' of '{path}'")
        root = {key: _scalar(value) for key, value in file.attrs.items()}
        yield Table(table.names, table.column, table.where, {**root, **table.attrs})


def resolve_columns(
    table: Table, spellings: Mapping[str, str | Sequence[str]], names: Sequence[str]
) -> dict[str, str]:
    """The column each of ``names`` is read from: the first of its spellings the table
    has, a name with no spelling given being the column of its own name.

    Every name that cannot be resolved is reported at once.

    Raises
    ------
    MissingColumnError
        If the table has none of the spellings of some name.
    """
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for name in names:
        name = str(name)
        candidates = spellings.get(name, name)
        column = table.first_of(candidates)
        if column is None:
            tried = [candidates] if isinstance(candidates, str) else list(candidates)
            missing.append(f"'{name}' (tried {tried})")
        else:
            resolved[name] = column
    if missing:
        raise MissingColumnError(
            f"{table.where} has no column for {', '.join(missing)}; it has"
            f" {sorted(table.names)}. Map a parameter to its column in the"
            " configuration's `columns`"
        )
    return resolved


def read_columns(table: Table, names: Sequence[str]) -> np.ndarray:
    """The named columns side by side, ``(n_rows, len(names))``, in the order asked.

    Every missing name is reported at once, and columns of different lengths are refused
    rather than broadcast.
    """
    missing = [str(name) for name in names if str(name) not in table.names]
    if missing:
        raise MissingColumnError(
            f"{table.where} has no column(s) {missing}; it has {sorted(table.names)}"
        )
    return stack_columns({str(name): table.read(name) for name in names}, table.where)


def stack_columns(columns: Mapping[str, np.ndarray], where: str) -> np.ndarray:
    """1-D arrays of one length as the columns of one ``(n_rows, n_columns)`` array."""
    lengths = {name: np.shape(values)[0] for name, values in columns.items()}
    if len(set(lengths.values())) > 1:
        raise InvalidDataError(f"the columns of {where} are not one length: {lengths}")
    if not columns:
        raise InvalidDataError(f"no column of {where} was asked for")
    return np.stack([np.asarray(v, dtype=np.float64) for v in columns.values()], -1)


#: What is done with a row holding a value that is not finite: refuse the file, or
#: leave the row out and say how many were.
NonFinitePolicy = Literal["raise", "drop"]


def finite_rows(
    arrays: Mapping[str, np.ndarray | None], policy: NonFinitePolicy, where: str
) -> np.ndarray | None:
    """Which rows are finite in every one of ``arrays``, by ``policy``.

    Each array is ``(n_rows,)`` or ``(n_rows, n_columns)``; ``None`` entries are
    skipped. Returns ``None`` when every row is finite, and otherwise a boolean mask
    of the rows to keep -- or raises, under ``"raise"``, naming what was not finite.

    Raises
    ------
    InvalidDataError
        Under ``"raise"`` if any value is not finite; under ``"drop"`` if no row
        would be left.
    """
    keep: np.ndarray | None = None
    counts: dict[str, int] = {}
    for label, values in arrays.items():
        if values is None:
            continue
        finite = np.isfinite(values)
        if finite.ndim > 1:
            finite = finite.all(axis=tuple(range(1, finite.ndim)))
        if not finite.all():
            counts[label] = int((~finite).sum())
            keep = finite if keep is None else keep & finite
    if keep is None:
        return None
    if policy == "raise":
        raise InvalidDataError(
            f"{where} holds rows with non-finite values ({counts}); set"
            " nonfinite='drop' to leave those rows out"
        )
    if not keep.any():
        raise InvalidDataError(f"every row of {where} holds a non-finite value")
    logger.warning(
        "%s: dropped %d of %d rows with non-finite values (%s)",
        where,
        int((~keep).sum()),
        keep.shape[0],
        counts,
    )
    return keep
