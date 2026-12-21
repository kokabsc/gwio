import h5py
import numpy as np
import pytest

from gwio import DataError, InvalidDataError, MissingColumnError, Table
from gwio.tables import (
    finite_rows,
    hdf5_table,
    open_hdf5_table,
    read_columns,
    stack_columns,
)


def test_from_columns_reads_float64_and_reports_names():
    table = Table.from_columns({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]}, where="t")
    assert table.names == ("a", "b")
    assert "a" in table and "c" not in table
    column = table.read("a")
    assert column.dtype == np.float64 and column.shape == (3,)
    assert table.first_of(("x", "b", "a")) == "b"
    assert table.first_of("x") is None


def test_missing_column_names_what_is_there():
    table = Table.from_columns({"a": [1.0]}, where="my table")
    with pytest.raises(MissingColumnError, match=r"my table has no column 'b'.*'a'"):
        table.read("b")


def test_non_numeric_and_non_1d_columns_are_refused():
    table = Table.from_columns({"s": ["x", "y"], "m": np.zeros((2, 2))})
    with pytest.raises(InvalidDataError, match="not numeric"):
        table.read("s")
    with pytest.raises(InvalidDataError, match="one number per row"):
        table.read("m")
    assert table.raw("s").tolist() == ["x", "y"]


def test_from_structured_needs_named_fields():
    array = np.array([(1.0, 2.0)], dtype=[("a", "f8"), ("b", "f8")])
    assert Table.from_structured(array).names == ("a", "b")
    with pytest.raises(DataError, match="no named columns"):
        Table.from_structured(np.zeros(3))


def test_hdf5_both_layouts_read_the_same(tmp_path):
    path = tmp_path / "t.h5"
    data = np.array([(1.0, 2.0), (3.0, 4.0)], dtype=[("a", "f8"), ("b", "f8")])
    with h5py.File(path, "w") as f:
        f.create_dataset("compound", data=data)
        group = f.create_group("group")
        group.create_dataset("a", data=data["a"])
        group.create_dataset("b", data=data["b"])
        group.create_dataset("matrix", data=np.zeros((2, 2)))
        group.attrs["n"] = np.int64(7)
        f.attrs["root"] = "yes"
    with h5py.File(path, "r") as f:
        compound, group = hdf5_table(f["compound"]), hdf5_table(f["group"])
        assert group.names == ("a", "b")  # the 2-D member is not a column
        assert group.attrs == {"n": 7}
        np.testing.assert_array_equal(
            read_columns(compound, ("b", "a")), read_columns(group, ("b", "a"))
        )
    with open_hdf5_table(path, ("absent", "group")) as table:
        assert table.attrs == {"root": "yes", "n": 7}
        assert read_columns(table, ("a",)).shape == (2, 1)


def test_open_hdf5_table_errors(tmp_path):
    with pytest.raises(DataError, match="does not exist"):
        with open_hdf5_table(tmp_path / "nope.h5", "x"):
            pass
    text = tmp_path / "text.h5"
    text.write_text("not hdf5")
    with pytest.raises(DataError, match="not an HDF5 file"):
        with open_hdf5_table(text, "x"):
            pass
    path = tmp_path / "t.h5"
    with h5py.File(path, "w") as f:
        f.create_group("empty")
        f.create_dataset("plain", data=np.zeros(3))
    with pytest.raises(DataError, match=r"none of the dataset paths \['a', 'b'\]"):
        with open_hdf5_table(path, ("a", "b")):
            pass
    with pytest.raises(DataError, match="no 1-D dataset"):
        with open_hdf5_table(path, "empty"):
            pass
    with pytest.raises(DataError, match="no named columns"):
        with open_hdf5_table(path, "plain"):
            pass


def test_read_columns_reports_every_missing_name_and_ragged_columns():
    table = Table.from_columns({"a": [1.0, 2.0], "b": [1.0]}, where="t")
    with pytest.raises(MissingColumnError, match=r"\['x', 'y'\]"):
        read_columns(table, ("a", "x", "y"))
    with pytest.raises(InvalidDataError, match="not one length"):
        read_columns(table, ("a", "b"))
    with pytest.raises(InvalidDataError, match="no column"):
        stack_columns({}, "t")


def test_finite_rows_policies():
    good = np.ones((3, 2))
    assert finite_rows({"x": good, "y": None}, "raise", "t") is None
    bad = np.array([[1.0, np.nan], [1.0, 2.0], [np.inf, 1.0]])
    with pytest.raises(InvalidDataError, match="nonfinite='drop'"):
        finite_rows({"x": bad}, "raise", "t")
    np.testing.assert_array_equal(
        finite_rows({"x": bad}, "drop", "t"), [False, True, False]
    )
    with pytest.raises(InvalidDataError, match="every row"):
        finite_rows({"x": np.full((2, 1), np.nan)}, "drop", "t")
