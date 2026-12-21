# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""What every loader configuration is, and how one is read from JSON."""

import json
import os
from typing import Annotated, Any, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from .errors import ConfigurationError
from .tables import NonFinitePolicy


def read_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    """The object a JSON file holds.

    A configuration is one JSON object, its fields by name, so a file that is missing,
    is not JSON, or is JSON of another kind is the same thing to whoever passed its
    path: a statement about that file.

    Raises
    ------
    ConfigurationError
        If the file cannot be read, is not JSON, or does not hold an object.
    """
    name = os.fspath(path)
    try:
        with open(name, encoding="utf-8") as file:
            content = json.load(file)
    except OSError as error:
        raise ConfigurationError(f"'{name}' cannot be read: {error}") from error
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"'{name}' is not valid JSON: {error}") from error
    if not isinstance(content, dict):
        raise ConfigurationError(
            f"'{name}' holds a JSON {type(content).__name__}, and a configuration is"
            " an object: its fields by name"
        )
    return content


def _unique(names: tuple[str, ...]) -> tuple[str, ...]:
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"parameters are named once each; repeated: {repeated}")
    return names


#: The parameters a loader returns, in order: at least one name, none repeated.
ParameterNames = Annotated[
    tuple[str, ...], Field(min_length=1), AfterValidator(_unique)
]


class LoaderConfig(BaseModel):
    """The validated description of a dataset: where it is and how it is read.

    A configuration is data and holds no reading logic; a :class:`~gwio.Loader` is built
    from one and does the reading. It is a ``pydantic`` model with unknown fields
    forbidden, because a misspelled key in a plain dictionary is a default silently
    taken, while here it is a ``ValidationError`` naming the key. It is frozen, so the
    configuration a result was loaded under cannot drift from the one that is written
    down.

    Every concrete configuration declares ``kind`` as a ``Literal`` with a default: the
    name its loader is registered under and the key a JSON file is dispatched on.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: The name of the loader this configures. Concrete models narrow it to a
    #: ``Literal`` with a default.
    kind: str
    #: The parameters to return, in the order of the columns of ``samples``.
    parameters: ParameterNames
    #: What is done with a row holding a non-finite value: ``"raise"`` refuses the
    #: file, ``"drop"`` leaves the row out and logs how many were. Never silent.
    nonfinite: NonFinitePolicy = "raise"

    @classmethod
    def from_json(cls, path: str | os.PathLike[str], **overrides: Any) -> Self:
        """The configuration a JSON file describes.

        The file is an object of this model's fields. ``overrides`` are fields the
        caller supplies beside the file -- the ``parameters`` a study states once,
        say -- and a field given both ways is refused rather than settled silently
        for either. A relative path inside the file is relative to the working
        directory, as it would be in Python.

        Raises
        ------
        ConfigurationError
            If the file is not a JSON object or repeats an override.
        pydantic.ValidationError
            If what it holds is not a valid configuration of this kind.
        """
        content = read_json(path)
        twice = sorted(set(content) & set(overrides))
        if twice:
            raise ConfigurationError(
                f"'{os.fspath(path)}' holds {twice}, which the caller supplies as"
                " well; a field is stated in one place"
            )
        return cls.model_validate({**content, **overrides})

    def to_json(self, path: str | os.PathLike[str]) -> None:
        """Write the configuration as JSON that :meth:`from_json` reads back."""
        with open(path, "w", encoding="utf-8") as file:
            file.write(self.model_dump_json(indent=2))
            file.write("\n")
