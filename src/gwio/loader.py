# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The loader base class and the registry JSON configurations are dispatched through."""

import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, cast, ClassVar, Generic, Self, TypeVar

from .config import LoaderConfig, read_json
from .errors import ConfigurationError


ConfigT = TypeVar("ConfigT", bound=LoaderConfig)
DataT = TypeVar("DataT")


class Loader(ABC, Generic[ConfigT, DataT]):
    """A configuration and the reading it describes.

    The two are separate objects on purpose. The configuration is the user-facing
    half: a ``pydantic`` model that can be written to JSON, compared and validated
    without touching a data file's contents. The loader is the other half: it holds
    the configuration as ``self.config`` and implements :meth:`load`.

    A subclass sets ``config_class`` and implements ``load``. The two category bases,
    :class:`~gwio.InjectionLoader` and :class:`~gwio.CatalogLoader`, implement
    ``load`` as a fixed pipeline over a few small hooks, so a new file format is a
    subclass that overrides one hook, not a rewrite.

    Parameters
    ----------
    config : LoaderConfig | Mapping[str, Any] | None
        The configuration, as an instance of ``config_class`` or a mapping of its
        fields. Omit it to give the fields as keywords.
    **fields : Any
        The configuration's fields, where ``config`` is omitted.
    """

    #: The configuration model this loader is built from.
    config_class: ClassVar[type[LoaderConfig]]

    def __init__(
        self, config: ConfigT | Mapping[str, Any] | None = None, /, **fields: Any
    ) -> None:
        if config is not None and fields:
            raise ConfigurationError(
                f"{type(self).__name__} takes a configuration or its fields as"
                " keywords, not both"
            )
        if isinstance(config, LoaderConfig):
            if not isinstance(config, self.config_class):
                raise ConfigurationError(
                    f"{type(self).__name__} is configured by"
                    f" {self.config_class.__name__}, not {type(config).__name__}"
                )
            validated: LoaderConfig = config
        else:
            validated = self.config_class.model_validate(
                dict(config) if config is not None else fields
            )
        # `config_class` is the model `ConfigT` names, which a class variable cannot
        # say in its annotation.
        self.config: ConfigT = cast(ConfigT, validated)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.config!r})"

    @classmethod
    def kind(cls) -> str:
        """The name this loader's configurations carry in their ``kind`` field."""
        default = cls.config_class.model_fields["kind"].default
        if not isinstance(default, str):
            raise ConfigurationError(
                f"{cls.config_class.__name__}.kind has no default; declare it as"
                ' `kind: Literal["my-name"] = "my-name"`'
            )
        return default

    @classmethod
    def from_json(cls, path: str | os.PathLike[str], **overrides: Any) -> Self:
        """The loader a JSON file configures; see :meth:`gwio.LoaderConfig.from_json`.

        The file may omit ``kind``, the class being stated by the call; a ``kind``
        naming a different loader is refused by validation.
        """
        return cls(cast(ConfigT, cls.config_class.from_json(path, **overrides)))

    @abstractmethod
    def load(self) -> DataT:
        """Read the data the configuration describes."""
        raise NotImplementedError


_LOADERS: dict[str, type[Loader[Any, Any]]] = {}

LoaderT = TypeVar("LoaderT", bound=type[Loader[Any, Any]])


def register_loader(cls: LoaderT) -> LoaderT:
    """Class decorator: make a loader constructible from JSON by its ``kind``.

    The name is the default of the ``kind`` field of the loader's ``config_class``,
    so it is stated once. Registering is all it takes for
    :func:`loader_from_json` and :func:`loader_from_config` to build the loader; no
    other part of the package is edited.

    Raises
    ------
    ConfigurationError
        If the class has no ``config_class`` with a default ``kind``, or the name is
        already taken by a different class.
    """
    if not isinstance(getattr(cls, "config_class", None), type) or not issubclass(
        cls.config_class, LoaderConfig
    ):
        raise ConfigurationError(
            f"{cls.__name__} must set `config_class` to a LoaderConfig subclass"
        )
    kind = cls.kind()
    existing = _LOADERS.get(kind)
    if existing is not None and existing is not cls:
        raise ConfigurationError(
            f"the kind '{kind}' is already registered to {existing.__name__}"
        )
    _LOADERS[kind] = cls
    return cls


def available_loaders() -> tuple[str, ...]:
    """Every registered ``kind``, sorted."""
    return tuple(sorted(_LOADERS))


def get_loader_class(kind: str) -> type[Loader[Any, Any]]:
    """The loader class registered under ``kind``.

    Raises
    ------
    ConfigurationError
        If nothing is registered under it.
    """
    try:
        return _LOADERS[kind]
    except KeyError:
        raise ConfigurationError(
            f"no loader is registered under kind '{kind}'; the registered kinds are"
            f" {list(available_loaders())}"
        ) from None


def loader_from_config(
    config: LoaderConfig | Mapping[str, Any],
) -> Loader[Any, Any]:
    """The loader for a configuration, chosen by its ``kind``.

    Raises
    ------
    ConfigurationError
        If a mapping has no ``kind``, or no loader is registered under it.
    """
    if isinstance(config, LoaderConfig):
        return get_loader_class(config.kind)(config)
    if "kind" not in config:
        raise ConfigurationError(
            "a configuration is dispatched on its 'kind', and this one has none;"
            f" the registered kinds are {list(available_loaders())}"
        )
    return get_loader_class(config["kind"])(config)


def loader_from_json(
    path: str | os.PathLike[str], **overrides: Any
) -> Loader[Any, Any]:
    """The loader a JSON file configures, chosen by the file's ``kind``.

    ``overrides`` are fields supplied beside the file, as in
    :meth:`gwio.LoaderConfig.from_json`.
    """
    content = read_json(path)
    twice = sorted(set(content) & set(overrides))
    if twice:
        raise ConfigurationError(
            f"'{os.fspath(path)}' holds {twice}, which the caller supplies as well;"
            " a field is stated in one place"
        )
    try:
        return loader_from_config({**content, **overrides})
    except ConfigurationError as error:
        raise ConfigurationError(f"'{os.fspath(path)}': {error}") from error
