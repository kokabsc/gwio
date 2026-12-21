# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The loader base class and the registry JSON configurations are dispatched through."""

import enum
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, cast, ClassVar, Generic, Self, TypeVar

from .config import LoaderConfig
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
    def from_json(cls, path: str | os.PathLike[str], **overrides: Any) -> Self:
        """The loader a JSON file configures; see :meth:`gwio.LoaderConfig.from_json`.

        The class is stated by the call, so the file holds the configuration's fields
        and nothing else.
        """
        return cls(cast(ConfigT, cls.config_class.from_json(path, **overrides)))

    @abstractmethod
    def load(self) -> DataT:
        """Read the data the configuration describes."""
        raise NotImplementedError


class LoaderKind(enum.StrEnum):
    """The names the loaders of this package are registered under.

    The ``kind`` argument of :func:`loader_from_json`, :func:`loader_from_config` and
    :func:`get_loader_class` is one of these: ``LoaderKind.GWTC`` cannot be misspelled
    the way ``"gwtc"`` can, and an editor lists the choices. A member is a ``str``,
    equal to its value, so the plain string is accepted wherever a member is.

    A loader registered outside this package is not a member, an enumeration being
    closed once it is defined; it is asked for by the string it was registered under.
    """

    GWTC = "gwtc"
    GWTC_EVENT = "gwtc-event"
    LVK_INJECTIONS = "lvk-injections"


_LOADERS: dict[str, type[Loader[Any, Any]]] = {}

LoaderT = TypeVar("LoaderT", bound=type[Loader[Any, Any]])


def register_loader(kind: LoaderKind | str) -> Callable[[LoaderT], LoaderT]:
    """Class decorator: register a loader under the name ``kind``.

    The name is how a caller that does not hold the class asks for it:
    :func:`get_loader_class`, :func:`loader_from_json` and :func:`loader_from_config`
    take it as an argument. Registering is all it takes; no other part of the package
    is edited. A configuration does not carry the name.

    Raises
    ------
    ConfigurationError
        If ``kind`` is not a non-empty string, the class has no ``config_class``, or
        the name is already taken by a different class.
    """
    if not isinstance(kind, str) or not kind:
        raise ConfigurationError(
            "register_loader takes the name to register under, as in"
            ' `@register_loader("my-loader")`'
        )

    def register(cls: LoaderT) -> LoaderT:
        if not isinstance(getattr(cls, "config_class", None), type) or not issubclass(
            cls.config_class, LoaderConfig
        ):
            raise ConfigurationError(
                f"{cls.__name__} must set `config_class` to a LoaderConfig subclass"
            )
        existing = _LOADERS.get(str(kind))
        if existing is not None and existing is not cls:
            raise ConfigurationError(
                f"the kind '{kind}' is already registered to {existing.__name__}"
            )
        _LOADERS[str(kind)] = cls
        return cls

    return register


def available_loaders() -> tuple[str, ...]:
    """Every registered ``kind``, sorted: the members of :class:`LoaderKind` and the
    names of any loader registered beside them.
    """
    return tuple(sorted(_LOADERS))


def get_loader_class(kind: LoaderKind | str) -> type[Loader[Any, Any]]:
    """The loader class registered under ``kind``: a :class:`LoaderKind`, or the name of
    a loader registered outside this package.

    Raises
    ------
    ConfigurationError
        If nothing is registered under it.
    """
    try:
        return _LOADERS[str(kind)]
    except KeyError:
        raise ConfigurationError(
            f"no loader is registered under kind '{kind}'; the registered kinds are"
            f" {list(available_loaders())}"
        ) from None


def loader_from_config(
    config: LoaderConfig | Mapping[str, Any], kind: LoaderKind | str | None = None
) -> Loader[Any, Any]:
    """The loader for a configuration.

    With ``kind``, the loader registered under that name, built from a configuration
    or from a mapping of its fields. Without it, ``config`` has to be a configuration
    object, and the loader is the registered one whose ``config_class`` is its type.

    Raises
    ------
    ConfigurationError
        If no loader is registered under ``kind``; or, without ``kind``, if ``config``
        is a mapping, or no registered loader is configured by its type.
    """
    if kind is not None:
        return get_loader_class(kind)(config)
    if not isinstance(config, LoaderConfig):
        raise ConfigurationError(
            "a mapping of fields does not say which loader it configures; pass"
            f" `kind`, one of {list(available_loaders())}"
        )
    for cls in _LOADERS.values():
        if cls.config_class is type(config):
            return cls(config)
    raise ConfigurationError(
        f"no registered loader is configured by {type(config).__name__}; build the"
        " loader from its class, or pass `kind`"
    )


def loader_from_json(
    path: str | os.PathLike[str], kind: LoaderKind | str, **overrides: Any
) -> Loader[Any, Any]:
    """The loader registered under ``kind``, configured by a JSON file.

    For a caller that holds a name and not a class; with the class in hand,
    ``LoaderClass.from_json(path)`` is the same thing. ``overrides`` are fields
    supplied beside the file, as in :meth:`gwio.LoaderConfig.from_json`.

    Raises
    ------
    ConfigurationError
        If no loader is registered under ``kind``, or the file is not a JSON object
        or repeats an override.
    """
    return get_loader_class(kind).from_json(path, **overrides)
