# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The configuration models of the injection loaders."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FilePath,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

from ..config import LoaderConfig
from ..cosmology import DEFAULT_COSMOLOGY, available_cosmologies


class DetectionConfig(BaseModel):
    """What "found" means: the thresholds an injection has to clear.

    An injection is found if it clears *any* configured criterion, the union the
    catalogues themselves are assembled under. The thresholds are a choice, and the
    one the catalogue being analysed was cut at.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: An injection is found if some pipeline's inverse false-alarm rate, in years,
    #: is above this. ``None`` applies no such criterion.
    ifar_threshold_yr: PositiveFloat | None = 1.0
    #: The columns holding inverse false-alarm rates in years. ``None`` finds them by
    #: name: every column with ``ifar`` in it, or failing that every false-alarm-rate
    #: column (``far_*``, ``*_far``), inverted.
    ifar_columns: tuple[str, ...] | None = None
    #: An injection is found if its signal-to-noise ratio is above this. ``None``
    #: applies no such criterion.
    snr_threshold: PositiveFloat | None = None
    #: The column ``snr_threshold`` is applied to, on every row. Left unset, a loader
    #: that knows its format's own rule applies that; one that does not, refuses.
    snr_column: str | None = None

    @model_validator(mode="after")
    def _some_criterion(self) -> Self:
        if self.ifar_threshold_yr is None and self.snr_threshold is None:
            raise ValueError(
                "an injection counts as found by clearing some threshold, and neither"
                " ifar_threshold_yr nor snr_threshold is set; to keep every row, set"
                " the loader's `detection` to null"
            )
        if self.snr_column is not None and self.snr_threshold is None:
            raise ValueError("snr_column is given without an snr_threshold to apply")
        return self


class DrawPriorConfig(BaseModel):
    r"""That the density the injections were drawn from is wanted, and over what.

    Leaving a loader's ``draw_prior`` unset loads no density at all. Setting it loads
    the logarithm of the draw density as ``InjectionSet.log_draw_prior``; the
    injections themselves are never reweighted or resampled.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: The column holding the density over the native coordinates. ``None`` asks the
    #: loader to find it the way its format states it; a loader with no such
    #: knowledge refuses.
    column: str | None = None
    #: Whether ``column`` holds the logarithm of the density.
    column_is_log: bool = False
    #: A column the density is divided by: the share of a mixture each row stands for.
    weights_column: str | None = None
    #: ``"parameters"`` carries the density, with its Jacobian, onto the parameters
    #: being loaded; ``"native"`` returns it as the file states it, over source-frame
    #: component masses, redshift and Cartesian spins.
    coordinates: Literal["parameters", "native"] = "parameters"
    #: The largest spin magnitude the campaign drew, read where a spin is integrated
    #: out or replaced by a marginal on the way to ``"parameters"``.
    spin_amax: PositiveFloat = 1.0


#: A lower and an upper bound, either of which may be ``None`` for unbounded.
Range = tuple[float | None, float | None]


class InjectionConfig(LoaderConfig):
    """The settings every injection loader shares.

    A concrete loader's configuration subclasses this, adds where its file is, and
    narrows ``kind``.
    """

    #: The column a parameter is read from, or several to try in order, laid over
    #: the loader's own defaults. Keys are parameter names -- the native coordinates
    #: (``mass_1_source``, ``mass_2_source``, ``redshift``, ``spin_1x`` ...) every
    #: derived parameter is computed from, or any plain column asked for.
    columns: dict[str, str | tuple[str, ...]] = Field(default_factory=dict)
    #: What "found" means. ``None`` keeps every row, for a file that holds only the
    #: injections that were recovered.
    detection: DetectionConfig | None = Field(default_factory=DetectionConfig)
    #: Whether, and how, the draw density is loaded. ``None`` loads none.
    draw_prior: DrawPriorConfig | None = None
    #: Ranges on the loaded parameters; an injection outside any of them is left out.
    #: The bounds are inclusive.
    cuts: dict[str, Range] = Field(default_factory=dict)
    #: Further columns to carry along for the kept injections, as they are stored:
    #: detection statistics, say.
    extra_columns: tuple[str, ...] = ()
    #: The cosmology a luminosity distance is derived with, by name.
    cosmology: str = DEFAULT_COSMOLOGY
    #: How many injections the campaign drew, found or not. ``None`` takes what the
    #: file states.
    total_generated: PositiveInt | None = None
    #: The observing time the campaign covers, in years. ``None`` takes what the
    #: file states.
    analysis_time_yr: PositiveFloat | None = None

    @field_validator("cosmology")
    @classmethod
    def _known_cosmology(cls, name: str) -> str:
        if name not in available_cosmologies():
            raise ValueError(
                f"'{name}' is not a known cosmology; the choices are"
                f" {list(available_cosmologies())}"
            )
        return name

    @model_validator(mode="after")
    def _cuts_are_on_parameters(self) -> Self:
        unknown = sorted(set(self.cuts) - set(self.parameters))
        if unknown:
            raise ValueError(
                f"cuts are on the loaded parameters, and {unknown} are not among"
                f" {list(self.parameters)}"
            )
        for name, (low, high) in self.cuts.items():
            if low is not None and high is not None and not low < high:
                raise ValueError(
                    f"the cut on '{name}' is [{low}, {high}], which is empty"
                )
        return self


#: Where the LVK releases keep the table: the ``injections`` group of an O3 file, or
#: the ``events`` compound dataset of a multi-run mixture.
LVK_GROUPS: tuple[str, ...] = ("injections", "events")

#: The attributes an LVK release states its observing time in seconds under.
LVK_ANALYSIS_TIME_ATTRS: tuple[str, ...] = (
    "analysis_time_s",
    "total_analysis_time",
    "analysis_time",
)


class LVKInjectionConfig(InjectionConfig):
    """An LVK sensitivity-estimate file: the O3 releases and the O4a-era mixtures."""

    kind: Literal["lvk-injections"] = "lvk-injections"
    #: The HDF5 file. It has to exist when the configuration is built.
    file: FilePath
    #: The table inside the file, or several paths to try in order.
    group: Annotated[tuple[str, ...], Field(min_length=1)] = LVK_GROUPS
    #: The attribute the number of injections drawn is stated under.
    total_generated_attr: str = "total_generated"
    #: The attributes the observing time, in seconds, may be stated under, in order.
    analysis_time_attrs: tuple[str, ...] = LVK_ANALYSIS_TIME_ATTRS
    #: The column a mixture's draw density is divided by where the file has it, when
    #: the density is found by the releases' own rule (``draw_prior.column`` unset).
    #: ``None`` never divides.
    mixture_weights: str | None = "weights"
