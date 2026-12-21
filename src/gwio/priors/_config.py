# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""How a parameter-estimation prior is stated in a configuration."""

from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    PositiveFloat,
    field_validator,
    model_validator,
)

from ..cosmology import DEFAULT_COSMOLOGY, available_cosmologies


#: The prior the samples were drawn under, in the masses.
#: ``"flat-detector-components"`` is the LVK default;
#: ``"flat-detector-chirp-mass-ratio"`` is a run that sampled flat in
#: :math:`(\mathcal{M}, q)`; ``"flat-source-components"`` is a synthetic study that
#: drew in the source frame.
MassPrior = Literal[
    "flat-detector-components",
    "flat-detector-chirp-mass-ratio",
    "flat-source-components",
]

#: The prior in the spins. ``"component"`` is magnitudes uniform on
#: :math:`[0, a_{\max}]` and isotropic orientations, the LVK default.
SpinPrior = Literal["component"]

#: The prior in the distance. ``"euclidean"`` is :math:`p(d_L) \propto d_L^2`, the LVK
#: default for the ``nocosmo`` samples; ``"comoving"`` is uniform in comoving volume
#: and source-frame time, which the ``cosmo`` samples were reweighted to.
DistancePrior = Literal["euclidean", "comoving"]


class PriorConfig(BaseModel):
    r"""The prior a set of posterior samples was drawn under: one of three routes.

    * ``column`` names a column of the posterior table holding the prior of each
      sample, already over the parameters being loaded; ``column_is_log`` says
      whether it holds :math:`\log\pi` (the default) or :math:`\pi`.
    * ``flat=True`` states that the samples were drawn under a prior flat in exactly
      the parameters being loaded, so :math:`\log\pi = 0`. It is a claim, which is why
      it has to be made rather than being what an empty configuration means.
    * ``mass``, ``distance`` and ``spin`` name the standard priors, and the density
      over the loaded parameters is computed from the samples, Jacobians included.
      Any of the three may be left unset, meaning that factor is not included.

    The routes are exclusive: a column is the whole prior already, and adding a named
    factor to it would count that factor twice. Leaving the loader's ``prior`` unset
    altogether is the fourth choice -- no prior is evaluated and none is assumed.

    Every density is unnormalised: a named prior is correct up to a constant that
    does not depend on the sample, which is all an importance weight needs.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str | None = None
    column_is_log: bool = True
    flat: bool = False
    mass: MassPrior | None = None
    distance: DistancePrior | None = None
    spin: SpinPrior | None = None
    #: The largest spin magnitude the prior allowed; read only by ``spin``.
    spin_amax: PositiveFloat = 1.0
    #: The cosmology a distance prior and a frame change are computed with, by name.
    cosmology: str = DEFAULT_COSMOLOGY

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
    def _one_route(self) -> Self:
        named = any(x is not None for x in (self.mass, self.distance, self.spin))
        routes = int(self.column is not None) + int(self.flat) + int(named)
        if routes == 0:
            raise ValueError(
                "a prior has to be stated: a column holding it, flat=true, or the"
                " mass/distance/spin prior the samples were drawn under. To evaluate"
                " no prior at all, leave the loader's `prior` unset"
            )
        if routes > 1:
            raise ValueError(
                "a column, flat=true and a named mass/distance/spin prior are three"
                " routes to the same number; give one of them"
            )
        return self
