# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Prior configuration, and the densities moved between coordinates."""

from ._config import (
    DistancePrior as DistancePrior,
    MassPrior as MassPrior,
    PriorConfig as PriorConfig,
    SpinPrior as SpinPrior,
)
from ._coordinates import (
    chirp_mass_jacobian as chirp_mass_jacobian,
    linear_names as linear_names,
    LOG_MASSES as LOG_MASSES,
    mass_pair as mass_pair,
    MassPair as MassPair,
)
from ._dilog import dilog as dilog, dilog_complex as dilog_complex
from ._injections import (
    derive_injections as derive_injections,
    DerivedInjections as DerivedInjections,
    NATIVE_PARAMETERS as NATIVE_PARAMETERS,
)
from ._pe import log_pe_prior as log_pe_prior
from ._spins import (
    aligned_spin_prior as aligned_spin_prior,
    chi_effective_chi_p_prior as chi_effective_chi_p_prior,
    chi_effective_prior as chi_effective_prior,
)
