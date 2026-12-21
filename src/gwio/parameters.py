# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The names of the event parameters, as one closed vocabulary."""

import enum


@enum.unique
class Parameters(enum.StrEnum):
    r"""The parameters the package knows how to derive or to write a prior over.

    A member *is* its string -- ``Parameters.REDSHIFT == "redshift"``, and it formats,
    hashes and serialises as that string -- so a member and its spelling are
    interchangeable everywhere, a JSON file included. What the enum buys is that
    ``mass_1`` (detector frame) and ``mass_1_source`` (source frame) cannot be mixed up
    by a typo: a name that does not exist fails where it is written.

    The spellings are those of the GWTC parameter-estimation releases. A loader is not
    limited to these names: any other string in a configuration's ``parameters`` is
    read as the column of that name, with no prior or change of variables attached.
    """

    CHI_1 = "chi_1"
    CHI_2 = "chi_2"
    CHIRP_MASS_DETECTED = "chirp_mass"
    CHIRP_MASS_SOURCE = "chirp_mass_source"
    COS_TILT_1 = "cos_tilt_1"
    COS_TILT_2 = "cos_tilt_2"
    EFFECTIVE_SPIN = "chi_eff"
    LOG_PRIMARY_MASS_DETECTED = "log_mass_1"
    LOG_PRIMARY_MASS_SOURCE = "log_mass_1_source"
    LOG_SECONDARY_MASS_DETECTED = "log_mass_2"
    LOG_SECONDARY_MASS_SOURCE = "log_mass_2_source"
    LUMINOSITY_DISTANCE = "luminosity_distance"
    MASS_RATIO = "mass_ratio"
    PRECESSING_SPIN = "chi_p"
    PRIMARY_MASS_DETECTED = "mass_1"
    PRIMARY_MASS_SOURCE = "mass_1_source"
    PRIMARY_SPIN_MAGNITUDE = "a_1"
    PRIMARY_SPIN_X = "spin_1x"
    PRIMARY_SPIN_Y = "spin_1y"
    PRIMARY_SPIN_Z = "spin_1z"
    REDSHIFT = "redshift"
    SECONDARY_MASS_DETECTED = "mass_2"
    SECONDARY_MASS_SOURCE = "mass_2_source"
    SECONDARY_SPIN_MAGNITUDE = "a_2"
    SECONDARY_SPIN_X = "spin_2x"
    SECONDARY_SPIN_Y = "spin_2y"
    SECONDARY_SPIN_Z = "spin_2z"
