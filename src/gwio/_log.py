# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The package's logger: the standard library's, under the name ``gwio``.

Silent unless the application configures logging, as a library's should be. What is
logged is what a read decided that the configuration did not state: which dataset a
file was read at, how many injections were found, how many rows were dropped.
"""

import logging


logger = logging.getLogger("gwio")
logger.addHandler(logging.NullHandler())
