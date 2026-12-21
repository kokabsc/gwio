# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""An attribute's description, kept whole when it has a colon in it.

napoleon reads the first line of what is said of an attribute as "type: what it is", so
a sentence with a colon in it loses its first half to a type nobody wrote. The colons of
that line are held out of napoleon's sight and put back after it. The hook is GWFlex's,
from its ``author_sections`` extension.
"""

from sphinx.application import Sphinx


#: What stands for a colon while napoleon reads an attribute's first line.
_HELD_COLON = "\x01"


def hold(app: Sphinx, what: str, name: str, obj, options, lines: list[str]) -> None:
    """Hide, in place, the colons of an attribute's first line."""
    if what in {"attribute", "data", "property"} and lines:
        lines[0] = lines[0].replace(":", _HELD_COLON)


def restore(app: Sphinx, what: str, name: str, obj, options, lines: list[str]) -> None:
    """Put back, in place, the colons :func:`hold` hid."""
    lines[:] = [line.replace(_HELD_COLON, ":") for line in lines]


def setup(app: Sphinx) -> dict[str, bool]:
    """Connect one hook ahead of napoleon's, which is at the default priority, and one
    behind it.
    """
    app.setup_extension("sphinx.ext.autodoc")
    app.connect("autodoc-process-docstring", hold, priority=400)
    app.connect("autodoc-process-docstring", restore, priority=600)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
