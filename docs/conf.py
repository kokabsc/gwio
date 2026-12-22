# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""The Sphinx configuration of the site.

The pages are Markdown, read by MyST; the API Reference is the docstrings, which are
reStructuredText under numpydoc sections, read by autodoc and napoleon. The build
imports the package, so it needs the package's own dependencies beside the ``docs``
group. The theme and its settings are GWFlex's.
"""

import os
import sys

from docutils import nodes


sys.path.insert(0, os.path.abspath("_ext"))

from gwio import __version__  # noqa: E402


project = "GWIO"
author = "The GWIO Authors"
copyright = "2026, The GWIO Authors"  # noqa: A001
release = __version__
version = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
    # This repository's own, in ``_ext``.
    "attribute_colons",
    "public_data",
    "shell_lexer",
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# An unresolved reference is a warning, and the build is run with ``-W``: a name a
# docstring points at that is not there fails the build and not a reader.
nitpicky = True
# What a signature's annotations name and no inventory holds: h5py's and pydantic's
# classes by the private modules they say they are from, type variables, and this
# package's own private modules. A docstring's own references are to public names.
nitpick_ignore_regex = [
    ("py:class", r"h5py\..*"),
    ("py:class", r"pydantic.*"),
    ("py:class", r"annotated_types\..*"),
    ("py:class", r"pathlib\._local\.Path"),
    ("py:class", r"FieldInfo|MinLen|NoneType|PydanticUndefined|Gt|AfterValidator"),
    ("py:class", r"gwio(\.\w+)*\._\w+(\.\w+)*"),
    ("py:class", r"(gwio(\.\w+)*\.)?(ConfigT|EventConfigT|DataT|LoaderT)"),
    ("py:class", r"numpy\.random\._generator\.Generator"),
    ("py:obj", r"gwio(\.\w+)*\.(ConfigT|EventConfigT|DataT|LoaderT)"),
    ("py:exc", r"pydantic\..*"),
]
# `FilePath` is `Annotated[Path, PathType("file")]`, and a signature's `"file"` is looked
# up as a name: it matches the `file` field of every configuration that has one. That
# ambiguity, and it alone, is `ref.python`; a reference that is not found still fails.
suppress_warnings = ["ref.python"]
# A function is named as the docstring names it, which writes a call where it means one.
add_function_parentheses = False

# -- Markdown pages ----------------------------------------------------------------

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
# A heading down to the third level is a target, so ``page.md#a-heading`` resolves.
myst_heading_anchors = 3

# -- The API Reference -------------------------------------------------------------

# A public name is listed whether or not anything is said of it, in the order the
# source has it. What pydantic adds to every model is left out: it is pydantic's.
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
    "exclude-members": "model_config, model_fields, model_computed_fields,"
    " model_post_init",
}
autoclass_content = "class"
autodoc_typehints = "signature"
autodoc_typehints_format = "short"

# The docstrings are numpydoc's. A parameter is rendered with its type as the docstring
# writes it and not as a reference, the type there being prose as often as a name.
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = False
napoleon_use_rtype = False
napoleon_use_ivar = False

# What a reference to somebody else's object links to; fetched at every build.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pydantic": ("https://docs.pydantic.dev/latest/", None),
}

# -- The pages as HTML -------------------------------------------------------------

html_theme = "sphinx_rtd_theme"
# Code is set light on dark, in GitHub's dark palette. A shell block is read by
# `_ext/shell_lexer.py`, so that a command and its flags are tokens.
pygments_style = "github-dark"
html_theme_options = {
    "collapse_navigation": False,
    "logo_only": True,
    "navigation_depth": 3,
    # The logo is drawn for a dark ground.
    "style_nav_header_background": "#111111",
}
html_logo = "assets/gwio-logo-on-dark.svg"
html_favicon = "assets/favicon.svg"
html_static_path = ["_static"]
html_css_files = ["gwio.css"]


def number_lines(app, doctree) -> None:
    """Number the lines of every block of code that has more than one.

    Sphinx numbers a block that asks for it and has no setting for all of them; this
    asks on behalf of each, a page's and a docstring's alike. A block of one line is
    left bare. The numbers are not selected with the code and the copy button leaves
    them out.
    """
    for block in doctree.findall(nodes.literal_block):
        if "\n" in block.astext().strip("\n"):
            block["linenos"] = True


def setup(app) -> None:
    """Connect what this file itself adds to the build."""
    app.connect("doctree-read", number_lines)
