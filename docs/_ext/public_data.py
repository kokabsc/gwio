# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""A module's constants, listed where the module is documented.

autodoc lists a class or a function of a module by what it is, and a constant only where
the module's own source has a ``#:`` comment above it. Two kinds of constant here have
none there and would be left out: one a subpackage re-exports, whose comment is above it
in the private module that defines it -- ``gwio.injections.LVK_COLUMNS`` -- and one
nobody commented, which is listed bare. Before the build reads anything, each is entered
in what autodoc knows of its module: with the comment it has where it is defined, or
with nothing said of it, which lists it as any other name nothing is said of is listed.
The extension is GWFlex's.
"""

import ast
import inspect
import sys

from sphinx.application import Sphinx
from sphinx.pycode import ModuleAnalyzer


PACKAGE = "gwio"


def _assigned(tree: ast.Module) -> dict[str, tuple[str | None, str]]:
    """The names a module's own source binds at its top level: for each, the private
    module it is imported from (``None`` where it is assigned here) and its name
    there.
    """
    names: dict[str, tuple[str | None, str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            for alias in node.names:
                names[alias.asname or alias.name] = (node.module, alias.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names[target.id] = (None, target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names[node.target.id] = (None, node.target.id)
    return names


def list_constants(app: Sphinx) -> None:
    """Enter every public constant of every public module of the package."""
    for name, module in sorted(sys.modules.items()):
        if name != PACKAGE and not name.startswith(PACKAGE + "."):
            continue
        if any(part.startswith("_") for part in name.split(".")):
            continue
        try:
            analyzer = ModuleAnalyzer.for_module(name)
            analyzer.analyze()
            bound = _assigned(ast.parse(inspect.getsource(module)))
        except Exception:  # noqa: BLE001 - a module with no source has no constants
            continue
        for member, (origin, original) in bound.items():
            value = vars(module).get(member)
            if member.startswith("_") or ("", member) in analyzer.attr_docs:
                continue
            if inspect.ismodule(value) or inspect.isclass(value):
                continue
            if inspect.isroutine(value):
                continue
            said = [""]
            if origin is not None:
                try:
                    defined = ModuleAnalyzer.for_module(f"{name}.{origin}")
                    defined.analyze()
                    said = defined.attr_docs.get(("", original), said)
                except Exception:  # noqa: BLE001
                    pass
            analyzer.attr_docs["", member] = list(said)


def setup(app: Sphinx) -> dict[str, bool]:
    """Enter the constants once the configuration, which imports the package, is
    read.
    """
    app.connect("builder-inited", list_constants)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
