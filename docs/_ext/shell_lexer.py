# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Shell blocks with their commands and their flags told apart.

Pygments' Bash lexer is written for scripts: it knows a keyword, a builtin, a variable
and a string, and everything else is text. A block of this site is a command line, most
of which is exactly that everything else -- ``uv sync --group docs`` comes out in one
colour. This lexer is that one with two things named: the command a line begins with,
and each flag handed to it. Registered for ``bash``, ``sh`` and ``shell``, so a block is
written as it was. The lexer is GWFlex's.
"""

from pygments.lexer import bygroups, inherit
from pygments.lexers.shell import BashLexer
from pygments.token import Name, Operator, Whitespace
from sphinx.application import Sphinx


#: A command's name: a word, or a path to one.
_COMMAND = r"[\w./][\w./+-]*"


class CommandLineLexer(BashLexer):
    """Bash, with a line's command and a command's flags as tokens of their own."""

    name = "Shell commands"
    aliases = []  # reached by the names it is registered under, not looked up
    tokens = {
        "root": [
            # Kept from the whitespace rule, which would take a line's indentation
            # with the newline and leave the next rule no line to begin at.
            (r"\n", Whitespace),
            # The word a line begins with, where the line is not the continuation of
            # the one before it: not an assignment, which is followed by `=`.
            (
                rf"(?<!\\\n)^([ \t]*)({_COMMAND})(?=[ \t\n]|$)",
                bygroups(Whitespace, Name.Function),
            ),
            # And the word after a pipe, a list operator or a semicolon.
            (
                rf"(\|\|?|&&|;)([ \t]*)({_COMMAND})(?=[ \t\n]|$)",
                bygroups(Operator, Whitespace, Name.Function),
            ),
            # A flag: `-o`, `--model-cfg`, and the name half of `--flag=value`. A tag
            # to Pygments, which is the name every style has a colour of its own for.
            (r"(?<![\w-])--?[A-Za-z][\w-]*", Name.Tag),
            inherit,
        ],
    }


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the lexer under every name a shell block is written with."""
    for alias in ("bash", "sh", "shell"):
        app.add_lexer(alias, CommandLineLexer)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
