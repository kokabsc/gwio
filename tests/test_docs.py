"""The documentation's examples run.

Every block fenced as ```` ```python ```` in a page is executed, in order, in one
namespace per page and in an empty working directory. A block that is illustration and
not meant to run is written as a ```` ```{code-block} python ```` directive.
"""

import re
from pathlib import Path

import pytest

from gwio.loader import _LOADERS


DOCS = Path(__file__).parent.parent / "docs"
PAGES = sorted(
    path
    for path in DOCS.glob("*.md")
    if re.search(r"^```python$", path.read_text(), re.M)
)
_BLOCK = re.compile(r"^```python\n(.*?)^```$", re.M | re.S)


def test_the_pages_with_examples_are_found():
    assert {"index.md", "getting_started.md", "configuration.md", "extending.md"} <= {
        page.name for page in PAGES
    }


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_examples_run(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    registered = dict(_LOADERS)
    namespace: dict = {"__name__": f"docs_{page.stem}"}
    try:
        for number, block in enumerate(_BLOCK.findall(page.read_text()), start=1):
            try:
                exec(compile(block, f"{page.name}[block {number}]", "exec"), namespace)
            except Exception as error:
                raise AssertionError(
                    f"block {number} of {page.name} failed: {error!r}\n{block}"
                ) from error
    finally:
        _LOADERS.clear()
        _LOADERS.update(registered)
