# Copyright 2026 The gwio Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare two pytest-benchmark JSON files and write the comparison as Markdown.

Run as ``python benchmarks/compare.py BASE.json HEAD.json``. The table goes to standard
output; the exit status is 0 whatever the timings say, since a shared CI runner is too
noisy for a threshold to fail a build on.
"""

import argparse
import json
from pathlib import Path


#: The first line of the comment, by which the workflow finds it to update it.
MARKER = "<!-- gwio-benchmarks -->"


def read(path: Path) -> dict[str, float]:
    """The median time of every benchmark in a pytest-benchmark file, in seconds."""
    if not path.is_file():
        return {}
    report = json.loads(path.read_text())
    return {
        bench["fullname"].removeprefix("benchmarks/"): bench["stats"]["median"]
        for bench in report.get("benchmarks", [])
    }


def show(seconds: float) -> str:
    """A time in the unit that keeps it between 1 and 1000."""
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6)):
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds / 1e-9:.3g} ns"


def compare(
    base: dict[str, float],
    head: dict[str, float],
    *,
    base_name: str,
    head_name: str,
    threshold: float,
) -> str:
    """The Markdown comparing ``head`` with ``base``, slowest change first."""
    rows = []
    for name in sorted(set(base) | set(head)):
        before, after = base.get(name), head.get(name)
        if before is None or after is None:
            ratio, verdict = float("inf"), "new" if before is None else "removed"
            change = "–"
        else:
            ratio = after / before
            change = f"{ratio - 1.0:+.1%}"
            if ratio > 1.0 + threshold:
                verdict = "🔴 slower"
            elif ratio < 1.0 / (1.0 + threshold):
                verdict = "🟢 faster"
            else:
                verdict = "same"
        rows.append((ratio, name, before, after, change, verdict))
    rows.sort(key=lambda row: (-row[0], row[1]))

    slower = sum(row[5].endswith("slower") for row in rows)
    faster = sum(row[5].endswith("faster") for row in rows)
    lines = [
        MARKER,
        "## Benchmarks",
        "",
        f"`{head_name}` against `{base_name}`: {slower} slower, {faster} faster,"
        f" {len(rows) - slower - faster} unchanged or not comparable.",
        "",
        f"| Benchmark | `{base_name}` | `{head_name}` | Change | |",
        "|---|---:|---:|---:|---|",
    ]
    for _, name, before, after, change, verdict in rows:
        lines.append(
            f"| `{name}` | {show(before) if before is not None else '–'}"
            f" | {show(after) if after is not None else '–'} | {change} | {verdict} |"
        )
    if not rows:
        lines.append("| no benchmark ran | | | | |")
    lines += [
        "",
        f"Median times, both measured in one job on one runner. A change within"
        f" ±{threshold:.0%} is reported as the same: a shared runner is noisy, and a"
        " small difference here is not evidence of one.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", type=Path, help="pytest-benchmark JSON of the base")
    parser.add_argument("head", type=Path, help="pytest-benchmark JSON of the change")
    parser.add_argument("--base-name", default="main")
    parser.add_argument("--head-name", default="PR")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="the relative change below which two times are called the same",
    )
    args = parser.parse_args()
    print(
        compare(
            read(args.base),
            read(args.head),
            base_name=args.base_name,
            head_name=args.head_name,
            threshold=args.threshold,
        ),
        end="",
    )


if __name__ == "__main__":
    main()
