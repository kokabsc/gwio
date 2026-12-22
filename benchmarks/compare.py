# Copyright 2026 The GWIO Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare pytest-benchmark results of two refs and write the report as Markdown.

Run as ``python benchmarks/compare.py --base BASE.json... --head HEAD.json...``, with
one file for every round a ref was measured in. A benchmark's time is its fastest call
over all of a ref's rounds. The report goes to standard output; the exit status is 0
whatever the timings say.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


#: The first line of the comment, by which the workflow finds it to update it.
MARKER = "<!-- gwio-benchmark-report -->"

#: The packages whose versions the report states, as the benchmarks record them.
PACKAGES = ("gwio", "numpy", "h5py", "pydantic")


@dataclass(frozen=True)
class Run:
    """What one ref measured: the best time of each benchmark, and where it ran."""

    times: dict[tuple[str, str], float]
    machine: dict
    rounds: int


@dataclass(frozen=True)
class Row:
    """One benchmark of the report."""

    group: str
    name: str
    base: float | None
    head: float | None
    #: ``-`` slower, ``+`` faster, a space for neither: the marker a diff block colours.
    sign: str
    delta: str
    #: Why the benchmark could not be compared, where it could not.
    note: str = ""


def read(paths: Sequence[Path]) -> Run:
    """The fastest call of every benchmark over the files of one ref."""
    times: dict[tuple[str, str], float] = {}
    machine: dict = {}
    rounds = 0
    for path in paths:
        if not path.is_file():
            continue
        report = json.loads(path.read_text())
        machine = machine or report.get("machine_info", {})
        rounds += 1
        for bench in report.get("benchmarks", []):
            file, _, function = bench["fullname"].partition("::")
            key = (
                Path(file).stem.removeprefix("test_bench_"),
                function.removeprefix("test_"),
            )
            times[key] = min(times.get(key, float("inf")), bench["stats"]["min"])
    return Run(times, machine, rounds)


def show(seconds: float | None) -> str:
    """A time to three significant figures, in the unit that suits it."""
    if seconds is None:
        return "–"
    for unit, scale in (("s", 1.0), ("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)):
        if seconds >= scale or unit == "ns":
            value = seconds / scale
            digits = 2 if value < 10 else 1 if value < 100 else 0
            return f"{value:.{digits}f} {unit}"
    raise AssertionError("unreachable")


def rows_of(base: Run, head: Run, threshold: float, floor: float) -> list[Row]:
    rows = []
    for key in sorted(set(base.times) | set(head.times)):
        before, after = base.times.get(key), head.times.get(key)
        if before is None or after is None:
            note = (
                "new in this PR, or failed on the baseline"
                if before is None
                else "not run on this PR"
            )
            rows.append(Row(*key, before, after, " ", "†", note))
            continue
        change = after / before - 1.0
        delta = f"{change:+.1%}"
        sign = " "
        if abs(change) > threshold:
            if max(before, after) < floor:
                delta = f"({delta})"
            else:
                sign = "-" if change > 0 else "+"
        rows.append(Row(*key, before, after, sign, delta))
    return rows


def table(rows: Sequence[Row]) -> str:
    """A fixed-width table in a diff block, so that a changed row is coloured."""
    cells = [(row.name, show(row.base), show(row.head), row.delta) for row in rows]
    header = ("benchmark", "baseline", "this PR", "Δ")
    widths = [max(len(line[i]) for line in [header, *cells]) for i in range(4)]

    def line(sign: str, values: tuple[str, str, str, str]) -> str:
        name, *numbers = values
        right = "  ".join(v.rjust(w) for v, w in zip(numbers, widths[1:], strict=True))
        return f"{sign} {name.ljust(widths[0])}  {right}".rstrip()

    rule = "─" * (sum(widths) + 8)
    body = [line(row.sign, cell) for row, cell in zip(rows, cells, strict=True)]
    return "\n".join(["```diff", line(" ", header), rule, *body, "```"])


def link(repo_url: str, commit: str) -> str:
    if not commit:
        return "unknown"
    short = f"`{commit[:8]}`"
    return f"[{short}]({repo_url}/commit/{commit})" if repo_url else short


def report(
    base: Run,
    head: Run,
    *,
    base_name: str,
    head_name: str,
    base_commit: str,
    head_commit: str,
    repo_url: str,
    run_url: str,
    threshold: float,
    floor: float,
) -> str:
    """The Markdown report comparing ``head`` with ``base``."""
    rows = rows_of(base, head, threshold, floor)
    slower = [row for row in rows if row.sign == "-"]
    faster = [row for row in rows if row.sign == "+"]
    changed = sorted(slower + faster, key=lambda row: (row.sign != "-", row.name))
    skipped = [row for row in rows if row.note]

    summary = []
    if slower:
        summary.append(f"- run time: {len(slower)} slower")
    if faster:
        summary.append(f"+ run time: {len(faster)} faster")
    if not changed:
        summary.append(f"  run time: unchanged across {len(rows)} benchmarks")
    else:
        summary.append(f"  run time: {len(rows) - len(changed)} unchanged")

    out = [
        MARKER,
        "## Benchmark report",
        "",
        f"**this PR** `{head_name}` at {link(repo_url, head_commit)} vs"
        f" **baseline** `{base_name}` at {link(repo_url, base_commit)}",
        "",
        "```diff",
        *summary,
        "```",
        "",
    ]
    if changed:
        out += [f"### Significant changes ({len(changed)})", "", table(changed), ""]
    out += [
        "<sub>Red is slower, green is faster. A delta in parentheses cleared the"
        " threshold on a measurement below the resolution floor, so it is shown"
        " without being called a change. † marks a benchmark that could not be"
        " compared.</sub>",
        "",
        "<details>",
        "<summary>Full results</summary>",
        "",
    ]
    for group in sorted({row.group for row in rows}):
        out += [f"#### `{group}`", ""]
        out += [table([row for row in rows if row.group == group]), ""]
    if not rows:
        out += ["No benchmark ran.", ""]
    for row in skipped:
        out.append(f"† `{row.group}`: `{row.name}` — {row.note}.")
    if skipped:
        out.append("")
    out += ["</details>", ""]

    def version(run: Run, package: str) -> str:
        return str(run.machine.get("versions", {}).get(package, "unknown"))

    machine = head.machine or base.machine
    cpu = machine.get("cpu", {})
    out += [
        "<details>",
        "<summary>Methodology and environment</summary>",
        "",
        "Each benchmark is set up untimed, warmed up, and then called repeatedly with"
        " the garbage collector off. Its time is the **fastest call**: noise on a"
        " shared runner only ever adds time, so the minimum is the steadiest estimate"
        " of what the code costs.",
        "",
        f"Both refs were measured in one job on one runner, over {head.rounds}"
        " interleaved round(s) whose order alternates, taking the best observation"
        " per benchmark. The runs are pinned to one CPU, numerical libraries are held"
        " to one thread, and the files the loaders read are in memory. Both refs use"
        " the same benchmarks and the same locked dependencies. A result is called"
        f" neutral when it moves less than ±{threshold:.0%}, or when the measurement"
        f" itself is under {floor * 1e3:g} ms, which a shared CI runner cannot resolve.",
        "",
        "| | baseline | this PR |",
        "| --- | --- | --- |",
        f"| ref | `{base_name}` | `{head_name}` |",
        f"| commit | {link(repo_url, base_commit)} | {link(repo_url, head_commit)} |",
    ]
    for package in PACKAGES:
        out.append(
            f"| {package} | {version(base, package)} | {version(head, package)} |"
        )
    python = (base.machine.get("python_version"), head.machine.get("python_version"))
    out += [
        f"| python | {python[0] or 'unknown'} | {python[1] or 'unknown'} |",
        "",
        f"Runner: `{machine.get('system', 'unknown')}-{machine.get('release', '')}"
        f"-{machine.get('machine', '')}`, {cpu.get('count', 'unknown')} CPUs.",
        "",
        "</details>",
    ]
    if run_url:
        out += ["", f"<sub>Produced by [this benchmark run]({run_url}).</sub>"]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--base", type=Path, nargs="+", required=True)
    parser.add_argument("--head", type=Path, nargs="+", required=True)
    parser.add_argument("--base-name", default="main")
    parser.add_argument("--head-name", default="PR")
    parser.add_argument("--base-commit", default="")
    parser.add_argument("--head-commit", default="")
    parser.add_argument("--repo-url", default="")
    parser.add_argument("--run-url", default="")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="the relative change below which two times are called the same",
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=1e-3,
        help="the time in seconds below which a change is shown and not called one",
    )
    args = parser.parse_args()
    print(
        report(
            read(args.base),
            read(args.head),
            base_name=args.base_name,
            head_name=args.head_name,
            base_commit=args.base_commit,
            head_commit=args.head_commit,
            repo_url=args.repo_url,
            run_url=args.run_url,
            threshold=args.threshold,
            floor=args.floor,
        ),
        end="",
    )


if __name__ == "__main__":
    main()
