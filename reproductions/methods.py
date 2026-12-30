"""Measure numbers of the papers with every method of scalerqec.rare, for the picture on the page of a paper.

    python reproductions/methods.py                        # which numbers have results of several methods
    python reproductions/methods.py 2204.13834             # six numbers of each curve, 15 seconds for each of them
    python reproductions/methods.py --all --seconds 20 --most 4

`run.py` lets ScaLERQEC choose the method and compares its result with the paper. Here all methods sample the same circuit with the
same decoder and different random numbers, so they check each other. The results are in results/<paper>.methods.jsonl, and the same
command goes on where it ended. No proof uses them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from compare import Item, Study, call, decoder_of, labels, name_of  # noqa: E402
from run import load, studies  # noqa: E402

from scalerqec import rare  # noqa: E402
from scalerqec.inputs import experiment  # noqa: E402
from scalerqec.pages import version  # noqa: E402

READ = ("postselect",)
"""Options that say what is measured. Others, such as how many shots at most, are for the method that `run.py` takes."""
WIDEST = 30
"""A result is left out if its 95 % interval ends so many times above its value: it would say nothing in a picture."""


def file_of(paper: str) -> Path:
    return HERE / "results" / f"{name_of(paper)}.methods.jsonl"


def results(paper: str) -> list[dict[str, Any]]:
    """The results of a paper. A later line replaces an earlier one of the same number."""
    if not file_of(paper).exists():
        return []
    every = map(json.loads, file_of(paper).read_text(encoding="utf-8").splitlines())
    return list({json.dumps([x["item"], x["labels"]], sort_keys=True): x for x in every}.values())


def text_of(point: dict[str, Any]) -> str:
    """The labels of a number as one text, to find it again."""
    return json.dumps(labels(point), sort_keys=True)


def some(study: Study, item: Item, most: int) -> list[dict[str, Any]]:
    """Not more than so many numbers of a curve, from its first to its last one."""
    points = [p for p in study.published()[item.name]["points"] if p["value"] > 0]
    places = np.unique(np.linspace(0, len(points) - 1, min(most, len(points))).round().astype(int))
    return [points[i] for i in places]


def measure(item: Item, point: dict[str, Any], seconds: float, seed: int) -> dict[str, list[float]]:
    """What each method finds for this number, with its 95 % interval, in the unit of the paper."""
    known = labels(point)
    # as `logical_error_rate` reads it: a circuit, a list of errors, or a program that decides by its results
    made, noise = item.experiment(known)
    options = {k: v for k, v in item.options.items() if k in READ}
    asked = experiment(made, noise=noise, decoder=decoder_of(item, known), workers=1, **options)
    report = rare.cross_check(asked, seconds=seconds, seed=seed)
    found = {}
    for method, estimate in report.estimates.items():
        one = estimate.at(1.0)
        if one.ler > 0 and one.high <= WIDEST * one.ler:
            values = [float(one.ler), float(one.low), float(one.high)]
            if item.convert is not None:
                values = [float(call(item.convert, x, **known)) for x in values]
            found[method] = [float(f"{x:.5g}") for x in values]
    return found


def suits(item: Item) -> str:
    """Why the methods cannot say something about this curve, or nothing."""
    if item.measure is not None:
        return "its numbers are no rates of one circuit"
    if more := [k for k in item.options if k not in READ and k != "method"]:
        return f"it has options: {', '.join(more)}"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("papers", nargs="*")
    parser.add_argument("--all", action="store_true", help="all papers")
    parser.add_argument(
        "--seconds", type=float, default=15, help="for each number, all methods together"
    )
    parser.add_argument("--most", type=int, default=6, help="so many numbers of each curve")
    parser.add_argument("--seed", type=int, default=1)
    asked = parser.parse_args()
    if not asked.papers and not asked.all:
        for paper in studies():
            if n := len(results(paper)):
                print(f"{paper}: {n} numbers")
        return
    for paper in studies() if asked.all else asked.papers:
        study = load(paper)
        for item in study.items:
            if reason := suits(item):
                print(f"{paper}, {item.name}: left out, {reason}", flush=True)
                continue
            for point in some(study, item, asked.most):
                known = {"item": item.name, "labels": labels(point)}
                if known in [{k: x[k] for k in known} for x in results(paper)]:
                    continue
                start = time.perf_counter()
                try:
                    found = measure(item, point, asked.seconds, asked.seed)
                except (
                    ValueError,
                    TypeError,
                    AttributeError,
                    MemoryError,
                    NotImplementedError,
                ) as error:
                    print(
                        f"{paper}, {item.name}, {known['labels']}: {type(error).__name__}: {error}",
                        flush=True,
                    )
                    break
                line = {
                    **known,
                    "methods": found,
                    "seconds": round(time.perf_counter() - start, 1),
                    "seed": asked.seed,
                    "scalerqec": version(),
                    "when": f"{datetime.now():%Y-%m-%d %H:%M}",
                }
                with open(file_of(paper), "a", encoding="utf-8", newline="\n") as file:
                    file.write(json.dumps(line) + "\n")
                print(
                    f"{paper}, {item.name}, {known['labels']}: {', '.join(found)}, {line['seconds']} s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
