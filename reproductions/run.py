"""Measure the points of published papers again.

    python reproductions/run.py                         # list all papers
    python reproductions/run.py 2204.13834              # measure the points that have no result yet, and compare
    python reproductions/run.py 2204.13834 --item 0 --seconds 30 --again
    python reproductions/run.py --report                # write docs/reproductions.md from the results

The results are in results/<paper>.jsonl. After an interruption, the same command goes on where it
ended.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from circuits import fingerprints  # noqa: E402
from compare import (  # noqa: E402
    Item,
    Ours,
    Study,
    Verdict,
    call,
    compare,
    decoder_of,
    deviation,
    labels,
    name_of,
    script_of,
)

from scalerqec.pages import version  # noqa: E402


def studies() -> dict[str, Path]:
    """The script of every paper."""
    papers = (
        json.loads(file.read_text(encoding="utf-8"))["paper"]
        for file in sorted((HERE / "published").glob("*.json"))
    )
    return {paper: script_of(paper) for paper in papers if script_of(paper).exists()}


def load(paper: str) -> Study:
    if (path := studies().get(paper)) is None:
        raise SystemExit(f"There is no paper {paper} here. The papers are {', '.join(studies())}.")
    known = sys.modules.get(path.stem)
    if known and getattr(known, "__file__", None) == str(path):
        study: Study = known.study  # some scripts use others, and there must not be two of one
        return study
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module  # so that worker processes find its classes
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[path.stem]  # half of a module is of no use to the scripts that import it
        raise
    return module.study


def measure(
    item: Item,
    point: dict[str, Any],
    *,
    rel_err: float,
    seconds: float,
    workers: int,
    seed: int = 0,
) -> Ours:
    """What ScaLERQEC finds for a point."""
    known = labels(point)
    start = time.perf_counter()
    if item.measure is not None:
        found = call(
            item.measure, **known, rel_err=rel_err, seconds=seconds, workers=workers, seed=seed
        )
        return Ours(found.value, found.low, found.high, found.how, time.perf_counter() - start)
    from scalerqec import logical_error_rate

    options = {
        "rel_err": rel_err,
        "seconds": seconds,
        "workers": workers,
        "seed": seed,
        **item.options,
    }
    made, noise = item.experiment(known)
    answer = logical_error_rate(made, noise=noise, decoder=decoder_of(item, known), **options)
    values = answer.ler, answer.low, answer.high
    if item.convert is not None:
        values = tuple(call(item.convert, x, **known) for x in values)
    return Ours(*map(float, values), answer.method, time.perf_counter() - start)


def results_of(study: Study) -> Path:
    """The file with the results of a study."""
    return HERE / "results" / f"{name_of(study.paper)}.jsonl"


def lines(study: Study, item: Item) -> list[dict[str, Any]]:
    """The results of an item. A later line replaces an earlier one of the same point."""
    all_ = (
        results_of(study).read_text(encoding="utf-8").splitlines()
        if results_of(study).exists()
        else []
    )
    found = {
        json.dumps(x["labels"], sort_keys=True): x
        for x in map(json.loads, all_)
        if x["item"] == item.name
    }
    return list(found.values())


def results(study: Study, item: Item) -> list[tuple[dict[str, Any], Ours]]:
    """The labels and the results of the points that were measured."""
    return [(x["labels"], Ours(**x["ours"])) for x in lines(study, item)]


def save(study: Study, item: Item, point: dict[str, Any], ours: Ours, seed: int = 0) -> None:
    """Add a line. Several processes may do so at the same time."""
    versions = {"scalerqec": version()} | {
        name: metadata.version(name)
        for name in ("stim", "pymatching", "ldpc", "chromobius")
        if _installed(name)
    }
    line = {
        "item": item.name,
        "labels": labels(point),
        "ours": {**asdict(ours), "seconds": round(ours.seconds, 1)},
        "versions": versions,
        "seed": seed,
        "when": f"{datetime.now():%Y-%m-%d %H:%M}",
    }
    line |= fingerprints(
        item, labels(point)
    )  # so that a test can see if the script still builds them
    with open(results_of(study), "a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(line) + "\n")


def _installed(name: str) -> bool:
    try:
        return bool(metadata.version(name))
    except metadata.PackageNotFoundError:
        return False


def verdict(study: Study, item: Item) -> tuple[Verdict, list[tuple[dict[str, Any], Ours]]]:
    """Compare the results so far."""
    found = results(study, item)
    pairs = [
        (point, ours)
        for point in study.published()[item.name]["points"]
        for known, ours in found
        if known == labels(point)
    ]
    return compare(pairs, item.tolerance), pairs


def show(study: Study, item: Item) -> Verdict:
    result, pairs = verdict(study, item)
    print(f"\n{study.paper}: {item.name}")
    for point, ours in pairs:
        name = " ".join(f"{key}={x}" for key, x in labels(point).items())
        ratio = ours.value / point["value"] if point["value"] else float("nan")
        print(
            f"  {name:<50} published {point['value']:.4g}  ours {ours.value:.4g} ({ours.low:.4g} "
            f"to {ours.high:.4g})  ratio {ratio:.3f}  {deviation(point, ours):+.1f} sd  "
            f"{ours.how}, {ours.seconds:.0f} s"
        )
    total = len(study.published()[item.name]["points"])
    print(
        f"  => {result.text}: {result.points} of {total} points, ours / published = "
        f"{result.ratio:.3f} ({result.low:.3f} to {result.high:.3f}), "
        f"largest deviation {result.worst:+.1f} sd, probability {result.chance:.2g}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("papers", nargs="*")
    parser.add_argument("--item", type=int, action="append", help="number of an item, from 0")
    parser.add_argument(
        "--rel-err", type=float, default=0.05, help="the relative error to reach at every point"
    )
    parser.add_argument("--seconds", type=float, default=60, help="at most, for every point")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--again", action="store_true", help="also the points that have a result")
    parser.add_argument("--show", action="store_true", help="only compare")
    parser.add_argument("--report", action="store_true", help="write docs/reproductions.md")
    options = parser.parse_args()
    if options.report:
        from report import write

        return write({paper: load(paper) for paper in studies()})
    if not options.papers:
        for paper in studies():
            study = load(paper)
            print(
                f"{paper:<18} {study.title} ({study.authors}): "
                f"{', '.join(verdict(study, item)[0].text for item in study.items)}"
            )
        return None
    for paper in options.papers:
        study = load(paper)
        for number, item in enumerate(study.items):
            if options.item and number not in options.item:
                continue
            for point in study.published()[item.name]["points"] * (not options.show):
                if options.again or labels(point) not in [
                    known for known, _ in results(study, item)
                ]:
                    save(
                        study,
                        item,
                        point,
                        measure(
                            item,
                            point,
                            rel_err=options.rel_err,
                            seconds=options.seconds,
                            workers=options.workers,
                            seed=options.seed,
                        ),
                        options.seed,
                    )
            show(study, item)
    return None


if __name__ == "__main__":
    main()
