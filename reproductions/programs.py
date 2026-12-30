"""Has Lean checked the programs of the papers?

An experiment that is written in LogicalQ has a specification, and ScaLERQEC finds its proof. This script asks Lean to check the
proofs of the sizes that are in the papers, from the smallest one on, and then writes what it has accepted into programs.json, so
that it counts also on computers without Lean. So it does with the codes and programs of the theorems in `theorems.py`. The same file has a table for the pages of the papers: for every experiment the
smallest and the largest size, what the proof is about, and what Lean says.

    python reproductions/programs.py                                  # show the table
    python reproductions/programs.py --check 60 --table               # ask Lean, until one proof takes more than 60 seconds
    python reproductions/programs.py --check 60 --table 2204.13834    # only for this paper
    python reproductions/programs.py --table                          # write the table again from the records, without Lean
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

from claims import valued
from compare import PROGRAMS, Study, call, labels, script_of, written
from run import load, studies

from scalerqec import Test
from scalerqec.language.checked import Checked, Unproved
from scalerqec.language.lean import Library, fingerprint
from scalerqec.language.shown import listed
from scalerqec.logicalq import Trial

SMALL = 3  # for a size that a paper does not give with its points, as at a threshold
TOO_LARGE = 40_000  # qubits times lines of the specification: Lean gets no larger programs
UNWRITTEN = 50_000  # nor is the text for Lean written above this, because that can take hours


def experiments(study: Study, name: str) -> list[tuple[dict[str, Any], Trial]]:
    """All different experiments of an item, or of a test in `claims.py`, with the labels of their points, the smallest one
    first. There are none if it is not written in LogicalQ."""
    found = dict[str, tuple[dict[str, Any], Trial]]()
    for item in study.items:
        made = item.build or item.of
        if item.name != name or made is None or written(study, item) != "program":
            continue
        parameters = inspect.signature(made).parameters
        for point in study.published()[name]["points"]:
            known = labels(point)
            for key, p in parameters.items():
                if p.default is p.empty:
                    known.setdefault(key, SMALL)
            some = {key: known.get(key) for key in parameters}
            if str(some) not in found:
                found[str(some)] = some, call(made, **known)
    for case in tests(study)[name].cases if name in tests(study) else ():
        if not case.tree.names and isinstance(one := valued(case.tree.program, case.names), Trial):
            found[case.numbers] = {"for": case.numbers}, one
    different = {
        f"{one.name}\n{one.program.definition}": (some, one) for some, one in found.values()
    }
    return sorted(different.values(), key=lambda pair: size(pair[1]))


def tests(study: Study) -> dict[str, Test]:
    """The tests of a paper that has some, by their names."""
    paper = getattr(sys.modules[script_of(study.paper).stem], "paper", None)
    return {test.name: test for test in paper.tests} if paper else {}


def names(study: Study) -> list[str]:
    """All items and tests."""
    return [*(item.name for item in study.items), *tests(study)]


def called(some: list[tuple[dict[str, Any], Trial]]) -> list[str]:
    """Names for these experiments, with their code, and with what else is different if two of them have the same name."""
    names = []
    for known, one in some:
        same = [other for other, x in some if x.name == one.name]
        more = [
            f"code {value}" if key == "code" else f"{key} = {value}"
            for key, value in known.items()
            if (key == "code" and str(value) not in one.name)
            or any(other[key] != value for other in same)
        ]
        names.append(", ".join([one.name, *more]))
    return names


def size(experiment: Trial) -> int:
    """How much work the proof is, roughly."""
    return experiment.program.found.size * (1 + (experiment.repeat > 1))


def status(experiment: Trial) -> str:
    """What is known about the proof, in a sentence for the page of the paper."""
    of, proof = experiment.program, experiment.proof
    if experiment.program.found._open:
        return str(of.proof.status.text)
    with unwritten(proof) if size(experiment) > UNWRITTEN else nullcontext():
        missing, said = proof.missing, str(proof.status.text)
    if "there is no record that it was checked" in missing:
        said = "ScaLERQEC has found a proof of every line. Lean has not checked it for this size"
        if assumed := of.proof.assumed:
            said += f". ASSUMED: {listed(assumed)}"
    return said


@contextmanager
def unwritten(proof: Checked) -> Iterator[None]:
    """In this block, no text of this proof is written for Lean, and there is no answer of Lean about anything."""
    with (
        mock.patch.object(type(proof), "lean", ""),
        mock.patch.object(Library, "ask", return_value=None),
    ):
        yield


def entry(name: str, experiment: Trial) -> dict[str, Any]:
    """One line of the table."""
    said = status(experiment)
    return {
        "program": name,
        "spec": str(experiment.program.spec),
        "covers": experiment.covers,
        "status": said,
        "checked": size(experiment) <= UNWRITTEN and not experiment.proof.missing,
        "size": size(experiment),
    }


def rows(study: Study, name: str) -> list[dict[str, Any]]:
    """The smallest and the largest of these experiments, and the largest one that Lean has checked."""
    every = experiments(study, name)
    small = [i for i, (_, x) in enumerate(every) if size(x) <= TOO_LARGE]
    best = next((i for i in reversed(small) if not every[i][1].proof.missing), 0)
    some = [every[i] for i in sorted({0, best, len(every) - 1})] if every else []
    return [entry(name, one) for name, (_, one) in zip(called(some), some, strict=True)]


@contextmanager
def noted() -> Iterator[tuple[dict[str, str], set[str]]]:
    """The fingerprints of all texts in this block whose proof Lean has accepted before, with those of the rules, and the
    versions of Lean. Lean itself does not run here, because one of these texts may be large."""
    found, versions, ask = dict[str, str](), set[str](), Library.ask

    def asks(self: Library, text: str, *more: Any, **options: Any) -> Any:
        answer = ask(self, text, *more, **options)
        if answer and answer.good:
            found[fingerprint(text)] = answer.rules
            versions.add(answer.lean)
        return answer

    with (
        mock.patch.object(Library, "ask", asks),
        mock.patch.dict(os.environ, {"SCALERQEC_LEAN": "off"}),
    ):
        yield found, versions


def needed(papers: list[str]) -> Iterator[str]:
    """Writes the files of the theorems about these papers, so that somebody sees which proofs they need: those of codes and programs that no item
    has. It yields what is missing."""
    import theorems

    for of in theorems.every():
        if of.paper in papers:
            try:
                assert of.text
            except Unproved as error:
                yield f"{of.name}: {error}"


def check(papers: list[str], seconds: float) -> None:
    """Asks Lean about the experiments of these papers. For every item, the first proof that takes too long is the last one."""
    for paper in papers:
        study = load(paper)
        for name in names(study):
            for _, one in experiments(study, name):
                if size(one) > TOO_LARGE:
                    print(f"{paper}: {one.name} is too large", flush=True)
                    break
                start = time.perf_counter()
                try:
                    said = status(one)
                except Unproved as error:
                    said = str(error)
                took = time.perf_counter() - start
                print(f"{paper}: {one.name}: {said} [{took:.0f} s]", flush=True)
                if took > seconds:
                    break
    for missing in needed(papers):
        print(missing, flush=True)


def write(papers: list[str]) -> None:
    """Writes the table of these papers and the records of all of them."""
    old = json.loads(PROGRAMS.read_text(encoding="utf-8")) if PROGRAMS.exists() else {}
    tables = dict(old.get("papers", {}))
    with noted() as (found, versions):
        for paper in papers:
            study = load(paper)
            some = {name: r for name in names(study) if (r := rows(study, name))}
            tables.pop(paper, None)
            tables |= {paper: some} if some else {}
        for missing in needed(papers):
            print(missing, flush=True)
    proved = {**old.get("proved", {}), **found} if len(papers) < len(studies()) else found
    day = time.strftime("%Y-%m-%d") if proved != old.get("proved") else old["day"]
    whole = {
        "lean": max(versions, default=old.get("lean", "")),
        "day": day,
        "proved": dict(sorted(proved.items())),
        "papers": dict(sorted(tables.items())),
    }
    PROGRAMS.write_text(
        json.dumps(whole, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("papers", nargs="*", help="arXiv numbers. None is for all papers")
    parser.add_argument(
        "--check",
        type=float,
        metavar="SECONDS",
        help="ask Lean, and stop each item after a proof that takes longer",
    )
    parser.add_argument("--table", action="store_true", help="write the table and the records")
    args = parser.parse_args()
    papers = args.papers or list(studies())
    if args.check:
        check(papers, args.check)
    if args.table:
        write(papers)
        if args.check:  # what Lean has just checked is a record now, and a new process reads it
            subprocess.run([sys.executable, __file__, *papers, "--table"], check=True)
            return
    if not PROGRAMS.exists():
        return
    for paper, items in json.loads(PROGRAMS.read_text(encoding="utf-8"))["papers"].items():
        for name, some in items.items() if paper in papers else ():
            print(f"{paper}: {name}")
            for row in some:
                print(f"  {row['program']}, {row['covers']}: {row['status']}")


if __name__ == "__main__":
    main()
