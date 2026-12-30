"""The theorems about papers that have all layers in one file for Lean, and what each of them says about the published numbers.

    python reproductions/theorems.py            # each theorem, and whether there is a record that Lean has checked it with the rules of today
    python reproductions/theorems.py --check    # Lean checks those without such a record
    python reproductions/theorems.py --check "d = 3"    # only those whose name has this in it
    python reproductions/theorems.py --again Shor       # Lean makes the proof again, although there is a record

They are in p<paper>.py, as Python functions with @theorem or as general forms, and a code with its specification is a theorem, too. Its `ABOUT` says which published
number each of them is about, see `about.py`. `whole.py` writes the file: the code with its specification, the program
with its triple, the noise, the decoder in DecoderIR with its promise, the rate, and that all of them are about the same code. The
records are in theorems.json: the statement, its derivation line by line, and which Lean has checked it. The proof itself is not kept, because it is long, mechanical, and can be made again at any time.

The theorems about 2208.05601 import `CatStates`. In a checkout, `lake build CatStates` in verified/prob compiles it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import date
from fractions import Fraction
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from about import About, Known, Said, Whole  # noqa: E402

from scalerqec.claims.derived import read_back  # noqa: E402
from scalerqec.claims.ends import at  # noqa: E402
from scalerqec.claims.schemes.curved import At  # noqa: E402
from scalerqec.claims.schemes.form import AtP, Form  # noqa: E402
from scalerqec.claims.schemes.least import LeastAt  # noqa: E402
from scalerqec.claims.schemes.near import SHARE, Near  # noqa: E402
from scalerqec.claims.schemes.parts import ask, divided, imports  # noqa: E402
from scalerqec.claims.schemes.whole import Stated  # noqa: E402
from scalerqec.language.lean import Installation, fingerprint  # noqa: E402
from scalerqec.logicalq import Code  # noqa: E402
from scalerqec.logicalq._lean import RULES  # noqa: E402

RECORDS = HERE / "theorems.json"
LARGE = replace(RULES, memory=8000)
"""One file has all layers. For d = 7 of 1108.5738 the kernel adds up 2³¹ sets of flips in it, and for 2307.10147 all 2¹⁶ patterns of detectors. The
usual limit is not always enough for these runs. This is only a limit: the process had at most 2.7 GB and 4.4 GB in use."""


@cache
def _names() -> Mapping[str, list[str]]:
    """The files of each paper that have an `ABOUT`: {"2502.07150": ["p2502_07150"]}"""
    found: dict[str, list[str]] = {}
    for file in sorted(HERE.glob("p[0-9]*.py")):
        if "\nABOUT = " in file.read_text(encoding="utf-8"):
            found.setdefault(file.stem[1:11].rstrip("_").replace("_", "."), []).append(file.stem)
    return found


PAPERS = (*_names(),)
"""The papers with theorems"""


@cache
def groups(paper: str) -> list[About]:
    """What the files of a paper say about their theorems."""
    return [import_module(name).ABOUT for name in _names().get(paper, [])]


@cache
def theorems(paper: str) -> Mapping[Hashable, Whole]:
    """The theorems about a paper, by their labels."""
    return {k: x for one in groups(paper) for k in one.theorems if (x := one.theorem(k))}


@cache
def on_curves(paper: str) -> Mapping[Hashable, Whole]:
    """What the theorems for every p say at the published values, by the same labels."""
    return {k: x for one in groups(paper) for k in one.curves if (x := one.on_curve(k))}


def curves(paper: str) -> list[Whole]:
    """The theorems for every p."""
    found = {x.file: replace(x, of=x.of.of) for x in on_curves(paper).values()}
    return [*found.values()]


def says(paper: str) -> str:
    """What the theorems say about the numbers of a paper, for its page."""
    return " ".join(x.says for x in groups(paper) if x.says)


def decoders(paper: str) -> str:
    """Which decoders the theorems of a paper are about."""
    return "; ".join(x.decoders for x in groups(paper) if x.decoders)


def facts(paper: str) -> Mapping[str, str]:
    """The items that are only about a code."""
    return {k: x for one in groups(paper) for k, x in one.facts.items()}


def said(paper: str, item: str, known: Known) -> Said | None:
    """The theorem about a published number, or None if there is none yet."""
    return next((x for one in groups(paper) if (x := _said(one, item, known))), None)


def _said(about: About, item: str, known: Known) -> Said | None:
    if about.said and (found := about.said(item, known)):
        return found
    if about.items and item not in about.items:
        return None
    labels = about.key(item, known)
    of = about.on_curve(labels) or about.theorem(labels)
    if of is None:
        return None
    if isinstance(of.of, Code):
        what = about.facts.get(item)
        value = {"k": of.of.sheet.k, "d": _distance(of.of)}.get(what or "")
        return Said(of, Fraction(value), Fraction(value), f"{what} of the code") if value else None
    p = Fraction(str(known.get("p", 0)))
    if isinstance(form := of.of, Form):
        if item == SHARE and form.often:
            return Said(of, *form.often, f"how often a shot counts {form.how}")
        if isinstance(form, Near) and p != form.p:
            return None
        shot = (form.low, form.high) if isinstance(form, (Near, At, LeastAt)) else None
        return Said(of, *form.printed, form.how, shot, form.often)
    low, high = of.ends
    what = "polynomial" if low == high else "polynomials"
    return Said(of, at(low, p), at(high, p), f"the {what} at p = {p}") if p else None


def _distance(code: Code) -> int:
    """The distance, if the code promises that it is at least and at most this."""
    ends = {x.sign: x.value for x in code.claims if x.what == "distance"}
    exact = ends.get("=") or (ends.get("≥") if ends.get("≥") == ends.get("≤") else 0)
    return exact or 0


def read() -> dict[str, dict[str, Any]]:
    """The records by the names of the theorems: {"text": its fingerprint, "rules": ..., "lean": ..., "day": ..., "seconds": ...}."""
    if not RECORDS.exists():
        return {}
    found: dict[str, dict[str, Any]] = json.loads(RECORDS.read_text(encoding="utf-8"))
    return found


def _project() -> Installation:
    return Installation(HERE.parent / RULES.project, replace(RULES, more=()))


@cache
def _rules(imports: tuple[str, ...]) -> str:
    return _project().rules("".join(f"import {x}\n" for x in imports))


def record(of: Whole) -> dict[str, Any] | None:
    """The record of Lean's answer about this theorem, if it is for the rules of today. That the text is the one of today is tested."""
    found = read().get(of.file)
    if not found or found["rules"] != _rules(tuple(found["imports"])):
        return None
    return {**found, "says": of.says} if isinstance(of.of, AtP) else found


def check(of: Whole) -> str:
    """Lean checks the file now. The answer is an error, or nothing and then there is a record."""
    text, large = of.text, isinstance(of.of, Form) and of.of.large
    name = of.file.partition(" ")[2]
    answer = ask(LARGE, text, name, fine=large)
    if answer is None or not (answer.good and answer.here):
        return answer.text if answer else "there is no Lean here"
    found = {
        "says": of.says,
        "text": fingerprint(of.record_text),
        "imports": imports(text),
        "rules": answer.rules,
        "lean": answer.lean,
        "day": str(date.today()),
        "seconds": round(answer.seconds),
        "derivation": derivation(of),
    }
    if large:
        found["parts"] = len(divided(text, name, fine=True))
    _keep(of, found)
    return ""


def copied(of: Whole) -> bool:
    """Whether another paper has the same theorem, with a record for the rules of today. Then this is a record of this one, too."""
    text = fingerprint(of.record_text)
    for name, found in read().items():
        if name != of.name and (found["text"], found["rules"]) == (
            text,
            _rules(tuple(found["imports"])),
        ):
            _keep(of, {**found, "says": of.says})
            return True
    return False


def _keep(of: Whole, found: dict[str, Any]) -> None:
    every = dict(sorted({**read(), of.name: found}.items()))
    RECORDS.write_text(
        json.dumps(every, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def names(paper: str) -> str:
    """The words for what is reproduced of a paper, with the place {n} for how many numbers."""
    return next((x.what for x in groups(paper) if x.what), "{n} numbers")


def derivation(of: Whole) -> list[str]:
    """The lines of its derivation, as Lean prints them, with the rule and the lines that it uses. A code has none."""
    if isinstance(of.of, Code):
        return []
    return _lines(of.of)


def _lines(of: Stated) -> list[str]:
    assert not isinstance(of, Code)
    spelled, after = (of.spelled, of.after) if isinstance(of, Form) else ((), ())
    found = of.read if isinstance(of, Form) else read_back(str(of.proof.lean))
    about = [*spelled, *found.about]
    rows = [*found.assertion, "", *(["where", *(f"  {x}" for x in about), ""] if about else [])]
    for i, x in enumerate(found.lines, 1):
        by = f"by {x.rule}" if x.rule else "by the kernel"
        rows += [f"{i:3}  {x.text}", f"       {by}{_used(x.uses)}{f': {x.why}' if x.why else ''}"]
    rows += [f"  ∴  the theorem, by Born's rule{_used(found.ends)}"]
    if after:
        rows += ["", "and so, by arithmetic,", *(f"  {x}" for x in after)]
    return rows


def _used(lines: Sequence[int]) -> str:
    """``, lines 2 and 4``"""
    some = [*map(str, sorted({*lines}))]
    if len(some) < 2:
        return f", line {some[0]}" if some else ""
    return f", lines {', '.join(some[:-1])} and {some[-1]}"


def closed(paper: str) -> tuple[str, str]:
    """The name of the first theorem of a paper that has a record with a derivation, and its lines, for the closed part of a page."""
    for x in (*curves(paper), *theorems(paper).values()):
        if (found := record(x)) and (rows := found.get("derivation")):
            return x.of.name, "\n".join(rows)
    return "", ""


def shown(paper: str) -> str:
    """What is reproduced of a paper, for a page: the formula of each theorem that has a record, or of the first one of each form."""
    out = []
    for one in groups(paper):
        some = [x for x in one.files if record(x)]
        out += some if one.each else [*{type(x.of): x for x in reversed(some)}.values()][::-1]
    return ", ".join(f"`{_formula(x.of)}`" for x in out)


def _formula(of: Stated) -> str:
    """``24·p² ≤ ℙ[E] ≤ …`` from ``{ input } ↦ { 24·p² ≤ ℙ[E] ≤ … }``, with a short name for the event."""
    if isinstance(of, Code):
        return f"⟦{of.sheet.n}, {of.sheet.k}, {_distance(of)}⟧"
    if isinstance(of, Form):
        return of.formula
    text = str(of.spec).rpartition("↦ { ")[2].removesuffix(" }")
    before, _, rest = text.partition("ℙ[ ")
    return f"{before}ℙ[E]{rest[rest.rindex(' ]') + 2 :]}"


def every() -> Iterator[Whole]:
    """All theorems with all layers."""
    for paper in PAPERS:
        for one in groups(paper):
            yield from one.files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("only", nargs="?", default="", help="a part of the name")
    parser.add_argument("--check", action="store_true", help="let Lean check what has no record")
    parser.add_argument("--again", action="store_true", help="let Lean check all of them")
    given = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for of in every():
        if given.only not in of.name:
            continue
        ask_now = given.again or (given.check and not record(of) and not copied(of))
        why = check(of) if ask_now else ""
        if why and given.again:
            print(f"{of.name}: NOT PROVED this time: {why}", flush=True)
            continue
        if found := record(of):
            print(
                f"{of.name}: all layers checked by Lean {found['lean']}, {found['seconds']} s",
                flush=True,
            )
        else:
            print(f"{of.name}: {why or 'no record for the rules of today'}", flush=True)


if __name__ == "__main__":
    main()
