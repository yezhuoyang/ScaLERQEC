"""The theorems about papers that have all layers in one file for Lean, and what each of them says about the published numbers.

    python reproductions/theorems.py            # each theorem, and whether Lean has accepted its file with the rules of today
    python reproductions/theorems.py --check    # Lean checks those without such a record

They are in p<paper>.py, as Python functions with @theorem. `whole.py` writes the file: the code with its specification, the program
with its triple, the noise, the decoder in DecoderIR with its promise, the rate, and that all of them are about the same code. The
records are in theorems.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import date
from fractions import Fraction
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from whole import whole  # noqa: E402

from scalerqec.claims.ends import Polynomial, at, polynomial  # noqa: E402
from scalerqec.claims.theorems import Theorem  # noqa: E402
from scalerqec.language.lean import Installation, fingerprint  # noqa: E402
from scalerqec.logicalq import Code  # noqa: E402
from scalerqec.logicalq._lean import RULES  # noqa: E402

RECORDS = HERE / "theorems.json"
PAPERS = {"1108.5738": ("p1108_5738", "SquareOctagon"), "2511.15177": ("p2511_15177", "Toric")}
"""The file with the theorems of a paper, and their code."""
WHAT = {
    "1108.5738": "3 polynomials, with them {n}",
    "2511.15177": "the counts 24 and 120, {n}",
}
"""How a page says what is reproduced: the paper prints the polynomials, and the numbers are their values."""
POLYNOMIALS = "Perfect syndromes, exact polynomials"
COUNTS = "Sets of d/2 faults that cannot be corrected"


@dataclass(frozen=True)
class Whole:
    """A theorem about a paper, with its code."""

    paper: str
    of: Theorem
    code: Code

    @property
    def name(self) -> str:
        return f"{self.paper} {self.of.name}"

    @property
    def text(self) -> str:
        """The file for Lean. To write it takes some seconds."""
        return whole(self.of, self.code)

    @property
    def ends(self) -> tuple[Polynomial, Polynomial]:
        """The lower and the upper end, as polynomials in p. They are the same if the theorem says ℙ[E] = …"""
        tree = self.of.tree
        low, high = (tree.value or x for x in (tree.low, tree.high))
        assert low is not None and high is not None
        return polynomial(low, "p"), polynomial(high, "p")


@cache
def theorems(paper: str) -> dict[int, Whole]:
    """The theorems about a paper, by their distance."""
    if paper not in PAPERS:
        return {}
    module, code = (import_module(PAPERS[paper][0]), PAPERS[paper][1])
    return {d: Whole(paper, of, getattr(module, code)(d)) for d, of in module.THEOREMS.items()}


@dataclass(frozen=True)
class Said:
    """What a theorem says about a published number: both ends of it, and in words how they follow."""

    by: Whole
    low: Fraction
    high: Fraction
    how: str


def said(paper: str, item: str, known: dict[str, Any]) -> Said | None:
    """The theorem about a published number, or None if there is none yet."""
    of = theorems(paper).get(known.get("d", 0))
    if of is None:
        return None
    low, high = of.ends
    if (paper, item) == ("1108.5738", POLYNOMIALS):
        p = Fraction(str(known["p"]))
        return Said(of, at(low, p), at(high, p), f"the polynomial for d = {known['d']} at p = {p}")
    if (paper, item, known.get("code")) == ("2511.15177", COUNTS, "UT"):
        first = [next((k, c) for k, c in enumerate(end) if c) for end in (low, high)]
        if first[0][0] == first[1][0] == known["d"] // 2:
            return Said(
                of, first[0][1], first[1][1], f"the first term of both ends, · p^{first[0][0]}"
            )
    return None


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
    found = read().get(of.name)
    if not found or found["rules"] != _rules(tuple(found["imports"])):
        return None
    return found


def check(of: Whole) -> str:
    """Lean checks the file now. The answer is an error, or nothing and then there is a record."""
    text = of.text
    answer = RULES.ask(text, text.count("#print axioms "), again=True, name=of.name)
    if answer is None or not (answer.good and answer.here):
        return answer.text if answer else "there is no Lean here"
    imports = [x.split()[1] for x in text.splitlines() if x.startswith("import ")]
    found = {
        "says": str(of.of.spec),
        "text": fingerprint(text),
        "imports": imports,
        "rules": answer.rules,
        "lean": answer.lean,
        "day": str(date.today()),
        "seconds": round(answer.seconds),
    }
    every = dict(sorted({**read(), of.name: found}.items()))
    RECORDS.write_text(
        json.dumps(every, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return ""


def names(paper: str) -> str:
    """The word for what is reproduced of a paper, with the place {n} for how many numbers."""
    return WHAT.get(paper, "{n}")


def shown(paper: str) -> str:
    """What is reproduced of a paper, for a page: the formula of each theorem that has a record, or of the first one if a paper prints them."""
    some = [x for x in theorems(paper).values() if record(x)]
    some = some[:1] if paper == "1108.5738" else some
    return ", ".join(f"`{_formula(x.of)}`" for x in some)


def _formula(of: Theorem) -> str:
    """``24·p² ≤ ℙ[E] ≤ …`` from ``{ input } ↦ { 24·p² ≤ ℙ[E] ≤ … }``, with a short name for the event."""
    text = str(of.spec).rpartition("↦ { ")[2].removesuffix(" }")
    before, _, rest = text.partition("ℙ[ ")
    return f"{before}ℙ[E]{rest[rest.rindex(' ]') + 2 :]}"


def every() -> Iterator[Whole]:
    """All theorems with all layers."""
    for paper in PAPERS:
        yield from theorems(paper).values()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--check", action="store_true", help="let Lean check what has no record")
    given = parser.parse_args()
    for of in every():
        why = check(of) if given.check and not record(of) else ""
        if found := record(of):
            print(
                f"{of.name}: all layers checked by Lean {found['lean']}, {found['seconds']} s",
                flush=True,
            )
        else:
            print(f"{of.name}: {why or 'no record for the rules of today'}", flush=True)


if __name__ == "__main__":
    main()
