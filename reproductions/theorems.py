"""The theorems about papers that have all layers in one file for Lean, and what each of them says about the published numbers.

    python reproductions/theorems.py            # each theorem, and whether there is a record that Lean has checked it with the rules of today
    python reproductions/theorems.py --check    # Lean checks those without such a record
    python reproductions/theorems.py --check "d = 3"    # only those whose name has this in it
    python reproductions/theorems.py --again Shor       # Lean makes the proof again, although there is a record

They are in p<paper>.py, as Python functions with @theorem, and a code with its specification is a theorem, too. `whole.py` writes the file: the code with its specification, the program
with its triple, the noise, the decoder in DecoderIR with its promise, the rate, and that all of them are about the same code. The
records are in theorems.json: the statement, its derivation line by line, and which Lean has checked it. The proof itself is not kept, because it is long, mechanical, and can be made again at any time.

The theorems about 2208.05601 import `CatStates`. In a checkout, `lake build CatStates` in verified/prob compiles it.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from fractions import Fraction
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from cats import Crossing, Mean, Rate  # noqa: E402
from p2404_07482 import SAYS as COLORS  # noqa: E402

from scalerqec.claims.derived import read_back  # noqa: E402
from scalerqec.claims.ends import Polynomial, at, polynomial  # noqa: E402
from scalerqec.claims.schemes.colored import Colored  # noqa: E402
from scalerqec.claims.schemes.curved import At, Curved  # noqa: E402
from scalerqec.claims.schemes.kept import Kept  # noqa: E402
from scalerqec.claims.schemes.kept_exactly import KeptExactly  # noqa: E402
from scalerqec.claims.schemes.near import SHARE, Near, NearKept  # noqa: E402
from scalerqec.claims.schemes.parts import ask, divided, imports  # noqa: E402
from scalerqec.claims.schemes.ties import Ties  # noqa: E402
from scalerqec.claims.schemes.whole import Stated, whole  # noqa: E402
from scalerqec.claims.theorems import Theorem  # noqa: E402
from scalerqec.language.lean import Installation, fingerprint  # noqa: E402
from scalerqec.logicalq import Code  # noqa: E402
from scalerqec.logicalq._lean import RULES  # noqa: E402

RECORDS = HERE / "theorems.json"
LARGE = replace(RULES, memory=8000)
"""One file has all layers. For d = 7 of 1108.5738 the kernel adds up 2³¹ sets of flips in it, and for 2307.10147 all 2¹⁶ patterns of detectors. The
usual limit of 3500 MB ends these runs. This is only a limit: the process had at most 2.7 GB and 4.4 GB in use."""
PAPERS = {
    "1108.5738": ("p1108_5738", "SquareOctagon"),
    "1905.06903": ("p1905_06903", "code"),
    "2208.05601": ("p2208_05601", "code"),
    "2307.10147": ("p2307_10147", "code"),
    "2404.07482": ("p2404_07482", "code"),
    "2407.18490": ("p2407_18490", "Product"),
    "2409.17595": ("p2409_17595", "code"),
    "2502.07150": ("p2502_07150", "code"),
    "2511.15177": ("p2511_15177", "code"),
    "2604.21472": ("p2604_21472", "code"),
}
"""The file with the theorems of a paper, and their code."""
WHAT = {
    "1108.5738": "{n} numbers of 3 polynomials",
    "1905.06903": "all {n} output errors with perfect logical gates",
    "2208.05601": "{n} averages of rounds, error rates and pseudothresholds at distance 3",
    "2307.10147": "the 3 × 3 patch at p = 0.001 in both bases",
    "2404.07482": "{n} rates of the color codes with d = 3 and 5 under bit flips",
    "2407.18490": "k and the distance of the four codes",
    "2409.17595": "{n} rates of a Clifford state at distance 3",
    "2502.07150": "{n} rates of nine surface codes of distance 3",
    "2511.15177": "the counts 24 and 120, eight rates of the two tori with d = 6, and seven shares f(w) of the sets of w flips that fail",
    "2604.21472": "{n} numbers of injected states at distance 3",
}
"""How a page says what is reproduced."""
SAYS = {
    "1108.5738": "Each theorem is about all p ≤ 1/2, and the numbers are values of the polynomials.",
    "1905.06903": "No decoder: only the shots with d = 0 count. The equations hold for 0 ≤ p ≤ 1, and each published number is their value at p = 10⁻⁴, rounded. The noise is that of "
    "the paper: after each π/8 rotation a Pauli error with probability p. LogicalQ has no T gates, so the program has a qubit for each rotation. Each file also has the paper's "
    "own definition with density matrices, and the proof that its output error is the rate in the assertion.",
    "2307.10147": "The paper decodes with PyMatching. The theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one. "
    "Blossom is proved to be one. For PyMatching this is tested, not proved. Both published numbers are samples, 0.3 and 0.4 % below the lower "
    "end. Their own error is about 14 %, if the paper took the P^−1.5 shots that it names as the least. In these theorems X and Z are exchanged "
    "compared with the paper: its basis X is the memory of Z̄ here, and its basis Z the memory of X̄. After this exchange every error flips the same "
    "detectors with the same probability as in the circuits of the authors.",
    "2208.05601": "The paper gives no error and no number of shots for its averages. Its error rates are samples, and the proved ends lie inside the bounds that the paper draws. "
    "A pseudothreshold is where the error rate is 2/3·p: it is at most this at the first of two values of p and at least this at the second one. A search has found the two. "
    "That there is only one such p is not proved.",
    "2404.07482": COLORS,
    "2407.18490": "The distance ≥ 9 of ⟦625, 25, 9⟧ follows from a theorem about products of codes: the kernel looks at the 2⁵ words of the classical code, and at "
    "no error on the 625 qubits. For the other three codes these are 2³, 2³ and 2⁴ words.",
    "2409.17595": "No decoder: only the shots with d = 0 count. Each theorem says how often this is, too. The six points of the state T are not among these numbers: the "
    "program has T gates there, and no theorem is about them yet.",
    "2502.07150": "The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/20 heavier than a lightest one. "
    "Blossom is proved to be one. For PyMatching this is tested for every pattern of detectors, not proved. That rounds and codes are independent is an "
    "assumption of the paper, and its formula is a part of the theorem.",
    "2511.15177": "The rates and the shares are about every decoder that answers with a set of the fewest flips: so the paper defines a minimum-weight decoder. `Fewest` and "
    "`Blossom` are proved to be such. That PyMatching, which the paper uses, is one is not proved. Several smallest sets can flip different logical operators, and the paper does "
    "not say which one its decoder takes. So both ends are apart: by 21 to 31 % for P(p) of RT(6), and by up to a factor of 5.7 for f(5) of UT(6). f(3) of UT(6) is exactly "
    "120/59640. This is the formula of the paper; the point in its figure is a sample, 12 % below, and its error bar contains the exact value. P(0.002) of RT(6) is a sample, too, "
    "3 % above the upper end, and its own error is 13 %. In the theorems Toric4, Toric6 and RotatedToric6 X and Z are exchanged compared with the paper; the toric code is the same "
    "after this exchange.",
    "2604.21472": "Only the shots in which no check of the two rounds fires count. Each theorem has both numbers: how many shots these are, and their error rate. "
    "The paper decodes with PyMatching. The theorems are about every decoder that finds, for these shots, a set of edges at most 1/50 heavier than a lightest one. "
    "Blossom is proved to be one. For PyMatching this is tested for each of the 16 patterns that are left, not proved. All 16 published numbers are "
    "samples. They lie outside of the ends, because these are narrow: by at most 2.1 standard deviations of the paper's own counts, and 9 of the 16 by less than one.",
}
"""What the theorems say about these numbers."""
DECODERS = {
    "1108.5738": "`Fewest`: a smallest set of errors",
    "1905.06903": "none: only the shots with d = 0 count",
    "2208.05601": "`Lookup`: a table with one error for each syndrome; the averages need none",
    "2307.10147": "every one at most 1/100 from a lightest set; for the paper's PyMatching this is tested, not proved",
    "2404.07482": "every one that answers by smallest sets on each lattice; for the paper's PyMatching this is tested, not proved",
    "2409.17595": "none: only the shots with d = 0 count",
    "2502.07150": "every one at most 1/20 from a lightest set; for the paper's PyMatching this is tested, not proved",
    "2511.15177": "every one with a set of the fewest flips; that the paper's is one is not proved",
    "2604.21472": "every one at most 1/50 from a lightest set; for the paper's PyMatching this is tested, not proved",
}
"""Which decoders the theorems are about, for the table at the top of the page."""
CODES = {"2407.18490": {"Number of logical qubits": "k", "Distance": "d"}}
"""Numbers that are only about a code: no program, noise, decoder or rate. They are counted apart."""
KEYS = {
    "1905.06903": ("p", "protocol", "error"),
    "2307.10147": ("basis", "h", "w"),
    "2404.07482": ("d", "p"),
    "2407.18490": ("code",),
    "2409.17595": ("state", "injection", "d", "p"),
    "2502.07150": ("p",),
    "2511.15177": ("code", "d", "p"),
    "2604.21472": ("place", "state", "d", "p"),
}
"""The labels of a number that say which theorem is about it. For the other papers it is the distance d."""
POLYNOMIALS = "Perfect syndromes, exact polynomials"
COUNTS = "Sets of d/2 faults that cannot be corrected"


@dataclass(frozen=True)
class Whole:
    """A theorem about a paper, with its code."""

    paper: str
    of: Stated
    code: Code

    @property
    def says(self) -> str:
        """What Lean is asked, as people read it."""
        return str(self.of).partition(" ≔")[0] if isinstance(self.of, Code) else str(self.of.spec)

    @property
    def name(self) -> str:
        of = self.of
        return f"{self.paper} {of.title if isinstance(of, (Mean, Rate, Crossing)) else of.name}"

    @property
    def file(self) -> str:
        """The name of its record. The theorem for all p and those for the published p are in one file."""
        return f"{self.paper} {self.of.of.name}" if isinstance(self.of, At) else self.name

    @property
    def text(self) -> str:
        """The file for Lean. To write it takes some seconds."""
        return whole(self.of, self.code)

    @property
    def ends(self) -> tuple[Polynomial, Polynomial]:
        """The lower and the upper end, as polynomials in p. They are the same if the theorem says ℙ[E] = …"""
        if isinstance(self.of, NearKept):
            low, high = self.of.rate
            return [low], [high]
        if isinstance(self.of, (Near, At)):
            low, high = self.of.printed
            return [low], [high]
        if isinstance(self.of, KeptExactly):
            return [self.of.value], [self.of.value]
        if isinstance(self.of, (Kept, Mean, Rate, Crossing)):
            low, high = self.of.ends
            return [low], [high]
        if isinstance(self.of, (Ties, Colored)):
            return [self.of.low], [self.of.high]
        assert not isinstance(self.of, Code)
        tree = self.of.tree
        low, high = (tree.value or x for x in (tree.low, tree.high))
        assert low is not None and high is not None
        return polynomial(low, "p"), polynomial(high, "p")


@cache
def theorems(paper: str) -> Mapping[Hashable, Whole]:
    """The theorems about a paper, by their distance, or by the labels in `KEYS`."""
    if paper not in PAPERS:
        return {}
    module, code = (import_module(PAPERS[paper][0]), PAPERS[paper][1])
    every = {**module.THEOREMS, **getattr(module, "MORE", {})}
    return {d: Whole(paper, of, getattr(module, code)(d)) for d, of in every.items()}


@cache
def on_curves(paper: str) -> Mapping[Hashable, Whole]:
    """The same from theorems for all small p, by the same labels."""
    if paper not in PAPERS:
        return {}
    module, code = (import_module(PAPERS[paper][0]), PAPERS[paper][1])
    some = getattr(module, "ON_CURVES", {})
    return {d: Whole(paper, of, getattr(module, code)(d)) for d, of in some.items()}


def curves(paper: str) -> list[Whole]:
    """The theorems for all small p."""
    found = {x.file: replace(x, of=x.of.of) for x in on_curves(paper).values()}
    return [*found.values()]


@dataclass(frozen=True)
class Said:
    """What a theorem says about a published number: both ends of it, and in words how they follow."""

    by: Whole
    low: Fraction
    high: Fraction
    how: str
    shot: tuple[Fraction, Fraction] | None = None
    """Both ends for a shot, if the paper has another unit."""
    often: tuple[Fraction, Fraction] | None = None
    """Both ends of how often a shot is kept, if only some count."""


def said(paper: str, item: str, known: dict[str, Any]) -> Said | None:
    """The theorem about a published number, or None if there is none yet."""
    if paper == "2208.05601":
        return _adaptive(item, known)
    labels = tuple(known.get(x, 0) for x in KEYS.get(paper, ("d",)))
    if paper == "2511.15177" and (found := _toric(item, known)):
        return found
    label = labels if len(labels) > 1 else labels[0]
    of = on_curves(paper).get(label)
    if of is None or not record(of):  # then there can be a theorem for this p alone
        of = theorems(paper).get(label)
    if of is None:
        return None
    if isinstance(of.of, At):
        how = f"at p = {of.of.p}, from the theorem for all p ≤ {of.of.of.top}"
        return Said(of, *of.of.printed, how, of.of.ends)
    if isinstance(of.of, Code):
        what = CODES[paper].get(item)
        value = {"k": of.of.sheet.k, "d": _distance(of.of)}.get(what or "")
        return Said(of, Fraction(value), Fraction(value), f"{what} of the code") if value else None
    if isinstance(of.of, Kept):
        return Said(of, *of.of.ends, f"at p = {of.of.p}", often=of.of.often)
    if isinstance(of.of, KeptExactly):
        each = f", divided by the {of.of.each} logical qubits" if of.of.each > 1 else ""
        return Said(of, of.of.value, of.of.value, f"the formula at p = {of.of.p}{each}")
    if isinstance(of.of, (Ties, Colored)):
        if isinstance(of.of, Colored) and item != "Bit flips":
            return None
        return Said(of, of.of.low, of.of.high, f"at p = {of.of.p}")
    if isinstance(of.of, NearKept):
        at_p, often = f"at p = {of.of.p}", of.of.often
        if item == SHARE:
            return Said(of, *often, f"how often a shot counts {at_p}")
        return Said(of, *of.of.rate, at_p, often=often)
    low, high = of.ends
    if isinstance(of.of, Near):
        same = Fraction(str(known["p"])) == of.of.p
        shot = (of.of.low, of.of.high)
        return Said(of, *of.of.printed, f"at p = {of.of.p}", shot) if same else None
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


def _adaptive(item: str, known: dict[str, Any]) -> Said | None:
    """What a theorem says about a published number of 2208.05601: an average, an error rate, or the two values of p around a pseudothreshold."""
    begins = {"Average": "rounds", "Figure": "rate", "Pseudothresholds": "pseudothreshold"}
    labels = (
        begins[re.split(r"[ ,]", item)[0]],
        *(known[x] for x in ("d", "rule", "p") if x in known),
    )
    if (of := theorems("2208.05601").get(labels)) is None:
        return None
    if isinstance(of.of, Crossing):
        return Said(
            of,
            *of.of.ends,
            "at the lower p the rate is at most 2/3·p, and at the upper one at least",
        )
    assert isinstance(of.of, (Mean, Rate))
    return Said(of, *of.of.ends, f"at p = {of.of.p}")


def _toric(item: str, known: dict[str, Any]) -> Said | None:
    """What a theorem about every p says about a published rate or share of 2511.15177."""
    module = import_module(PAPERS["2511.15177"][0])
    share = "w" in known
    labels = (known["code"], known["d"], known.get("w" if share else "p", 0))
    if item == COUNTS or not (at_p := (module.SHARES if share else module.RATES).get(labels)):
        return None
    of = theorems("2511.15177")[at_p]
    if share:
        ends = of.of.proof.given.get(known["w"])  # nothing without a record of the code
        return Said(of, *ends, f"given that {known['w']} qubits are flipped") if ends else None
    p = Fraction(str(known["p"]))
    return Said(of, *(at(end, p) for end in of.ends), f"the polynomials at p = {p}")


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
    return {**found, "says": of.says} if isinstance(of.of, At) else found


def check(of: Whole) -> str:
    """Lean checks the file now. The answer is an error, or nothing and then there is a record."""
    text, large = of.text, isinstance(of.of, Near) and of.of.large
    answer = ask(LARGE, text, of.of.name, fine=large)
    if answer is None or not (answer.good and answer.here):
        return answer.text if answer else "there is no Lean here"
    found = {
        "says": of.says,
        "text": fingerprint(text),
        "imports": imports(text),
        "rules": answer.rules,
        "lean": answer.lean,
        "day": str(date.today()),
        "seconds": round(answer.seconds),
        "derivation": derivation(of),
    }
    if large:
        found["parts"] = len(divided(text, of.of.name, fine=True))
    every = dict(sorted({**read(), of.name: found}.items()))
    RECORDS.write_text(
        json.dumps(every, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return ""


def names(paper: str) -> str:
    """The words for what is reproduced of a paper, with the place {n} for how many numbers."""
    return WHAT.get(paper, "{n} numbers")


def derivation(of: Whole) -> list[str]:
    """The lines of its derivation, as Lean prints them, with the rule and the lines that it uses. A code has none."""
    if isinstance(of.of, Code):
        return []
    if isinstance(of.of, Crossing):
        return [*_lines(of.of.below), "", *_lines(of.of.above)]
    return _lines(of.of)


def _lines(of: Stated) -> list[str]:
    found = read_back(str(of.proof.lean if isinstance(of, Theorem) else of.lean))
    about = [*(of.spelled if isinstance(of, Kept) else ()), *found.about]
    rows = [*found.assertion, "", *(["where", *(f"  {x}" for x in about), ""] if about else [])]
    for i, x in enumerate(found.lines, 1):
        by = f"by {x.rule}" if x.rule else "by the kernel"
        rows += [f"{i:3}  {x.text}", f"       {by}{_used(x.uses)}{f': {x.why}' if x.why else ''}"]
    return [*rows, f"  ∴  the theorem, by Born's rule{_used(found.ends)}"]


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


ONE = ("1108.5738", "2307.10147", "2409.17595", "2502.07150", "2604.21472")
"""Papers with many theorems of the same form. A page prints the formula of the first one."""


def shown(paper: str) -> str:
    """What is reproduced of a paper, for a page: the formula of each theorem that has a record, or of the first one."""
    if paper == "2208.05601":  # the first one of each kind
        some = [(labels, x) for labels, x in theorems(paper).items() if record(x)]
        first = {labels[0]: x for labels, x in reversed(some)}
        return ", ".join(f"`{_formula(x.of)}`" for x in reversed([*first.values()]))
    some = [x for x in (*curves(paper), *theorems(paper).values()) if record(x)]
    some = some[:1] if paper in ONE else some
    return ", ".join(f"`{_formula(x.of)}`" for x in some)


def _formula(of: Stated) -> str:
    """``24·p² ≤ ℙ[E] ≤ …`` from ``{ input } ↦ { 24·p² ≤ ℙ[E] ≤ … }``, with a short name for the event."""
    if isinstance(of, Code):
        return f"⟦{of.sheet.n}, {of.sheet.k}, {_distance(of)}⟧"
    if isinstance(of, Curved):
        low, high = of.formulas
        return f"{low} ≤ ℙ[ c ≠ L ] ≤ {high} for all p ≤ {of.top}"
    if isinstance(of, Crossing):
        return f"ℙ[E] ≤ 2/3·p at p = {of.below.p} and ℙ[E] ≥ 2/3·p at p = {of.above.p}"
    if isinstance(of, (Mean, Rate)):
        low, high = map(float, of.ends)
        return f"{low:.10g} ≤ {of.what if isinstance(of, Mean) else 'ℙ[E]'} ≤ {high:.10g} at p = {of.p}"
    if isinstance(of, (Near, Kept)):
        ends = (
            of.rate if isinstance(of, NearKept) else of.printed if isinstance(of, Near) else of.ends
        )
        low, high = map(float, ends)
        return f"{low:.7e} ≤ {of.what} ≤ {high:.7e}"
    if isinstance(of, KeptExactly):
        return f"ℙ[E | d = 0] = {of.shown_rate}"
    if isinstance(of, (Ties, Colored)):
        return f"{float(of.low):.6e} ≤ ℙ[E] ≤ {float(of.high):.6e} at p = {of.p}"
    text = str(of.spec).rpartition("↦ { ")[2].removesuffix(" }")
    before, _, rest = text.partition("ℙ[ ")
    return f"{before}ℙ[E]{rest[rest.rindex(' ]') + 2 :]}"


def every() -> Iterator[Whole]:
    """All theorems with all layers."""
    for paper in PAPERS:
        yield from curves(paper)
        yield from theorems(paper).values()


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
        why = check(of) if given.again or (given.check and not record(of)) else ""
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
