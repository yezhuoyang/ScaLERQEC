"""Both ends of the published logical error rates, as theorems that Lean has checked.

    python reproductions/bounds.py                          # for each paper: how many of its numbers have proved ends
    python reproductions/bounds.py 2108.10457               # each number with its ends
    python reproductions/bounds.py 2108.10457 --search      # what could be proved, without Lean, and why the rest could not
    python reproductions/bounds.py 2108.10457 --prove       # Lean checks what the search finds, the quick ones first
    python reproductions/bounds.py --prove --only "d = 3" --count 1   # one theorem, about a circuit with this distance

A published number is reproduced if Lean has accepted a derivation whose last line is about it, and has accepted all that it
rests on: see `LAYERS`. The theorems are in bounds/<paper>.json. Each end is the last line of a derivation, about the circuit of this
folder's script and a class of decoders. No number comes from samples. An end that only the search has found is not proved: it is
kept with the files for Lean on this computer, and shown as "search only".

An upper end is about the program `matching` of ScaLERQEC, so it speaks about a published number only if the paper decodes
with plain matching, too. A lower end speaks about every decoder that sees no more than its class says.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from fractions import Fraction
from functools import cache, cached_property
from itertools import pairwise
from pathlib import Path
from typing import Any
from unittest import mock

import stim
from scipy import stats

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import programs  # noqa: E402
import theorems  # noqa: E402
from adaptive import Adaptive  # noqa: E402
from cats import Mean  # noqa: E402
from compare import Item, Study, call, decoder_of, labels, name_of, written  # noqa: E402
from run import load, studies  # noqa: E402

from scalerqec.certify import _lean as lean  # noqa: E402
from scalerqec.certify import _rates as rates  # noqa: E402
from scalerqec.certify._model import Unsupported, read_circuit  # noqa: E402
from scalerqec.claims.schemes.form import Form  # noqa: E402
from scalerqec.claims.schemes.kept_range import KeptRangeAt  # noqa: E402
from scalerqec.claims.schemes.near import SHARE, NearKept  # noqa: E402
from scalerqec.language.checked import Checked  # noqa: E402
from scalerqec.language.lean import Installation, builds  # noqa: E402
from scalerqec.language.shown import listed  # noqa: E402
from scalerqec.logicalq import Code  # noqa: E402

FOLDER = HERE / "bounds"
MATCHING, OTHER = "matching", "another decoder"
Sign = str
OURS = (rates.GIVEN, rates.PROGRAM)
CLASSES: dict[str, dict[Sign, tuple[str, ...]]] = {
    MATCHING: {"≤": OURS, "≥": (*OURS, rates.BASIS, rates.EVERY)},
    OTHER: {"≤": (), "≥": (rates.EVERY,)},
}
"""Which theorems speak about a published number, by the decoder of the paper. Plain matching corrects each basis for itself."""
LAYERS = ("code", "program", "noise", "decoder", "rate", "link")
"""What a published number rests on: the code, the program of the experiment, the noise, the decoder, the rate, and that the circuit
in the theorem about the rate is this program with this noise."""
PROVED, TESTED, MISSING, NEEDLESS = "proved", "tested", "missing", "not needed"
CLOSED = (PROVED, NEEDLESS)
KINDS = (
    "exact",
    "both ends",
    "one end",
    "proved for the circuit",
    "one end for the circuit",
    "about the code",
    "proved; the published value is outside the proved ends",
    "not yet",
)
REPRODUCED = KINDS[:2]
"""Only these count: Lean has accepted both ends, and every layer is proved."""
ABOUT_CODE = KINDS[5]
"""Numbers such as a distance, with a proof. They are no error rates, and they are counted apart."""
OUTSIDE = KINDS[6]
"""Lean has accepted both ends, every layer is proved, and `outside` says that the published value is not there. It is not reproduced."""
FAR = 5
"""An end that is further from the published number than this factor says little, so Lean is not asked for it."""
SUM = "the rate itself"
"""Both ends from the sum over all patterns of the detectors, for circuits with few of them. The two agree in six digits."""
LARGE = {SUM: 1500, rates.GIVEN: 1500, rates.BASIS: 300, rates.EVERY: 100}
"""Detectors: for more, the search needs gigabytes of memory, and is only made if --large asks for it."""
NO_RATE = "this number is not the logical error rate of one circuit"
NO_DECODER = "the number is about the program and its noise alone"
NO_PROGRAM_AT_ALL = "the number is about the code alone"
NO_ALARM = "a shot counts only if no detector fires, so there is nothing to decode"
BEFORE = "a shot counts or not before it is decoded"
BY_ITSELF = "the program decides by itself what it corrects, so there is nothing to decode"
UNIT = "Lean has the rate of a shot, and Python computes the unit of the paper from it"
TWO_EVENTS = (
    "the lower end counts a shot in which the decoder has no answer, and the upper end does not"
)
"""`matching` checks a proposal, and has no answer if the check does not hold. That this never happens is not proved."""
NO_PROGRAM = "no derivation starts from the program of this decoder yet"
PRIVATE = "the paper's decoder is not public"
UNSAID = "the paper does not say what its decoder does after more than t errors"
CORRELATED = ("2204.13834", "2206.12780", "2302.02192", "2302.07395", "2312.04522", "2312.08813")
"""Papers whose matching with correlations is a program that is not public, by their own words."""
NO_TEXT = "the experiment is written with the Python interface, so it has no specification"
NO_CODE = "the program names no code"
TOO_LONG = "its proof is too long to be written for Lean"
LINK = "Python makes the circuit from the program, and tests compare them"
WAITS = "found by the search, and not checked by Lean yet"
RARE = 3
"""A published number so many standard deviations beyond an end is not chance: Lean is not asked before somebody has looked at it."""
WORDS = {"≥": "lower", "≤": "upper"}


@dataclass(frozen=True)
class Number:
    """A published number, and what is asked about it."""

    study: Study
    item: Item
    point: dict[str, Any]

    def __str__(self) -> str:
        known = ", ".join(f"{k} = {v}" for k, v in self.known.items())
        return self.item.name + (f", {known}" if known else "")

    @cached_property
    def known(self) -> dict[str, Any]:
        return labels(self.point)

    @property
    def said(self) -> bool:
        """Whether the paper says what the errors of its numbers are."""
        return bool(self.study.published()[self.item.name]["said"])

    @cached_property
    def decoder(self) -> str:
        """`MATCHING` if the paper decodes with plain matching, and else `OTHER`."""
        found = self.item.decoder
        if found is None or isinstance(found, str):  # the others are functions, which may take long
            return MATCHING if found == "pymatching" else OTHER
        return MATCHING if decoder_of(self.item, self.known) == "pymatching" else OTHER

    def circuit(self) -> stim.Circuit:
        """Its circuit, with one observable."""
        if self.item.build is None:
            raise Unsupported(NO_RATE)
        made = self.item.circuit(self.known)
        if isinstance(made, stim.DetectorErrorModel):
            made = circuit_of(made)
        if not isinstance(made, stim.Circuit):
            raise Unsupported(f"the experiment is no Stim circuit but {type(made).__name__}")
        if made.num_observables != 1:
            raise Unsupported(f"the circuit has {made.num_observables} observables")
        return made

    def convert(self, rate: float) -> float:
        """From the rate of a shot to the unit of the paper, or nan if the unit has no value for it."""
        if self.item.convert is None:
            return rate
        found = call(self.item.convert, rate, **self.known)
        return math.nan if isinstance(found, complex) else float(found)

    def rises_to(self) -> float:
        """Up to which rate of a shot the unit of the paper rises with it: 1 or 1/2.

        An end of the one is then an end of the other. It is tried on a grid, and a unit that falls anywhere below 1/2 raises an
        error.
        """
        if self.item.convert is None:
            return 1.0
        grid = [i / 400 for i in range(401)]
        found = [self.convert(x) for x in grid]
        rises = [a < b for a, b in pairwise(found)]
        if not all(rises[:200]):
            raise ValueError(f"{self.study.paper}, {self.item.name}: the unit does not rise")
        return 1.0 if all(rises) else 0.5

    def ends(self, shot: dict[Sign, Fraction]) -> dict[Sign, str]:
        """The ends in the unit of the paper, with four digits, rounded away from the rate."""
        top = self.rises_to()
        if shot.get("≤", 1) > top:  # the rate could be where the unit falls again
            shot = {}
        out = {}
        for sign, value in shot.items():
            apart = 1 + 1e-9 if sign == "≤" else 1 - 1e-9  # for the errors of floating point
            exact = self.item.convert is None
            found = value if exact else Fraction(self.convert(float(value)) * apart)
            out[sign] = rates.digits(found, sign)
        return out


def circuit_of(model: stim.DetectorErrorModel) -> stim.Circuit:
    """A circuit with these errors, for a study that has only them: a qubit for each detector and for each observable, faults that flip
    the qubits of one error, and a measurement of all.
    """
    detectors, lines = model.num_detectors, []
    for x in model.flattened():
        if x.type == "error":
            flipped = set[int]()  # a target that is there twice flips nothing
            for t in x.targets_copy():
                if not t.is_separator():
                    flipped ^= {t.val + detectors * t.is_logical_observable_id()}
            if flipped:
                lines.append(
                    f"E({x.args_copy()[0]!r}) " + " ".join(f"X{q}" for q in sorted(flipped))
                )
    count = detectors + model.num_observables
    lines += [f"M {q}" for q in range(count)]
    lines += [f"DETECTOR rec[{q - count}]" for q in range(detectors)]
    lines += [
        f"OBSERVABLE_INCLUDE({q}) rec[{q - model.num_observables}]"
        for q in range(model.num_observables)
    ]
    return stim.Circuit("\n".join(lines))


def numbers(paper: str, only: Sequence[str] = (), study: Study | None = None) -> Iterator[Number]:
    """The published numbers of a paper, in the order of the file published/<paper>.json.

    With `only` those whose text has all of these parts, such as ["Surface code", "d = 3"].
    """
    study = study or load(paper)
    published = study.published()
    for x in study.items:
        for point in published[x.name]["points"]:
            number = Number(study, x, point)
            if all(part in str(number) for part in only):
                yield number


# ------------------------------------------------------------------------------------------ the search


def fingerprint(circuit: stim.Circuit) -> str:
    """The same for all circuits with the same operations: a theorem is about these."""
    return lean.fingerprints(read_circuit(circuit))["circuit"]


def place(circuit: stim.Circuit) -> Path:
    """The folder for the files of a circuit: the same as that of `scalerqec.certify.error_rate`."""
    return builds().parent / "rates" / fingerprint(circuit)[:12]


def _upper(circuit: stim.Circuit) -> Fraction:
    from scalerqec.certify import _fewest as fewest
    from scalerqec.certify._model import error_model, matching_graph
    from scalerqec.certify._strip import edge_prices, find_strip

    strip = find_strip(matching_graph(error_model(circuit)[0]))
    return Fraction(fewest.search(strip, edge_prices(strip, read_circuit(circuit)), None).bound)


def _walks(circuit: stim.Circuit, kind: str) -> Any:
    from scalerqec.certify._walks import best_walks, find_walks

    if kind == rates.BASIS:
        return best_walks(circuit)
    return find_walks(circuit, every=True, shared=circuit.num_detectors < 100)


@cache
def code() -> str:
    """The fingerprint of the Python files of the search."""
    files = sorted(Path(lean.__file__).parent.rglob("*.py"))
    return hashlib.sha256(b"\0".join(x.read_bytes() for x in files)).hexdigest()[:12]


def _sum(circuit: stim.Circuit) -> dict[Sign, Fraction]:
    from scalerqec.certify import _syndromes as syndromes
    from scalerqec.certify._model import denominator, error_model, matching_graph
    from scalerqec.certify._strip import find_strip

    strip = find_strip(matching_graph(error_model(circuit)[0]))
    found = syndromes.search(strip, read_circuit(circuit), denominator(circuit))
    return {"≥": found.lower, "≤": found.upper}


SEARCHES: dict[str, Callable[[stim.Circuit], dict[Sign, Fraction]]] = {
    SUM: _sum,
    rates.GIVEN: lambda circuit: {"≤": _upper(circuit)},
    rates.BASIS: lambda circuit: {"≥": _walks(circuit, rates.BASIS).bound},
    rates.EVERY: lambda circuit: {"≥": _walks(circuit, rates.EVERY).bound},
}


GIVES: dict[str, list[tuple[Sign, str]]] = {
    SUM: [("≥", rates.PROGRAM), ("≤", rates.PROGRAM)],
    rates.GIVEN: [("≤", rates.GIVEN)],
    rates.BASIS: [("≥", rates.BASIS)],
    rates.EVERY: [("≥", rates.EVERY)],
}
"""The theorems that Lean has after `prove`."""


def asked(circuit: stim.Circuit, decoder: str, large: bool = False) -> tuple[str, ...]:
    """What is looked for, by the decoder of the paper."""
    if decoder == OTHER:
        return (rates.EVERY,)
    if "ends" in search(circuit, SUM, large):
        return (SUM,)
    return rates.GIVEN, rates.BASIS


def search(circuit: stim.Circuit, kind: str, large: bool = False) -> dict[str, Any]:
    """What the search finds, without Lean: {"ends": {sign: ...}, "seconds": ...}, or "why" instead of the ends.

    It is kept in the folder of the circuit. A reason is kept only until the code of the search changes.
    """
    file = place(circuit) / "search.json"
    kept = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    if kind not in kept or kept[kind].get("code", code()) != code():
        if circuit.num_detectors > LARGE[kind] and not large:
            why = f"not tried yet: the circuit has {circuit.num_detectors} detectors"
            return {"why": why, "seconds": 0.0}
        start = time.time()
        try:
            found = {"ends": {k: str(Fraction(x)) for k, x in SEARCHES[kind](circuit).items()}}
        except Unsupported as error:
            found = {"why": str(error), "code": code()}
        kept[kind] = {**found, "seconds": round(time.time() - start, 1)}
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(kept, indent=1), encoding="utf-8", newline="\n")
    answer: dict[str, Any] = kept[kind]
    if "value" in answer:  # written before there was a search for both ends
        answer = {**answer, "ends": {"≤" if kind == rates.GIVEN else "≥": answer["value"]}}
    return answer


def ends_of(found: dict[str, Any]) -> dict[Sign, Fraction]:
    """The ends that a `search` has found."""
    return {sign: Fraction(value) for sign, value in found.get("ends", {}).items()}


def close(number: Number, sign: Sign, value: Fraction) -> bool:
    """Whether an end says something about the published number."""
    if value > number.rises_to():
        return False
    there, here = float(number.point["value"]), number.convert(float(value))
    return here > 0 and (here / there if sign == "≤" else there / here) <= FAR


# ------------------------------------------------------------------------------------------ the theorems


def file_of(paper: str) -> Path:
    return FOLDER / f"{name_of(paper)}.json"


def read(paper: str) -> dict[str, Any]:
    """What is proved for a paper: {"lean": ..., "circuits": {fingerprint: ...}, "points": [...]}."""
    file = file_of(paper)
    found = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    return {"circuits": {}, "points": [], **found}


def write(paper: str, data: dict[str, Any]) -> None:
    FOLDER.mkdir(exist_ok=True)
    theorems = json.dumps(
        {k: v for k, v in data.items() if k != "points"}, indent=1, ensure_ascii=False
    )
    points = ",\n".join(f"  {json.dumps(x, ensure_ascii=False)}" for x in data["points"])
    text = f'{theorems[:-2]},\n "points": [\n{points}\n ]\n}}\n'
    file_of(paper).write_text(text, encoding="utf-8", newline="\n")


def about(number: Number) -> dict[str, str]:
    """The names that stand above the derivations of its circuit."""
    where = f"arXiv:{number.study.paper}, {number}"
    return {**rates.GENERAL, "circuit": where, "noise": "the noise of the paper"}


@cache
def rules(*modules: str) -> str:
    """The fingerprint of these files of the Lean library, and of all that they import."""
    return lean.rules_of(modules)


def proved(data: dict[str, Any], circuit: stim.Circuit) -> dict[tuple[Sign, str], dict[str, Any]]:
    """The recorded theorems about a circuit, by their sign and class of decoders. If the library has changed since, they do not count."""
    entry = data["circuits"].get(fingerprint(circuit), {"ends": []})
    return {
        (end["sign"], end["decoders"]): end
        for end in entry["ends"]
        if end["rules"] == rules(*end["imports"])
    }


def prove(number: Number, circuit: stim.Circuit, kind: str) -> None:
    """Have Lean check what the search finds, and write it down."""
    from scalerqec.certify._syndromes import prove_sum
    from scalerqec.certify._upper import prove_upper
    from scalerqec.certify._walks import prove_walks

    part = place(circuit) / {SUM: "sum", rates.GIVEN: "upper"}.get(kind, kind)
    if kind == SUM:
        found = prove_sum(part, circuit)
    elif kind == rates.GIVEN:
        found = {("≤", k): x for k, x in prove_upper(part, circuit).items()}
    else:
        found = {("≥", kind): prove_walks(part, circuit, _walks(circuit, kind))}
    for (sign, decoders), theorem in found.items():
        rates.record(
            circuit,
            f"{number.study.paper}, {number.item.name}",
            sign,
            decoders,
            theorem,
            about=about(number),
            imports=lean.imports_of(part),
            day=str(date.today()),
            file=file_of(number.study.paper),
        )


def line(number: Number, data: dict[str, Any], large: bool = False) -> dict[str, Any]:
    """What is known about a published number, as it stands in bounds/<paper>.json."""
    if said := theorems.said(number.study.paper, number.item.name, number.known):
        records = [x for of in (said.by, *said.also) if (x := theorems.record(of))]
        if len(records) == 1 + len(said.also):
            return by_theorem(number, said, records)
    out: dict[str, Any] = {"item": number.item.name, "labels": number.known}
    out["decoder"] = number.decoder
    classes_of = CLASSES[number.decoder]
    why, shot = dict[Sign, str](), dict[Sign, dict[str, Any]]()
    try:
        circuit = number.circuit()
        there = proved(data, circuit)
        out["circuit"] = fingerprint(circuit)
        if silent := [k for sign, k in there if k not in classes_of[sign]]:
            out["says nothing"] = [*dict.fromkeys(silent)]  # not about the paper's decoder
        for sign, classes in classes_of.items():
            best = max if sign == "≥" else min
            if ends := [there[sign, c] for c in classes if (sign, c) in there]:
                shot[sign] = best(ends, key=lambda end: Fraction(end["value"]))
            else:
                why[sign] = _why(number, circuit, sign, large)
    except Unsupported as error:
        why = dict.fromkeys(classes_of, str(error))
    in_unit = number.ends({sign: Fraction(end["value"]) for sign, end in shot.items()})
    for sign, word in WORDS.items():
        if sign in in_unit:
            out[word] = {
                "value": in_unit[sign],
                "shot": shot[sign]["value"],
                "decoders": shot[sign]["decoders"],
                "theorem": statement(circuit, data, sign, shot[sign]),
                "seconds": shot[sign]["seconds"],
            }
    out["layers"] = layers(number, [*in_unit])
    out["kind"] = kind_of(in_unit, shot, out["layers"])
    if why:
        reasons = [*dict.fromkeys(why.values())]
        out["why"] = reasons[0] if len(reasons) == 1 else {k: why[k] for k in ("≥", "≤")}
    return out


def by_theorem(
    number: Number, said: theorems.Said, records: list[dict[str, Any]]
) -> dict[str, Any]:
    """The same as `line`, if one theorem has all layers of this number, or if several have together."""
    record, names = records[0], " and ".join(x.of.name for x in (said.by, *said.also))
    one = said.by.of
    alone = isinstance(one, Code)
    share = isinstance(one, (NearKept, KeptRangeAt)) and not said.often
    decoders = "" if share or alone else one.decoders if isinstance(one, Form) else one.decoder.name
    ends = {
        word: {
            "value": str(value) if value.denominator == 1 else f"{float(value):.7e}",
            "shot": str(shot),
            "decoders": decoders,
            "theorem": "\n\n".join(x["says"] for x in records),
            "seconds": sum(x["seconds"] for x in records),
        }
        for word, value, shot in zip(
            ("lower", "upper"), (said.low, said.high), said.shot or (said.low, said.high)
        )
    }
    if isinstance(one, Form) and not one.upper:
        del ends["upper"]
    with_all = f"in the theorem layers about {names}, checked by Lean {record['lean']}"
    on = {layer: [PROVED, with_all] for layer in LAYERS}
    if not (alone or decoders):
        on["decoder"] = [NEEDLESS, NO_DECODER if isinstance(one, Mean) else NO_ALARM]
    if share:
        on["decoder"] = [NEEDLESS, BEFORE]
    if isinstance(getattr(one, "of", one), Adaptive):
        on["decoder"] = [NEEDLESS, BY_ITSELF]
    if alone:
        on = {layer: [NEEDLESS, NO_PROGRAM_AT_ALL] for layer in LAYERS}
        on["code"] = [PROVED, f"{one.name}: checked by Lean {record['lean']}"]
    shot = dict(zip("≥≤", said.shot or (said.low, said.high)))
    if "upper" not in ends:
        del shot["≤"]
    return {
        "item": number.item.name,
        "labels": number.known,
        "decoder": number.decoder,
        "whole": said.by.name,
        **ends,
        **({"kept": [*map(str, said.often)]} if said.often else {}),
        "how": said.how,
        "layers": on,
        "kind": ABOUT_CODE
        if alone
        else OUTSIDE
        if outside(number, shot)
        else kind_of(dict.fromkeys(shot, ""), {k: {"value": x} for k, x in shot.items()}, on),
        **({} if "upper" in ends else {"why": NO_PROGRAM}),
    }


ROUNDING = "the rounding to the last digit"
"""So a file in published/ says that a paper gives no error. The digits are those of its table."""


def rounded(number: Number) -> tuple[Fraction, Fraction] | None:
    """All numbers that are printed as this one, if the paper gives no error of it. How many digits it has, its reading error says: this is the standard deviation of the
    rounding, half of the last digit divided by √3. Without it, a table has as many digits after the point for each of its numbers. A single number can have "errors": "none" too."""
    if {"shots", "low"} & number.point.keys():
        return None
    table = number.study.published()[number.item.name]
    if not number.point.get("errors", table["errors"]).startswith((ROUNDING, "none")):
        return None
    value, reading = number.point["value"], number.point.get("reading")
    if table["errors"].startswith(ROUNDING) and reading:
        digits = round(-math.log10(2 * math.sqrt(3) * reading * value))
    else:
        points = table["points"] if table["errors"].startswith(ROUNDING) else [number.point]
        digits = max(-int(Decimal(repr(x["value"])).as_tuple().exponent) for x in points)
    half = Fraction(1, 2 * 10 ** max(digits, 0))
    return Fraction(repr(value)) - half, Fraction(repr(value)) + half


def outside(number: Number, shot: dict[Sign, Fraction]) -> bool:
    """Whether the proved ends for a shot and the published value have no common point.

    The value is taken with the error that the paper gives, up to `RARE` standard deviations. If it gives none, the value stands for all numbers
    that are rounded to it.
    """
    if not (some := rounded(number)):
        return beyond(number, shot) > RARE
    low, high = some
    ends = {sign: Fraction(number.convert(end)) for sign, end in shot.items()}
    return ("≥" in ends and high < ends["≥"]) or ("≤" in ends and ends["≤"] < low)


def kind_of(
    in_unit: dict[Sign, str], shot: dict[Sign, dict[str, Any]], on: dict[str, list[str]]
) -> str:
    """One of the `KINDS`."""
    whole = all(on[layer][0] in CLOSED for layer in LAYERS)
    if len(in_unit) == 2:
        exact = Fraction(shot["≥"]["value"]) == Fraction(shot["≤"]["value"])
        return ("exact" if exact else "both ends") if whole else "proved for the circuit"
    if in_unit:
        return "one end" if whole else "one end for the circuit"
    return "not yet"


def _why(number: Number, circuit: stim.Circuit, sign: Sign, large: bool) -> str:
    """Why there is no theorem about this end."""
    if number.decoder == OTHER and sign == "≤":
        return NO_PROGRAM
    kinds = asked(circuit, number.decoder, large)
    found = search(circuit, kinds[0 if sign == "≤" else -1], large)
    if "why" in found:
        return str(found["why"])
    if not close(number, sign, ends_of(found)[sign]):
        side = "above" if sign == "≤" else "below"
        return (
            f"the noise is too strong: the end would be more than a factor of {FAR} {side} the published "
            "number"
        )
    return WAITS


def layers(number: Number, ends: Sequence[Sign]) -> dict[str, list[str]]:
    """For each of the `LAYERS` a word, and what it rests on. Lean is not started for this: only its records count."""
    known = number.known
    made = number.item.build or number.item.of
    needs = inspect.signature(made).parameters if made else {}
    if made is None or any(k not in known and x.default is x.empty for k, x in needs.items()):
        out = {layer: [MISSING, NO_RATE] for layer in LAYERS}
    else:
        build = {k: known[k] for k in needs if k in known}
        out = _written(number.study.paper, number.item.name, json.dumps(build))
        out = {**out, "noise": _noise(number)}
    if number.decoder == MATCHING:
        out["decoder"] = [
            PROVED,
            "matching: its program returns a lightest correction, or none (matching_spec)",
        ]
    elif number.item.decoder == "none":
        out["decoder"] = [NEEDLESS, NO_DECODER]
    elif number.item.options.get("postselect") == "detectors":
        out["decoder"] = [NEEDLESS, NO_ALARM]
    else:
        out["decoder"] = [MISSING, closed(number) or NO_PROGRAM]
    said = {2: [MISSING, TWO_EVENTS], 1: [PROVED, "one end"], 0: [MISSING, "no end"]}
    out["rate"] = said[len(ends)]
    if number.item.build is None:
        out["rate"] = [MISSING, NO_RATE]
    elif ends and number.item.convert is not None:
        out["rate"] = [MISSING, UNIT]
    return {layer: out[layer] for layer in LAYERS}


def closed(number: Number) -> str:
    """Why no derivation can start from the decoder of the paper. Empty if nothing is in the way."""
    paper = number.study.paper
    if paper in CORRELATED and number.item.decoder == "correlated":
        return PRIVATE
    if paper == "2302.12292" and "Error rate" in number.item.name:  # with post-selection
        return PRIVATE
    if paper == "2208.05601" and number.known["d"] > 3 and "rounds" not in number.item.name:
        return UNSAID
    return ""


def all_closed(some: Iterable[Study]) -> dict[str, int]:
    """How many of the numbers of these papers have such a reason, for each reason."""
    with_numbers = [study for study in some if study.items]
    every = (x for study in with_numbers for x in numbers(study.paper, study=study))
    return dict(Counter(why for x in every if (why := closed(x))))


@cache
def _written(paper: str, name: str, build: str) -> dict[str, list[str]]:
    """The layers that depend only on the program of the experiment."""
    study = load(paper)
    (item,) = (x for x in study.items if x.name == name)
    if written(study, item) != "program":
        return {layer: [MISSING, NO_TEXT] for layer in ("code", "program", "link")}
    with mock.patch.dict(os.environ, {"SCALERQEC_LEAN": "off"}):
        one = (item.build or item.of)(**json.loads(build))
        out = {"link": [TESTED, LINK], "program": [MISSING, f"{one.name}: {TOO_LONG}"]}
        codes = one.program.cases[0].codes
        open_ = [
            f"{name}: {_short(code.proof)}" for name, code in codes.items() if _open(code.proof)
        ]
        good = [f"{name}: {_short(code.proof)}" for name, code in codes.items()]
        out["code"] = [
            MISSING if open_ or not codes else PROVED,
            "; ".join(open_ or good) or NO_CODE,
        ]
        if open_:
            out["program"] = [MISSING, f"{one.name}: the proof of its code comes first"]
        elif programs.size(one) <= programs.UNWRITTEN:
            word = MISSING if _open(one.proof) else PROVED
            out["program"] = [word, f"{one.name}: {_short(one.proof)}"]
    return out


def _noise(number: Number) -> list[str]:
    from noises import PAPERS

    if number.item.noise is None:
        if number.study.paper in PAPERS:
            return [TESTED, "a test compares the circuit with the text of the noise in LogicalQ"]
        return [MISSING, "the noise has no text in LogicalQ"]
    with mock.patch.dict(os.environ, {"SCALERQEC_LEAN": "off"}):
        noise = call(number.item.noise, **number.known)
        if noise.missing or noise.outside:
            return [MISSING, f"{noise.name}: {noise.outside or 'a value is open'}"]
        if not noise.definition.promises:
            return [MISSING, f"{noise.name}: it has no specification"]
        return [MISSING if _open(noise.proof) else PROVED, f"{noise.name}: {_short(noise.proof)}"]


def _open(proof: Checked) -> str:
    """Why a proof does not count yet, or nothing. A record that was made with other rules than those of this folder does not count."""
    if proof.gap:
        return str(proof.gap)
    if proof.missing or not (answer := proof.answer):
        return "the proof is written down, and there is no record that Lean has checked it"
    library = proof.library
    project = Installation(HERE.parent / library.project, replace(library, more=()))
    if answer.rules != _rules(project, proof.lean):
        return "the proof is written down, and Lean has checked it with older rules only"
    return ""


@cache
def _rules(project: Installation, text: str) -> str:
    return project.rules(text)


def _short(proof: Checked) -> str:
    """What is known about a proof, in few words."""
    if why := _open(proof):
        return why
    answer = proof.answer
    assumed = f", with assumptions: {', '.join(proof.assumed)}" if proof.assumed else ""
    return f"checked by Lean {answer.lean if answer else '?'}{assumed}"


def statement(circuit: stim.Circuit, data: dict[str, Any], sign: Sign, end: dict[str, Any]) -> str:
    """The theorem as a formula: ``{input} ↦ {ℙ[event] ⋈ value} ≔ circuit ∥ noise ∥ decoder``."""
    names = data["circuits"][fingerprint(circuit)]["about"]
    steps = tuple(lean.Step(*step) for step in end["steps"])
    value = Fraction(end["value"])
    differs = rates._differs(circuit)[0]
    more = dict(value=value, steps=steps, source="record")
    return rates._end(differs, names, sign, end["decoders"], **more)[1].statement


def update(
    paper: str,
    only: Sequence[str] = (),
    large: bool = False,
    tell: Callable[[str], None] | None = None,
    circuit: str = "",
) -> None:
    """Write what is known about each published number of a paper, or only about those with this circuit. This takes the searches
    that are missing."""
    data = read(paper)
    kept = {_key(x): x for x in data["points"]}
    for number in numbers(paper, only):
        before = kept.get(_key({"item": number.item.name, "labels": number.known}), {})
        if circuit and before.get("circuit", circuit) != circuit:
            continue
        found = line(number, data, large)
        kept[_key(found)] = found
        if tell:
            tell(shown(number, found) + _searched(number))
    data = read(paper)  # again: another process may have written theorems meanwhile
    for entry in data["circuits"].values():  # a theorem with older rules does not count
        entry["ends"] = [e for e in entry["ends"] if e["rules"] == rules(*e["imports"])]
    data["circuits"] = {k: v for k, v in data["circuits"].items() if v["ends"]}
    order = [_key({"item": x.item.name, "labels": x.known}) for x in numbers(paper)]
    data["points"] = [kept[key] for key in order if key in kept]
    write(paper, data)


def _searched(number: Number) -> str:
    """What only the search has found, which is no theorem."""
    shot = dict[Sign, Fraction]()
    try:
        circuit = number.circuit()
        for kind in asked(circuit, number.decoder):
            shot |= ends_of(search(circuit, kind))
    except Unsupported:
        return ""
    ends = " and ".join(f"{sign} {value}" for sign, value in sorted(number.ends(shot).items()))
    return f"; search only: {ends}, {where(number, shot)}" if ends else ""


def _key(x: dict[str, Any]) -> str:
    return json.dumps([x["item"], x["labels"]], sort_keys=True)


# ------------------------------------------------------------------------------------------ the scoreboard


def chance(number: Number, shot: dict[Sign, Fraction]) -> float | None:
    """How likely a result at least as far outside of the ends is as the published one, if the rate is at the nearest end.

    None if the published number is between the ends. If the paper gives its failures and shots, this is the probability of so
    many failures or more, or of so many or fewer. Otherwise its interval of 95 % is taken as that of a normal distribution of
    the logarithm, and the answer is 0 if nobody knows an error.
    """
    from items import Z95, theirs

    if sample := counted(number):
        failures, tries = sample
        if "≤" in shot and failures / tries > shot["≤"]:
            return float(stats.binom.sf(failures - 1, tries, float(shot["≤"])))
        if "≥" in shot and failures / tries < shot["≥"]:
            return float(stats.binom.cdf(failures, tries, float(shot["≥"])))
        return None
    value, share = number.point["value"], theirs(number.point)
    for sign, end in shot.items():
        limit = number.convert(float(end))
        if (value > limit) if sign == "≤" else (value < limit):
            edge = share and (share.low if sign == "≤" else share.high)
            if not edge or not value:
                return 0.0
            return float(stats.norm.sf(Z95 * abs(math.log(value / limit) / math.log(value / edge))))
    return None


def beyond(number: Number, shot: dict[Sign, Fraction]) -> float:
    """How many standard deviations the published number is beyond the nearest end, and 0 if it is on the right side."""
    found = chance(number, shot)
    return 0.0 if found is None else max(0.0, float(stats.norm.isf(found)))


def itself(shot: dict[Sign, Fraction], digits: int = 6) -> float | None:
    """The logical error rate of a shot itself, if both ends agree in so many digits. For a sample of the paper, 3 are enough."""
    if len(shot) == 2 and shot["≤"] - shot["≥"] <= shot["≥"] / 10**digits:
        return float(shot["≤"] + shot["≥"]) / 2
    return None


def where(number: Number, shot: dict[Sign, Fraction]) -> str:
    """Where the published number is, in words."""
    if (p := itself(shot)) and not number.point.get("shots"):
        value = number.point["value"]
        if abs(value - p) <= number.point.get("reading", 0) * value:
            return "the proved value" if value == p else "the proved value, rounded"
    if rounded(number) and chance(number, shot) is not None:
        end = "proved value" if p else "end"
        if not outside(number, shot):
            return f"the {end}, rounded"
        high = "≤" in shot and number.point["value"] > number.convert(float(shot["≤"]))
        return f"{'above' if high else 'below'} the {end}, and no error is given"
    far = NEAR[min(math.ceil(beyond(number, shot)), RARE + 1)]
    if itself(shot, 3) and number.point.get("shots"):
        return f"a sample of the proved rate, {far}"
    if chance(number, shot) is None:
        return "between the ends" if len(shot) == 2 else "on the right side of the end"
    high = "≤" in shot and number.point["value"] > number.convert(float(shot["≤"]))
    return f"{'above' if high else 'below'} the end, {far}"


NEAR = (
    "within one standard deviation",
    "within one standard deviation",
    "within two standard deviations",
    "within three standard deviations",
    "by more than three standard deviations",
)


def facts(number: Number, shot: dict[Sign, Fraction]) -> str:
    """For a number beyond an end, or a sample of a rate that is known: what the paper has counted, the end or the rate for a shot, and
    how likely such a count is there."""
    from items import theirs

    if where(number, shot).startswith("the proved value"):
        return ""
    if (some := rounded(number)) and outside(number, shot):
        low, high = map(float, some)
        return f"the published value {number.point['value']} stands for {low:g} to {high:g}"
    if (p := itself(shot, 3)) and (sample := counted(number)):
        failures, tries = sample
        more = failures > p * tries
        found = (
            stats.binom.sf(failures - 1, tries, p) if more else stats.binom.cdf(failures, tries, p)
        )
        assumed = "" if number.said else ", a number of shots that we assume"
        what = "kept shots" if number.item.name == SHARE else "failures"
        rate = (
            f"exact: {p:.5e}"
            if itself(shot)
            else f"{float(shot['≥']):.5e} to {float(shot['≤']):.5e}"
        )
        return (
            f"{rate} for a shot; the paper's sample: {failures:,} {what} of {tries:,}{assumed}, expected {p * tries:,.1f}, "
            f"probability of so {'many or more' if more else 'few or fewer'} {found:.2g}"
        )
    if (found := chance(number, shot)) is None:
        return ""
    sign = "≤" if where(number, shot).startswith("above") else "≥"
    failures, tries = number.point.get("failures"), number.point.get("shots")
    if tries and failures is not None:
        paper = f"{failures:,} failures in {tries:,} shots"
    elif share := theirs(number.point):
        paper = f"95 % interval {share.low:.3e} to {share.high:.3e}"
    else:
        paper = "no error given"
    return f"{paper}, end for a shot {rates.digits(shot[sign], sign)}, probability {found:.2g}"


def counted(number: Number) -> tuple[int, int] | None:
    """The failures and the shots behind a published number, if it is their quotient in the unit of the paper."""
    failures, tries = number.point.get("failures"), number.point.get("shots")
    if not tries or failures is None:
        return None
    same = math.isclose(
        number.convert(failures / tries), number.point["value"], rel_tol=0.01, abs_tol=1e-12
    )
    return (failures, tries) if same else None


def together(samples: Sequence[tuple[Number, dict[Sign, Fraction]]]) -> str:
    """For all samples of one item whose rates are known: chi², and how likely one so large is."""
    parts = []
    for number, shot in samples:
        if (p := itself(shot, 3)) and (sample := counted(number)):
            failures, tries = sample
            parts.append((failures - p * tries) ** 2 / (p * (1 - p) * tries))
    if len(parts) < 2:
        return ""
    total = sum(parts)
    return f"chi² = {total:.1f} for {len(parts)} samples, probability {stats.chi2.sf(total, len(parts)):.2g}"


def keeps(number: Number, found: dict[str, Any]) -> str:
    """How often a shot is kept, by the theorem and in the paper, and how likely such a count is. Empty if all shots count."""
    if "kept" not in found:
        return ""
    low, high = map(Fraction, found["kept"])
    ends = dict.fromkeys(f"{float(x):.6g}" for x in (low, high))
    text = f"A shot is kept with the probability {' to '.join(ends)}"
    if taken := number.point.get("taken"):
        count, q = number.point["shots"], float(low)
        more = count > q * taken
        chance = stats.binom.sf(count - 1, taken, q) if more else stats.binom.cdf(count, taken, q)
        text += (
            f"; the paper kept {count:,} of {taken:,}, expected {q * taken:,.0f}, probability of so "
            f"{'many or more' if more else 'few or fewer'} {chance:.2g}"
        )
    return text


def apart(found: dict[str, Any]) -> str:
    """How far the two ends are from each other in the unit of the paper, or nothing if they agree in two digits."""
    low, high = (float(found.get(word, {}).get("value", 0)) for word in ("lower", "upper"))
    return f"The upper end is {high / low:.3g} times the lower one" if high > 1.01 * low > 0 else ""


def shots(found: dict[str, Any]) -> dict[Sign, Fraction]:
    """The ends for a shot, from bounds/<paper>.json."""
    return {sign: Fraction(found[word]["shot"]) for sign, word in WORDS.items() if word in found}


def beside(paper: str, study: Study | None = None) -> list[str]:
    """The numbers of a paper that are `OUTSIDE`, each with the published value and the proved one, for a page."""
    points, rows = {_key(x): x for x in read(paper)["points"]}, []
    if any(x["kind"] == OUTSIDE for x in points.values()):
        for number in numbers(paper, study=study):
            found = points.get(_key({"item": number.item.name, "labels": number.known}))
            if found and found["kind"] == OUTSIDE:
                ends = dict.fromkeys(f"{float(found[x]['value']):.5g}" for x in WORDS.values())
                name = ", ".join(
                    str(v) if k == "rule" else f"{k} = {v}" for k, v in number.known.items()
                )
                rows.append(
                    f"{name}: published {number.point['value']}, proved {' to '.join(ends)}"
                )
    return rows


def shown(number: Number, found: dict[str, Any]) -> str:
    """A row of text for a number."""
    ends = [found[w]["value"] if w in found else "?" for w in ("lower", "upper")]
    row = f"{number}: {ends[0]} ≤ {number.point['value']:.3e} ≤ {ends[1]}"
    shot = shots(found)
    said = f", {where(number, shot)}" if shot else ""
    about = [x for x in (facts(number, shot), apart(found), keeps(number, found)) if x]
    said += f" ({'. '.join(about)})" if about else ""
    why = f"  ({found['why']})" if "why" in found else ""
    return f"{row}  {found['kind']}{said}{why}"


def scoreboard(paper: str, study: Study | None = None) -> tuple[Counter[str], int, Counter[str]]:
    """How many of the published numbers of a paper are of each of the `KINDS`, how many numbers there are, and where those with an
    end are.
    """
    points = {_key(x): x for x in read(paper)["points"]}
    kinds, places, count = Counter[str](), Counter[str](), 0
    for number in numbers(paper, study=study):
        count += 1
        if found := points.get(_key({"item": number.item.name, "labels": number.known})):
            kinds[found["kind"]] += 1
            if shot := shots(found):
                places[where(number, shot)] += 1
    return kinds, count, places


def bare(study: Study) -> int:
    """How many published numbers of a paper have no program in LogicalQ, and so no specification of a code and of a circuit.

    A number whose theorem has a program of its own has one, also if the script of the paper builds its circuit in another way.
    """
    codes, known = theorems.facts(study.paper), file_of(study.paper).exists()
    points = read(study.paper)["points"] if known else []
    own = {_key(x) for x in points if x.get("layers", {}).get("program", [MISSING])[0] in CLOSED}
    some = {x.name for x in study.items if written(study, x) != "program" and x.name not in codes}
    return sum(
        x.item.name in some and _key({"item": x.item.name, "labels": x.known}) not in own
        for x in (numbers(study.paper, study=study) if some else ())
    )


OPEN = {
    "code": "of its code",
    "program": "of its program",
    "noise": "of its noise",
    "decoder": "of its decoder",
    "rate": "that both ends are about one event",
    "link": "that its circuit is this program with this noise",
}


def waits(papers: Sequence[str]) -> str:
    """Why none of the numbers of these papers is reproduced: what is not proved for any of those with both ends."""
    both = [x for paper in papers for x in read(paper)["points"] if x["kind"] == KINDS[3]]
    if not both:
        return "no number has both ends"
    never = [text for k, text in OPEN.items() if all(x["layers"][k][0] not in CLOSED for x in both)]
    if not never:
        return "for each number with both ends, something of this is not proved"
    return f"each number with both ends waits for a proof {listed(never)}"


def summary(paper: str, study: Study | None = None) -> dict[str, Any]:
    """What is proved about the numbers of a paper, for its page: how many are reproduced, why the others are not, and those with an end.

    ``bare`` counts the numbers without a program, ``least`` those with one end and with a proof of every layer, and ``layers`` says for each of the `LAYERS` how many of the numbers with an end have a proof of it.
    """
    study = study or load(paper)
    count, never = bare(study), all_closed([study])
    if not file_of(paper).exists():
        return {
            "bare": count,
            "closed": never,
            "reproduced": 0,
            "what": "",
            "says": "",
            "codes": 0,
            "both": 0,
            "one": 0,
            "least": 0,
            "outside": 0,
            "waits": "nobody has looked for a proof yet",
            "rows": [],
            "samples": {},
            "layers": {},
        }
    from items import theirs

    points, rows = {_key(x): x for x in read(paper)["points"]}, []
    samples: dict[str, list[tuple[Number, dict[Sign, Fraction]]]] = {}
    for number in numbers(paper):
        found = points.get(_key({"item": number.item.name, "labels": number.known}))
        if not found or not (shot := shots(found)):
            continue
        share = theirs(number.point)
        samples.setdefault(number.item.name, []).append((number, shot))
        rows.append(
            {
                "item": number.item.name,
                "name": ", ".join(f"{k} = {v}" for k, v in number.known.items()),
                "labels": number.known,
                "published": number.point["value"],
                "error": [share.low, share.high] if share else None,
                "ends": [found.get(word, {}).get("value") for word in ("lower", "upper")],
                "theorems": [
                    found[word]["theorem"] for word in ("lower", "upper") if word in found
                ],
                "kind": found["kind"],
                "where": where(number, shot),
                "facts": ". ".join(
                    x for x in (facts(number, shot), apart(found), keeps(number, found)) if x
                ),
                "layers": found["layers"],
            }
        )
    kinds, _, _ = scoreboard(paper)
    return {
        "bare": count,
        "closed": never,
        "reproduced": (done := sum(kinds[k] for k in REPRODUCED)),
        "codes": (codes := kinds[ABOUT_CODE]),
        "what": theorems.names(paper).format(n=done),
        "says": theorems.says(paper) if done or codes or kinds[OUTSIDE] or kinds[KINDS[2]] else "",
        "both": kinds[KINDS[3]],
        "one": kinds[KINDS[4]],
        "least": kinds[KINDS[2]],
        "outside": kinds[OUTSIDE],
        "waits": waits([paper]),
        "rows": rows,
        "samples": {name: said for name, some in samples.items() if (said := together(some))},
        "layers": {k: sum(x["layers"][k][0] in CLOSED for x in rows) for k in LAYERS},
    }


def told(found: dict[str, Any], count: int) -> str:
    """A `summary` as a sentence or two."""
    text = f"Reproduced by a proof: {found['reproduced']} of {count:,} number{'s' * (count > 1)}"
    if found["codes"]:
        text += f", and {found['codes']} statement{'s' * (found['codes'] > 1)} about codes"
    done = found["reproduced"] or found["codes"]
    text += f": {found['what']}. {found['says']}".rstrip() if done else "."
    if n := found["outside"]:
        text += f" {n} more {'are' if n > 1 else 'is'} {OUTSIDE}."
    if n := found["least"]:
        text += f" One end of {n}{' more' * bool(done)}, with every layer proved.{'' if done else ' ' + found['says']}"
    ends = [f"both ends of {found['both']}"] * (found["both"] > 0)
    ends += [f"one end of {found['one']}"] * (found["one"] > 0)
    if ends:
        text += f" For the circuit, {listed(ends)} {'is' if not found['both'] and found['one'] == 1 else 'are'} proved."
    if not done:
        text += f" {found['waits'][0].upper()}{found['waits'][1:]}."
    more = [programless(found["bare"], count)] * (found["bare"] > 0) + shut(found["closed"], count)
    return " ".join([text, *more])


def shut(reasons: Mapping[str, int], count: int) -> list[str]:
    """Of how many numbers the decoder cannot be written, and why, as sentences."""
    return [
        f"{'All' if n == count else f'{n:,} of the'} {count:,} numbers: {why}."
        for why, n in reasons.items()
    ]


def programless(some: int, count: int) -> str:
    """How many numbers have no program, as a sentence, so that nobody takes the count of proofs for a count of last steps."""
    which = f"{some:,} of the {count:,} numbers have" if count > 1 else "The number has"
    return (
        f"{which} no program in LogicalQ yet: nothing says what the code and the circuit promise."
    )


# ------------------------------------------------------------------------------------------ the command


def jobs(papers: list[str], only: Sequence[str], seconds: float) -> list[tuple[float, Number, str]]:
    """What the search has found and Lean has not checked yet, the quick ones first. A circuit of several numbers is there once.

    A number that the end would exclude is printed, and not asked for: its circuit, its noise, its unit and its decoder have to
    be compared with the paper first.
    """
    out, seen = [], set[tuple[str, str, str]]()
    for paper in papers:
        data = read(paper)
        for number in numbers(paper, only):
            try:
                circuit = number.circuit()
            except Unsupported:
                continue
            there = proved(data, circuit)
            for kind in asked(circuit, number.decoder):
                job = (paper, place(circuit).name, kind)
                if job in seen or all(key in there for key in GIVES[kind]):
                    continue
                found = search(circuit, kind)
                if found["seconds"] > seconds or not (ends := ends_of(found)):
                    continue
                if beyond(number, ends) >= RARE:
                    lean.say(f"LOOK {paper} {number}: {where(number, ends)}")
                elif all(close(number, sign, value) for sign, value in ends.items()):
                    seen.add(job)
                    out.append((found["seconds"], number, kind))
    return sorted(out, key=lambda x: x[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("papers", nargs="*", help="arXiv numbers, by default all")
    parser.add_argument(
        "--only", action="append", default=[], help='only numbers with this, such as "d = 3"'
    )
    parser.add_argument("--search", action="store_true", help="look for ends, without Lean")
    parser.add_argument("--large", action="store_true", help="also for large circuits")
    parser.add_argument("--prove", action="store_true", help="have Lean check what is found")
    parser.add_argument("--count", type=int, default=0, help="at most so many theorems")
    parser.add_argument("--seconds", type=float, default=60, help="only if the search was so quick")
    given = parser.parse_args()
    papers = given.papers or [*studies()]
    if given.prove:
        lean.library()
        todo = jobs(papers, given.only, given.seconds)
        for _, number, kind in todo[: given.count or None]:
            start, circuit = time.time(), number.circuit()
            prove(number, circuit, kind)
            key = fingerprint(circuit)
            update(number.study.paper, given.only, circuit=key)
            lean.say(
                f"{time.strftime('%H:%M')} {number.study.paper} {number}: "
                f"{rates.CLASSES.get(kind, kind)}, {time.time() - start:.0f} s"
            )
        lean.say(f"{max(0, len(todo) - (given.count or len(todo)))} left")
    elif given.search:
        for paper in papers:
            update(paper, given.only, given.large, lean.say)
    elif given.papers:
        for paper in papers:
            points = {_key(x): x for x in read(paper)["points"]}
            for number in numbers(paper, given.only):
                if found := points.get(_key({"item": number.item.name, "labels": number.known})):
                    lean.say(shown(number, found))
    else:
        every, everywhere, total = Counter[str](), Counter[str](), 0
        for paper in papers:
            kinds, count, places = scoreboard(paper)
            every, everywhere, total = every + kinds, everywhere + places, total + count
            said = ", ".join(f"{kinds[k]} {k}" for k in KINDS if kinds[k])
            lean.say(f"{paper:17} {count:4} numbers: {said or 'not looked at'}")
        lean.say(f"{'all':17} {total:4} numbers: " + ", ".join(f"{every[k]} {k}" for k in KINDS))
        lean.say(f"{'reproduced':17} {sum(every[k] for k in REPRODUCED):4}")
        lean.say(f"{'about codes':17} {every[ABOUT_CODE]:4}")
        for place, count in everywhere.most_common():
            lean.say(f"{'':17} {count:4} {place}")


if __name__ == "__main__":
    main()
