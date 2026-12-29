"""Both ends of a logical error rate, and the derivations that lead to them.

:func:`error_rate` answers for a noisy circuit, a decoder and perhaps a claim. The package has records
of theorems that Lean has checked, so for these circuits the answer is there at once, without Lean.

Each end is the last line of a derivation (:attr:`End.steps`). A decoder has an upper end only if its
program is proved: the rule H-promise takes the triple about this program. A lower end is about every
decoder, with the rule H-twins. No number comes from samples, and no decoder is run.

An end holds for a class of decoders, and the classes are never mixed:

* ``"blossom"``: the program :func:`scalerqec.decoders.blossom`;
* ``"matching"``: the program :func:`scalerqec.decoders.matching`;
* ``"blossom on one basis"`` and ``"matching on one basis"``: the same programs, which get only the
  detectors that are connected with the logical value, such as those of the Z checks;
* ``"one basis"``: every decoder that gets only these detectors;
* ``"every"``: every decoder.

A lower end is one for ``ℙ[c = ⊥ ∨ …]``, where ``c = ⊥`` says that the decoder has no answer. So is the
upper end of ``blossom``: it is proved for which syndromes it has one, and how likely the others are.
The program of ``matching`` checks a proposal, and it has no answer if the check does not hold. Nothing
is proved about how often this is, so its upper end is one for ``ℙ[c ≠ ⊥ ∧ …]``. The rest of the event
comes from the circuit, such as ``m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0``. If the last rule is H-born, it stands
in the theorem, as the probability of these results by Born's rule.
"""

from __future__ import annotations

import hashlib
import json
import re
import textwrap
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import numpy as np
import stim

from ..inputs import _read
from ..language.lean import builds
from ..language.lines import KERNEL, LINES, Line, Row
from ..language.shown import listed
from ..language.view import Tree, View
from . import _lean as lean
from . import _quantum as quantum
from ._decoders import MOST, named, options
from ._lean import Step
from ._model import (
    Edge,
    Program,
    Unsupported,
    effects,
    error_model,
    matching_graph,
    plain_model,
    read_circuit,
)
from ._strip import find_strip
from ._unit import UNIT

RECORDS = Path(__file__).with_name("records.json")
"""The theorems that Lean has checked before, by the fingerprints of their circuits."""

PROGRAM, GIVEN, BASIS, EVERY = "matching", "matching on one basis", "one basis", "every"
BLOSSOM = ("blossom", "blossom on one basis")
"""With other options it is ``"blossom(most=256,scale=1024)"``, and the same with ``" on one basis"``."""
CLASSES = {
    **{x: x for x in (*BLOSSOM, PROGRAM, GIVEN)},
    BASIS: "every decoder that gets the detectors of one basis",
    EVERY: "every decoder",
}
"""The classes of decoders in words."""

BORN = "H-born"
"""The last rule of an end that is about the results of the circuit, and not only about its errors."""
FRAMES = "errors move through the gates as Pauli frames, and the circuit file means what Stim means"
ERRORS = "the errors in the theorem, and what they flip, are those of the circuit that Stim reads"
DEVICE = "the noise model describes the device"
COPIES = "rounds and copies fail independently and equally often. Only the formula in the last line needs this"
SOURCE = (
    "the theorem has the circuit that Stim reads from the file: Lean prints the source it has stored, "
    "and Python compares it line by line with what Stim reads"
)
MATRICES = "the gates in Lean have the matrices of Stim"
Faults = tuple[tuple[tuple[int, ...], tuple[int, ...], Fraction], ...]
Measured = tuple[float, float, float]


class Contradiction(RuntimeError):
    """Two ends of one circuit, or an end and the measured rate, do not fit together."""


@dataclass(frozen=True)
class End:
    """One end of the rate.

    Attributes:
        value: The bound, as an exact fraction.
        status: Always ``"proved"``: Lean has checked it. Other numbers are no ends.
        decoders: The class of decoders for which it holds: ``"blossom"``, or ``"blossom(most=256)"`` if up to 256
            detectors may fire, ``"matching"``, the same with
            ``" on one basis"`` (the program gets only the detectors that are connected with the
            logical value), ``"one basis"`` (every decoder that gets only these) or ``"every"``.
        event: What the value is the probability of, such as ``"c = ⊥ ∨ m[0] ⊕ m[3] ⊕ m[6] ⊕ c ≠ 0"``. An
            upper end of ``matching`` has ``c ≠ ⊥ ∧`` in place of ``c = ⊥ ∨``.
        statement: The theorem as a formula: ``{input} ↦ {ℙ[event] ⋈ value} ≔ program ∥ noise ∥ decoder``.
        steps: The derivation, as Lean found it in the proof that it has checked. The last line is the
            bound. If its rule is H-born, the event above is the one in this line. Otherwise this line
            has ``c ≠ L(T)``, and Python writes the event for the circuit in hand.
            :attr:`RateBounds.about` says what the letters stand for.
        source: ``"record"`` if it comes with the package, or ``"checked now"``.
        seconds: How long Lean needed, if this is known.
        day: The day of the record, or "" if it does not say it.
        lean: The version of Lean in the record, or "".
    """

    value: Fraction
    status: str
    decoders: str
    event: str
    statement: str
    steps: tuple[Step, ...]
    source: str
    seconds: float | None = None
    day: str = ""
    lean: str = ""

    @property
    def born(self) -> bool:
        """Whether Lean has gone from the errors to the results of the circuit."""
        return any(s.rule == BORN for s in self.steps)

    @property
    def quantity(self) -> str:
        """What the value is an end of: the probability of the event, or a formula with it."""
        last = self.steps[-1]
        return _left(last) if last.rule == UNIT else f"ℙ[{self.event}]"


@dataclass(frozen=True)
class RateBounds:
    """What is known about the logical error rate of a decoder for a circuit.

    Attributes:
        differs: The event that the answer ``c`` of the decoder is not what the errors did to the
            logical value: which results of the circuit make this value, and what it is without
            errors.
        names: What the letters in it mean, with the basis of the results.
        upper: The smallest upper end that holds for this decoder, or None.
        lower: The largest lower end that holds for this decoder, or None.
        claim: ``"proved"``, ``"refuted"`` or ``"open"``. It is refuted only by a theorem about the same
            event. Both ends of ``blossom`` have the same one. Those of ``matching`` have different
            ones, so a claim about ``matching`` is proved or open.
        why: Why it is open, or "".
        ends: All ends that are known for this circuit, also those for other classes of decoders.
        about: What the letters in the derivations stand for, by letter: the circuit, its noise,
            ``L(T)``, ``s``, and what a lightest correction is. This is written by Python. Lean knows
            the circuit and the graph, and not these words.
        assumed: What the theorems do not prove. That errors move as Pauli frames is proved for each end
            with the last rule H-born, and assumed for the others.
        tested: What was compared, and is not proved.
        measured: The rate of PyMatching by another method, as value, lower and upper end of the 95 %
            interval, or None. For few detectors every pattern of them is decoded, and then the three
            are equal. It is a cross-check and no premise of a theorem. If an end contradicts it,
            there is an error.
        rows: The noise of the circuit in the theorems: for each noisy operation its faults, of which
            at most one occurs, with their detectors, observables and probabilities. Faults that flip
            nothing are left out.
    """

    differs: str
    names: str
    upper: End | None
    lower: End | None
    claim: str
    why: str
    ends: tuple[End, ...]
    about: dict[str, str]
    assumed: tuple[str, ...]
    tested: tuple[str, ...]
    measured: Measured | None
    rows: tuple[Faults, ...]

    def summary(self) -> dict[str, Any]:
        """The same as plain data, without the rows. Fractions are texts."""

        def plain(x: Any) -> Any:
            if isinstance(x, dict):
                return {k: plain(v) for k, v in x.items() if k != "rows"}
            if isinstance(x, (list, tuple)):
                return [plain(v) for v in x]
            return str(x) if isinstance(x, Fraction) else x

        return plain(asdict(self))

    def __str__(self) -> str:
        lines, places = [], self._places
        for sign, end in (("≥", self.lower), ("≤", self.upper)):
            if end:
                lines.append(
                    f"{end.quantity} {sign} {digits(end.value, sign, places)}   {end.status}, for {CLASSES.get(end.decoders, end.decoders)}"
                )
        lines.append(self.names if lines else "no end is known: check=True looks for one")
        return "\n".join(lines)

    @property
    def _places(self) -> int:
        """Four digits, or as many as show that the ends are not equal."""
        if self.lower is None or self.upper is None:
            return 4
        places = 4
        while (
            places < 12
            and self.lower.value < self.upper.value
            and digits(self.lower.value, "≤", places) == digits(self.upper.value, "≤", places)
        ):
            places += 1
        return places

    @cached_property
    def tree(self) -> Tree:
        """The lines of the derivations of both ends, for `view`."""
        heads, hows, lines, size = list[str](), list[str](), list[Line](), 0
        faults = hashlib.sha256(repr(self.rows).encode()).hexdigest()[:12]
        about = {k: self.about[k] for k in ("circuit", "noise")} | {"faults": f"mark {faults}"}
        for end in filter(None, (self.lower, self.upper)):
            sign = "≥" if end is self.lower else "≤"
            bound = f"{sign} {end.value}"
            near = f"{bound} ({sign} {digits(end.value, sign, self._places)})"  # also rounded it is true
            said = end.statement.replace(bound, near).replace(" ≔ ", "\n    ≔ ")
            day = f"Lean {end.lean or '?'}, {end.day or 'its day is not in the record'}"
            how = f"○ proof recorded ({day}), not checked here"
            how = how if end.source == "record" else "✓ proved, checked by Lean now"
            heads += [f"  {said}"]
            hows += [f"  {how}"]
            before = len(lines)
            for s, uses in zip(end.steps[1:], _uses(end.steps)[1:], strict=True):
                kernel = f", computed {KERNEL}" * ("the kernel has checked" in s.because)
                rounded = f" ({sign} {digits(end.value, sign, self._places)})"
                text = s.formula + rounded * (s.formula == end.steps[-1].formula)
                by = f"by {SAME.get(s.rule, s.rule)}{LINES}{kernel}"
                row = Row(text, KERNEL if s.rule == FACT else by, s.because)
                names = tuple(str(before + k) for k in uses)
                lines.append(Line(str(len(lines) + 1), (row,), names))
                if found := re.search(r"\|G\| = (\d+)", s.formula):
                    size = int(found[1])
        both = len({*hows}) == 1 < len(hows)
        known = [hows[0].replace("proof ", "both proofs ")] if both else hows
        if not all(end.born for end in (self.lower, self.upper) if end):
            known += [f"  c ≠ L(T) means {self.differs}: written by Python, not by Lean"]
        if "x" in self.about:  # the results are compared with a run without noise
            known += [f"  x {self.about['x']}"]
        known += [f"  assumed: {x}" for x in self.assumed] + [f"  tested: {x}" for x in self.tested]
        known += [
            "  lines: printed by Lean when the proof was checked. Letters and decimals: written by Python"
        ]
        words = "\n".join(self._letters())
        closed = {"all letters": ("with the numbers of the circuit", words)}
        return Tree(
            "\n".join(heads),
            tuple(lines),
            self._short_letters(size),
            closed=closed,
            known="\n".join(known),
            about=about,
        )

    def _short_letters(self, size: int) -> dict[str, str]:
        """The letters in one row each. ``G`` is a set of `size` edges, if this is not 0."""
        circuit = self.about["circuit"].split(". ")[0]
        circuit = re.sub(r" with distance (\d+): ", r", d = \1: ", circuit)
        circuit = circuit.replace(", and all data qubits measured in ", ", basis ")
        ends = {"lower": self.lower, "upper": self.upper}
        gets = {k: end.statement.rpartition("(")[2].rstrip(")") for k, end in ends.items() if end}
        got = " and ".join({*gets.values()})
        if len({*gets.values()}) > 1:
            got = " and ".join(f"{x} for the {k} end" for k, x in gets.items())
        flips = (
            self.about["L(T)"].partition(", and 0 if not")[0].replace("the errors flip", "T flips")
        )
        said = " ".join(s.formula for end in ends.values() if end for s in end.steps)
        names = [e.decoders for e in ends.values() if e and e.decoders.startswith("blossom")]
        scales = {options(name)["scale"] for name in names}
        weighs = (
            f"round({scales.pop()}·ln((1 − p)/p))"
            if len(scales) == 1
            else "ln((1 − p)/p) in whole units"
        )
        others = {
            "F": "ranges over the chains of edges in the table",
            "G": f"ranges over all sets of {size} edges",
            "C is lightest": f"∀ E, ∂E = ∂C → weight(C) ≤ weight(E). An edge weighs {weighs}, p its rate",
            "o": "a value of L(T)",
            "p(e)": "a number that is at least the probability of the faults that flip e",
            "share(E, E')": "what E and E' give of ℙ[E] and ℙ[E'] for this pair, a number of the table",
        }
        return {
            "circuit": circuit,
            "T": f"the errors: which fault of each noisy operation in circuit ∥ {self.about['noise']} happens",
            "∂T, ∂C, ∂E": "the detectors that T flips, and so for sets of edges",
            "L(T), L(C), L(E)": f"{flips}, and 0 if not, and so for sets of edges",
            "s": f"what the decoder gets: {got}",
            "C, E": f"sets of edges e of the matching graph for circuit ∥ {self.about['noise']}. An edge is what some faults flip",
            **{k: v for k, v in others.items() if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", said)},
            **{k: v[8:] for k, v in self.about.items() if v.startswith("the sum ")},
        }

    def view(self, lines: int = 12) -> View:
        """Both derivations in at most so many lines: those nearest to the ends."""
        return View(self.tree, lines)

    def _letters(self) -> list[str]:
        """All that Python says about the letters."""
        return [row for k, v in self.about.items() for row in _put(f"  {k:9} ", v)]

    def derivation(self) -> str:
        """The derivations of both ends as text. What Python says about the letters stands above them."""
        lines = ["The letters (written by ScaLERQEC, and not part of what Lean has checked):"]
        lines += self._letters()
        for title, end in (("The lower end", self.lower), ("The upper end", self.upper)):
            if end:
                lines += ["", f"{title}, as Lean has checked it:"]
                for i, (s, uses) in enumerate(zip(end.steps, _uses(end.steps), strict=True)):
                    lines.append(f"  {i or '':2} {s.rule:9} {s.formula}")
                    of = f"line{'s' * (len(uses) > 1)} {listed(uses)}" * bool(uses)
                    if why := "; ".join(filter(None, (of, s.because))):
                        lines += _put(f"  {'':12}   because: ", why)
        return "\n".join(lines)


def _put(label: str, text: str) -> list[str]:
    return textwrap.wrap(text, 110, initial_indent=label, subsequent_indent=" " * len(label))


def digits(value: Fraction, sign: str, places: int = 4) -> str:
    """A bound with so many digits. It is rounded away from the rate, so that it stays true."""
    context = Context(places, ROUND_FLOOR if sign == "≥" else ROUND_CEILING)
    ratio = context.divide(Decimal(value.numerator), Decimal(value.denominator))
    return f"{ratio:.{places - 1}e}"


_BASES = {"M": "Z", "MZ": "Z", "MR": "Z", "MRZ": "Z", "MX": "X", "MRX": "X", "MY": "Y", "MRY": "Y"}


def _differs(circuit: stim.Circuit) -> tuple[str, str]:
    """The event ``differs`` of :class:`RateBounds`, and what its letters mean."""
    results: list[tuple[int, str] | None] = []  # the qubit and the basis, or None for a product
    sums: dict[int, list[int]] = {}
    for ins in circuit.flattened():
        if ins.name in _BASES:
            results += [(t.value, _BASES[ins.name]) for t in ins.targets_copy()]
        elif ins.name == "OBSERVABLE_INCLUDE":
            chosen = sums.setdefault(int(ins.gate_args_copy()[0]), [])
            for t in ins.targets_copy():
                chosen.append(len(results) + t.value)
        else:
            results += [None] * stim.Circuit(str(ins)).num_measurements
    sample = circuit.reference_sample()
    last = {r[0]: i for i, r in enumerate(results) if r}
    parts, bases, numbered = [], set(), False
    for k, chosen in sorted(sums.items()):
        found = [results[i] for i in chosen]
        if all(r and last[r[0]] == i for r, i in zip(found, chosen, strict=True)):
            names = [f"m[{i}]" for i in sorted(r[0] for r in found if r)]
            bases |= {r[1] for r in found if r}
        else:
            names, numbered = [f"r[{i}]" for i in chosen], True
        answer = "c" if len(sums) == 1 else f"c[{k}]"
        value = int(sum(bool(sample[i]) for i in chosen) % 2)
        parts.append(" ⊕ ".join([*names, answer]) + f" ≠ {value}")
    says = "c is the answer of the decoder, and ⊥ if it has none"
    if numbered:
        says = "r[k] is result number k of the circuit, from 0 on; " + says
    if bases:
        says = (
            f"m[i] is the last result of qubit i, measured in {' or '.join(sorted(bases))}; {says}"
        )
    return " ∨ ".join(parts), says


def one_observable(circuit: stim.Circuit, observable: int) -> stim.Circuit:
    """The circuit with one logical question: this observable alone, with the number 0."""
    if not 0 <= observable < circuit.num_observables:
        raise ValueError(
            f"the circuit has {circuit.num_observables} observables, so none has the number {observable}"
        )
    out = stim.Circuit()
    for ins in circuit.flattened():
        if ins.name != "OBSERVABLE_INCLUDE":
            out.append(ins)
        elif int(ins.gate_args_copy()[0]) == observable:
            out.append("OBSERVABLE_INCLUDE", ins.targets_copy(), 0)
    return out


def fault_rows(circuit: stim.Circuit) -> tuple[Faults, ...]:
    """The noise of a circuit as the theorems see it, see :class:`RateBounds`."""
    program = read_circuit(circuit)
    return _rows(program)


def _rows(program: Program) -> tuple[Faults, ...]:
    detectors, count = len(program.detectors), len(program.detectors) + len(program.observables)
    flat = list(effects(program, [1 << i for i in range(count)]))[::-1]
    out, at = [], 0
    for op in program.ops:
        if op[0] != "noise":
            continue
        # backwards, the faults of an operation come in their own order
        size = len(op[1])
        faults = flat[at : at + size][::-1]
        at += size
        row = []
        for p, flipped in faults:
            if p and flipped:
                bits = [i for i in range(flipped.bit_length()) if flipped >> i & 1]
                ds = tuple(i for i in bits if i < detectors)
                row.append((ds, tuple(i - detectors for i in bits if i >= detectors), p))
        out.append(tuple(row))
    return tuple(out)


# ------------------------------------------------------------------------------------- records


FACT = "kernel"
"""What Lean writes in place of a rule, if the line is a fact about the errors, or about numbers, that its kernel has checked."""
PREMISES = {
    "H-decoder": 0,
    "H-sum": 0,
    "H-groups": 0,
    "H-twins": 0,
    "H-weaken": 1,
    "H-noise": 1,
    BORN: 1,
    UNIT: 1,
    "H-promise": 2,
    "H-differ": 2,
    "H-union": 2,
    "H-minus": 2,
    "H-both": 2,
}
"""How many judgements a rule uses, in ``Derives.lean``. In a record that does not say which lines these are, they are the last ones that no
other line has used, because Lean writes them first."""
SAME = {"H-differ": "H-promise", BORN: "Born's rule"}
"""Names in Lean that have another one for people, in `scalerqec.language.hoare`."""


def _uses(steps: tuple[Step, ...]) -> list[tuple[int, ...]]:
    """The numbers of the lines that each line uses. The first one is no line of the derivation, and has the number 0."""
    if all(s.uses is not None for s in steps):
        return [s.uses or () for s in steps]
    out, left = list[tuple[int, ...]]([()]), list[int]()
    for i, s in enumerate(steps[1:], 1):
        k = len(left) - PREMISES[s.rule]
        out.append(tuple(left[k:]))
        left[k:] = [i]
    return out


@cache
def _records() -> dict[str, Any]:
    if not RECORDS.exists():
        return {}
    data = json.loads(RECORDS.read_text(encoding="utf8"))
    for entry in data.get("circuits", {}).values():
        for end in entry["ends"]:
            end["lean"] = data.get("lean", "").lstrip("v")
    return data.get("circuits", {})


def _event(differs: str, silent: bool) -> str:
    """The event of an end. ``silent`` says whether ``c = ⊥`` belongs to it."""
    if silent:
        return f"c = ⊥ ∨ {differs}"
    return f"c ≠ ⊥ ∧ ({differs})" if "∨" in differs else f"c ≠ ⊥ ∧ {differs}"


def _left(step: Step) -> str:
    """The left side of a line ``quantity ≤ number``."""
    return re.sub(r" [≤≥] \S+$", "", step.formula)


def _end(
    differs: str, names: Mapping[str, str], sign: str, decoders: str, **more: Any
) -> tuple[str, End]:
    """An end with its sign. ``more`` are the value, the steps, the source and the seconds."""
    event, last = _event(differs, sign == "≥" or decoders.startswith("blossom")), more["steps"][-1]
    for step in more["steps"]:
        if step.rule == BORN:
            event = step.formula.removeprefix("ℙ[").rpartition(f"] {sign} ")[0]
    quantity = _left(last) if last.rule == UNIT else f"ℙ[{event}]"
    decoder = "D" if decoders in (BASIS, EVERY) else decoders.split(maxsplit=1)[0]
    gets = f"∂T on {names['basis']}" if decoders.endswith("one basis") else "∂T"
    who, block = "∀ D: " * (decoder == "D"), names["block"] and f"{names['block']}, "
    said = (
        f"{who}{{{block}{names['input']}}} ↦ {{{quantity} {sign} {more['value']}}} "
        f"≔ circuit ∥ {names['noise']} ∥ c ← {decoder}({gets})"
    )
    return sign, End(status="proved", decoders=decoders, event=event, statement=said, **more)


GENERAL = {
    "circuit": "the given circuit",
    "block": "",
    "input": "|0…0⟩",
    "noise": "its noise",
    "operator": "the logical value",
    "basis": "one basis",
}
"""The names for a circuit that has no record. Stim starts with all qubits in |0⟩."""
SAME_ERRORS = (
    "the given circuit. Its errors move as those of a recorded one, and the theorem is about them"
)
"""The name of a circuit with the operations of a record, but other Pauli gates or signs, for example."""


def text_of(circuit: stim.Circuit) -> str:
    """The SHA-256 of all that a circuit does, with the names of its gates, Pauli gates, inverted results
    and probabilities. The fingerprint of the operations leaves out what does not change how errors
    move, such as an X that prepares |1̄⟩, so it cannot say what the names of a record say.
    Coordinates, TICK, tags and the grouping of instructions change nothing here either.
    """
    lines = []
    for ins in circuit.flattened():
        if ins.name in ("TICK", "QUBIT_COORDS", "SHIFT_COORDS"):
            continue
        numbers = [] if ins.name == "DETECTOR" else [repr(x) for x in ins.gate_args_copy()]
        whole = ins.name in ("DETECTOR", "OBSERVABLE_INCLUDE")
        for group in [ins.targets_copy()] if whole else ins.target_groups():
            lines.append(" ".join([ins.name, *numbers, "|", *map(str, group)]))
    return hashlib.sha256("".join(x + "\n" for x in lines).encode()).hexdigest()


def _about(
    circuit: stim.Circuit,
    program: Program,
    differs: str,
    names: Mapping[str, str],
    compared: str,
    sums: str,
) -> dict[str, str]:
    """What the letters in the derivations stand for. ``differs`` is "" if the derivations say what
    ``c ≠ L(T)`` means for the results. ``sums`` says which results make the logical value.
    """
    noisy, n = sum(op[0] == "noise" for op in program.ops), len(program.detectors)
    out = {
        "circuit": f"{names['circuit']}. {len(program.ops)} operations, {noisy} of them noisy, {n} detectors",
        "input": names["input"] + (", as in Stim" if names["input"] == GENERAL["input"] else ""),
        "noise": names["noise"],
        "T": "the errors: which fault of each noisy operation happens. ∂T are the detectors that they flip",
        "L(T)": (
            f"1 if the errors flip {names['operator']}, and 0 if not"
            if len(program.observables) == 1
            else "for each observable: 1 if the errors flip it, and 0 if not"
        )
        + (f". So c ≠ L(T) means {differs}" if differs else ""),
        **({"x": f"the logical value. It {compared}"} if compared else {}),
        **({names["operator"]: f"the sum {sums}"} if sums and names["block"] else {}),
        "s": "what the decoder gets of ∂T",
        "o": "a value of L(T)",
    }
    try:
        graph = matching_graph(error_model(circuit)[0])
    except Unsupported:
        return out
    out["s"] += _on_one_basis(graph, names, n)
    return out | {
        "e": f"an edge of the matching graph for {names['noise']}: one or two detectors that some faults flip, and whether "
        "these faults flip the logical value",
        "C, E, E'": "sets of edges, and so is F. ∂C are the detectors that C flips, and L(C) is 1 if C flips the logical value",
        "share": "share(E, E') is what E and E' give of ℙ[E] and ℙ[E'] for this pair, a number of the table. No E gives more than ℙ[E]",
        "lightest": "no set of edges with the same ∂C weighs less than C. An edge weighs round(k·ln((1 − p)/p)), with k = 64 for `blossom` or the scale in its name, "
        f"where p is the probability for {names['noise']} that its faults flip it",
    }


def _on_one_basis(graph: list[Edge], names: Mapping[str, str], n: int) -> str:
    """What the decoder gets on one basis, or "" if this makes no difference."""
    try:
        keep = find_strip(graph).detectors
    except Unsupported:
        return ""
    who = (
        "those that the matching graph connects with the logical value"
        if names["basis"] == "one basis"
        else f"the detectors of the {names['basis']}"
    )
    mask = sum(1 << d for d in keep)
    return f". On one basis it gets {len(keep)} of the {n} detectors, {who}: {_listed(keep)} (the mask {mask})"


def _listed(numbers: Iterable[int]) -> str:
    """``0-3, 7, 9`` for 0, 1, 2, 3, 7, 9."""
    parts: list[list[int]] = []
    for x in sorted(numbers):
        if parts and x == parts[-1][-1] + 1:
            parts[-1][1:] = [x]
        else:
            parts.append([x])
    return ", ".join("-".join(map(str, p)) for p in parts)


def _graph_of(circuit: stim.Circuit, program: Program) -> str | None:
    """The fingerprint of the graph on which ``matching`` works for this circuit, if it has one."""
    try:
        return lean.fingerprints(program, matching_graph(error_model(circuit)[0]))["graph"]
    except Unsupported:
        return None


@cache
def _words_of(model: str, most: int, scale: int) -> str:
    """The SHA-256 of what ``blossom`` is for the errors of a circuit: its machine code, and the graph and the limits in its memory."""
    from ..decoders import blossom

    made = blossom(most=most, scale=scale)
    words = [*made.code, *made.tables(made.graph(stim.DetectorErrorModel(model)))]
    return hashlib.sha256(np.array(words, "<u4").tobytes()).hexdigest()


def _program_of(circuit: stim.Circuit, decoder: str) -> str | None:
    """The same for the name of the decoder, or None if it is no decoder for this circuit."""
    try:
        return _words_of(str(error_model(circuit)[0]), **options(decoder))
    except (Unsupported, ValueError):
        return None


def _recorded(
    circuit: stim.Circuit, program: Program, differs: str
) -> tuple[list[tuple[str, End]], Measured | None, dict[str, str]]:
    """The recorded ends for a circuit, each with its sign, the measured rate, and the names for the
    circuit, its input and its noise. A theorem is about the operations, and all but those for every
    decoder also about the matching graph. The names are for one circuit, see :func:`text_of`.
    """
    found = _records().get(lean.fingerprints(program)["circuit"])
    if not found:
        return [], None, GENERAL
    same = text_of(circuit) == found["text"]

    def steps(recorded: list[list[str]]) -> tuple[Step, ...]:
        # Born's rule is about the gates and signs of one circuit, and the lines before it about its errors
        kept = recorded if same or recorded[-1][0] != BORN else recorded[:-1]
        return tuple(Step.read(s) for s in kept)

    names = GENERAL | (found["about"] if same else {"circuit": SAME_ERRORS})
    graph = _graph_of(circuit, program) == found["graph"]

    def same_decoder(r: dict[str, Any]) -> bool:
        if r["decoders"].startswith("blossom"):
            return r["program"] == _program_of(circuit, r["decoders"])
        return graph or r["decoders"] == EVERY

    ends = [
        _end(
            differs,
            names,
            r["sign"],
            r["decoders"],
            value=Fraction(r["value"]),
            steps=steps(r["steps"]),
            source="record",
            seconds=r.get("seconds"),
            day=r.get("day", ""),
            lean=r["lean"],
        )
        for r in found["ends"]
        if same_decoder(r)
    ]
    s = found.get("measured") if graph else None
    return ends, (s["value"], s["low"], s["high"]) if s else None, names


def _compare(ends: Iterable[tuple[str, Fraction, str]], measured: Measured | None) -> None:
    """Stop if two ends of one circuit, or an end and the measured rate, exclude each other. The
    classes may differ: a decoder on one basis is in all of them. But ``matching`` and ``blossom`` have
    different weights, so an end that is only for one of them says nothing about the other. The measured
    rate is one for the weights of ``matching``.
    """
    ends, said = list(ends), []
    names = [who.split()[0] for _, _, who in ends if who not in (EVERY, BASIS)]
    for name in dict.fromkeys((PROGRAM, *names)):
        own = [
            (sign, v) for sign, v, who in ends if who in (EVERY, BASIS) or who.split()[0] == name
        ]
        lower = max((v for sign, v in own if sign == "≥"), default=None)
        upper = min((v for sign, v in own if sign == "≤"), default=None)
        if lower is not None and upper is not None and lower > upper:
            said.append(
                f"the lower end {digits(lower, '≥')} is above the upper end {digits(upper, '≤')}"
            )
        if measured and name == PROGRAM:
            rate, low, high = measured
            how = f"with the 95 % interval [{low:.3e}, {high:.3e}]"
            interval = f"the measured rate {rate:.3e} {how if low < high else 'over all patterns'}"
            if lower is not None and lower > high:
                said.append(f"the lower end {digits(lower, '≥')} is above {interval}")
            if upper is not None and upper < low:
                said.append(f"the upper end {digits(upper, '≤')} is below {interval}")
    if said:
        raise Contradiction(
            "; ".join(dict.fromkeys(said))
            + ". So there is an error, or `matching` often has no answer. Use none of "
            "these numbers, and please report the circuit at https://github.com/yezhuoyang/ScaLERQEC/issues"
        )


# --------------------------------------------------------------------------------- the decoder


def _classes(decoder: Any) -> tuple[str, ...]:
    """The classes that a decoder is in. A name proves nothing: the package means its own programs only
    by four texts, by what :func:`scalerqec.decoders.matching` returns, and by the program of
    :func:`scalerqec.decoders.blossom`. Everything else, such as ``pymatching.Matching``, is some
    decoder.
    """
    from ..decoder_language import WrittenDecoder
    from ..decoders import blossom, matching
    from ..decoding import known

    own = (*BLOSSOM, PROGRAM, GIVEN)
    if isinstance(decoder, str):
        known(decoder)
        name = decoder if decoder in own else ""
    elif isinstance(decoder, WrittenDecoder):
        most = decoder.limits[0] if decoder.limits else 64
        name = BLOSSOM[decoder.one_basis] if decoder.program == blossom(most=most).program else ""
        name = name.replace("blossom", named(most, decoder.scale))
    else:
        name = next((x for x in (PROGRAM, GIVEN) if decoder is matching(x == GIVEN)), "")
    if not name:
        return (EVERY,)
    return (name, BASIS, EVERY) if name.endswith("one basis") else (name, EVERY)


# ------------------------------------------------------------------------------------ the call


def _best(ends: list[tuple[str, End]], sign: str, classes: Iterable[str]) -> End | None:
    found = [e for s, e in ends if s == sign and e.decoders in classes and e.status == "proved"]
    if not found:
        return None
    # of equal ends, the one for more decoders
    order = (EVERY, BASIS, *BLOSSOM, PROGRAM, GIVEN)
    best = min if sign == "≤" else max
    value = best(e.value for e in found)
    return min(
        (e for e in found if e.value == value),
        key=lambda e: order.index(e.decoders) if e.decoders in order else len(order),
    )


def _verdict(
    decoder: str,
    upper: End | None,
    lower: End | None,
    at_most: Fraction | None,
    at_least: Fraction | None,
) -> tuple[str, str]:
    """The claim, and why it is open. ``decoder`` is the class that has an upper end, or "every".

    A shot without an answer counts, but for one case: ``at_most`` for ``matching``. So with ℙ[c = ⊥ ∨ E] =
    ℙ[c = ⊥] + ℙ[c ≠ ⊥ ∧ E], one end of ``matching`` refutes no claim about the other event, but says how
    often c = ⊥ has to be.
    """
    two = decoder in (PROGRAM, GIVEN)  # events
    if at_most is None and at_least is None:
        return "open", "there is no claim"
    only = "it can hold only if the decoder has no answer with probability"
    why = []
    if at_most is not None and (upper is None or upper.value > at_most):
        if lower and lower.value > at_most:
            if not two:
                return "refuted", ""
            why.append(f"{only} {digits(lower.value - at_most, '≥')} or more, by the lower end")
        elif decoder == EVERY:
            why.append(
                "only the programs of `matching` and `blossom` have an upper end: no derivation starts "
                "from a proof about the program of this decoder"
            )
        elif upper is None:
            why.append("there is no proved upper end for this circuit")
        else:
            why.append(f"the best proved upper end is {digits(upper.value, '≤')}")
    if at_least is not None and (lower is None or lower.value < at_least):
        if upper and upper.value < at_least:
            if not two:
                return "refuted", ""
            why.append(f"{only} {digits(at_least - upper.value, '≥')} or more, by the upper end")
        elif lower is None:
            why.append("there is no proved lower end for this circuit and decoder")
        else:
            why.append(f"the best proved lower end is {digits(lower.value, '≥')}")
    return ("open", "; ".join(why)) if why else ("proved", "")


def _between(lower: End | None, claim: Fraction, upper: End | None) -> bool:
    return (not lower or lower.value < claim) and (not upper or claim < upper.value)


def error_rate(
    circuit: Any,
    decoder: Any = "matching",
    *,
    at_most: Fraction | str | None = None,
    at_least: Fraction | str | None = None,
    observable: int | None = None,
    rounds: int = 1,
    copies: int = 1,
    check: bool = False,
    directory: str | Path | None = None,
    tell: Callable[[str], None] = lean.say,
) -> RateBounds:
    """Both ends of the logical error rate of a decoder, as far as they are proved.

    Args:
        circuit: A noisy Stim circuit with detectors and observables, or its file or text.
        decoder: ``"blossom"``, whose two ends are about one event, or ``"matching"``, which is faster. With
            ``" on one basis"`` the ends are closest: see :attr:`End.decoders`.
            ``scalerqec.decoders.blossom()`` and ``blossom(one_basis=True)`` are the same, and so for
            ``matching``. For a large code, ``blossom(one_basis=True, most=256)`` has an answer more often. The other names are those of :func:`scalerqec.logical_error_rate`. All others
            have only a lower end, whatever their names are, because no derivation starts from a proof
            about their programs.
        at_most: A claim, as an exact fraction: the rate is at most this. A shot without an answer
            counts, but not for ``matching``: see :attr:`End.event`.
        at_least: A claim: the rate is at least this. A shot without an answer counts.
        observable: Which observable the question is about, if the circuit has several, such as the
            values of two blocks and the outcome of a lattice surgery. Each one has its own ends.
        rounds: Papers often print the rate for one of several rounds. With this number, and with
            ``copies``, both ends are about ``1 - ((1 + (1 - 2 P) ** (1 / rounds)) / 2) ** copies``, where
            P is the probability of the event. The formula assumes that rounds and copies fail
            independently and equally often. It needs ``check``, and a circuit whose observable is
            connected with at most 18 detectors.
        copies: The formula is about one of so many copies that fail.
        check: Look for what the records do not have, and let Lean check it. This takes from a minute
            to hours. The first time, the library has to be compiled, which takes about ten
            minutes; a message says so before it starts.
        directory: Where the files for Lean are kept, by default in the home directory. A second call
            goes on with them.
        tell: Gets messages about the progress.

    Raises:
        Unsupported: if the circuit has instructions that the theorems do not cover, or if a
            detector or an observable is random without errors.
        LeanError: with ``check``, if Lean is missing or refuses a proof.
        Contradiction: if a lower end is above an upper end of the same circuit, or if the measured
            rate lies outside. With ``check`` the rate is measured for some seconds, and a
            lower end is compared before Lean starts.
    """
    circuit = circuit if isinstance(circuit, stim.Circuit) else _read(circuit)
    if observable is not None:
        circuit = one_observable(circuit, observable)
    many = circuit.num_observables
    most, least = (None if x is None else Fraction(x) for x in (at_most, at_least))
    program, classes = read_circuit(circuit), _classes(decoder)
    plain_model(circuit)  # without errors, the detectors and the logical value are fixed
    differs, letters = _differs(circuit)
    ends, measured, names = _recorded(circuit, program, differs)
    _compare(((s, e.value, e.decoders) for s, e in ends), measured)
    missing: list[str] = []
    ours, unit = classes != (EVERY,), (rounds, copies)
    if unit != (1, 1):
        if min(unit) < 1 or not (check and ours):
            raise ValueError("`rounds` and `copies` need check=True, and `matching` or `blossom`")
        ends = []

    def answer() -> tuple[End | None, End | None, str, str]:
        upper, lower = _best(ends, "≤", classes), _best(ends, "≥", classes)
        claim, why = _verdict(classes[0], upper, lower, most, least)
        if many > 1 and claim == "open":
            why = (
                f"for {many} observables together only `blossom` has ends, for few detectors and with check=True. "
                f"For one of them, choose it with observable=0 to {many - 1}"
            )
        return upper, lower, claim, "; ".join([why, *missing] if claim == "open" else [])

    upper, lower, claim, why = answer()
    whole = many > 1 and classes[0] == "blossom" and unit == (1, 1)  # all observables together
    if check and claim == "open" and (many == 1 or whole):
        lean.require()  # before the searches
        folder = (
            Path(directory)
            if directory
            else builds().parent / "rates" / lean.fingerprints(program)["circuit"][:12]
        )
        folder.mkdir(parents=True, exist_ok=True)
        measured = measured or _measure(circuit)
        both = most is None and least is None

        def compare(found: Fraction, upper: Fraction | None = None, who: str = EVERY) -> None:
            new = [("≥", found, who)] + ([("≤", upper, who)] if upper is not None else [])
            _compare([*((s, e.value, e.decoders) for s, e in ends), *new], measured)

        def keep(sign: str, kind: str, p: lean.Proved) -> None:
            more = dict(value=p.value, steps=p.steps, source="checked now", seconds=p.seconds)
            ends.append(_end(differs, names, sign, kind, **more))

        def add(sign: str, find: Callable[[], dict[str, lean.Proved]]) -> None:
            try:
                found = find()
            except Unsupported as e:
                missing.append(f"no {'lower' if sign == '≥' else 'upper'} end was found: {e}")
                return
            for kind, p in found.items():
                keep(sign, kind, p)
            _compare(((s, e.value, e.decoders) for s, e in ends), measured)

        basis, name = BASIS in classes, classes[0].split()[0]
        summed = ours and _sum(circuit, classes[0], folder, tell, compare, keep, unit)
        if whole:
            if not summed:
                missing.append("for all observables together there are too many detectors")
        elif unit != (1, 1):
            if not summed:
                missing.append("`rounds` and `copies` need the sum over all syndromes")
        elif summed:
            _compare(((s, e.value, e.decoders) for s, e in ends), measured)
        # no search can help a claim on the other side of the end that is there
        elif ours and (both or most is not None and _between(lower, most, upper)):
            room = circuit.num_detectors if name == PROGRAM else options(name)["most"]
            even = circuit.num_detectors + circuit.num_detectors % 2
            if not basis and circuit.num_detectors > room:
                missing.append(
                    f"`{name}` always has an answer if there are at most {room} detectors, and here are {circuit.num_detectors}: "
                    f"`{name} on one basis` has an upper end"
                    + f", and blossom(most={even})"
                    * (even <= MOST[-1])
                )
            else:
                where = folder / ("upper" if name == PROGRAM else _folder(name))
                add("≤", lambda: _search().prove_upper(where, circuit, name, tell=tell))
        if (
            not summed
            and unit == (1, 1)
            and (both or least is not None and _between(lower, least, upper))
        ):
            add("≥", lambda: _check_lower(circuit, basis, folder, tell, compare))
        upper, lower, claim, why = answer()
    sums = f"{differs.rpartition(' ⊕ c ')[0]}. {letters.partition('; c is')[0]}" * (many == 1)
    born = [e for _, e in ends if e.born]
    all_born, compared = 0 < len(born) == len(ends), ""
    if any("x ⊕ c" in e.event for e in born):
        compared = (
            f"is compared with a run without noise, because the circuit has {quantum.last_step(circuit).compared}. "
            f"So x ⊕ c ≠ 0 means {differs}"
        )
        letters = f"x {compared}\n{letters}"
    return RateBounds(
        differs,
        letters,
        upper,
        lower,
        claim,
        why,
        tuple(e for _, e in ends),
        _about(circuit, program, "" if all_born else differs, names, compared, sums),
        ((DEVICE,) if all_born else (FRAMES,)) + (COPIES,) * (unit != (1, 1)),
        (SOURCE, MATRICES) if all_born else (ERRORS,),
        measured,
        _rows(program),
    )


def _folder(decoder: str) -> str:
    """The name of its folder: without parentheses."""
    return re.sub(r"\W+", " ", decoder).strip()


def _sum(
    circuit: stim.Circuit,
    decoder: str,
    folder: Path,
    tell: Callable[[str], None],
    compare: Callable[[Fraction, Fraction, str], None],
    keep: Callable[[str, str, lean.Proved], None],
    unit: tuple[int, int],
) -> bool:
    """Both ends for the program of ``matching`` or ``blossom`` from the sum over all syndromes, if they are few enough."""
    from ._groups import prove_groups
    from ._syndromes import prove_sum

    name = decoder.split(maxsplit=1)[0]
    found = None
    if decoder == "blossom" and unit == (1, 1):  # closer if many corrections weigh the same
        with suppress(Unsupported):
            found = prove_groups(
                folder / "blossom groups",
                circuit,
                tell=tell,
                compare=lambda low, high: compare(low, high, name),
            )
    try:
        found = found or prove_sum(
            folder / ("sum" if name == PROGRAM else f"{_folder(name)} sum"),
            circuit,
            name,
            unit=unit,
            tell=tell,
            compare=lambda low, high: compare(low, high, name),
        )
    except Unsupported:
        return False  # the tables of chains and of walks may do it
    for (sign, kind), p in found.items():
        keep(sign, kind, p)
    return True


def _search() -> Any:
    """The module that looks for upper ends. It needs numba."""
    try:
        from . import _upper as upper
    except ModuleNotFoundError as error:
        if (error.name or "").partition(".")[0] != "numba":
            raise
        raise ImportError(
            'new proofs need the package numba: pip install "scalerqec[proofs]"'
        ) from error
    return upper


def _measure(circuit: stim.Circuit) -> Measured:
    """The rate of PyMatching, by another method than the proofs."""
    from ..auto import logical_error_rate

    found = logical_error_rate(circuit, decoder="pymatching", seconds=10, rel_err=0.03)
    return found.ler, found.low, found.high


def _check_lower(
    circuit: stim.Circuit,
    basis: bool,
    folder: Path,
    tell: Callable[[str], None],
    compare: Callable[[Fraction], None],
) -> dict[str, lean.Proved]:
    from ._walks import best_walks, find_walks, prove_walks

    kind = BASIS if basis else EVERY
    tell(f"looking for a lower end for {CLASSES[kind]}")
    # pairs that look the same to all detectors make the certificate of a larger code too large
    small = circuit.num_detectors < 100
    walks = best_walks(circuit) if basis else find_walks(circuit, every=True, shared=small)
    compare(walks.bound)
    return {kind: prove_walks(folder / ("one basis" if basis else "every"), circuit, walks)}


def record(
    circuit: stim.Circuit,
    name: str,
    sign: str,
    decoders: str,
    found: lean.Proved,
    *,
    about: Mapping[str, str],
    imports: list[str],
    day: str,
    file: Path | None = None,
) -> None:
    """Add a theorem that Lean has just checked to the records of the package. ``about`` has the names
    of the circuit, its input, its noise, the logical operator and the basis, as in ``GENERAL``.
    ``imports`` are the modules of the library that its files use. ``file`` is another file for a trial.
    """
    file = file or RECORDS
    ours = decoders.startswith("blossom")
    if not (ours or decoders in CLASSES) or sign not in ("≤", "≥"):
        raise ValueError("a record needs a class of decoders and one of the signs ≤ and ≥")
    data = json.loads(file.read_text(encoding="utf8")) if file.exists() else {}
    data.setdefault("lean", lean._version().split(":")[-1])
    entry = data.setdefault("circuits", {}).setdefault(
        lean.fingerprints(read_circuit(circuit))["circuit"], {"name": name, "ends": []}
    )
    entry["about"], entry["text"] = dict(about), text_of(circuit)
    entry["graph"] = _graph_of(circuit, read_circuit(circuit))
    entry["ends"] = [e for e in entry["ends"] if (e["sign"], e["decoders"]) != (sign, decoders)]
    own = {"program": _program_of(circuit, decoders)} if ours else {}
    entry["ends"].append(
        dict(
            **own,
            sign=sign,
            value=str(found.value),
            decoders=decoders,
            seconds=round(found.seconds),
            day=day,
            imports=imports,
            rules=lean.rules_of(imports),
            steps=[s.texts() for s in found.steps],
        )
    )
    file.write_text(
        json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf8", newline="\n"
    )
    _records.cache_clear()
