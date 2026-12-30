"""Diagrams of noise models: a star at every place where an error can happen, with the rule that has put it there.

A circuit with the noise of a model becomes lines for `scalerqec.diagrams._text`, as every circuit does. A noise model alone is shown on a small
circuit that has one operation of each kind for which it has a rule.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from fractions import Fraction
from itertools import chain, product
from typing import Any, NamedTuple

import stim

from ..language import clifford as c
from ..language.source import LanguageError, Place
from ..logicalq._noise_on import Line, NoisyCircuit, shown
from ._channels import Channel, channel, erased
from ._model import Cut, Mark, Op, state
from ._text import NOISE, SILENT, Marked, Ruled, groups, kinds

PREPARE = ("R 0 1 2", "RX 0 1 2", "RY 0 1 2")
PIECES = (
    "H 0",
    "S 0",
    "CX 0 1",
    "CX 1 2",
    "CZ 0 1",
    "MXX 0 1",
    "MPP X0*X1*X2",
    "MR 2",
    "M 0 1 2",
    "MX 0 1 2",
    "MY 0 1 2",
)
"""Of these, a noise model alone is shown on those that it has rules for. Of some that are alike the first one is enough, if no other one has a rule of its own."""
BELIEVED = {"LEAKAGE": "DEPOLARIZE1", "LEVEL_TRANSITION": "DEPOLARIZE1"}
"""What the decoder of a circuit with leakage takes a leak for, see `scalerqec.leakage.folded`."""
ALIKE = ({"R", "RX", "RY"}, {"H", "S"}, {"CX", "CZ"}, {"MXX", "MPP"}, {"M", "MX", "MY"})


def value(x: Any) -> Any:
    """A rate as a number, or as the text that a noise model has: ``5·p``."""
    try:
        return float(Fraction(str(x)))
    except ValueError:
        return str(x)


class Reader:
    """Reads a circuit with the noise of a model.

    Attributes:
        rows: Its text, with the number of each line.
        lines: The same for `scalerqec.diagrams._text.Drawer`.
    """

    def __init__(self, of: NoisyCircuit) -> None:
        self.rows, self.reports, out = list[tuple[int, str]](), 0, list[Any]()
        for part in of.lines:
            if part.times == 1:
                out += chain(*map(self.line, part.lines))
                continue
            head = self.row(f"REPEAT {part.times} {{")
            body = tuple(chain(*(self.line(x, "    ") for x in part.lines)))
            self.row("}")
            out.append(c.Repeat(part.times, body, place=head))
        self.lines = tuple(out)

    def row(self, text: str) -> Place:
        self.rows.append((len(self.rows) + 1, text))
        return Place(len(self.rows), 1)

    def line(self, x: Line, before: str = "") -> Iterator[Any]:
        places = [self.row(before + text) for text in shown(x)]
        at = places[0]
        if x.note:
            for y in c.parse(x.note).lines:
                yield _at(y, at)
        elif x.name.startswith("at "):
            yield Marked(x.name, tuple(q for g in x.groups for q in g), place=at)
        elif x.source:
            yield from self.errors(x, at)
        else:
            tag, wrong, rule = "ideal" if x.ideal else "", "", ""
            if w := x.wrong:
                p, rule = w.rates[0], w.rule
                every = "I, X, Y and Z on both qubits, each with a flipped result and without, all equally likely"
                wrong = (
                    f"with probability {p} the pair and its result become random: {every}"
                    if w.name == "uniform"
                    else f"the result is flipped with probability {p}"
                )
            targets = lines(f"{x.name} {x.targets}")[0].targets
            name = f"M{x.name[2:]}" if x.inside else x.name
            yield Ruled(name, targets, (), tag, place=at, rule=rule, wrong=wrong)
            for inner, place in zip(x.inside, places[1:-1], strict=True):
                yield from self.errors(inner, place)
            if x.inside:
                on = tuple(c.Qubit(q) for g in x.groups for q in g)
                yield Ruled(x.name[1:], on, (), tag, place=places[-1])

    def errors(self, x: Line, at: Place) -> Iterator[Any]:
        """The stars of one line of the noise."""
        s = x.source
        assert s
        rates = tuple(map(value, s.rates))
        for group in x.groups:
            letters = s.letters if s.name == "E" else " " * len(group)
            on = tuple(c.Qubit(q, a.strip()) for q, a in zip(group, letters, strict=True))
            named: tuple[str, ...] = ()
            if s.reports:
                named, self.reports = (f"report[{self.reports}]",), self.reports + 1
            words = tuple((w, value(p)) for w, p in s.words) if s.reports else ()
            yield Ruled(s.name, on, rates, s.tag, named, place=at, rule=s.rule, words=words)


def errors(line: Line, name: Callable[[int], str], number: int) -> Iterator[Op]:
    """The stars of one line of the noise, for qubits with other names."""
    s = line.source
    assert s
    rates = [value(p) for p in s.rates]
    text = str(s.rates[0]) if len(rates) == 1 else ""
    for group in line.groups:
        if s.name == "E":
            letters = [*s.letters]
        elif s.reports:
            letters = ["XYZ"] * len(group)
        else:
            letters = kinds(s.name, rates, len(group))
        marks = tuple(Mark(name(q), x) for q, x in zip(group, letters, strict=True))
        yield Op(
            "noise", marks, text if len(text) < 9 else "", s.rule, number, of=(f"rule {s.rule}",)
        )


def channels(lines_: Iterable[Line]) -> list[Channel]:
    """The table of each kind of noise in these lines, once."""
    out = dict[Channel, None]()
    for x in lines_:
        for s in filter(None, (x.source, x.wrong, *(y.source for y in x.inside))):
            rates, words = (
                [value(p) for p in s.rates],
                [(w, value(p)) for w, p in s.words] if s.reports else [],
            )
            name = f"{s.name} {s.letters}" if s.name == "E" else s.name
            found = (
                erased(name, rates, words, s.size, s.rule)
                if words
                else channel(name, rates, s.tag, s.rule)
            )
            out[found] = None
    return [*out]


def lines(text: str) -> tuple[Any, ...]:
    return c.parse(text).lines


class Step(NamedTuple):
    """One operation on its qubits, or a loop.

    Attributes:
        place: Where it stands: ``"3.2:4"``.
        what: Its name for Stim and its targets.
        leak: Whether it is a leak, which has the name that a decoder takes it for.
        loop: What stands in it.
    """

    place: str
    what: tuple[str, ...]
    leak: bool = False
    loop: Any = None

    @property
    def rare(self) -> bool:
        """Whether the other circuit can be without it: an error with probability 0, or something that Stim has no line for."""
        return self.what[0] in NOISE or self.what[0] not in stim.gate_data()


def _steps(some: Iterable[Any], path: str) -> list[Step]:
    out = list[Step]()
    for i, x in enumerate(some):
        if isinstance(x, c.Repeat):
            out.append(Step(f"{path}{i}", ("REPEAT",), loop=x.body))
        elif isinstance(x, c.Operation) and x.name not in (
            *SILENT,
            "DETECTOR",
            "OBSERVABLE_INCLUDE",
        ):
            known = stim.gate_data().get(x.name)
            name = BELIEVED.get(x.name) or (known.name if known else x.name)
            leak = x.name in BELIEVED
            out += [
                Step(f"{path}{i}:{g.at}", (name, *map(str, g.targets)), leak) for g in groups(x)
            ]
            out += [Step(f"{path}{i}", (name,))] * (name == "TICK")
    return out


def same_places(some: Sequence[Any], circuit: stim.Circuit) -> dict[str, Step]:
    """Where the errors and results of a circuit stand in these lines, which say the same, by the place in the circuit.

    Both have the same operations in the same order. But Stim joins lines that are alike, the circuit has no errors with probability 0, and what Stim
    has no line for, such as a leak, is something else there. What is only in the circuit has no place here.
    """
    out = dict[str, Step]()

    def walk(ours: Sequence[Step], theirs: Sequence[Step]) -> None:
        at = 0
        for x in theirs:
            for j in range(at, len(ours)):
                if ours[j].what == x.what:
                    out[x.place], at = ours[j], j + 1
                    if x.loop is not None:
                        walk(
                            _steps(ours[j].loop, f"{ours[j].place}."), _steps(x.loop, f"{x.place}.")
                        )
                    break
                if not ours[j].rare:
                    break

    walk(_steps(some, ""), _steps(lines(str(circuit)), ""))
    return out


def _at(x: Any, place: Place) -> Any:
    from dataclasses import replace

    return replace(x, place=place)


def example(noise: Any) -> tuple[Any, tuple[str, ...]]:
    """The model with some of three qubits for each open set, such as ``data``, and a note that says which."""
    sets = [x for x in getattr(noise, "missing", ()) if x in _sets(noise)]
    values = {x: {0, 1} if len(sets) == 1 else {i % 3} for i, x in enumerate(sets)}
    if not values:
        return noise, ()
    said = ", ".join(f"{k} = {{{', '.join(map(str, sorted(v)))}}}" for k, v in values.items())
    return noise(**values), (f"Here {said}",)


def _sets(noise: Any) -> list[str]:
    """The parameters of a model that are sets of qubits."""
    typed = getattr(getattr(noise, "definition", None), "parameters", ())
    return [n for x in typed if str(x.type).startswith("Set") for n in x.names]


def sample(noise: Any) -> stim.Circuit:
    """A small circuit with an operation of each kind that this model has a rule for, on three qubits. While one works, the others rest."""
    marks, out = _marks(noise), stim.Circuit()
    rules, done = set[str](), set[str]()
    named = bool(_sets(noise))
    for piece in (*PREPARE, "", *PIECES):
        if not piece:
            out += marks
            marks = stim.Circuit()
            continue
        name = piece.split()[0]
        new = stim.Circuit(f"{piece}\nTICK")
        if (found := _rules(noise, out + new + marks)) is None:
            continue
        again = any(name in some and some & done for some in ALIKE)
        if again and not found - rules and not (named and piece == "CX 1 2"):
            continue
        out += new
        rules |= found
        done.add(name)
    return out


def _marks(noise: Any) -> stim.Circuit:
    """All marks that the rules of a model ask for, each for one qubit or for two."""
    names = [*dict.fromkeys(getattr(noise, "marks", ()))]
    for some in product(("I_ERROR[{}] 0 1 2", "II_ERROR[{}] 0 1"), repeat=len(names)):
        lines = [x.format(name) for x, name in zip(some, names, strict=True)]
        out = stim.Circuit("\nTICK\n".join([*lines, ""]))
        if _rules(noise, out) is not None:
            return out
    return stim.Circuit()


def _rules(noise: Any, circuit: stim.Circuit) -> set[str] | None:
    """The rules that put an error somewhere in this circuit, or None if the model is not for it."""
    try:
        found = noise.on(circuit) if hasattr(noise, "on") else noise.apply(circuit)
    except (LanguageError, ValueError, TypeError, KeyError):
        return None
    if not isinstance(found, NoisyCircuit):
        return set()
    if found.why or (len(circuit) and not found.lines):
        return None
    every = (x for part in found.lines for x in part.lines)
    return {
        s.rule
        for x in every
        for s in (x.source, x.wrong, *(y.source for y in x.inside))
        if s is not None
    }


def promised(noise: Any) -> tuple[Cut, ...]:
    """The specification of a noise model, as an assertion that holds in every circuit."""
    status = str(noise.proof.status)
    said = ", ".join(map(str, noise.definition.promises))
    return (Cut((said,), "circuits", state(status), status),) if said else ()


def given(noise: Any) -> tuple[str, ...]:
    """The numbers that its parameters have."""
    numbers: Sequence[str] = [
        f"{k} = {v:g}" for k, v in noise.numbers.items() if isinstance(v, int | float)
    ]
    return (", ".join(numbers),) if numbers else ()


__all__ = ["Reader", "channels", "errors", "given", "promised", "same_places", "sample"]
