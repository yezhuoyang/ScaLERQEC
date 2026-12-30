"""Diagrams of noise models: a star at every place where an error can happen, with the rule that has put it there.

A circuit with the noise of a model becomes lines for `scalerqec.diagrams._text`, as every circuit does. A noise model alone is shown on a small
circuit that has one operation of each kind for which it has a rule.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from fractions import Fraction
from itertools import chain
from typing import Any

import stim

from ..language import clifford as c
from ..language.source import LanguageError, Place
from ..logicalq._noise_on import Line, NoisyCircuit, shown
from ._channels import Channel, channel, erased
from ._model import Cut, Mark, Op, state
from ._text import Marked, Ruled, kinds

PIECES = (
    "R 0 1 2",
    "RX 0 1 2",
    "H 0",
    "S 0",
    "CX 0 1",
    "CZ 0 1",
    "MXX 0 1",
    "MPP X0*X1*X2",
    "MR 2",
    "M 0 1 2",
    "MX 0 1 2",
)
"""Of these, a noise model alone is shown on those that it has rules for. Of two alike the first one is enough."""
ALIKE = ({"R", "RX"}, {"H", "S"}, {"CX", "CZ"}, {"MXX", "MPP"}, {"M", "MX"})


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


def _at(x: Any, place: Place) -> Any:
    from dataclasses import replace

    return replace(x, place=place)


def sample(noise: Any) -> stim.Circuit:
    """A small circuit with an operation of each kind that this model has a rule for, on three qubits. While one works, the others rest."""
    out, done = stim.Circuit(), set[str]()
    marks = [f"I_ERROR[{m}] 0 1 2" for m in getattr(noise, "marks", ())]
    marks += [f"II_ERROR[{m}] 0 1" for m in getattr(noise, "marks", ())]
    for piece in (*PIECES[:2], *marks, *PIECES[2:]):
        name = piece.split("[")[0].split()[0]
        if any(name in some and some & done for some in ALIKE):
            continue
        new = stim.Circuit(f"{piece}\nTICK")
        if _works(noise, out + new):
            out += new
            done.add(name)
    return out


def _works(noise: Any, circuit: stim.Circuit) -> bool:
    try:
        if isinstance(
            found := noise.on(circuit) if hasattr(noise, "on") else noise.apply(circuit),
            NoisyCircuit,
        ):
            return not found.why and bool(found.lines)
    except (LanguageError, ValueError, TypeError, KeyError):
        return False
    return True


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


__all__ = ["Reader", "channels", "errors", "given", "promised", "sample"]
