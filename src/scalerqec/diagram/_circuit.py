"""Diagrams of circuits with noise: a star at every place where an error can happen, with the rule that put it there."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

from ..logicalq._noise_on import Line, NoisyCircuit, Source
from ._model import Frame, Item, Mark, Op, Picture, Wire

ONE = {"X_ERROR": "X", "Y_ERROR": "Y", "Z_ERROR": "Z"}
_DOTS = {
    "CX": ("dot", "⊕"),
    "CY": ("dot", "Y"),
    "CZ": ("dot", "dot"),
    "SWAP": ("×", "×"),
    "XCZ": ("⊕", "dot"),
}
_KETS = {"R": "|0⟩", "RZ": "|0⟩", "RX": "|+⟩", "RY": "|i⟩"}
_READ = {"M": "Z", "MZ": "Z", "MX": "X", "MY": "Y", "MR": "Z", "MRZ": "Z", "MRX": "X", "MRY": "Y"}
_PAIR = {"MXX": "X", "MYY": "Y", "MZZ": "Z"}
Name = Callable[[int], str]


def said(noise: Source) -> str:
    """The rule and its rates, for the mouse: ``idle ↦ depolarize(p)``."""
    return noise.rule or f"{noise.name}({', '.join(map(str, noise.rates))})"


def letters(noise: Source, size: int) -> list[str]:
    """The Pauli operators that can happen on each qubit of one place: ``["X"]``, or ``["XYZ", "XYZ"]`` for two depolarized qubits."""
    if noise.name in ONE:
        return [ONE[noise.name]] * size
    if noise.name.startswith("DEPOLARIZE"):
        return ["XYZ"] * size
    words = [w for w, _ in noise.words] or [noise.letters]
    every = ["".join(x for x in "XYZ" if x in {w[i : i + 1] for w in words}) for i in range(size)]
    return [x or "XYZ" for x in every]


def errors(line: Line, name: Name, number: int, rates: bool = True) -> Iterator[Op]:
    """The stars of one line of the noise."""
    assert line.source
    text = str(line.source.rates[0]) if rates and len(line.source.rates) == 1 else ""
    for group in line.groups:
        kinds = letters(line.source, len(group))
        marks = tuple(Mark(name(q), kind) for q, kind in zip(group, kinds, strict=True))
        yield Op("noise", marks, text if len(text) < 9 else "", said(line.source), number)


def products(targets: str) -> list[list[tuple[str, int]]]:
    """The factors of each product that is measured: ``X0*X1 !Z2``."""
    return [
        [(factor.strip("!")[0], int(factor.strip("!")[1:])) for factor in one.split("*")]
        for one in targets.split()
    ]


def step(line: Line, name: Name, result: Name, first: int, number: int) -> tuple[list[Op], int]:
    """The operation of a line on each of its groups, and how many results it has. `first` is the number of the first one."""
    of, out, at = line.name, list[Op](), first
    if of == "MPP":
        for some in products(line.targets):
            marks = [Mark(name(q), letter) for letter, q in some]
            out.append(
                Op("measure", (*marks, Mark(result(at), "bit", "")), "", f"{line.targets}", number)
            )
            at += 1
        return out, at - first
    for group in line.groups:
        on = [name(q) for q in group]
        says = f"{of} {' '.join(map(str, group))}"
        if of in _READ or of in _PAIR:
            letter = _READ.get(of) or _PAIR[of]
            marks = [Mark(w, letter) for w in on]
            out.append(Op("measure", (*marks, Mark(result(at), "bit", "")), "", says, number))
            at += 1
            if of.startswith("MR"):
                ket = _KETS[of[1:]]
                out.append(Op("prepare", tuple(Mark(w, "box", ket) for w in on), "", says, number))
        elif of in _KETS:
            out.append(
                Op("prepare", tuple(Mark(w, "box", _KETS[of]) for w in on), "", says, number)
            )
        elif of in _DOTS:
            out.append(Op("gate", tuple(map(Mark, on, _DOTS[of])), "", says, number))
        else:
            out.append(Op("gate", tuple(Mark(w, "box", of) for w in on), "", says, number))
    return out, at - first


def picture(of: NoisyCircuit) -> Picture:
    """The diagram of a circuit with noise. One time step stands in one column."""
    used = sorted(
        {q for part in of.lines for line in part.lines for group in line.groups for q in group}
    )
    items, results, number = list[Item](), 0, 1

    def name(q: int) -> str:
        return f"{q}"

    for part in of.lines:
        inside, before = list[Item](), results
        for line in part.lines:
            if line.name == "TICK" or line.note or line.name.startswith("at "):
                number += line.name == "TICK"
                continue
            if line.source:
                inside += errors(line, name, number)
                continue
            ops, many = step(line, name, lambda i: "m", results, number)
            inside += ops
            results += many
            for x in line.inside:
                inside += errors(x, name, number) if x.source else ()
        if part.times > 1:
            items.append(Frame("loop", f"{part.times} times", tuple(inside)))
            results = before + part.times * (results - before)
        else:
            items += inside
        number += 1
    wires = [Wire(f"{q}", f"{q}", "qubit", True) for q in used]
    if results:
        wires.append(Wire("m", "results", "bit", False))
    rules = list(dict.fromkeys(said(x.source) for part in of.lines for x in part.lines if x.source))
    status = str(of.noise.proof.status)
    return Picture(
        str(of.spec),
        "circuit with noise",
        tuple(wires),
        tuple(items),
        status=status,
        ok=status[:1] in "✓○",
        notes=tuple(f"✹ {rule}" for rule in rules),
    )


def legend(sources: Sequence[Source], rules: Any = None) -> tuple[str, ...]:
    """A line for each rule that has put an error somewhere."""
    return tuple(dict.fromkeys(f"✹ {said(x)}" for x in sources))
