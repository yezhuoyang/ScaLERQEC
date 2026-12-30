"""What a diagram consists of. Every layer of ScaLERQEC makes these parts from its own programs, and `scalerqec.diagrams._svg` draws them.

Time goes from left to right, as in a circuit diagram. A `Wire` is something that keeps a value: a qubit, a bit, an array of a decoder. An
`Op` is one step on some of the wires, a `Frame` is a loop or a decision with the steps inside of it, and a `Cut` is an assertion: a line
through all wires at the place where it holds.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TypeAlias


def state(status: object) -> str:
    """What a picture says about a promise, from the line that says how it is known.

    Returns:
        ``"proved"`` only if Lean has checked all of it, ``"checked"`` if it is looked at while the program runs, and otherwise ``"open"``.
    """
    said = str(status)
    if not said or said[0] not in "✓○" or "NOT PROVED" in said or "ASSUMED" in said:
        return "open"
    return (
        "checked"
        if "checked in every shot" in said or "checked once for each" in said
        else "proved"
    )


@dataclass(frozen=True)
class Wire:
    """One line of the diagram.

    Attributes:
        name: How the steps call it. No other wire of the diagram has this name.
        label: What stands at its beginning.
        kind: ``"qubit"``, ``"block"`` for a code block in one line, ``"bit"`` for bits and numbers.
        there: Whether it is there at the beginning. Otherwise it begins with its first step.
        note: What a click or the mouse says about it.
    """

    name: str
    label: str = ""
    kind: str = "qubit"
    there: bool = True
    note: str = ""


@dataclass(frozen=True)
class Band:
    """Wires that belong together, such as the qubits of one block of a code. They stand one below the other."""

    label: str
    wires: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True)
class Mark:
    """What a step has on one wire.

    Attributes:
        wire: The name of the wire.
        sign: ``"X"``, ``"Y"`` or ``"Z"`` for a Pauli operator, ``"dot"`` for a wire that is only read, ``"⊕"``, ``"+"`` and other signs
            for a circle on a wire that changes, ``"box"`` for a box with `text`, ``"bit"`` for a result that is written, ``"×"`` for a swap.
            A step of the noise has the letters of the errors that can happen: ``"XYZ"``, and ``"L"`` for a leak.
        text: What stands in the box.
    """

    wire: str
    sign: str
    text: str = ""


@dataclass(frozen=True)
class Op:
    """One step.

    Attributes:
        kind: Its color: ``"prepare"``, ``"gate"``, ``"measure"``, ``"pauli"``, ``"noise"``, ``"program"``, ``"decoder"``, ``"set"``,
            ``"stop"``.
        marks: What it has on its wires.
        text: Words above it, such as the operand of a sum.
        says: The step as the program has it. The mouse shows it.
        line: The number of this step in the text of the program, from 1. 0: it has none.
        opens: The name of another diagram, which a click opens.
        noise: The noise that acts during this step, such as ``Flip(p)``.
        of: What else it touches: names that are in other pictures of the page, see `scalerqec.diagrams._links`.
        name: The name of this place for errors, if its wires are not enough: ``5.2:0`` for a place in a circuit.
        ends: Whether its wires end here, because a measurement leaves nothing of them.
    """

    kind: str
    marks: tuple[Mark, ...]
    text: str = ""
    says: str = ""
    line: int = 0
    opens: str = ""
    noise: str = ""
    of: tuple[str, ...] = ()
    name: str = ""
    ends: bool = False


@dataclass(frozen=True)
class Cut:
    """An assertion.

    Attributes:
        text: What holds here, in lines.
        kind: ``"starts"`` and ``"ends"`` for what operators are at the beginning and what they become, ``"before"``, ``"after"``, ``"always"`` for what holds in every turn of a loop, ``"circuits"`` for what holds in every
            circuit, or ``"here"``.
            ``"tick"`` is no assertion, but the end of a time step.
        state: ``"given"``, or what `state` says, or ``""``.
        note: More about it, such as the status of its proof.
        flows: For each line of `text` the name of its operator, see `Flow`.
    """

    text: tuple[str, ...]
    kind: str = "here"
    state: str = ""
    note: str = ""
    flows: tuple[str, ...] = ()


@dataclass(frozen=True)
class Frame:
    """Steps that belong together: a loop, one side of a decision, or a program that was called.

    Attributes:
        kind: ``"loop"``, ``"if"``, ``"else"``, ``"noise"`` or ``"program"``.
        label: What stands on it, such as ``for i ∈ {0..1}``.
        items: The steps.
        reads: The wires that decide whether or how often it runs.
        line: The number of the step, see `Op`.
        opens: The name of another diagram, which a click opens.
    """

    kind: str
    label: str
    items: tuple[Item, ...]
    reads: tuple[str, ...] = ()
    line: int = 0
    opens: str = ""


Item: TypeAlias = "Op | Cut | Frame"


@dataclass(frozen=True)
class Flow:
    """How one operator goes through the program.

    Attributes:
        name: The line of the specification, such as ``X̄(q) ↦ X̄(q)``, or a logical operator, such as ``Z̄(q)``.
        at: For each step, by its number, and 0 for the end: the assertion before it, and the letter for each wire.
    """

    name: str
    at: Mapping[int, tuple[str, Mapping[str, str]]]


@dataclass(frozen=True)
class Picture:
    """One diagram.

    Attributes:
        title: Its name.
        about: What it is, in a few words.
        wires: Its wires, from above.
        items: Its steps, from the left.
        bands: Wires that belong together.
        flows: The operators whose way through the program can be shown.
        text: The program as a text, one string for each step, and what stands around them.
        status: What is proved.
        ok: Whether Lean has checked it.
        notes: What stands below.
        language: Whose colors the text has: ``""`` for our own, ``"circuit"`` or ``"python"``.
    """

    title: str
    about: str
    wires: tuple[Wire, ...]
    items: tuple[Item, ...]
    bands: tuple[Band, ...] = ()
    flows: tuple[Flow, ...] = ()
    text: tuple[tuple[int, str], ...] = ()
    status: str = ""
    ok: bool = False
    notes: tuple[str, ...] = ()
    language: str = ""


def every(items: tuple[Item, ...]) -> Iterator[Item]:
    """All parts, also those inside of frames."""
    for x in items:
        yield x
        if isinstance(x, Frame):
            yield from every(x.items)


def touched(x: Item) -> list[str]:
    """The wires of a step, or of all steps of a frame."""
    if isinstance(x, Op):
        return [m.wire for m in x.marks]
    if isinstance(x, Frame):
        return [*x.reads, *(w for y in x.items for w in touched(y))]
    return []


def depth(items: tuple[Item, ...]) -> int:
    """How many frames stand in each other."""
    return max((1 + depth(x.items) for x in items if isinstance(x, Frame)), default=0)
