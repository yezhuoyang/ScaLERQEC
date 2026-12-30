"""Diagrams of circuits: those of Stim, those with leakage and rotations, and those with ``IF`` and ``WHILE``.

All of them are lines of the language in `scalerqec.language.clifford`, and `Drawer` makes the diagram of such lines. `lines_of` reads a circuit
or a text. A program that is a Python function becomes such lines in `scalerqec.diagrams._dynamic`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any, NamedTuple

import stim

from ..language import clifford as c
from ..language.clifford import _names
from ._channels import Channel, channel, erased
from ._model import Cut, Frame, Item, Mark, Op, Picture, Wire, every

WIRED = 8
"""Not more results than this have a wire of their own if they have no name."""
LOOK = 4000
"""So far ``rec`` looks back into a loop."""
APART = 8
"""An array of results with more elements is one wire."""
QUBITS, OPS = 120, 1500
"""What does not fit is left out, and the diagram says so."""
KETS = {"R": "|0⟩", "RZ": "|0⟩", "RX": "|+⟩", "RY": "|i⟩"}
READ = {"M": "Z", "MX": "X", "MY": "Y", "MR": "Z", "MRX": "X", "MRY": "Y", "MZ": "Z", "MRZ": "Z"}
PAIR = {"MXX": "X", "MYY": "Y", "MZZ": "Z"}
SIDE = {"X": "⊕", "Y": "Y", "Z": "dot"}
TWO = {"CX": "ZX", "CY": "ZY", "CZ": "ZZ", **{f"{a}C{b}": a + b for a in "XY" for b in "XYZ"}}
"""Controlled gates, and what they have on each side."""
THREE = {"CCX": ("dot", "dot", "⊕"), "CCZ": ("dot", "dot", "dot")}
PRODUCTS = {"MPP": "", "SPP": "√", "SPP_DAG": "√†", "TPP": "T", "TPP_DAG": "T†", "R_PAULI": "R"}
NAMES = {
    "SQRT_X": "√X",
    "SQRT_Y": "√Y",
    "SQRT_Z": "√Z",
    "SQRT_X_DAG": "√X†",
    "SQRT_Y_DAG": "√Y†",
    "S_DAG": "S†",
    "T_DAG": "T†",
    "ISWAP": "iSWAP",
    "ISWAP_DAG": "iSWAP†",
}
LEAKS = {
    "LEAKAGE": 1,
    "LEAKAGE_INTERACTION": 2,
    "LEVEL_TRANSITION": 1,
    "HERALD_LEAKAGE_EVENT": 1,
    "CH": 2,
    "CCX": 3,
    "CCZ": 3,
}
NOISE = frozenset(
    n for n, g in stim.gate_data().items() if g.is_noisy_gate and not g.produces_measurements
)
SILENT = frozenset(("QUBIT_COORDS", "SHIFT_COORDS"))


# More kinds of lines than the language has


@dataclass(frozen=True)
class Ruled(c.Operation):
    """An operation of a circuit with a noise model.

    Attributes:
        rule: The rule that has put it there.
        wrong: What can happen to its result.
        words: The errors of an erasure, each with its probability.
    """

    rule: str = ""
    wrong: str = ""
    words: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class Marked(c.Node):
    """A place with a name in a circuit, such as ``round``: a noise model can have a rule for it."""

    name: str
    qubits: tuple[int, ...]


@dataclass(frozen=True)
class Asked(c.Variable):
    """A condition of a Python function: its source is the name, and the results that it reads."""

    reads: tuple[str, ...]


@dataclass(frozen=True)
class Flip(c.Node):
    """``c.x(3, when=a)``: a Pauli operator on some qubits, if the bits say so."""

    pauli: str
    qubit: int
    reads: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.pauli} {self.qubit}" + f" if {' ^ '.join(self.reads)}" * bool(self.reads)


@dataclass(frozen=True)
class Seen(c.Node):
    """``c.detector(…)`` and ``c.observable(0, …)``: a sum of results with a name."""

    name: str
    reads: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.name} ⊕= {' ^ '.join(self.reads) or '0'}"


@dataclass(frozen=True)
class Inside(c.Node):
    """A call of another program: the qubits that it uses, the bits that it reads and gives back."""

    name: str
    qubits: tuple[int, ...]
    reads: tuple[str, ...] = ()
    results: tuple[str, ...] = ()

    def __str__(self) -> str:
        return f"{', '.join(self.results)}{' = ' if self.results else ''}{self.name}(…)"


@dataclass(frozen=True)
class Turns(c.Node):
    """A loop of a Python function, with one turn of it."""

    head: str
    reads: tuple[str, ...]
    body: tuple[Any, ...]


@dataclass(frozen=True)
class Leave(c.Node):
    """``return``, ``break`` or ``continue`` after a decision."""

    says: str
    reads: tuple[str, ...]


# Reading


def lines_of(of: Any) -> tuple[Any, ...]:
    """The lines of a text or a circuit. A text with leakage or rotations is read, too."""
    text = str(of)
    if isinstance(of, c.Program):
        return of.lines
    if not isinstance(of, stim.Circuit) and _strange(text):
        from .. import _engine

        return tuple(_line(x) for x in _engine.parse_circuit(text))
    return c.parse(text).lines


def _strange(text: str) -> bool:
    from ..leakage import ROTATIONS

    found = {*re.findall(r"^\s*([A-Za-z_]+)", text, re.MULTILINE)}
    return bool(found & {*LEAKS, *ROTATIONS})


def _line(x: tuple[Any, ...]) -> Any:
    _, name, tag, arguments, rest = x
    if name == "REPEAT":
        return c.Repeat(arguments, tuple(map(_line, rest)), tag)
    targets = list[Any]()
    for t in rest:
        targets.append(_target(t.rstrip("*")))
        if t.endswith("*"):
            targets.append(c.Star())
    return c.Operation(_names().get(name, name), tuple(targets), tuple(map(float, arguments)), tag)


def _target(text: str) -> Any:
    if found := re.fullmatch(r"rec\[-(\d+)\]", text):
        return c.Record(int(found[1]))
    if found := re.fullmatch(r"sweep\[(\d+)\]", text):
        return c.Sweep(int(found[1]))
    found = re.fullmatch(r"(!?)([XYZ]?)(\d+)", text)
    assert found, text
    return c.Qubit(int(found[3]), found[2], bool(found[1]))


class Group(NamedTuple):
    """The targets of one gate, and where they begin in the line."""

    targets: tuple[Any, ...]
    at: int


def groups(of: c.Operation) -> Iterator[Group]:
    """One after the other: ``CX 0 1 2 3`` are two gates."""
    if any(isinstance(t, c.Star) for t in of.targets) or of.name in PRODUCTS:
        now, first = list[Any](), 0
        for i, t in enumerate(of.targets):
            if now and not isinstance(t, c.Star) and not isinstance(of.targets[i - 1], c.Star):
                yield Group(tuple(now), first)
                now, first = [], i
            now += [] if isinstance(t, c.Star) else [t]
        if now:
            yield Group(tuple(now), first)
        return
    size = _size(of)
    for i in range(0, len(of.targets), size):
        yield Group(of.targets[i : i + size], i)


def _size(of: c.Operation) -> int:
    from ..leakage import ROTATIONS

    if (
        isinstance(of, Ruled)
        and of.name.startswith("HERALDED")
        or of.name
        in ("E", "CORRELATED_ERROR", "ELSE_CORRELATED_ERROR", "DETECTOR", "OBSERVABLE_INCLUDE")
    ):
        return max(1, len(of.targets))
    if of.name in LEAKS:
        return LEAKS[of.name]
    if of.name in ROTATIONS:
        return max(1, len(ROTATIONS[of.name]))
    return 2 if of.name in TWO or stim.gate_data(of.name).is_two_qubit_gate else 1


def _later(name: str, by: int) -> str:
    """The name of a result without a name of its own, ``m[3]``, in a later turn of a loop."""
    return f"m[{int(found[1]) + by}]" if (found := re.fullmatch(r"m\[(\d+)\]", name)) else name


def results_of(of: c.Operation) -> int:
    """How many results it has."""
    if not measures(of.name):
        return 0
    return len(of.targets) if of.name == "HERALD_LEAKAGE_EVENT" else sum(1 for _ in groups(of))


def count(lines: Iterable[Any], reports: bool = True) -> int | None:
    """How many results some lines have, with or without the reports of errors. None if this depends on a decision."""
    total = 0
    for x in lines:
        some: int | None = 0
        if isinstance(x, c.Operation):
            some = results_of(x)
            some -= 0 if reports else sum(r.startswith("report[") for r in x.results)
        elif isinstance(x, c.Repeat):
            some = count(x.body, reports)
            some = None if some is None else some * int(str(x.times))
        elif isinstance(x, c.If):
            bodies = [*(b for _, b in x.branches), x.otherwise or ()]
            ways = {count(body, reports) for body in bodies}
            some = ways.pop() if len(ways) == 1 else None
        elif isinstance(x, c.While):
            some = None
        if some is None:
            return None
        total += some
    return total


@cache
def measures(name: str) -> bool:
    """Whether an instruction has results."""
    return (
        name == "HERALD_LEAKAGE_EVENT"
        or name in stim.gate_data()
        and stim.gate_data(name).produces_measurements
    )


def walk(lines: Iterable[Any], loop: bool = False) -> Iterator[tuple[Any, bool]]:
    """All lines, and whether they stand in a loop."""
    for x in lines:
        yield x, loop
        if isinstance(x, c.If):
            for _, body in x.branches:
                yield from walk(body, loop)
            yield from walk(x.otherwise or (), loop)
        elif isinstance(x, c.Repeat | c.For | c.While | Turns):
            yield from walk(x.body, True)


# Drawing


@dataclass
class Drawer:
    """Makes the diagram of some lines.

    Attributes:
        lines: What it draws.
        about: Names from other pictures for some places, such as the detectors that a result belongs to: ``{"m 3": ["D1"]}``.
        matrices: Those of ``LEVEL_TRANSITION``, by their names.
        rows: The number of the row of the text for a line. Without it, the numbers of the places in the text.
        opens: The names of the diagrams that boxes open.
        small: Whether to leave out what stands above the stars, because there are too many of them.
        most: So many qubits and steps are drawn.
        names: What stands at the wires of some qubits instead of their numbers.
        counts: Whether ``rec[-k]`` counts the reports of errors, such as ``report[0]``.
    """

    lines: Sequence[Any]
    about: Mapping[str, Sequence[str]] = field(default_factory=dict)
    matrices: Mapping[str, Any] = field(default_factory=dict)
    rows: Mapping[int, int] = field(default_factory=dict)
    opens: Mapping[str, str] = field(default_factory=dict)
    channels: dict[Channel, None] = field(default_factory=dict)
    counters: Mapping[str, str] = field(default_factory=dict)
    most: tuple[int, int] = (QUBITS, OPS)
    names: Mapping[str, str] = field(default_factory=dict)
    counts: bool = True

    def __post_init__(self) -> None:
        self.done, self.many, self.sums = 0, 0, Counter[str]()
        # the names of the last results, and all that it can be if this depends on a decision
        self.recent: list[tuple[str, ...]] = []
        self.each: list[int] = []  # how many results each open loop has in a turn
        named, unnamed, loops, stars = dict[str, None](), 0, False, 0
        self.qubits = dict[int, None]()
        for x, loop in walk(self.lines):
            some: Iterable[str] = getattr(x, "results", ())
            if isinstance(x, c.Operation):
                if not x.results and (n := results_of(x)):
                    unnamed, loops = unnamed + n, loops or loop
                stars += len(x.targets) * (x.name in NOISE)
                if x.name not in SILENT:
                    self.qubits |= dict.fromkeys(
                        t.number
                        for t in x.targets
                        if isinstance(t, c.Qubit) and isinstance(t.number, int)
                    )
            elif isinstance(x, c.Let):
                some = (x.name,)
            elif isinstance(x, Flip):
                self.qubits[x.qubit] = None
            elif isinstance(x, Inside | Marked):
                self.qubits |= dict.fromkeys(x.qubits)
            named |= dict.fromkeys(some)
        self.small = stars > 60
        self.wired = unnamed <= WIRED and not loops
        self.arrays = Counter(x.partition("[")[0] for x in named if x.endswith("]"))
        self.bits = dict.fromkeys(map(self.wire, named))
        if self.wired:
            self.bits |= dict.fromkeys(f"m[{i}]" for i in range(unnamed))
        self.shown = set(sorted(self.qubits)[: self.most[0]])

    # Names

    def wire(self, name: str) -> str:
        """The wire of a result. The elements of a long array share one."""
        of = name.partition("[")[0]
        return of if name.endswith("]") and self.arrays[of] > APART else name

    def record(self, back: int) -> tuple[str, ...]:
        """What ``rec[-back]`` is."""
        return self.recent[-back] if back <= len(self.recent) else (f"rec[-{back}]",)

    def reads(self, of: Any) -> list[str]:
        """The results in a condition."""
        if isinstance(of, Asked):
            return [*of.reads]
        if isinstance(of, c.Record):
            return [*self.record(of.back)]
        if isinstance(of, c.Variable):
            return [of.name]
        if isinstance(of, c.Not):
            return self.reads(of.of)
        if isinstance(of, c.Combined):
            return [*dict.fromkeys(x for part in of.parts for x in self.reads(part))]
        return []

    def said(self, of: Any) -> str:
        """The condition, with the names of the results."""

        def name(m: re.Match[str]) -> str:
            some = self.record(int(m[1]))
            return some[0] if len(some) == 1 else f"({' or '.join(some)})"

        return re.sub(r"rec\[-(\d+)\]", name, str(of))

    def on(self, names: Iterable[str]) -> list[str]:
        """The wires of these results, as far as they have one."""
        return [w for w in dict.fromkeys(map(self.wire, names)) if w in self.bits]

    def row(self, of: Any) -> int:
        line = getattr(getattr(of, "place", None), "line", 0) or 0
        return self.rows.get(line, 0 if self.rows else line)

    def bit(self, name: str) -> str:
        """A new wire for bits."""
        self.bits.setdefault(name, None)
        return name

    # Lines

    def items(self, lines: Iterable[Any], path: str = "") -> tuple[Item, ...]:
        out = list[Item]()
        for i, x in enumerate(lines):
            if self.done >= self.most[1]:
                self.many += 1
                continue
            new = tuple(self.item(x, f"{path}{i}"))
            self.done += sum(isinstance(y, Op) for y in new)
            out += new
        return tuple(out)

    def item(self, x: Any, path: str) -> Iterator[Item]:
        n = self.row(x)
        if isinstance(x, c.Operation):
            yield from self.operation(x, path, n)
        elif isinstance(x, c.Repeat):
            before, sums, one = len(self.recent), self.sums.copy(), count(x.body)
            self.each.append(one or 0)
            yield Frame("loop", f"{x.times} times", self.items(x.body, f"{path}."), (), n)
            self.each.pop()
            new, more = self.recent[before:], int(str(x.times)) - 1
            for i in range(max(1, more - LOOK // max(1, len(new))), more + 1) if new else ():
                self.recent += [tuple(_later(y, i * (one or 0)) for y in names) for names in new]
            for k in ("m", "D") if one is not None else ():
                self.sums[k] += more * (self.sums[k] - sums[k])
        elif isinstance(x, c.For):
            yield Frame("loop", f"for {x.name} in {x.over}", self.items(x.body, f"{path}."), (), n)
        elif isinstance(x, Turns):
            on = tuple(self.on(x.reads))
            yield Frame("loop", x.head, self.items(x.body, f"{path}."), on, n)
        elif isinstance(x, c.While):
            on = tuple(self.on(self.reads(x.condition)))
            head = f"while {self.said(x.condition)}, at most {x.most} times" + {
                "FAIL": "",
                "DISCARD": ", then discard",
                "GO ON": ", then go on",
            }.get(x.then, "")
            self.recent = []  # nothing looks into the loop or out of it
            yield Frame("loop", head, self.items(x.body, f"{path}."), on, n)
            self.recent = []
        elif isinstance(x, c.If):
            yield from self.decision(x, path, n)
        elif isinstance(x, c.Stop):
            yield self.stop(x, n)
        elif isinstance(x, Leave):
            first = (
                self.on(x.reads)
                or [*self.bits][:1]
                or [f"{q}" for q in sorted(self.shown)[:1]]
                or [self.bit("shot")]
            )
            yield Op("stop", (Mark(first[0], "box", x.says),), "", str(x.says), n)
        elif isinstance(x, c.Let):
            others = [w for w in self.on(self.reads(x.value)) if w != self.wire(x.name)]
            yield Op(
                "set",
                (
                    *(Mark(w, "dot") for w in others),
                    Mark(self.wire(x.name), "box", self.said(x.value)),
                ),
                "",
                str(x),
                n,
            )
        elif isinstance(x, Flip):
            yield self.flip(x, n)
        elif isinstance(x, Seen):
            yield from self.sum(x.name, x.reads, str(x), n)
        elif isinstance(x, Inside):
            yield self.inside(x, n)
        elif isinstance(x, c.Decode | c.Call):
            kind, name = (
                ("decoder", x.decoder or "decoder")
                if isinstance(x, c.Decode)
                else ("program", x.function)
            )
            read = [y for b in x.bits for y in self.reads(b)]
            extra = ["syndrome"] if isinstance(x, c.Decode) and "syndrome" in self.bits else []
            yield self.box(kind, name, [*self.on(read), *extra], self.on(x.results), str(x), n)
        elif isinstance(x, c.Count):
            yield Op("set", (Mark(self.bit(x.name), "+"),), "1", f"COUNT {x.name}", n)
        elif isinstance(x, c.Syndrome):
            read = [y for b in x.checks for y in self.reads(b)]
            marks = (*(Mark(w, "dot") for w in self.on(read)), Mark(self.bit("syndrome"), "⊕"))
            yield Op("answer", marks, "", f"{x}: the decoder sees these results", n)

    def decision(self, x: c.If, path: str, n: int) -> Iterator[Item]:
        before, ways = self.recent, list[list[tuple[str, ...]]]()
        for i, (condition, body) in enumerate(x.branches):
            self.recent = [*before]
            on = tuple(self.on(self.reads(condition)))
            label = f"{'else ' * bool(i)}if {self.said(condition)}"
            yield Frame("if", label, self.items(body, f"{path}.{i}."), on, self.row(condition) or n)
            ways.append(self.recent)
        self.recent = [*before]
        if x.otherwise is not None:
            yield Frame(
                "else",
                "else",
                self.items(x.otherwise, f"{path}.e."),
                tuple(self.on(self.reads(x.branches[0][0]))),
                n,
            )
        ways.append(self.recent)
        size = count((x,), self.counts)
        last = [w[max(0, len(w) - size) :] for w in ways] if size else []
        same = (tuple(dict.fromkeys(name for y in some for name in y)) for some in zip(*last))
        self.recent = [] if size is None else [*before, *same]

    def stop(self, x: c.Stop, n: int) -> Op:
        how = "discard the shot" if x.how == "DISCARD" else "the shot fails"
        on = (
            self.on(self.reads(x.condition))
            or [*self.bits][:1]
            or [f"{q}" for q in sorted(self.shown)[:1]]
            or [self.bit("shot")]
        )
        always = isinstance(x.condition, c.Bit) or str(x.condition) in ("1", "True")
        text = how if always else f"{how} if {self.said(x.condition)}"
        return Op(
            "stop", (*(Mark(w, "dot") for w in on[1:]), Mark(on[0], "box", text)), "", str(x), n
        )

    def flip(self, x: Flip, n: int) -> Op:
        return Op(
            "pauli",
            (*(Mark(w, "dot") for w in self.on(x.reads)), Mark(f"{x.qubit}", x.pauli)),
            "",
            str(x),
            n,
        )

    def inside(self, x: Inside, n: int) -> Op:
        qubits = [f"{q}" for q in sorted(x.qubits) if q in self.shown]
        return self.box(
            "program",
            x.name,
            [*qubits, *self.on(x.reads)],
            self.on(x.results),
            str(x),
            n,
            self.opens.get(x.name, ""),
        )

    def box(
        self,
        kind: str,
        name: str,
        reads: Sequence[str],
        writes: Sequence[str],
        says: str,
        n: int,
        opens: str = "",
    ) -> Op:
        marks = [
            *(Mark(w, "reads") for w in reads if w not in writes),
            *(Mark(w, "writes") for w in writes),
        ]
        return Op(kind, tuple(marks or [Mark(self.bit("syndrome"), "reads")]), name, says, n, opens)

    def sum(self, name: str, reads: Sequence[str], says: str, n: int) -> Iterator[Op]:
        """A detector or a logical value."""
        on = self.on(reads)
        if on or not reads:
            yield Op("set", (*(Mark(w, "dot") for w in on), Mark(self.bit(name), "⊕")), "", says, n)

    def operation(self, x: c.Operation, path: str, n: int) -> Iterator[Item]:
        if x.name == "TICK":
            yield Cut((), "tick")
        if x.name in SILENT or x.name == "TICK":
            return
        if x.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            number = (
                f"L{int(float(str(x.arguments[0])))}" if x.name[0] == "O" else f"D{self.sums['D']}"
            )
            self.sums["D"] += x.name[0] == "D"
            read = [y for t in x.targets for y in self.reads(t)]
            if self.wired or any(y in self.bits for y in read):
                yield from self.sum(number, read, str(x), n)
            return
        results = iter(x.results)
        for g in groups(x):
            yield from self.gate(x, g, f"{path}:{g.at}", next(results, ""), n)

    def gate(self, x: c.Operation, g: Group, place: str, result: str, n: int) -> Iterator[Op]:
        """One gate, one error or one measurement."""
        name = x.name
        qubits = [t for t in g.targets if isinstance(t, c.Qubit)]
        on = [f"{t.number}" for t in qubits]
        hidden = any(t.number not in self.shown for t in qubits)
        says = f"{replace(x, targets=(), results=())!s} {' '.join(map(str, g.targets))}"
        about = tuple(self.about.get(place, ()))
        measured = measures(name)
        if measured:
            called = result or f"m[{self.sums['m']}]"
            self.sums["m"] += 1
            if self.counts or not called.startswith("report["):
                self.recent.append((called,))
            about = (*about, *self.about.get(f"m {self.sums['m'] - 1}", ()))
            if any(self.each) and called == _later(called, 0):
                says += f"\n{called} in the first turn of the loop, then {_later(called, self.each[-1])}"
            to = self.on([called])
            other = "¬" * (sum(t.inverted for t in qubits) % 2)
            bit = tuple(Mark(w, "bit", other + (called if w != called else "")) for w in to)
            above = "" if to else other + called
        if hidden:
            return
        if name in NOISE or name in ("LEAKAGE", "LEAKAGE_INTERACTION", "LEVEL_TRANSITION"):
            yield self.noise(x, qubits, says, place, about, n)
        elif name.startswith("HERALDED"):
            yield self.noise(x, qubits, says, place, about, n, bit, above)
        elif name == "MPAD":
            if to:
                yield Op("set", (Mark(to[0], "box", str(g.targets[0])),), "", says, n, of=about)
        elif measured:
            if name == "MPP":
                marks = [Mark(w, t.pauli) for w, t in zip(on, qubits, strict=True)]
            elif name == "HERALD_LEAKAGE_EVENT":
                marks = [Mark(on[0], "box", "leaked?")]
            else:
                marks = [Mark(w, PAIR.get(name) or READ[name]) for w in on]
            wrong, rule = self.wrong(x), getattr(x, "rule", "")
            about = (*about, f"rule {rule}") if rule else about
            yield Op(
                "measure",
                (*marks, *bit),
                above,
                says,
                n,
                noise=wrong,
                of=about,
                name=place if wrong else "",
            )
            if name.startswith("MR"):
                yield Op("prepare", (Mark(on[0], "box", KETS["R" + name[2:]]),), "", says, n)
        elif len(qubits) < len(g.targets):  # a gate that a result controls
            bits = [y for t in g.targets for y in self.reads(t)]
            kind = (
                TWO.get(name, "ZX")[::-1]
                if not isinstance(g.targets[0], c.Qubit)
                else TWO.get(name, "XZ")
            )
            marks = [*(Mark(w, "dot") for w in self.on(bits)), *(Mark(w, kind[0]) for w in on)]
            yield Op(
                "pauli",
                tuple(marks),
                "" if self.on(bits) else "if " + " ^ ".join(bits or map(str, g.targets[:1])),
                says,
                n,
                of=about,
            )
        elif name in KETS:
            yield Op("prepare", (Mark(on[0], "box", KETS[name]),), "", says, n, of=about)
        else:
            yield Op("gate", *self.symbol(x, qubits), says, n, of=about)

    def symbol(self, x: c.Operation, qubits: Sequence[Any]) -> tuple[tuple[Mark, ...], str]:
        """What a gate has on each wire, and the words above it."""
        from ..leakage import ROTATIONS

        name, on = x.name, [f"{t.number}" for t in qubits]
        angle = f"({_angle(x.arguments[0])})" if x.arguments else ""
        if name in PRODUCTS:
            return tuple(Mark(w, t.pauli) for w, t in zip(on, qubits, strict=True)), PRODUCTS[
                name
            ] + angle
        if name in TWO:
            return tuple(Mark(w, SIDE[k]) for w, k in zip(on, TWO[name], strict=True)), ""
        if name in THREE:
            return tuple(map(Mark, on, THREE[name])), ""
        if name == "CH":
            return (Mark(on[0], "dot"), Mark(on[1], "box", "H")), ""
        if name == "SWAP":
            return tuple(Mark(w, "×") for w in on), ""
        if name in ("CXSWAP", "SWAPCX", "CZSWAP"):
            return tuple(Mark(w, "box", name) for w in on), ""
        if len(ROTATIONS.get(name, "")) == 2:
            return tuple(
                Mark(w, k) for w, k in zip(on, ROTATIONS[name], strict=True)
            ), name.replace("R_", "R") + angle
        if name.startswith("SQRT_") and len(on) == 2:
            return tuple(Mark(w, name[5]) for w in on), "√" + "†" * name.endswith("DAG")
        if name in ROTATIONS and angle:
            return (Mark(on[0], "box", name.replace("R_", "R") + angle),), ""
        word = (
            "T" * (x.tag == "T") + "†" * (x.tag == "T" and name == "S_DAG")
            if name in ("S", "S_DAG") and x.tag == "T"
            else NAMES.get(name, name)
        )
        return tuple(Mark(w, "box", word) for w in on), ""

    def note(self, x: c.Operation) -> Channel:
        """The table of this channel, which stands below the diagram once."""
        rule = getattr(x, "rule", "")
        name = "E" if x.name == "CORRELATED_ERROR" else x.name
        words = getattr(x, "words", ())
        found = (
            erased(name, x.arguments, words, len(x.targets), rule)
            if words
            else channel(
                name,
                x.arguments,
                x.tag,
                rule,
                self.matrices.get(x.tag) if name == "LEVEL_TRANSITION" else None,
            )
        )
        self.channels[found] = None
        return found

    def wrong(self, x: c.Operation) -> str:
        """That a result can be flipped."""
        if says := getattr(x, "wrong", ""):
            if rate := re.fullmatch("the result is flipped with probability (.*)", says):
                self.channels[channel("flip_result", [rate[1]], "", x.rule)] = None  # type: ignore[attr-defined]
            else:
                self.channels[Channel("uniform", says, rule=x.rule)] = None  # type: ignore[attr-defined]
            return f"{getattr(x, 'rule', '')}\n{says}".strip()
        p = x.arguments[0] if x.arguments and x.name != "HERALD_LEAKAGE_EVENT" else ""
        if not p:
            return ""
        self.channels[channel(x.name, [p], "", getattr(x, "rule", ""))] = None
        return f"the result is flipped with probability {p}"

    def noise(
        self,
        x: c.Operation,
        qubits: Sequence[Any],
        says: str,
        place: str,
        about: tuple[str, ...],
        n: int,
        bit: tuple[Mark, ...] = (),
        result: str = "",
    ) -> Op:
        """A star. An error with a report has a result, too."""
        of, p = self.note(x), [*x.arguments]
        on = [f"{t.number}" for t in qubits]
        if x.name == "LEVEL_TRANSITION":
            marks = [Mark(on[0], "box", x.tag or "jump")]
        elif x.name == "LEAKAGE_INTERACTION":
            can = "".join(k for k, q in zip("XYZL", p, strict=False) if q)
            marks = [Mark(on[0], "leaked", "L"), Mark(on[1], can)]
        elif x.name in ("E", "CORRELATED_ERROR", "ELSE_CORRELATED_ERROR"):
            marks = [Mark(w, t.pauli) for w, t in zip(on, qubits, strict=True)]
        else:
            marks = [Mark(w, k) for w, k in zip(on, kinds(x.name, p, len(on)), strict=True)]
        rate = (
            p[0]
            if len(p) == 1 and isinstance(p[0], str)
            else str(c._number(p[0]))
            if len(p) == 1
            else ""
        )
        above = "" if self.small or len(rate) > 8 else ("else " * x.name.startswith("ELSE")) + rate
        above = result or above
        rule = getattr(x, "rule", "")
        return Op(
            "noise",
            (*marks, *bit),
            above,
            f"{rule}\n{says}" if rule else says,
            n,
            of=(*about, f"noise {of.name}", *([f"rule {rule}"] if rule else [])),
            name=place,
        )

    # The whole

    def picture(
        self,
        title: str,
        about: str,
        text: Sequence[tuple[int, str]] = (),
        notes: Iterable[str] = (),
        language: str = "circuit",
    ) -> Picture:
        """The diagram, with wires only for what it uses."""
        items = self.items(self.lines)
        used = {m.wire for x in every(items) if isinstance(x, Op) for m in x.marks}
        used |= {w for x in every(items) if isinstance(x, Frame) for w in x.reads}
        wires = [
            Wire(f"{q}", self.names.get(f"{q}", f"{q}"), "qubit", True, f"qubit {q}")
            for q in sorted(self.shown)
            if f"{q}" in used
        ]
        last = {"syndrome": 1}
        bits = sorted(
            (b for b in self.bits if b in used),
            key=lambda b: last.get(b, 2 if re.fullmatch(r"[DL]\d+", b) else 0),
        )
        wires += [
            Wire(
                b,
                b + "[ ]" * (self.arrays[b] > APART),
                "bit",
                False,
                self.counters.get(b, _what(b)),
            )
            for b in bits
        ]
        if not wires:  # a program in which nothing happens to a qubit
            wires = [Wire("shot", "", "bit", False, "one run of the program")]
        more = [*notes]
        if self.many:
            more.append(
                f"Here are the first {self.done} steps. {self.many} more lines of the text are not drawn"
            )
        if len(self.qubits) > self.most[0]:
            more.append(f"Here are the first {self.most[0]} of {len(self.qubits)} qubits")
        return Picture(
            title,
            about,
            tuple(wires),
            items,
            text=tuple(text),
            notes=tuple(more),
            language=language,
        )


def kinds(name: str, p: Sequence[Any], size: int) -> list[str]:
    """The errors that a channel can make on each of its qubits, as letters."""
    if name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
        return [name[0]] * size
    if name == "LEAKAGE":
        return ["L"] * size
    if name == "PAULI_CHANNEL_1":
        return ["".join(k for k, q in zip("XYZ", p, strict=True) if q) or "XYZ"]
    if name == "PAULI_CHANNEL_2":
        words = [a + b for a in "IXYZ" for b in "IXYZ"][1:]
        there = [w for w, q in zip(words, p, strict=True) if q] or words
        return [
            "".join(k for k in "XYZ" if any(w[i] == k for w in there)) or "XYZ" for i in range(2)
        ]
    return ["XYZ"] * size


def _angle(x: Any) -> str:
    return f"{float(str(x)):.4g}π" if re.fullmatch(r"[-+.\deE]+", str(x)) else str(x)


def _what(name: str) -> str:
    if re.fullmatch(r"D\d+", name):
        return "a detector: a sum of results that is the same in every shot without errors"
    if re.fullmatch(r"L\d+", name):
        return "a logical value: the sum of these results"
    return "what the decoder sees" if name == "syndrome" else "a result"


__all__ = [
    "Asked",
    "Drawer",
    "Flip",
    "Inside",
    "Leave",
    "Marked",
    "Ruled",
    "Seen",
    "Turns",
    "lines_of",
]
