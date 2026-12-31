"""An experiment that tests a specification: its detectors and observables are the lines of the specification.

The program runs between perfect measurements. Before it, all checks of the blocks that go in are measured, and every
logical qubit is entangled with a reference qubit that has no noise. After it, all checks of the blocks that come out are
measured. A line of the specification says that two values are equal. So without noise, their sum never changes:

* a line about something that is known, such as ``S[i](q) ↦ (−1)^s[i]`` or ``1 ↦ (−1)^(s ⊕ t)``, is a detector;
* a line about a logical operator, such as ``X̄(a) ↦ X̄(b)``, is an observable, and so is a line about a bit that goes in,
  such as ``(−1)^x ↦ (−1)^L``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import reduce
from itertools import groupby
from typing import TYPE_CHECKING, Any, TypeAlias

import stim

from .._drawn import DrawnText
from ..language.checked import Unproved
from ..language.shown import Shown, listed, with_comment
from ._algebra import FALSE, Assertion, Group, Is, Word, plain
from ._built import used
from ._compiled import results
from ._course import holds
from ._decided import decides, experiment
from ._meaning import (
    Block,
    Command,
    Decide,
    Gate,
    Meaning,
    Measure,
    Pauli,
    Plus,
    Prepare,
    Qubits,
    Tick,
    Value,
    bits,
    commands,
    placed,
    signed,
)
from ._noise_records import ADDED, counted, in_parts
from ._proof import Derivation, Tree, derive_all
from ._repeat import Repeated, checks
from ._syntax import Def, For
from ._walk import steps_on_purpose

if TYPE_CHECKING:
    from ..feedback.program import Dynamic
    from ._program import Program, Proof

Records: TypeAlias = frozenset[int]
"""The numbers of some measurements of the circuit. Their sum is meant."""
NONE: Records = frozenset()


class Writer:
    """Writes a circuit, and counts its measurements."""

    def __init__(self, count: int = 0) -> None:
        self.circuit, self.count = stim.Circuit(), count
        self.ticks = 0
        self.steps: list[int] = []  # the time step of every measurement

    def measure(self, p: Word) -> Records:
        """The measurement of an operator, and its number."""
        targets: list[stim.GateTarget] = []
        for q in bits(p.qubits):
            first = _minus(p) and not targets
            targets += [stim.target_pauli(q, p.letter(q), first), stim.target_combiner()]
        if len(targets) == 2:
            name = {"X": "MX", "Y": "MY", "Z": "M"}[targets[0].pauli_type]
            q = targets[0].value
            self.circuit.append(name, [stim.target_inv(q) if _minus(p) else q])
        elif targets:
            self.circuit.append("MPP", targets[:-1])
        else:
            return NONE
        self.count += 1
        self.steps.append(self.ticks)
        return frozenset([self.count - 1])

    def mark(self, name: str, of: Records, at: Sequence[int] | int) -> None:
        """A detector or an observable."""
        self.circuit.append(name, [stim.target_rec(i - self.count) for i in sorted(of)], at)

    def run(self, body: Iterable[Command], first: int, given: int) -> dict[int, Records]:
        """The commands of a program. For every result the number of its measurement. `first` is the first result.

        `given` has a one for every bit that goes in. All of them are 0, so a gate that sets an input is not there.
        """
        at, found = first, dict[int, Records]()
        for c in body:
            if isinstance(c, Tick):
                self.circuit.append("TICK")
                self.ticks += 1
            elif isinstance(c, Gate):
                self.circuit.append(c.name, c.qubits)
            elif isinstance(c, (Prepare, Plus)):
                self.circuit.append("R" if isinstance(c, Prepare) else "RX", [c.qubit])
            elif isinstance(c, Measure):
                found[at] = self.measure(c.word)
            elif not isinstance(c, (Pauli, Decide)) or results(c.condition) & ~given:
                raise ValueError("the program does something only for some results")
            elif isinstance(c, Decide):
                found |= self.run(c.yes if holds(c.condition, 0) else c.no, at, given)
            elif holds(c.condition, 0):
                for q in range(c.word.qubits.bit_length()):
                    if c.word.qubits >> q & 1:
                        self.circuit.append(c.word.letter(q), [q])
            at += c.size
        return found


def _minus(p: Word) -> bool:
    return (p.a - (p.x & p.z).bit_count()) % 4 == 2


def _sum(parts: Iterable[Records]) -> Records:
    return reduce(frozenset.symmetric_difference, parts, NONE)


def _told(results: Mapping[int, Records], sign: int) -> Records:
    """The sum of the results whose bits are set."""
    return _sum(results.get(i, NONE) for i in bits(sign))


def promised(side: Mapping[str, Value]) -> list[tuple[Word, Assertion]]:
    """The checks whose values the types tell, such as ``(−1)^s[0]·S[0](q)`` for ``q : Five[s]``. Also products of others."""
    found: list[tuple[Word, Assertion]] = []
    for v in side.values():
        if isinstance(v, Block) and v.known:
            signs = v.bits or [FALSE] * len(v.code.checks)
            words = [placed(p, v) for p in v.code.checks]
            found += [(p, signed(p, sign)) for p, sign in zip(words, signs, strict=True)]
    return found


def _logical(side: Mapping[str, Value]) -> list[tuple[Word, Word]]:
    """X̄ and Z̄ of every logical qubit. A qubit that is in no block is one, too."""
    found: list[tuple[Word, Word]] = []
    for v in side.values():
        if isinstance(v, Block):
            found += [(placed(x, v), placed(z, v)) for x, z in zip(v.code.X, v.code.Z)]
        elif isinstance(v, Qubits):
            found += [(Word(x=1 << q), Word(z=1 << q)) for q in v]
    return found


class Known:
    """The values of some operators: which measurements tell them."""

    def __init__(self, n: int, values: Mapping[Word, Records]) -> None:
        self.values = {(w.x, w.z): r for w, r in values.items()}
        self.group = Group(n, values)

    def __contains__(self, p: Word) -> bool:
        return self.group.parts(p) is not None

    def of(self, p: Word) -> Records:
        """The value of a product of these operators, up to a sign."""
        if (own := self.values.get((p.x, p.z))) is not None:
            return own
        for w, own in self.values.items():  # two of them, before a longer product
            if (other := self.values.get((p.x ^ w[0], p.z ^ w[1]))) is not None:
                return own ^ other
        used = self.group.parts(p)
        if used is None:
            raise ValueError("the value of an operator is not known")
        return _sum(self.values[w.x, w.z] for i, w in enumerate(self.group.words) if used >> i & 1)


class Trial(DrawnText, Shown):
    """A program as an experiment, for `scalerqec.logical_error_rate` and `scalerqec.Test`: `Program.trial` makes it.

    .. code-block:: python

        logical_error_rate(SurfaceRound(5).trial(repeat=20), noise=SI1000NoiseModel(0.001))

    Attributes:
        program: What is tested.
        repeat: How often it runs, one after the other.
        observables: Which lines can fail: "X" or "Z" for those about X̄ or Z̄, or numbers among the lines about logical
            operators, or the names of results, such as ["L"] for the lines that say something about L. None is for all lines
            about logical operators.
        unproved: Whether the program is also used without a proof of its specification.
        detectors: Which checks have detectors: "XZ" for all, "X" or "Z" for those with this letter only, or their numbers. The
            other checks are measured, too, but the decoder does not see them. Lines that begin with ``1 ↦`` are always detectors.
    """

    def __init__(
        self,
        program: Program,
        repeat: int = 1,
        observables: Sequence[int] | Sequence[str] | str | None = None,
        unproved: bool = False,
        detectors: str | Sequence[int] = "XZ",
    ) -> None:
        if type(repeat) is not int or repeat < 1:
            raise ValueError(f"a program runs 1, 2, 3, ... times, not {repeat!r}")
        if isinstance(observables, str) and observables not in ("X", "Z", "XZ"):
            raise ValueError(f"observables={observables!r}: there are 'X', 'Z' and 'XZ'")
        if isinstance(detectors, str) and detectors not in ("X", "Z", "XZ"):
            raise ValueError(f"detectors={detectors!r}: there are 'X', 'Z' and 'XZ'")
        named = {n for n in observables or () if isinstance(n, str)} - {"X", "Z"}
        if missing := named - {n for t in program.definition.outputs for n in t.names}:
            raise ValueError(
                f"{program.title} has no result with the name {listed(sorted(missing))}"
            )
        self.program, self.repeat, self.unproved = program, repeat, unproved
        self.named, self.detectors = named, detectors
        self.observables = None if observables == "XZ" else observables

    @property
    def name(self) -> str:
        """Such as "20 times SurfaceRound(d = 5)"."""
        return f"{self.repeat} times {self.program.name}" if self.repeat > 1 else self.program.name

    @property
    def proof(self) -> Proof | Repeated:
        """The proof that all rounds together meet the specification. For more than one round, it is one for every number."""
        return self.program.repeated if self.repeat > 1 else self.program.proof

    @property
    def _open(self) -> bool:
        """Whether qubits go in or come out. Then perfect measurements stand before and after the program."""
        side = self.program.cases[0]
        return any(isinstance(v, Qubits) for v in (*side.inputs.values(), *side.outputs.values()))

    @property
    def covers(self) -> str:
        """What the proof is about. These are the words that every page uses.

        - "every number of rounds, ends perfect": the rule H-repeat, see `Program.repeated`.
        - "one run, ends perfect": the program once, such as a gate between blocks.
        - "this distance and this number of rounds, ends perfect": the program once, and it calls the rounds in a loop.
        - "this distance and this number of rounds, ends included": nothing goes in, and the rounds stand in the
          program, see `scalerqec.logicalq.rounds.memory_program`.
        - "the whole program, ends included": the same without rounds.
        """
        if self.repeat > 1:
            return "every number of rounds, ends perfect"
        ends = "perfect" if self._open else "included"
        once = "one run" if self._open else "the whole program"
        what = "this distance and this number of rounds" if self._rounds else once
        return f"{what}, ends {ends}"

    @property
    def _rounds(self) -> bool:
        """Whether another program is called in a loop."""
        of = self.program
        called = {n for s in of.definition.steps if isinstance(s, For) for n in used(s.body)}
        return any(isinstance(getattr(of.library.get(n), "definition", None), Def) for n in called)

    @property
    def between(self) -> str:
        """The name, and whether it stands between perfect measurements."""
        return self.name + ", between perfect measurements" * self._open

    @property
    def text(self) -> str:
        """The name, the specification, whether it is proved, and what the proof is about."""
        more = ".circuit() is the circuit, logical_error_rate(…, noise=…) tests it"
        head = f"{self.between}{self._which}{self._seen}{self.given}"
        status = f"{self.proof.status}\nabout {self.covers}"
        return with_comment(f"{head}\n{self.program.spec}\n{status}", more)

    @property
    def _which(self) -> str:
        some = self.observables
        if some is None:
            return ""
        if self.named:
            return f". The lines about {listed(sorted(self.named))} are tested"
        lines = f"those about {some}̄" if isinstance(some, str) else f"{listed(map(str, some))}"
        return f". Of the lines about logical operators, only {lines} are tested"

    @property
    def _seen(self) -> str:
        some = self.detectors
        if some == "XZ":
            return ""
        if isinstance(some, str):
            return f". Only checks of {some} are detectors"
        short = isinstance(some, range) and some.step == 1 and len(some) > 2
        which = f"{some[0]} to {some[-1]}" if short else listed(map(str, some))
        return f". Only the checks {which} are detectors"

    @property
    def zeros(self) -> list[str]:
        """The bits that go in. Each of them is 0, and it is set without noise."""
        signs = [t.type.signs for t in self.program.parameters]
        own = [n for t in self.program.parameters for n in t.names if t.type.name == "𝔹"]
        return [n for n in own if n not in signs]

    @property
    def given(self) -> str:
        """What is said about the bits that go in, after the first sentence. Empty if there are none."""
        some = self.zeros
        if len(some) == 1:
            return f". The input {some[0]} is 0, and it is set without noise"
        return f". The inputs {listed(some)} are 0, and they are set without noise" if some else ""

    @property
    def _some(self) -> Any:
        """Which lines are observables, as `trial` takes it."""
        if self.named:
            return [bool(used(f.after) & self.named) for f in self.program.instances]
        return self.observables

    @property
    def lines(self) -> tuple[str, ...]:
        """The lines of the specification whose signs are the observables L0, L1, ... of the circuit."""
        of = self.program
        lines = [(before, after) for before, after in of.flows if isinstance(after, Is)]
        logical, _ = _parted(of.found.cases[0], lines, self._some)
        return tuple(str(of.instances[i]) for i in logical)

    def circuit(self, noise: Any = None) -> stim.Circuit:
        """The circuit. Its detectors and its observables are the lines of the specification.

        Args:
            noise: A noise model for the program, such as ``SI1000(p=0.001)``. The measurements before and after it are
                perfect. Its rule ``at round`` is for the qubits that go into the program, once in every
                round: in the time step in which the first other qubit is prepared, or before the first step if there
                is no other qubit. If no qubits go in, it is for the blocks that the program gives to other
                programs, such as those that measure the checks, and these have to prepare other qubits.

        Raises:
            Unproved: If the specification of the program or of the noise is not proved. With ``unproved=True``, only if a
                line has no derivation.
            ValueError: If the program decides something by its results: then see `dynamic`. If it cannot be repeated. Or if
                the noise has a rule ``at round``, and nothing says where the rounds begin.
        """
        self._ready()
        of = self.program
        if self.decides:
            raise ValueError(
                f"{of.name} does something only for some results, so it has a circuit for each way: .dynamic() has all of them"
            )
        if self.unproved and hasattr(noise, "compile"):
            noise = noise.compile(unproved=True)
        made = of.found.cases[0]
        found = {c.word: trees[0] for c, trees in zip(made.wanted, of.found.checks)}
        wanted = promised(made.outputs)
        more = [(Word(), b) for p, b in wanted if p not in found]
        others = iter(derive_all(made, more))
        ends = [found.get(p) or next(others) for p, _ in wanted]
        trees = [d[0] for d in of.found.derivations]
        once = self._open and not self._rounds
        return trial(
            made, of.flows, trees, ends, noise, self.repeat, self._some, self.detectors, once
        )

    def _ready(self) -> None:
        """Whether everything has a value and a proof, or an error."""
        of = self.program
        if of.missing:
            raise ValueError(f"a circuit needs a value for {listed(of.missing)}")
        # The proof can be from outside, and then it says that the lines are true. How they are true is found here.
        if why := "" if self.unproved else of.proof.missing or self.proof.missing:
            raise Unproved(of.name if of.proof.missing else self.name, why)
        if why := of.found._open:
            raise Unproved(of.name, why)

    @property
    def decides(self) -> bool:
        """Whether the program does something only for some results. Then `dynamic` is the experiment, and there is no `circuit`."""
        return not self.program.missing and decides(self.program.cases[0])

    def dynamic(self) -> Dynamic:
        """The experiment for a program that decides something by its results, without noise.

        `logical_error_rate` uses it, and gives it the noise. The input is entangled with qubits without noise, and its checks
        have the values of the specification, because what the program does can depend on them. The sign of a line is a sum of
        results on each way through the program, so that a line is one detector or observable on every way.

        Raises:
            Unproved: As `circuit`.
            ValueError: If the program is to run more than once.
        """
        from ..feedback.text import from_text

        self._ready()
        of, made = self.program, self.program.cases[0]
        if self.repeat > 1:
            raise ValueError(
                f"{of.name} decides something by its results, so it runs only once here"
            )
        lines = of._lines
        logical, certain = _parted(made, [(a, Is(b, results(s))) for a, b, s in lines], self._some)
        text = experiment(
            made,
            [lines[i] for i in logical],
            [lines[i] for i in certain],
            _logical(made.inputs),
            _seen(self.detectors, made),
            {**made.outputs, **made.counts},
        )
        return from_text(text, name=of.name)


def _seen(detectors: str | Sequence[int], made: Meaning) -> Callable[[Word], bool]:
    """Whether the decoder sees a check, for the argument `detectors` of a trial."""
    if isinstance(detectors, str):
        return lambda check: detectors == "XZ" or not (check.z if detectors == "X" else check.x)
    every = [p for p, _ in promised(made.inputs)]
    numbers = [plain(every[int(i)]) for i in detectors]
    return lambda check: not check.qubits or plain(check) in numbers


def _about(letter: str, p: Word, side: Mapping[str, Value]) -> bool:
    """Whether an operator is a product of X̄, or of Z̄, and of checks."""
    return all(p.commutes(x if letter == "X" else z) for x, z in _logical(side))


def _parted(
    made: Meaning,
    lines: Sequence[tuple[Word, Is]],
    observables: Sequence[bool] | Sequence[int] | Sequence[str] | str | None,
) -> tuple[list[int], list[int]]:
    """The numbers of the lines that are observables, in their order, and of those about something that is known."""
    known, given = (
        Known(len(made.qubits), dict.fromkeys(checks(made.inputs), NONE)),
        (1 << made.free) - 1,
    )

    def asked(i: int) -> bool:
        """Whether the line can fail. If not, it is about something that is known."""
        return lines[i][0] not in known or lines[i][1].sign & given != 0

    every = range(len(lines))
    if observables and isinstance(observables[0], bool):
        logical = [i for i in every if observables[i]]
        return logical, [i for i in every if not observables[i] and not asked(i)]
    logical = [i for i in every if asked(i)]
    certain = [i for i in every if not asked(i)]
    if isinstance(observables, str):
        logical = [i for i in logical if _about(observables, lines[i][0], made.inputs)]
    elif observables is not None:
        logical = [logical[int(i)] for i in observables]
    return logical, certain


def _latest(value: Records, equal: Mapping[int, Sequence[Records]]) -> Records:
    """The latest results that are equal to these.

    A line ``1 ↦ (−1)^(a ⊕ b)`` says that the results a and b are equal. What comes after the program is compared with
    the later one, because there are fewer errors between them.

    Args:
        value: Some results.
        equal: The results of these lines, by the first of them.
    """
    while value:
        rest = [
            line - value
            for line in equal.get(min(value), ())
            if value < line and len(line) == 2 * len(value) and min(line - value) > max(value)
        ]
        if not rest:
            break
        value = max(rest, key=min)
    return value


def _times(some: Sequence[Records], steps: Mapping[int, int]) -> list[int]:
    """The time of every detector: 0, 1, 2, ... It is one more than that of the detectors before it with one of its results.

    So the rounds of a memory that is one program have the times 0, 1, 2, ..., as the rounds of `Program.memory` do. A detector
    whose results no other one has had before is as early as the others that end in the same time step. If two of them end in the same
    step, one is before the other if the other has all its results of this step and more: the last round comes before the
    comparison with the qubits of the code, also if all are measured together.

    Args:
        some: The results whose sum is a detector.
        steps: The time step of every result. Others, from before the program, do not matter.
    """
    ends = [max((steps[r] for r in of if r in steps), default=-1) for of in some]
    times, had, now = [0] * len(some), dict[int, int](), 0
    for step, group in groupby(sorted(range(len(some)), key=ends.__getitem__), ends.__getitem__):
        new = {i: frozenset(r for r in some[i] if steps.get(r) == step) for i in group}
        after = {
            i: 1 + max(had[r] for r in some[i] if r in had) for i in new if had.keys() & some[i]
        }
        first, begin = min(after.values(), default=now), dict[int, list[int]]()
        for i in sorted(new, key=lambda i: len(new[i])):
            before = (j for r in new[i] for j in begin.get(r, ()) if new[j] < new[i])
            times[i] = max([after.get(i, first), *(1 + times[j] for j in before)])
            if new[i]:
                begin.setdefault(min(new[i]), []).append(i)
        for i, own in new.items():
            for r in own:
                had[r] = max(had.get(r, 0), times[i])
        now = max(times[i] for i in new)
    return times


def _behind(circuit: stim.Circuit, first: int, more: int) -> stim.Circuit:
    """The same circuit, where each qubit from this one on has a number that is larger by ``more``."""
    out = stim.Circuit()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            out.append(
                stim.CircuitRepeatBlock(
                    op.repeat_count, _behind(op.body_copy(), first, more), tag=op.tag
                )
            )
            continue
        targets = list[Any]()
        for t in op.targets_copy():
            if t.qubit_value is None or t.qubit_value < first:
                targets.append(t)
                continue
            q = t.qubit_value + more
            of = {"X": stim.target_x, "Y": stim.target_y, "Z": stim.target_z}.get(t.pauli_type)
            put = of(q) if of else q
            targets.append(stim.target_inv(put) if t.is_inverted_result_target else put)
        out.append(stim.CircuitInstruction(op.name, targets, op.gate_args_copy(), tag=op.tag))
    return out


def trial(
    made: Meaning,
    flows: Sequence[tuple[Word, Assertion]],
    trees: Sequence[Tree],
    ends: Sequence[Tree],
    noise: Any,
    repeat: int,
    observables: Sequence[bool] | Sequence[int] | Sequence[str] | str | None,
    detectors: str | Sequence[int] = "XZ",
    once: bool = True,
) -> stim.Circuit:
    """The circuit.

    Args:
        made: The program.
        flows: The lines of its specification.
        trees: The derivation of each line.
        ends: The derivation of every check in `promised`.
        noise: What has `apply`, or None.
        repeat: How often the program runs, one after the other.
        observables: Which lines about logical operators count: those about X̄ or Z̄, or their numbers among these
            lines. None is for all. Or for every line whether it is an observable.
        detectors: The letter of the checks that have detectors, or "XZ", or the numbers of these checks.
        once: Whether the program is one round if it has no ancillas.
    """
    if any(not isinstance(t, Derivation) or t.wrong for t in (*trees, *ends)):
        raise ValueError("a line of the specification has no proof, or one that needs cases")
    needs = [made.group.product(t.used) for t in (*trees, *ends) if isinstance(t, Derivation)]
    lines = [(a, b, p) for (a, b), p in zip(flows, needs) if isinstance(b, Is)]
    if len(lines) < len(flows):
        raise ValueError("the sign of a line depends on more than a sum of results")
    after, signs = list[Word](), list[int]()
    for p, b in promised(made.outputs):
        if not isinstance(b, Is):
            raise ValueError("the sign of a check depends on more than a sum of results")
        after.append(p)
        signs.append(b.sign)
    n, before, given = len(made.qubits), checks(made.inputs), (1 << made.free) - 1
    known = Known(n, dict.fromkeys(before, NONE))

    seen = _seen(detectors, made)
    logical, certain = (
        [lines[i] for i in some]
        for some in _parted(made, [(a, b) for a, b, _ in lines], observables)
    )
    told = {plain(c.word) for c in commands(made.rows[: made.begin]) if isinstance(c, Measure)}
    have = {*promised(made.outputs)}
    # a check whose value goes in can have any value
    same = all(it in have or plain(it[0]) in told for it in promised(made.inputs))
    fits = before == after and same and not given
    if repeat > 1 and not (fits and all(b.word in (a, -a) for a, b, _ in logical)):
        raise ValueError(
            "only a program that gives back what it gets can run more than once: also checks with the values it needs"
        )

    # Every logical qubit has a reference qubit with the same number after all others.
    def partner(p: Word) -> Word:
        found = Word()
        for i, (x, z) in enumerate(_logical(made.inputs)):
            twin = 1 << n + i
            found *= Word(x=0 if p.commutes(z) else twin) * Word(z=0 if p.commutes(x) else twin)
        return Word((found.x & found.z).bit_count(), found.x, found.z)

    head = Writer()
    sums = [head.measure(a * partner(a)) for a, _, _ in logical]
    known = Known(n, {p: head.measure(p) for p in before})

    # A round measures some checks, or their products with others that are known: with an ancilla z that comes in the state
    # |0⟩, it measures S·Z(z). The next round compares its results with these, and not with older ones.
    kinds = {plain(a * p) for a, b, p in certain if not b.word.qubits}

    def measured_in(p: Word) -> tuple[Word, Word] | None:
        """Two known operators whose product is p. The first one is measured in every round."""
        both = ((plain(p * w), w) for w in (Word(), *before) if p.qubits)
        return next(((m, w) for m, w in both if m in kinds), None)

    ends_ = [(c, p, measured_in(p)) for c, p in zip(after, needs[len(flows) :])]
    alone = Writer()
    data = sorted(q for v in made.inputs.values() if isinstance(v, Qubits) for q in v)
    data = data or sorted(made.data)
    if marks := "round" in getattr(noise, "marks", ()):
        if not data:
            raise ValueError(
                "the noise model has a rule 'at round', and no block of a code says which qubits are the data qubits"
            )
        done = commands(made.timed)
        if marks := all(c.qubit in data for c in done if isinstance(c, (Prepare, Plus))):
            # There are no ancillas that say when a round begins: it begins with the program, if this is one round.
            if not once:
                raise ValueError(
                    "the noise model has a rule 'at round', and nothing says where the rounds of this program begin: it prepares "
                    "no qubits except those of the code. Use a round with ancillas, or .memory(rounds) of a program that is one round"
                )
            alone.circuit.append("I_ERROR", data, tag="round")
    own = alone.run(commands(made.timed), made.known, given)
    rounds, count, later = list[stim.Circuit](), head.count, dict[Word, Records]()
    for _ in range(repeat):
        w, later, found = Writer(count + alone.count), {}, list[tuple[int, Records]]()
        w.circuit += alone.circuit
        results = {i: frozenset(count + r for r in records) for i, records in own.items()}
        results |= {i: known.of(p) for i, p in enumerate(told)}

        measured, number, equal = dict[Word, Records](), 0, dict[int, list[Records]]()
        for a, b, p in certain:
            value = _told(results, b.sign)
            if b.word.qubits:
                later[b.word] = value ^ known.of(a * p)
                continue
            if seen(a):
                found.append((number, value ^ known.of(a * p)))
            number += 1
            if (a * p).qubits:
                measured[plain(a * p)] = value
            elif value:
                equal.setdefault(min(value), []).append(value)
        times = _times([of for _, of in found], dict(enumerate(alone.steps, count)))
        for (at, of), t in zip(found, times):
            w.mark("DETECTOR", of, (at, t))
        sums = [s ^ _told(results, b.sign) ^ known.of(p) for s, (_, b, p) in zip(sums, logical)]
        known = Known(
            n,
            {
                c: _told(results, sign)
                ^ (_latest(measured[now[0]], equal) ^ known.of(now[1]) if now else known.of(p))
                for (c, p, now), sign in zip(ends_, signs, strict=True)
            },
        )
        w.circuit.append("SHIFT_COORDS", [], (0, 1 + max(times, default=0)))
        w.circuit.append("TICK")
        rounds.append(w.circuit)
        count = w.count
    body = stim.Circuit()
    for _, copies in groupby(rounds):
        one, *others = copies
        body += one * (1 + len(others))

    tail = Writer(count)
    for number, (c, value, word) in enumerate([(c, known.of(c), tail.measure(c)) for c in after]):
        if seen(c):
            tail.mark("DETECTOR", value ^ word, (number, 0))
    for number, (p, value) in enumerate(later.items(), len(after)):
        if seen(p):
            tail.mark("DETECTOR", value ^ tail.measure(p), (number, 0))
    for i, (total, (a, b, _)) in enumerate(zip(sums, logical)):
        end = b.word if repeat % 2 else a  # b is a or −a if there is more than one round
        tail.mark("OBSERVABLE_INCLUDE", total ^ tail.measure(end * partner(a)), i)
    if noise is not None:
        ancillas = "round" in getattr(noise, "marks", ()) and not marks
        with steps_on_purpose(), in_parts():
            noisy = noise.apply(body, data=data) if ancillas else noise.apply(body)
        # an error of two qubits with a report needs one more qubit, and the numbers behind the last one are those of the references
        first = body.num_qubits
        body = (
            _behind(noisy, first, n + len(_logical(made.inputs)) - first)
            if noisy.num_qubits > first
            else noisy
        )
    whole = head.circuit + body + tail.circuit
    return counted(whole) if ADDED in str(body) else whole
