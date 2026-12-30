"""What runs in a theorem of `least.py`, and what the decoder gets: one round that is repeated (`Between`), or a whole memory (`Whole`).

Each of them has the circuit without noise, cut into its rounds, and says which results each bit has that the decoder reads. It has the programs with their proofs for Lean, and the
lines that people read.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from functools import cached_property
from itertools import groupby, pairwise

import stim

from ...logicalq import Code, Program, Trial, program
from ...logicalq._algebra import Word
from ...logicalq._meaning import Block, Gate, Measure, Plus, Prepare, Tick
from . import outputs
from .form import MEMORY, space
from .kept import NOTES, _placed, timed
from .near import _commas, _runs, _set, block_names

BETWEEN = """
namespace LogicalQ.Paper
/-- Both programs are about the code above. -/
theorem same_code : rows = Checked.«round».code1 ∧ rows = Checked.Checks.code1 := ⟨rfl, rfl⟩«same»
/-- **All layers**: the code meets its specification, a round and the checks behind the last one have their own, and the rate. -/
theorem layers : (listed.words _ = Checked.«round».code1.words ∧ ∀ c ∈ spec, code.Has c) ∧«others» Checked.«round».program.Meets Checked.«round».spec ∧
    Checked.Checks.program.Meets Checked.Checks.spec ∧ Stated.assertion.Holds :=
  ⟨⟨same_code.1 ▸ rows_right, meets⟩,«proofs» Checked.«round».meets, Checked.Checks.meets, Stated.NAME⟩
#print axioms layers
end LogicalQ.Paper
"""
OTHER = "({0}.listed.words _ = Checked.«round».{1}.words ∧ ∀ c ∈ {0}.spec, {0}.code.Has c) ∧"
"""The same about the other codes in a round, such as that of its ancillas."""


def row(of: Iterable[object]) -> str:
    """A list of Lean."""
    return "[" + ", ".join(map(str, of)) + "]"


def on(word: Word, block: Sequence[int]) -> list[tuple[str, int]]:
    """The letters of an operator of a block, each with its qubit in the circuit."""
    return [(str(word.letter(i)), q) for i, q in enumerate(block) if word.qubits >> i & 1]


def factors(letters: Iterable[tuple[str, int]]) -> str:
    """The same for Lean."""
    return row(f"⟨{q}, {str(a in 'XY').lower()}, {str(a in 'ZY').lower()}⟩" for a, q in letters)


def over(name: str, some: Sequence[int]) -> str:
    """``i ∈ {0..11}``, and ``i ∈ {0}`` for one number."""
    return f"{name} ∈ {_set([*some])}"


def _steps(circuit: Iterable[object]) -> list[list[str]]:
    """The lines of a circuit for each time step. Each step ends with a TICK."""
    out: list[list[str]] = [[]]
    for line in map(str, circuit):
        out[-1].append(line)
        if line == "TICK":
            out.append([])
    if out.pop():
        raise ValueError("the last time step of the circuit has no end")
    return out


class Runs:
    """What runs, one call after the other, and what the decoder gets from it.

    Attributes:
        trial: The memory.
        program: Its program.
        rounds: How many rounds it has.
        code: The code.
        block: Its block, with the qubits.
        letter: "X" or "Z": the logical operators in the event.
        link: The last part of the file, and `texts` the programs for Lean.
        others: The other codes in it.
    """

    link = MEMORY
    others: Sequence[Code] = ()
    rounds: int
    code: Code
    block: Block
    letter: str
    known: int
    """So many results stand before those of the circuit: the signs of what goes in."""

    def __init__(self, trial: Trial) -> None:
        self.trial, self.program = trial, trial.program

    @property
    def k(self) -> int:
        """How many logical qubits the code has."""
        return int(self.block.code.k)

    @property
    def bar(self) -> str:
        """``X̄`` or ``Z̄``."""
        return f"{self.letter}̄"

    @property
    def checks(self) -> list[int]:
        """The numbers of the checks that notice an error of the operators in the event: those with the same letter."""
        found = [
            i
            for i, w in enumerate(self.block.code.checks)
            if not (w.z if self.letter == "X" else w.x)
        ]
        if found != [*range(found[0], found[0] + len(found))]:
            raise ValueError("the checks of one kind do not stand one after the other")
        return found

    @property
    def parts(self) -> list[list[str]]:
        """The lines of the circuit without noise, cut where a round begins."""
        raise NotImplementedError

    @property
    def asked(self) -> list[list[int]]:
        """Which results each bit has that the decoder reads."""
        raise NotImplementedError

    @property
    def logical(self) -> list[list[int]]:
        """Which results each logical value has, if it is measured in the circuit."""
        return []

    @property
    def operators(self) -> list[list[tuple[str, int]]]:
        """The logical operators in the event, if they are not measured in the circuit."""
        return []

    @property
    def perfect(self) -> list[list[tuple[str, int]]]:
        """The checks behind the last round that have no noise."""
        return []

    def each(self, one: str, more: str) -> str:
        """The first text for one logical qubit, and the second one for several of them."""
        return one if self.k == 1 else more

    @property
    def texts(self) -> list[str]:
        """The programs with their proofs, for Lean."""
        raise NotImplementedError

    @property
    def lean(self) -> dict[str, str]:
        """The fields of the assertion for Lean that say what runs."""
        raise NotImplementedError

    @property
    def right(self) -> str:
        """The proof that a memory in the text does what stands below it. Empty if there is none."""
        return ""

    needs: Sequence[str] = ()
    """More rules for `same`."""
    same: Sequence[str] = (
        "-- part Circuit",
        "/-- The circuit is the one of the text. -/",
        "theorem is_the_text : assertion.same found.given = true := Experiment.same_of (by decide +kernel)",
        "-- part Asked",
        "/-- What the decoder reads, and the event -/",
        "theorem is_asked : assertion.asked = some (found.asked, found.operators) := by decide +kernel",
    )
    """The theorems that compare the circuit and what the decoder reads with the text."""

    # What people read

    input = "{ any state }"
    event: str
    says: list[str]
    """What runs, and what the names are."""
    gets: list[str]
    """What the decoder gets, if it is no output."""
    flow: tuple[str, str]
    """The first line of the derivation without the errors, and what an error changes."""


class Between(Runs):
    """One round that runs so many times. The logical operators have the value 1 at the beginning, and behind the last round all checks of one kind are measured without noise."""

    def __init__(self, trial: Trial) -> None:
        super().__init__(trial)
        case, letter = self.program.cases[0], trial.observables
        if letter not in ("X", "Z") or trial.detectors != letter:
            raise ValueError(
                'a round by itself needs one kind of operators and only the checks that notice their errors: .memory(6, "X", detectors="X")'
            )
        self.rounds, self.letter = trial.repeat, str(letter)
        blocks = {
            name: x for name, x in case.inputs.items() if isinstance(x, Block) and not x.signs
        }
        *same, results = case.outputs
        codes = [name for name, x in blocks.items() if x.code.k]
        if [*blocks] != [*case.inputs] or same != [*blocks] or len(codes) != 1:
            raise ValueError(
                "a round takes blocks whose checks are 1, and gives them and its results"
            )
        self.blocks, self.results, (self.name,) = blocks, results, codes
        self.block = blocks[self.name]
        every = [x for x in case.codes.values() if isinstance(x, Code)]
        self.code = next(x for x in every if x.sheet.name == self.block.code.name)
        self.others = [x for x in every if x is not self.code]
        lines = {*map(str, self.program.instances)}
        if missing := [
            i for i in self.checks if f"S[{i}]({self.name}) ↦ (−1)^{results}[{i}]" not in lines
        ]:
            raise ValueError(f"{results}[{missing[0]}] is not the check {missing[0]}")
        self.known = sum(len(x.code.checks) for x in blocks.values()) + self.k

    @property
    def link(self) -> str:  # type: ignore[override]
        """The code, the other ones, both programs and the rate."""
        same, says, proofs = "", "", ""
        for x in self.others:
            name = f"code{1 + [*self.program.cases[0].codes.values()].index(x)}"
            same += f"\ntheorem same_{space(x)} : {space(x)}.rows = Checked.«round».{name} := rfl"
            says += "\n    " + OTHER.format(space(x), name)
            proofs += f" ⟨same_{space(x)} ▸ {space(x)}.rows_right, {space(x)}.meets⟩,"
        text = BETWEEN.replace("«same»", same).replace("«others»", says).replace("«proofs»", proofs)
        return text.replace("«round»", self.round)

    @cached_property
    def last(self) -> Program:
        """What stands behind the last round: the checks are measured, and the bits for the decoder are computed."""
        s, q, m, n = self.results, self.name, len(self.checks), self.rounds
        check = f"i + {self.checks[0]}" if self.checks[0] else "i"
        every = f"i ∈ {{0..{m - 1}}}"
        between = f"for t ∈ {{1..{n - 1}}}, {every} {{ d[t, i] ← {s}[t − 1, {check}] ⊕ {s}[t, {check}] }} ;\n  "
        a = f"[{'j'}]" if self.k > 1 else ""
        text = f"""def Checks ({q} : {self.block.code.name}[?]) ({s} : 𝔹^({n} × {self.width})) : ({q} : {self.block.code.name}[?], d : 𝔹^({n + 1} × {m}))
  ⊨ {self.bar}{a}({q}) ↦ {self.bar}{a}({q}){f" | j ∈ {{0..{self.k - 1}}}" * (self.k > 1)} ≔
  for {every} {{ m[i] ← M(S[{check}]({q})) }} ;
  for {every} {{ d[0, i] ← {s}[0, {check}] }} ;
  {between * (n > 1)}for {every} {{ d[{n}, i] ← {s}[{n - 1}, {check}] ⊕ m[i] }} ;
  return {q}, d
"""
        return program(text, **self.program.library)

    @property
    def width(self) -> int:
        """How many results a round has."""
        return len(outputs.bits(self.program, self.results))

    @cached_property
    def _own(self) -> list[int]:
        """Which measurement of a round each of its results is."""
        return outputs.numbers(self.program, self.results)

    @cached_property
    def parts(self) -> list[list[str]]:
        """The lines of each round, and the checks behind the last one."""
        lines: list[str] = []

        def of(c: object) -> tuple[str, tuple[int, ...]]:
            if isinstance(c, Gate):
                return c.name, c.qubits
            if isinstance(c, (Prepare, Plus)):
                return "R" if isinstance(c, Prepare) else "RX", (c.qubit,)
            if isinstance(c, Measure):
                ((letter, q),) = on(c.word, range(len(self.program.cases[0].qubits)))
                return {"X": "MX", "Y": "MY", "Z": "M"}[letter], (q,)
            if isinstance(c, Tick):
                return "TICK", ()
            raise ValueError(f"there is no line for {c}")

        for name, some in groupby(
            map(of, outputs.commands(self.program, timed=True)), lambda x: x[0]
        ):
            lines += [" ".join([name, *(str(q) for _, qubits in some for q in qubits)])]
        ideal = ["MPP[ideal] " + "*".join(f"{a}{q}" for a, q in w) for w in self.perfect]
        return [*[[*lines, "TICK"]] * self.rounds, [*ideal, "TICK"]]

    @cached_property
    def asked(self) -> list[list[int]]:
        """The checks of the first round, the changes from a round to the next one, and those to the last checks."""
        size = sum(isinstance(c, Measure) for c in outputs.commands(self.program))
        rounds = [
            [self.known + size * t + self._own[i] for i in self.checks] for t in range(self.rounds)
        ]
        end = self.known + size * self.rounds
        rows = [*rounds, [end + j for j in range(len(self.checks))]]
        return [[x] for x in rows[0]] + [
            [*x] for a, b in pairwise(rows) for x in zip(a, b, strict=True)
        ]

    @cached_property
    def operators(self) -> list[list[tuple[str, int]]]:
        """X̄ or Z̄ of each logical qubit."""
        return [on(w, self.block) for w in getattr(self.block.code, self.letter)]

    @cached_property
    def perfect(self) -> list[list[tuple[str, int]]]:
        """The checks of this kind."""
        return [on(self.block.code.checks[i], self.block) for i in self.checks]

    @property
    def round(self) -> str:
        """The name of the program."""
        return self.program.definition.name

    @property
    def texts(self) -> list[str]:
        """A round with its time steps, and the checks."""
        first = timed(self.program)
        second = _placed(self.last, tuple(self.block), len(self.program.cases[0].qubits))
        return [
            text.replace("LogicalQ.Checked", f"LogicalQ.Checked.{name}")
            for name, text in ((self.round, first), ("Checks", second))
        ]

    @property
    def lean(self) -> dict[str, str]:
        """The calls: a loop, and then the checks beside `nothing`."""
        q, s, r, n = self.name, self.results, self.round, self.rounds
        names = [*self.blocks]
        place = names.index(q)
        bar = f"(.{self.letter.lower()}bar {self.each('none', '(some i)')} {place})"
        # what has a name at the end: the blocks, the results of each round, `d` and `c`
        d = len(names) + n
        given = f"{bar}, .one"
        event = (
            f"(.differ {bar} (.sign (.is {self.each(f'(.all {d + 1})', f'(.part {d + 1} i)')})))"
        )
        loop = ", ".join([*(f'⟨"{x}", none⟩' for x in names), f'⟨"{s}", some "t"⟩'])
        takes = row(f'"{x}"' for x in names)
        over = f'"i" 0 {self.k - 1} fun i =>'
        return {
            "input": self.each(f"[.is {given.replace(', ', ' ')}]", f"[.all {over} ({given})]"),
            "event": self.each(event, f".any {over} {event}"),
            "runs": f"""[
    {{ loop := some ("t", {n}), calls := [{{ returns := [{loop}], calls := "{r}", takes := {takes}, program := .timed Checked.{r}.program Checked.{r}.steps }}] }},
    {{ calls := [{{ returns := [⟨"{q}", none⟩, ⟨"d", none⟩], calls := "Checks", takes := ["{q}", "{s}"], program := Checked.Checks.program, noise := .nothing }}] }}]""",
            "reads": str(d),
        }

    @property
    def _sign(self) -> str:
        return self.each(f"{self.bar}({self.name})", f"{self.bar}[i]({self.name})")

    @property
    def _all(self) -> str:
        return self.each("", f"∀ {over('i', range(self.k))}, ")

    @property
    def input(self) -> str:  # type: ignore[override]
        """The state at the beginning."""
        kinds = [f"{name} : {x.code.name}" for name, x in self.blocks.items()]
        return f"{{ {', '.join([*kinds, f'{self._all}{self._sign} = 1'])} }}"

    @property
    def event(self) -> str:  # type: ignore[override]
        """One of the logical qubits has another sign than the decoder says."""
        return self.each(
            f"{self._sign} ≠ (−1)^c", f"∃ {over('i', range(self.k))}, {self._sign} ≠ (−1)^c[i]"
        )

    @property
    def _calls(self) -> list[str]:
        names, q, s, n = ", ".join(self.blocks), self.name, self.results, self.rounds
        return [
            f"for t ∈ {{0..{n - 1}}} {{ «{names}, {s}[t] ← {self.round}({names})» }}",
            f"«{q}, d ← Checks({q}, {s})»",
        ]

    def said(self, noise: str) -> list[str]:
        """The calls, each beside its noise."""
        return [
            re.sub("«(.*)»", rf"(\1) ∥ {beside}", x)
            for x, beside in zip(self._calls, (noise, "nothing"), strict=True)
        ]

    says, gets = [], []

    @property
    def flow(self) -> tuple[str, str]:  # type: ignore[override]
        """The calls between what is known before and after them, and what an error changes."""
        calls = " ; ".join(x.replace("«", "").replace("»", "") for x in self._calls)
        after = self.each(f"{self._sign} = (−1)^L(T)", f"{self._all}{self._sign} = (−1)^L(T)[i]")
        return (
            f"{self.input} {calls} with errors T {{ d = ∂T, {after} }}",
            f"the sign of {self._sign}",
        )


class Whole(Runs):
    """A memory of `memory_program`: its preparation and its last measurements have noise, too. L is the logical value that was measured."""

    known = 1

    def __init__(self, trial: Trial) -> None:
        super().__init__(trial)
        case = self.program.cases[0]
        n = self.program.numbers.get("n")
        codes = [x for x in case.codes.values() if isinstance(x, Code)]
        if type(n) is not int or n < 2 or trial.repeat > 1 or len(codes) != 1:
            raise ValueError(
                "this is no memory of one code with two rounds or more, as `memory_program` makes it"
            )
        self.rounds, (self.code,) = n, codes
        data = [q for q, _ in block_names(trial)]
        self.block = Block(data, self.code.sheet)
        bases = {op.name for op in self._plain if {t.value for t in op.targets_copy()} & {*data}}
        self.letter = "X" if "MX" in bases else "Z"

    @cached_property
    def _plain(self) -> list[stim.CircuitInstruction]:
        return [
            op for op in self.trial.circuit().flattened() if isinstance(op, stim.CircuitInstruction)
        ]

    @cached_property
    def parts(self) -> list[list[str]]:
        """The lines of each round. The first one begins with the preparation, and the last one ends with the last measurements, also if these are time steps of their own."""
        steps = _steps(op for op in self._plain if op.name not in NOTES)
        (size, rest), first = divmod(len(steps), self.rounds), 0
        if rest:
            data = {*map(str, self.block)}
            first, last = (
                {x for x in " ".join(steps[i]).split() if x.isdigit()} <= data for i in (0, -1)
            )
            size, rest = divmod(len(steps) - first - last, self.rounds)
        if rest:
            raise ValueError("the rounds do not have the same number of time steps")
        cuts = [0, *(first + size * i for i in range(1, self.rounds)), len(steps)]
        return [sum(steps[a:b], []) for a, b in pairwise(cuts)]

    @cached_property
    def _bits(self) -> tuple[list[list[int]], list[list[int]]]:
        """The results of each detector, and of each logical value."""
        detectors: list[list[int]] = []
        logical: list[list[int]] = [[] for _ in range(self.k)]
        before = self.known
        for op in self._plain:
            if op.name == "DETECTOR":
                detectors.append(sorted(t.value + before for t in op.targets_copy()))
            elif op.name == "OBSERVABLE_INCLUDE":
                logical[int(op.gate_args_copy()[0])] += [
                    t.value + before for t in op.targets_copy()
                ]
            else:
                before += stim.Circuit(str(op)).num_measurements
        return detectors, logical

    @property
    def asked(self) -> list[list[int]]:
        """The detectors of the memory."""
        return self._bits[0]

    @property
    def logical(self) -> list[list[int]]:
        """The results of the data qubits in each logical operator."""
        return self._bits[1]

    @cached_property
    def seen(self) -> tuple[list[int], list[int], int]:
        """The checks that are known in the first round, those that the decoder gets in every round, and how many a round has."""
        m, n = len(self.block.code.checks), self.rounds
        first = [x[0] - self.known for x in self.asked if len(x) == 1]
        pairs = [[y - self.known for y in x] for x in self.asked if len(x) == 2]
        every = [a for a, b in pairs if a < m]
        last = len(self.checks)
        wanted = [[i] for i in first] + [
            [m * t + i, m * (t + 1) + i] for t in range(n - 1) for i in every
        ]
        found = [[y - self.known for y in x] for x in self.asked[: len(wanted)]]
        ends = [x[0] - self.known - m * (n - 1) for x in self.asked[len(wanted) :]]
        if found != wanted or ends != self.checks or len(_runs(every)) != 1:
            raise ValueError(
                "the decoder of this memory gets other bits than the changes of its checks"
            )
        assert last
        return first, every, m

    @property
    def texts(self) -> list[str]:
        """The memory: its preparation, a round and its last measurements, and that they fit together."""
        return [str(self.program.proof.lean)]

    needs = ("LogicalQ.CourseOnce",)
    same = (
        "-- part Fits",
        "/-- The time steps of the memory, one after the other, are its program. -/",
        "theorem fits_ : assertion.turnsFit = true := by decide +kernel",
        "-- part Course",
        "/-- What the memory does: its operations, and which results each output has -/",
        "def course := assertion.once",
        "theorem course_ : assertion.course = some course := Experiment.course_once fits_ (by decide +kernel)",
        "theorem right_ : assertion.rightOf course = true := by decide +kernel",
        "-- part Operations",
        "/-- The operations of the circuit are those of the memory. -/",
        "theorem operations_ : Experiment.fitsInLine (n := ‹n›) assertion.marks course.done (assertion.linesOf found.given) = true := by decide +kernel",
        "-- part Time",
        "/-- The time steps of the circuit are those of the memory. -/",
        "theorem time_ : (!assertion.rests || Experiment.timeInLine (n := ‹n›) course.done (assertion.linesOf found.given)) = true := by decide +kernel",
        "-- part Asked",
        "/-- The circuit is the one of the text. -/",
        "theorem is_the_text : assertion.same found.given = true := Experiment.same_once course_ right_ (by decide +kernel) operations_ time_",
        "/-- What the decoder reads, and the event -/",
        "theorem is_asked : assertion.asked = some (found.asked, found.operators) := (Experiment.asked_once course_).trans (by decide +kernel)",
    )
    right = "(Experiment.right_one rfl LogicalQ.Checked.begins LogicalQ.Checked.keeps LogicalQ.Checked.ends (by decide +kernel))"

    @property
    def title(self) -> str:
        """``Memory(3, 5)``: the program with its numbers."""
        numbers = ", ".join(map(str, self.program.numbers.values()))
        return f"{self.program.definition.name}({numbers})"

    @property
    def lean(self) -> dict[str, str]:
        """One call of the whole memory. Its outputs are L, s and e, and then there is c."""
        first, every, m = self.seen
        one = ".unequal (.is (.all 3)) (.is (.all 0))"
        a, more = every[0], len(every) - 1
        rows = [
            f'.all "i" {a} {b - a} fun i => .is (.part 1 i)'
            if a < b
            else f".one (.is (.part 1 {a}))"
            for a, b in _runs(first)
        ]
        if self.rounds > 2:
            rows.append(
                f'.each "r" 0 {self.rounds - 2} "i" {a} {more} fun r i => .xor (.is (.part 1 ({m} * r + i))) (.is (.part 1 ({m} * (r + 1) + i)))'
            )
        else:
            rows.append(
                f'.all "i" {a} {more} fun i => .xor (.is (.part 1 i)) (.is (.part 1 ({m} + i)))'
            )
        rows.append(f'.all "i" 0 {len(self.checks) - 1} fun i => .is (.part 2 i)')
        call = f'returns := [⟨"L", none⟩, ⟨"s", none⟩, ⟨"e", none⟩], calls := "{self.title}", takes := ["0"], program := .memory LogicalQ.Checked.memory {self.rounds}'
        return {
            "input": "[]",
            "event": self.each(
                one,
                f'.any "i" 0 {self.k - 1} fun i => .unequal (.is (.part 3 i)) (.is (.part 0 i))',
            ),
            "runs": f"[{{ calls := [{{ {call} }}] }}]",
            "reads": f'.rows "d" [{", ".join(rows)}]',
        }

    @property
    def event(self) -> str:  # type: ignore[override]
        """One of the answers is not the value that was measured."""
        return self.each("c ≠ L", f"∃ {over('i', range(self.k))}, c[i] ≠ L[i]")

    @property
    def says(self) -> list[str]:  # type: ignore[override]
        """The call, and what stands below it."""
        first, _, m = self.seen
        n, bar, all_ = self.rounds, self.bar, over("j", range(self.k))
        more = "" if first == self.checks else f" and S[i](q) = 1 | i ∈ {_set(first)}"
        at = f"i + {self.checks[0]}" if self.checks[0] else "i"
        many = self.each("one logical qubit", f"{self.k} logical qubits")
        prepared = self.each(f"{bar}(q) = 1", f"∀ {all_}, {bar}[j](q) = 1")
        measured = self.each(
            f"(−1)^L ≔ {bar}(q), measured at the end",
            f"(−1)^L[j] ≔ {bar}[j](q), measured at the end | {all_}",
        )
        return [
            f"L, s, e ← {self.title}(0)",
            f"  q : {self.block.code.name}, {many}, prepared with {prepared}{more}",
            f"  (−1)^s[r, i] ≔ S[i](q), measured in round r | {over('r', range(n))}, {over('i', range(m))}",
            f"  {measured}",
            f"  (−1)^e[i] ≔ (−1)^s[{n - 1}, {at}] · S[{at}](q), measured at the end | {over('i', range(len(self.checks)))}",
        ]

    @property
    def gets(self) -> list[str]:  # type: ignore[override]
        """The bits of d."""
        first, every, _ = self.seen
        those = over("i", every)
        sums = f"s[0, i] ⊕ s[1, i] | {those}"
        if self.rounds > 2:
            sums = f"s[r, i] ⊕ s[r + 1, i] | {over('r', range(self.rounds - 1))}, {those}"
        known = [f"s[0, i] | i ∈ {{{a}..{b}}}" if a < b else f"s[0, {a}]" for a, b in _runs(first)]
        last = f"e[i] | {over('i', range(len(self.checks)))}"
        return _commas("d ≔ ", [*known, sums, last]).split("\n")

    @property
    def flow(self) -> tuple[str, str]:  # type: ignore[override]
        """The call between what is known before and after it, and what an error changes."""
        after = self.each("L(T) = L", f"∀ {over('i', range(self.k))}, L(T)[i] = L[i]")
        about = self.each("whether c = L", "whether c[i] = L[i]")
        return (
            f"{{ any state }} L, s, e ← {self.title}(0) with errors T {{ d = ∂T, {after} }}",
            about,
        )
