"""The derivation of a specification, and the text in which Lean checks it."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias

from . import _algebra as algebra
from . import _compiled
from . import _many as many
from ._algebra import ANY, Assertion, Condition, Group, Is, Not, Sum, When, Word
from ._certain import certain
from ._course import Counterexample, search
from ._meaning import (
    Abort,
    Block,
    Command,
    Decide,
    Fork,
    Gate,
    Line,
    Meaning,
    Measure,
    Pauli,
    Prepare,
    Row,
    Tools,
    backwards,
    commands,
    size,
    turned,
)
from ._statement import body, circuit, codes, column, condition, members, quoted, statement, word
from ._syntax import Flow

MOST_TRIES = 256
"""After a discarded branch, two assertions can be right. So many combinations are tried at most."""
FEW_TRIES = 16
"""The same if there are cases."""
MOST_CASES = 32
"""A proof with more cases is given up."""
MOST_WORK = 2000
"""So many derivations are tried to find the cases."""


@dataclass(frozen=True)
class Step:
    """A line of a derivation: what holds before it."""

    before: Assertion
    row: Row
    yes: tuple[Step, ...] = ()
    no: tuple[Step, ...] = ()


@dataclass(frozen=True)
class Derivation:
    """`before` ↦ `after`, line by line.

    Attributes:
        steps: The lines, each with what holds before it.
        after: What holds at the end.
        wrong: Why there is no derivation, or "".
        place: The line that cannot be right, if it is one line.
        used: Which checks of the input are used: `before` times these checks is what the first line needs.
        chosen: Whether something was free, because nothing has to hold for some results.
        when: It is only about the results for which these sums have these values.
        stopped: How far a proof with cases was looked for, if the search was given up.
    """

    before: Word
    after: Assertion
    steps: tuple[Step, ...]
    wrong: str = ""
    place: Row | None = None
    used: int = 0
    chosen: bool = False
    when: When = ()
    stopped: str = ""

    def start(self, made: Meaning) -> Word:
        """What the first line needs."""
        return self.before * made.group.product(self.used)

    @property
    def end(self) -> Assertion:
        """What the last line gives."""
        return algebra.within(self.after, self.when)


@dataclass(frozen=True)
class Never:
    """These results never happen: the sum `of` has always this value, at least if ``why.when`` holds."""

    of: int
    value: bool
    why: Derivation
    wrong = ""


@dataclass(frozen=True)
class Split:
    """One proof for the results whose sum `of` is 1, and one for all others."""

    of: int
    yes: Tree
    no: Tree
    wrong = ""


Tree: TypeAlias = Derivation | Never | Split


def leaves(tree: Tree, when: When = ()) -> Iterator[tuple[When, Derivation | Never]]:
    """All cases: the values of the sums, and the proof."""
    if isinstance(tree, Split):
        yield from leaves(tree.yes, ((tree.of, True), *when))
        yield from leaves(tree.no, ((tree.of, False), *when))
    else:
        yield when, tree


class _Choices:
    """All sequences of answers, one after the other. The first one is always no."""

    def __init__(self) -> None:
        self.answers: list[bool] = []
        self.at = 0

    def __call__(self) -> bool:
        if self.at == len(self.answers):
            self.answers.append(False)
        self.at += 1
        return self.answers[self.at - 1]

    def next(self) -> bool:
        """Goes to the next sequence. Whether there is one."""
        del self.answers[self.at :]
        while self.answers and self.answers[-1]:
            self.answers.pop()
        if self.answers:
            self.answers[-1] = True
        self.at = 0
        return bool(self.answers)


def facts(made: Meaning) -> list[Never]:
    """Which sums of results always have the same value."""
    words = [p for _, p in made.given]
    found = (
        _certain(made, sum_, value, (), 1)
        for sum_, value in certain(len(made.qubits), words, commands(made.rows))
    )
    return [f for f in found if f]


def _certain(made: Meaning, of: int, value: bool, when: When, most: int) -> Never | None:
    """The proof that this sum always has this value, if `when` holds."""
    why = _derive(made, Word(2 * value), Is(Word(), of), most, when)
    return None if why.wrong else Never(of, value, why)


def derive(
    made: Meaning, before: Word, after: Assertion, some: Callable[[], list[Never]] | None = None
) -> Tree:
    """The derivation of before ↦ after. Without the certain sums `some`, it has no cases."""
    first = _derive(made, before, after, MOST_TRIES)
    if not first.wrong:
        return first
    again = _derive(made, before, after, MOST_TRIES, strict=True)
    if not again.wrong:
        return again
    if some is None or isinstance(search(made, before, after), Counterexample):
        return first
    cases = _Cases(made, before, after)
    return cases.found(some()) or replace(first, stopped=cases.stopped)


class _Cases:
    """Looks for a proof of a flow with cases: as few as possible, and a proof that these results never happen is
    better than a derivation.
    """

    def __init__(self, made: Meaning, before: Word, after: Assertion) -> None:
        self.made, self.before, self.after = made, before, after
        self.left, self.cases = MOST_WORK, MOST_CASES
        single = [1 << i for i in range(size(commands(made.rows)))]
        self.sums = list(dict.fromkeys([*_sums(commands(made.rows)), *single]))

    def found(self, some: Sequence[Never]) -> Tree | None:
        """The proof. `some` are sums that always have the same value."""
        when = tuple((f.of, f.value) for f in some)
        tree: Tree | None = self.lines(when)
        if tree is None:
            return self.split(())
        for case in when:  # which ones are not needed?
            fewer = tuple(w for w in when if w != case)
            if self.left > 0 and (shorter := self.lines(fewer)):
                when, tree = fewer, shorter
        for f in reversed(some):
            if (f.of, f.value) in when:
                tree = Split(f.of, tree, f) if f.value else Split(f.of, f, tree)
        return tree

    @property
    def stopped(self) -> str:
        if self.cases <= 0:
            return f"the search was given up: a proof needs more than {MOST_CASES} cases"
        return "the search for its cases took too long, and was given up" if self.left <= 0 else ""

    def lines(self, when: When) -> Derivation | None:
        self.left -= 1
        d = _derive(self.made, self.before, self.after, FEW_TRIES, when, strict=True)
        return None if d.wrong else d

    def case(self, when: When) -> Derivation | Never | None:
        """The proof for these results in one part."""
        if found := self.lines(when):
            return found
        for of, value in when:  # is this one certain, if all others are known?
            self.left -= 1
            rest = tuple(w for w in when if w != (of, value))
            if never := _certain(self.made, of, not value, rest, FEW_TRIES):
                return never
        return None

    def split(self, when: When) -> Tree | None:
        """The proof for these results in two parts, and so on."""
        self.cases -= 1
        best: tuple[int, int, list[Tree | None]] | None = None
        known = Group(0, [Word(z=of) for of, _ in when])
        for of in self.sums:
            if self.left <= 0 or self.cases <= 0:
                return None
            if known.copy().add(Word(z=of)) is not None:  # its value is known
                continue
            both: list[Tree | None] = [self.case(((of, v), *when)) for v in (True, False)]
            done = sum(part is not None for part in both)
            if best is None or done > best[0]:
                best = done, of, both
            if done == 2:
                break
        if best is None:
            return None
        _, of, both = best
        parts = [t or self.split(((of, v), *when)) for t, v in zip(both, (True, False))]
        yes, no = parts
        return Split(of, yes, no) if yes and no else None


def _sums(body: Iterable[Command]) -> Iterator[int]:
    """The sums in the conditions."""

    def inside(e: Condition) -> Iterator[int]:
        if isinstance(e, Sum):
            yield from [e.of] * bool(e.of)
        elif isinstance(e, Not):
            yield from inside(e.of)
        else:
            yield from (*inside(e.left), *inside(e.right))

    for c in body:
        if isinstance(c, (Pauli, Decide)):
            yield from inside(c.condition)
        if isinstance(c, Decide):
            yield from _sums((*c.yes, *c.no))


def _derive(
    made: Meaning,
    before: Word,
    after: Assertion,
    most: int,
    when: When = (),
    strict: bool = False,
) -> Derivation:
    """Goes backwards through the lines, from what is wanted at the end."""
    choices, first = _Choices(), None
    tools = Tools(made.words, choices, (Is(before), after), strict)
    for _ in range(most):
        found = replace(_tried(made, before, after, tools, when), when=when)
        if not found.wrong:
            return replace(found, chosen=found.chosen or first is not None)
        first = first or found
        if not choices.next():
            return first
    assert first
    if most < MOST_TRIES:
        return first
    return replace(
        first,
        wrong=f"no derivation was found with {most} ways to use the discarded shots. The first one: "
        + first.wrong,
    )


def _tried(made: Meaning, before: Word, after: Assertion, tools: Tools, when: When) -> Derivation:
    failed: dict[str, Row] = {}
    steps, start = _steps(made.rows, algebra.within(after, when), tools, failed)
    if failed:  # also if it is in a branch that is never taken: every line has to be right
        why, row = next(iter(failed.items()))
        return Derivation(before, after, steps, why, row)
    used = 0
    if start != ANY:
        good = isinstance(start, Is) and not start.sign
        found = made.group.find(before * start.word) if good and isinstance(start, Is) else None
        if found is None:
            needs = f"it needs {made.shown(start)}"
            if (
                before == Word()
                and isinstance(start, Is)
                and good
                and made.group.find(-start.word) is not None
            ):
                return Derivation(before, after, steps, "the other sign is certain")
            if before == Word():
                why = f"{needs} = 1 at the beginning, and nothing says so"
            else:
                why = f"{needs} at the beginning, and the specification has {made.words(before)}"
                why += ", also up to checks of the input" if made.given else ""
            return Derivation(before, after, steps, why)
        used = found
    if steps:
        own = Is(before * made.group.product(used))
        steps = (Step(own, steps[0].row, steps[0].yes, steps[0].no), *steps[1:])
    return Derivation(before, after, steps, used=used, chosen=start == ANY)


def _steps(
    rows: Sequence[Row], after: Assertion, tools: Tools, failed: dict[str, Row]
) -> tuple[tuple[Step, ...], Assertion]:
    found: list[Step] = []
    for row in reversed(rows):
        if isinstance(row, Line) and _passes(row, after):
            found.append(Step(after, row))
            continue
        if isinstance(row, Line):
            # H-meas can use a discarded shot in two ways, H-seq and H-init only in the first one
            alone = len(row.commands) == 1 and isinstance(row.commands[0], Measure)
            own_tools = tools if alone else replace(tools, choice=lambda: False)
            after = backwards(row.commands, row.first, after, own_tools)
            found.append(Step(after, row))
        else:
            sizes = [size(commands(r)) for r in (row.yes, row.no)]
            inner = []
            conditions = row.condition, algebra.negated(row.condition)
            for branch, own, taken in zip((row.yes, row.no), sizes, conditions):
                wanted = algebra.taken(taken, after, tools.strict)
                wanted = algebra.without(wanted, row.first + own, row.first + max(sizes))
                inner.append(_steps(branch, wanted, tools, failed))
            (yes, a), (no, b) = inner
            after = algebra.branch(row.condition, a, b)
            found.append(Step(after, row, yes, no))
        for reason in _reasons(after):
            failed.setdefault(reason, row)
    return tuple(reversed(found)), after


def _passes(row: Line, after: Assertion) -> bool:
    """Whether the line has nothing to do with this operator and its sign, so that both are the same before it."""
    return isinstance(after, Is) and not (
        row.qubits & after.word.qubits or row.results & after.sign
    )


def _reasons(a: Assertion) -> Iterator[str]:
    if isinstance(a, algebra.Fail):
        yield a.reason
    elif isinstance(a, algebra.Cases):
        yield from _reasons(a.yes)
        yield from _reasons(a.no)


# As people read it


# As Lean reads it


def _when(made: Meaning, when: When) -> str:
    return ", ".join(f"{made.sum(of)} = {int(value)}" for of, value in reversed(when))


def assertion(a: Assertion, n: int) -> str:
    if isinstance(a, Is):
        return f"(.is {word(a.word, n)} 0b{a.sign:b})"
    if isinstance(a, algebra.Cases):
        return f"(.cases 0b{a.of:b} {assertion(a.yes, n)} {assertion(a.no, n)})"
    return ".any" if a == ANY else ".fail"


def _rule(commands: Sequence[Command], first: int, n: int) -> tuple[str, ...]:
    """The name of the rule for a line, and what it is about."""
    if len(commands) == 1:
        c = commands[0]
        if isinstance(c, Prepare):
            return "H_init", str(c.qubit)
        if isinstance(c, Measure):
            return "H_meas", word(c.word, n)
        if isinstance(c, Pauli) and c.condition != algebra.TRUE:
            return "H_pauli", condition(c.condition, first), word(c.word, n)
        if isinstance(c, Abort):
            return ("H_abort",)
    if not commands:
        return ("H_skip",)
    gates = all(
        isinstance(c, Gate) or isinstance(c, Pauli) and c.condition == algebra.TRUE
        for c in commands
    )
    return "H_gate" if gates else "H_seq", f"({body(commands, first, n)})"


def lines(made: Meaning, steps: Sequence[Step], first: int) -> str:
    """The lines of a derivation in Lean. Above each one stands what people read."""
    n, out = len(made.qubits), list[str]()
    for s in steps:
        out.append(f"  -- {{ {made.shown(s.before)} }}  {s.row.text}")
        if isinstance(s.row, Line):
            rule, *parts = _rule(s.row.commands, first, n)
        else:
            yes, no = lines(made, s.yes, first), lines(made, s.no, first)
            rule, *parts = "H_if", condition(s.row.condition, first), f"(\n{yes})", f"(\n{no})"
        out.append(f"  {' '.join([rule, assertion(s.before, n), *parts])} <|")
        first += size(commands([s.row]))
    return "\n".join([*out, "  .done"])


def recursive(
    cases: Sequence[Meaning],
    flows: Sequence[Flow],
    derivations: Sequence[Sequence[Derivation]],
    title: str,
) -> str:
    """The file that Lean checks for a program that calls itself: a proof for every number."""
    zero, more = cases
    n = len(zero.qubits)
    first, holds, inner, rest = turned(more.rows, more.rows[-1])
    start = size(commands(first))
    e = condition(holds, start)
    out = [
        "import LogicalQ.Loop",
        "import LogicalQ.Block",
        "import LogicalQ.Text",
        "namespace LogicalQ.Checked",
        "open Circuit",
        f"/-! {title} -/",
        *codes(zero),
        "",
        f"def circuit : ℕ → Circuit {n}",
        f"  | 0 => {circuit(zero.rows, 0, n)}",
        f"  | k + 1 => ({circuit(first, 0, n)}) ;;",
        f"  .ite {e} (({circuit(inner, start, n)}) ;; circuit k) ({circuit(rest, start, n)})",
        *statement(zero, flows, every=True),
        "",
        _words("given", (), n),
    ]
    for k, (base, turn) in enumerate(derivations, 1):
        last = turn.steps[-1]
        with_, without = tuple[Step, ...](), tuple[Step, ...]()
        if isinstance(last.row, Fork):
            with_, without = (
                (last.yes, last.no) if last.row.condition == holds else (last.no, last.yes)
            )
        middle = assertion(last.before, n)
        out += [
            "",
            f"def base{k} : Derivation {n} :=\n{lines(zero, base.steps, 0)}",
            f"def turn{k} : Turn {n} where",
            f"  first :=\n{lines(more, turn.steps[:-1], 0)}",
            f"  -- {{ {more.shown(last.before)} }}  {last.row.text}",
            f"  middle := {middle}",
            f"  e := {e}",
            f"  more :=\n{lines(more, with_[:-1], start)}",
            f"  rest :=\n{lines(more, without, start)}",
            f"theorem same{k} : ∀ k, circuit k = Turn.again base{k}.circuit turn{k} k",
            "  | 0 => rfl",
            f"  | k + 1 => by rw [circuit, same{k} k]; rfl",
            f"/-- {zero.words(base.before)} ↦ {zero.shown(base.after)} -/",
            f"theorem flow{k} (k : ℕ) : Meets (circuit k) {word(base.before, n)} {assertion(base.after, n)} := by",
            f"  rw [same{k}]",
            "  exact H_rec _ _ _ _ rfl (by decide +kernel) (by decide +kernel) (by decide +kernel) k",
        ]
    # the flows of the lines, and then those of the checks of the result
    some = "(program 0)"
    proofs = [
        f"(flow{k} k).every (p := program k) (f := line{k}) (by decide +kernel : {some}.before line{k} = _)\n"
        f"      (by decide +kernel : (line{k}.2.cond {some}.outputs).own 0 = true) (by decide +kernel :\n"
        f"        (line{k}.2.word {some}.outputs).sg ((line{k}.2.cond {some}.outputs).at []) = _)"
        for k in range(1, len(flows) + 1)
    ]
    proofs += [f"(flow{k} k).free" for k in range(len(flows) + 1, len(derivations) + 1)]
    return "\n".join(
        [*out, *_together(zero, proofs[len(flows) :], proofs[: len(flows)], every=True)]
    )


def _words(name: str, row: Iterable[tuple[str, Word]], n: int) -> str:
    return f"def {name} : List (Word {n}) := {column(word(p, n) for _, p in row)}"


def _wanted(made: Meaning) -> list[str]:
    return [
        "",
        "/-- Checks of the blocks at the end. All others are products of these. -/",
        _words("wanted", made.wanted, len(made.qubits)),
    ]


def _products(made: Meaning) -> list[int]:
    """Every check of the blocks at the end as a product of those in `made.wanted`."""
    products, before = list[int](), 0
    for block in (v for v in made.outputs.values() if isinstance(v, Block)):
        code = block.code
        some = iter(code.products)
        products += [
            (1 << code.free.index(i) if i in code.free else next(some)) << before
            for i in range(len(code.checks))
        ]
        before += len(code.free)
    return products


def _together(
    made: Meaning, checks: Sequence[str], flows: Sequence[str], every: bool = False
) -> list[str]:
    """The theorem about the program, from the proofs of its parts. With `every` for every number k."""
    products = _products(made)
    parts = [members(proofs) for proofs in (checks, flows)]
    own = "(by decide +kernel)"
    given, applied, first, last = "", "program", own, own
    if every:  # the names are the same for all numbers
        given, applied, first = " (k : ℕ)", "(program k)", "(List.nil_sublist _)"
        last = "(by decide +kernel : checks (program 0).outputs = _)"
    return [
        *_wanted(made),
        "",
        "/-- **The program meets its specification.** -/",
        f"theorem meets{given} : {applied}.Meets spec :=",
        f"  Program.meets (S := given) (W := wanted) (products := {products}) {first} {last}",
        f"    ({parts[0]})",
        f"    ({parts[1]})",
        "",
        "#print axioms meets",
        "end LogicalQ.Checked",
        "",
    ]


def used(trees: Iterable[Tree]) -> list[Never]:
    """What is certain about the results, as far as these proofs use it."""
    return list(dict.fromkeys(c for t in trees for _, c in leaves(t) if isinstance(c, Never)))


def _ends(tree: Tree) -> tuple[Word, Assertion]:
    """The two sides of a line, which are the same in each case of its proof."""
    d = next(d for _, d in leaves(tree) if isinstance(d, Derivation))
    return d.before, d.after


def lean(
    made: Meaning,
    flows: Sequence[Flow],
    derivations: Sequence[Tree],
    checks: Sequence[Tree],
    title: str,
) -> str:
    """The file that Lean checks: the program, its specification, and a theorem for each flow and each check of the result."""
    n = len(made.qubits)
    ends, together = [_ends(tree) for tree in (*checks, *derivations)], None
    if len(commands(made.rows)) * len(ends) >= many.MANY_STEPS:
        together = many.together(made, ends)
    results = _compiled.names(made)
    circuit_lines = _compiled.without_time(made)
    out = [
        "import LogicalQ.Many" if together else "import LogicalQ.Block",
        "import LogicalQ.Text",
        "namespace LogicalQ.Checked",
        "open Circuit",
        *(["open scoped LogicalQ.Many"] if together else []),
        f"/-! {title} -/",
        *codes(made),
        "",
        *many.pieces("circuit", f"Circuit {n}", circuit(made.rows, 0, n), ";;"),
        "",
        "-- This circuit is the one that people get.",
        f"#guard circuit.reads [{', '.join(f'({i}, {quoted(name)})' for i, name in results.items())}] "
        + column(map(quoted, circuit_lines)),
        *statement(made, flows),
        "",
        "/-- Checks of the blocks at the beginning. All others are products of these. -/",
        _words("given", made.given, n),
    ]
    if together:
        return "\n".join([*out, *_wanted(made), *many.proof(made, together, _products(made))])

    own, some = "(by decide +kernel)", used([*derivations, *checks])

    def by(d: Derivation, name: str, short: bool) -> str:
        """The proof of one case. If it needs its lines, they are written down before."""
        start = f"(A' := {word(d.start(made), n)}) 0b{d.used:b} {own} {own}"
        if short and not d.chosen:
            return f"H_short {start}"
        out.extend(["", f"def {name} : Derivation {n} :=\n{lines(made, d.steps, 0)}"])
        return f"H_lines {name} {start}"

    def proof(tree: Tree, name: str, short: bool, deep: str = "  ") -> str:
        """The proof of a flow, with its cases."""
        if isinstance(tree, Never):
            return f"H_never certain{some.index(tree) + 1} {own} {own} {own}"
        if isinstance(tree, Derivation):
            return by(tree, name, short)
        numbered = isinstance(tree.yes, Never) or isinstance(tree.no, Never)
        names = (name, name) if numbered else (f"{name}_1", f"{name}_0")
        yes, no = (proof(t, own, short, deep + "  ") for t, own in zip((tree.yes, tree.no), names))
        return f"H_cases 0b{tree.of:b}\n{deep}  ({yes})\n{deep}  ({no})"

    for k, f in enumerate(some, 1):
        when = ", ".join(f"(0b{of:b}, {str(v).lower()})" for of, v in f.why.when)
        term = by(f.why, f"certain{k}_lines", True)
        about = _when(made, ((f.of, f.value),)) + (f" if {_when(made, f.why.when)}" * bool(when))
        out += ["", f"/-- Certain: {about} -/", f"theorem certain{k} :"]
        out += [
            f"    OnIf given circuit [{when}] (Word.one.sg {str(f.value).lower()}) (.is .one 0b{f.of:b}) :="
        ]
        out += [f"  {term}"]

    def proved(name: str, tree: Tree, ends: str, short: bool) -> None:
        """A theorem for one flow."""
        before, after = _ends(tree)
        term = proof(tree, f"{name}_lines", short)
        out.extend(["", f"/-- {made.words(before)} ↦ {made.shown(after)} -/"])
        out.extend([f"theorem {name} : On given circuit {ends} :=", f"  .all <| {term}"])

    for k, d in enumerate(checks, 1):
        proved(f"check{k}", d, f".one {assertion(_ends(d)[1], n)}", True)
    for k, d in enumerate(derivations, 1):
        proved(f"flow{k}", d, f"(program.before line{k}) (program.after line{k})", False)
    proofs = [f"check{k + 1}" for k in range(len(checks))]
    return "\n".join([*out, *_together(made, proofs, [f"flow{k + 1}" for k in range(len(flows))])])
