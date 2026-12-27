"""The derivation of a specification, and the text in which Lean checks it."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace

from . import _algebra as algebra
from . import _compiled
from . import _many as many
from ._algebra import ANY, Assertion, Is, Not, Sum, Word
from ._certain import certain
from ._meaning import (
    Abort,
    Again,
    Block,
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
from ._statement import body, circuit, codes, condition, members, quoted, statement, word
from ._syntax import Flow

MOST_TRIES = 256
"""After a discarded branch, two assertions can be right. So many combinations are tried at most."""
FEW_TRIES = 16
"""The same if results are certain."""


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
        chosen: Whether something was free, because shots are discarded.
        certain: Whether the derivation is for the certain results only. All others never happen.
    """

    before: Word
    after: Assertion
    steps: tuple[Step, ...]
    wrong: str = ""
    place: Row | None = None
    used: int = 0
    chosen: bool = False
    certain: bool = False

    def start(self, made: Meaning) -> Word:
        """What the first line needs."""
        return self.before * made.group.product(self.used)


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


@dataclass(frozen=True)
class Fact:
    """A sum of results that always has the same value, and why."""

    sum: int
    value: bool
    why: Derivation


def facts(made: Meaning) -> list[Fact]:
    """What is certain about the results of the measurements."""
    words = [p for _, p in made.given]
    found = []
    for sum_, value in certain(len(made.qubits), words, commands(made.rows)):
        one = Word(2 * value)
        why = _derive(made, made.rows, one, Is(Word(), sum_), 1)
        if not why.wrong:
            found.append(Fact(sum_, value, why))
    return found


def _guard(made: Meaning, some: Iterable[Fact]) -> tuple[Row, ...]:
    """Lines at the end that discard what never happens."""
    end = size(commands(made.rows))
    return tuple(
        Fork(
            f"if {made.sum(f.sum)} = {1 - f.value}",
            Not(Sum(f.sum)) if f.value else Sum(f.sum),
            (Line("never", (Abort(),), end),),
            (),
            end,
            f"{made.sum(f.sum)} = {int(f.value)}",
        )
        for f in some
    )


def derive(
    made: Meaning, before: Word, after: Assertion, some: Callable[[], Iterable[Fact]] = tuple
) -> Derivation:
    """The derivation of before ↦ after. It uses the facts only if it is needed."""
    found = _derive(made, made.rows, before, after, MOST_TRIES)
    if not found.wrong or not all(before.commutes(p) for _, p in made.given):
        return found
    if not (guard := _guard(made, some())):
        return found
    return replace(_derive(made, (*made.rows, *guard), before, after, FEW_TRIES), certain=True)


def _derive(
    made: Meaning, rows: Sequence[Row], before: Word, after: Assertion, most: int
) -> Derivation:
    """Goes backwards through the lines, from what is wanted at the end."""
    choices, first = _Choices(), None
    tools = Tools(made.words, choices, (Is(before), after))
    for _ in range(most):
        found = _tried(made, rows, before, after, tools)
        if not found.wrong:
            return replace(found, chosen=found.chosen or first is not None)
        first = first or found
        if not choices.next():
            return first
    assert first
    if most < MOST_TRIES:
        return first
    return Derivation(
        before,
        after,
        first.steps,
        f"no derivation was found with {most} ways to use the discarded shots. The first one: "
        + first.wrong,
        first.place,
    )


def _tried(
    made: Meaning, rows: Sequence[Row], before: Word, after: Assertion, tools: Tools
) -> Derivation:
    failed: dict[str, Row] = {}
    steps, start = _steps(rows, after, tools, failed)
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
        if isinstance(row, Line):
            after = backwards(row.commands, row.first, after, tools)
            found.append(Step(after, row))
        else:
            sizes = [size(commands(r)) for r in (row.yes, row.no)]
            inner = []
            for branch, own in zip((row.yes, row.no), sizes):
                wanted = algebra.without(after, row.first + own, row.first + max(sizes))
                inner.append(_steps(branch, wanted, tools, failed))
            (yes, a), (no, b) = inner
            after = algebra.branch(row.condition, a, b)
            found.append(Step(after, row, yes, no))
        for reason in _reasons(after):
            failed.setdefault(reason, row)
    return tuple(reversed(found)), after


def _reasons(a: Assertion) -> Iterator[str]:
    if isinstance(a, algebra.Fail):
        yield a.reason
    elif isinstance(a, algebra.Cases):
        yield from _reasons(a.yes)
        yield from _reasons(a.no)


# As people read it


def shown(made: Meaning, d: Derivation, flow: str, case: str = "") -> str:
    """The lines ``{ assertion } command``."""
    title = flow + (f"   for {case}" if case else "")
    out = [title, "─" * max(40, len(title))]
    if (own := f"{made.words(d.before)} ↦ {made.shown(d.after)}") != flow:
        out.insert(1, f"that is {own}")
    if d.wrong and d.place is None:
        out.append(f"✗ {d.wrong}")
    if d.used:
        out += [f"{{ {made.words(d.before)} }}", f"    {_product(made, d.used)} = 1 for this input"]
    out += _lines(made, d.steps, d.after, d)
    out.append(f"{{ {made.shown(d.after)} }}")
    return "\n".join(out)


def _product(made: Meaning, used: int) -> str:
    """The checks of the input that are used, by name."""
    return "·".join(name for i, (name, _) in enumerate(made.given) if used >> i & 1)


def table(made: Meaning, checks: Sequence[Derivation]) -> str:
    """Why every check of the result has the value 1."""
    out = ["the checks of the result are 1", "─" * 40]
    width = max(len(name) for name, _ in made.wanted)
    for (name, _), d in zip(made.wanted, checks):
        why = f"comes from {_product(made, d.used)}" if d.used else "is prepared or measured"
        out.append(f"{name:<{width}}    {f'✗ {d.wrong}' if d.wrong else why}")
    return "\n".join(out)


def sure(made: Meaning, some: Sequence[Fact]) -> str:
    """Which results are certain, and why."""
    out = ["these results are certain, so all others never happen", "─" * 53]
    names = [f"{made.sum(f.sum)} = {int(f.value)}" for f in some]
    width = max(map(len, names))
    for name, f in zip(names, some):
        why = f"{_product(made, f.why.used)} = 1" if f.why.used else "it follows from the steps"
        out.append(f"{name:<{width}}    {why}")
    return "\n".join(out)


def _lines(made: Meaning, steps: Sequence[Step], after: Assertion, d: Derivation) -> list[str]:
    out: list[str] = []
    width = max((len(s.row.text) for s in steps if isinstance(s.row, Line)), default=0)
    start = 0
    for i, s in enumerate(steps):
        if isinstance(s.row, Fork) and s.row.never:
            sure = [t.row.never for t in steps[i:] if isinstance(t.row, Fork)]
            return [
                *out[start:],
                f"{{ {made.shown(s.before)} }}",
                f"    {', '.join(sure)}    certain",
            ]
        if d.place is s.row:
            start = len(out)
        later = steps[i + 1].before if i + 1 < len(steps) else after
        failed = d.place is s.row and not s.yes and not s.no
        out.append("{ ? }" if list(_reasons(s.before)) else f"{{ {made.shown(s.before)} }}")
        if isinstance(s.row, Line):
            why = f"✗ {d.wrong}" if failed else reason(made, s, later)
            out.append(f"    {s.row.text:<{width}}    {why}".rstrip())
            continue
        for k, (title, branch) in enumerate(((s.row.text, s.yes), ("else", s.no))):
            if k and not branch:
                break
            out.append(f"    {title} {{")
            out += [f"        {t}" for t in _lines(made, branch, later, d)]
            out.append("    }")
    return out[start:]


def reason(made: Meaning, s: Step, after: Assertion) -> str:
    """In a few words: why the line is right."""
    body = s.row.commands if isinstance(s.row, Line) else ()
    if after == ANY or s.before == ANY or not body:
        return ""
    kinds = {type(c) for c in body}
    if isinstance(s.row, Line) and s.row.called:
        return ""
    if kinds == {Again}:
        return "the specification itself, for the number before"
    if s.before == after:
        return "commutes" if Measure in kinds or Pauli in kinds else ""
    if isinstance(body[0], Measure) and isinstance(s.before, Is) and isinstance(after, Is):
        first = body[0].word
        return f"{made.words(first)} = {made.signed(Word(), 1 << s.row.first)}"
    if isinstance(body[0], Prepare) and kinds <= {Prepare, Gate, Pauli} and body[1:] == body[1:2]:
        name = s.row.text.split(" ← ")
        return f"{name[0]} is new" if len(name) == 2 else ""
    if isinstance(body[0], Pauli) and body[0].condition != algebra.TRUE:
        return f"anticommutes with {made.words(body[0].word)}"
    return ""


# As Lean reads it


def assertion(a: Assertion, n: int) -> str:
    if isinstance(a, Is):
        return f"(.is {word(a.word, n)} 0b{a.sign:b})"
    if isinstance(a, algebra.Cases):
        return f"(.cases 0b{a.of:b} {assertion(a.yes, n)} {assertion(a.no, n)})"
    return ".any" if a == ANY else ".fail"


def lines(made: Meaning, steps: Sequence[Step], first: int) -> str:
    """The lines of a derivation in Lean. Above each one stands what people read."""
    n, out = len(made.qubits), list[str]()
    for s in steps:
        out.append(f"  -- {{ {made.shown(s.before)} }}  {s.row.text}")
        if isinstance(s.row, Line):
            out.append(f"  .line {assertion(s.before, n)} ({body(s.row.commands, first, n)}) <|")
        else:
            yes, no = lines(made, s.yes, first), lines(made, s.no, first)
            holds = condition(s.row.condition, None if s.row.never else first)
            out.append(f"  .cases {assertion(s.before, n)} {holds} (\n{yes}) (\n{no}) <|")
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
            "  exact Turn.meets _ _ _ _ rfl (by decide +kernel) (by decide +kernel) (by decide +kernel) k",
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
    rows = ",\n  ".join(word(p, n) for _, p in row)
    return f"def {name} : List (Word {n}) := " + (f"[\n  {rows}]" if rows else "[]")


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


def lean(
    made: Meaning,
    flows: Sequence[Flow],
    derivations: Sequence[Derivation],
    checks: Sequence[Derivation],
    title: str,
    some: Sequence[Fact] = (),
) -> str:
    """The file that Lean checks: the program, its specification, and a theorem for each flow and each check of the result."""
    n = len(made.qubits)
    every, together = [*checks, *derivations], None
    if len(commands(made.rows)) * len(every) >= many.MANY_STEPS and not some:
        together = many.together(made, [d.before for d in every], [d.after for d in every])
    results = _compiled.names(made)
    circuit_lines = str(_compiled.compiled("", made, "").program).splitlines()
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
        f"#guard circuit.reads [{', '.join(f'({i}, {quoted(name)})' for i, name in results.items())}] [",
        ",\n".join(f"  {quoted(line)}" for line in circuit_lines) + "]",
        *statement(made, flows),
        "",
        "/-- Checks of the blocks at the beginning. All others are products of these. -/",
        _words("given", made.given, n),
    ]
    if together:
        return "\n".join([*out, *_wanted(made), *many.proof(made, together, _products(made))])

    def on(d: Derivation, proof: str) -> str:
        """`proof` is right for what the first line needs, and that is `before` times some checks."""
        start = word(d.start(made), n)
        return f"Meets.on (A' := {start}) ({proof}) 0b{d.used:b} (by decide +kernel)"

    if some:
        rows = ", ".join(f"(0b{f.sum:b}, {str(f.value).lower()})" for f in some)
        proofs = [on(f.why, "Meets.whole (by decide +kernel)") for f in some]
        out += [
            "",
            "/-- Sums of results that are certain. -/",
            f"def certain : List (ℕ × Bool) := [{rows}]",
            "theorem known : ∀ f ∈ certain, On given circuit (Word.one.sg f.2) (.is .one f.1) :=",
            f"  {members(proofs)}",
        ]

    def proved(name: str, d: Derivation, ends: str, short: bool) -> list[str]:
        """A theorem for one flow."""
        own = "(by decide +kernel)"
        about = ["", f"/-- {made.words(d.before)} ↦ {made.shown(d.after)} -/"]
        proof, head = f"Meets.whole {own}", list[str]()
        if not short or d.chosen or d.certain:
            head = ["", f"def {name}_lines : Derivation {n} :=\n{lines(made, d.steps, 0)}"]
            proof = f"{name}_lines.meets _ _ {own} {own} {own}"
        proof = on(d, proof)
        if d.certain:
            proof = f"On.certain certain known {own} {own}\n    ({proof})"
        return [*head, *about, f"theorem {name} : On given circuit {ends} :=", f"  {proof}"]

    for k, d in enumerate(checks, 1):
        out += proved(f"check{k}", d, f".one {assertion(d.after, n)}", True)
    for k, d in enumerate(derivations, 1):
        ends = f"(program.before line{k}) (program.after line{k})"
        out += proved(f"flow{k}", d, ends, False)
    proofs = [f"check{k + 1}" for k in range(len(checks))]
    return "\n".join([*out, *_together(made, proofs, [f"flow{k + 1}" for k in range(len(flows))])])
