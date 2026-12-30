"""The diagram of a statement about a rate, from the text that Lean has compared.

Every form of theorem prints its statement in the same way, so one reader is enough for all of them:

    theorem Memory33Z (p : ℝ)                             the name
    p = 1/1000                                            the range
    { any state }                                         what holds at the beginning
    { 3.521261·10⁻⁴ ≤ ℙ[ c ≠ L ] ≤ 3.521263·10⁻⁴ }        what is proved
    L, s, e ← Memory(3, 3, 2)(0)                          a program, and in the lines below it what its results mean
    OneTenth(p)                                           its noise, which can also stand behind it: (q, s ← Checks(q)) ∥ Flip(p)
    d ≔ s[0, i] | i ∈ {4..7}, …                           what is computed from the results
    c ← D(d), for Blossom and every other decoder D with  the decoder, and its promise in the lines below it

A program can have its own text below it, with ``if``, or with ``repeat`` and ``until``. Then the diagram has the same frames.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from ._links import register
from ._model import Cut, Flow, Frame, Item, Mark, Op, Picture, Wire, state

LONG = 44
"""A formula with more letters gets a name in the picture, and the text has all of it."""
_NAMES = r"[^\W\d]\w*(?:\[[^\]]*\])?"
_RUN = re.compile(
    r"(?:for (?P<over>[^{]+\{[^}]*\}) \{ )?\(?(?P<out>[^←()]+) ← (?P<call>[^\W\d]\w*(?:\(.*?\))*?)(?:\) ∥ (?P<noise>[^}]+?))?(?: \})?$"
)
_DECODER = re.compile(
    r"(?P<answer>\w+) ← (?P<call>D\((?P<reads>.*?)\)), for (?P<who>.*?)(?: with)?$"
)
_KEPT = re.compile(r"only the shots with (.+?) count")


@dataclass
class Step:
    """One line of the text, and the lines below it that belong to it."""

    line: str
    more: list[str] = field(default_factory=list)

    @property
    def says(self) -> str:
        return "\n".join([self.line, *self.more[:14], *["…"] * (len(self.more) > 14)])


@dataclass
class Statement:
    """A statement in its parts, as they stand in the text."""

    name: str = ""
    head: str = ""
    range: list[str] = field(default_factory=list)
    given: str = ""
    claims: list[str] = field(default_factory=list)
    where: list[tuple[str, str]] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    text: list[str] = field(default_factory=list)

    @property
    def types(self) -> dict[str, str]:
        """The blocks of codes, and what they are: ``{"q": "Color(3)"}``."""
        found = dict(re.findall(r"(\w+) : ([A-Z]\w*(?:\([^)]*\))?)", self.given))
        for part in (x for step in self.steps for x in step.more):
            if hit := re.match(r"(\w+) : ([A-Z]\w*(?:\([^)]*\))?), ", part):
                found.setdefault(hit[1], hit[2])
        return found

    @property
    def heads(self) -> list[str]:
        """The programs that it names."""
        hits = (_RUN.match(step.line) for step in self.steps if not _DECODER.match(step.line))
        return [hit["call"].partition("(")[0] for hit in hits if hit]

    @property
    def named(self) -> str:
        """The decoder that it names, such as ``Blossom``, or "" if there is none."""
        for step in self.steps:
            if (hit := _DECODER.match(step.line)) and (
                own := re.match(r"([A-Z]\w*) and", hit["who"])
            ):
                return own[1]
        return ""


def read(text: str) -> list[Statement]:
    """The statements in a text: some files have more than one."""
    found, part = list[Statement](), ""
    for line in text.splitlines():
        if line.startswith("theorem ") or not found:
            found.append(Statement())
            found[-1].head, part = line, "range"
            found[-1].name = line.removeprefix("theorem ").partition(" ")[0]
            found[-1].text.append(line)
            continue
        now = found[-1]
        now.text.append(line)
        if part in ("given", "claims"):  # an assertion in several lines
            said = f"{now.given if part == 'given' else now.claims[-1]} {line.strip()}"
            if part == "given":
                now.given = said
            else:
                now.claims[-1] = said
            part = part if said.count("{") > said.count("}") else f"after {part}"
        elif line.startswith("{"):
            closed = line.count("{") == line.count("}")
            if part == "range":
                now.given, part = line, "after given" if closed else "given"
            else:
                now.claims.append(line)
                part = "after claims" if closed else "claims"
        elif part == "range":
            now.range.append(line.strip())
        elif line.startswith(" ") and not now.steps:
            name, _, of = line.strip().partition(" ≔ " if " ≔ " in line else " = ")
            now.where.append((name, of))
        elif line.startswith(" "):
            now.steps[-1].more.append(line[2:])
        elif line:
            now.steps.append(Step(line))
    for one in found:
        one.given = _inside(one.given)
        one.claims = [x for claim in one.claims for x in _divided(_inside(claim))]
        while one.text and not one.text[-1]:
            one.text.pop()
    return found


def _inside(said: str) -> str:
    return re.sub(r"^\{ ?| ?\}$", "", said).strip()


def _divided(said: str) -> list[str]:
    """The claims between commas, each of them about one ℙ or 𝔼."""
    out, deep, now = list[str](), 0, ""
    for part in re.split(r"(, )", said):
        if part.startswith("if ") and not now and out:  # belongs to the claim before it
            out[-1] += f", {part}"
            continue
        if part == ", " and not deep and re.search(r"[ℙ𝔼]\[", now):
            out.append(now)
            now = ""
            continue
        now += part
        deep += sum(map(part.count, "([{")) - sum(map(part.count, ")]}"))
    return [*out, now] if now else out


@dataclass(frozen=True)
class Claim:
    """``low ≤ what ≤ high``, or ``what = low``. An end that the claim doesn't have is ""."""

    what: str
    low: str
    high: str
    when: str = ""
    """For which numbers of rounds it holds, such as ``n ≥ 3``."""

    @property
    def exact(self) -> bool:
        return self.low == self.high


def claim(said: str) -> Claim | None:
    """The two ends of a claim, as they are printed."""
    hit = re.search(r"[ℙ𝔼]\[ .*? \]", said)
    if not hit:
        return None
    said, _, when = said.partition(", if ")
    what, before, after = hit[0], said[: hit.start()].strip(), said[hit.end() :].strip()
    if after[:1] == "=":
        return Claim(what, after[1:].strip(), after[1:].strip(), when)
    if after[:1] == "≥":
        return Claim(what, after[1:].strip(), "", when)
    low = before[:-1].strip() if before[-1:] == "≤" else ""
    high = after[1:].strip() if after[:1] == "≤" else ""
    return Claim(what, low, high, when) if low or high else None


def short(said: str) -> tuple[str, list[tuple[str, str]]]:
    """A claim whose long formulas have the names a(p) and b(p), and what these are."""
    ends = claim(said)
    if ends is None or ends.exact or ends.when or not ends.low:
        return said, []
    where, low, high = list[tuple[str, str]](), ends.low, ends.high
    if len(low) > LONG:
        where.append(("a(p)", low))
        low = "a(p)"
    if len(high) > LONG:
        where.append(("b(p)", high))
        high = "b(p)"
    return f"{low} ≤ {ends.what} ≤ {high}" if high else f"{ends.what} ≥ {low}", where


class Drawer:
    """Makes the picture of one statement."""

    def __init__(self, of: Statement, status: str, opens: Sequence[str]) -> None:
        self.of, self.status, self.opens = of, status, opens
        self.types = of.types
        self.blocks = dict.fromkeys(self.types)
        self.bits = dict[str, str]()  # each with what it means
        self.numbers = {id(step): i for i, step in enumerate(of.steps, 1)}
        self.there = {n for n in self.blocks if re.search(rf"\b{n} : ", of.given)}
        if not self.blocks:
            self.blocks["qubits"] = None

    # Steps

    def items(self) -> Iterator[Item]:
        noise = ""
        steps = [*self.of.steps]
        for i, step in enumerate(steps):
            number = self.numbers[id(step)]
            line = step.line
            after = steps[i + 1] if i + 1 < len(steps) else None
            if hit := _DECODER.match(line):
                yield from self.decoder(hit, step, number)
            elif line.startswith(("no decoder", "only the shots")):
                if kept := _KEPT.search(line):
                    on = register(kept[1].partition(" ")[0])
                    value = kept[1].partition(" = ")[2] or "0"
                    mark = Mark(on, "box", f"{value}?")
                    yield Op("stop", (mark,), "keep if", line, number)
            elif " ≔ " in line:
                name, _, of = line.partition(" ≔ ")
                reads = self.known(" ".join([of, *step.more]))
                self.bits.setdefault(name, step.says)
                yield Op(
                    "set",
                    (*(Mark(w, "dot") for w in reads), Mark(name, "⊕")),
                    "",
                    step.says,
                    number,
                )
            elif hit := _RUN.match(line):
                own = after if after and _is_noise(after.line) else None
                noise = hit["noise"] or (own.line if own else "")
                noise = "" if noise == "nothing" else noise
                yield self.run(hit, step, noise, number)

    def known(self, text: str) -> list[str]:
        """The bits that a text names."""
        names = [register(x) for x in re.findall(_NAMES, text)]
        return [x for x in dict.fromkeys(names) if x in self.bits]

    def outs(self, text: str) -> tuple[list[str], list[str]]:
        """The blocks and the bits that a program gives."""
        blocks, bits = list[str](), list[str]()
        for name in map(str.strip, re.split(r",(?![^\[]*\])", text)):
            (blocks if register(name) in self.blocks else bits).append(name)
        return blocks, bits

    def run(self, hit: re.Match[str], step: Step, noise: str, number: int) -> Item:
        """A program as a box, or as a frame if its own text stands below it."""
        blocks, bits = self.outs(hit["out"])
        call, head = hit["call"], hit["call"].partition("(")[0]
        meanings = dict[str, str]()
        for part in step.more:
            if sign := re.match(r"\(−1\)\^(\w+)(?:\[.*?\])? ≔ (.*)", part):
                meanings[sign[1]] = part
        for name in bits:
            self.bits.setdefault(register(name), meanings.get(register(name), ""))
        inside = [x for x in step.more if not re.match(r"\w+(\(\w+\))? : |\w+ ≔ |\(−1\)\^", x)]
        body = [
            x
            for x in inside
            if re.match(r" *(if |\} else|\}|repeat |until |[\w, ′]+(\[\w+\])? ← )", x)
        ]
        label = f"{step.line}" + (f"  ∥  {noise}" if noise and "∥" not in step.line else "")
        if body:
            items = [*Body(self, body, step, noise, number).items()]
            ends = [*map(register, bits)]
            counts = next((x for x in step.more if "counts the calls" in x), "")
            if counts:
                items = [_counting(x, ends[0]) for x in items]
            return Frame("program", label, tuple(items), (), number, head * (head in self.opens))
        reads = [x for x in self.known(call) if x not in map(register, bits)]
        classical = reads and not blocks and not re.search(rf"\b({'|'.join(self.blocks)})\b", call)
        inner = [w for w in self.blocks if w not in self.there or w in call]
        own = [*map(register, blocks)] or inner or [*self.blocks]
        if classical:  # a table that turns results into a correction
            marks = (
                *(Mark(w, "reads") for w in reads),
                *(Mark(register(b), "writes") for b in bits),
            )
            return Op("decoder", marks, head, step.says, number, head * (head in self.opens))
        marks = (
            *(Mark(w, "box", head) for w in own),
            *(Mark(w, "dot") for w in reads),
            *(Mark(register(b), "bit", b) for b in bits),
        )
        op = Op("program", marks, noise, step.says, number, head * (head in self.opens), noise)
        if over := hit["over"]:
            return Frame("loop", f"for {over}", (op,), (), number)
        return op

    def decoder(self, hit: re.Match[str], step: Step, number: int) -> Iterator[Item]:
        """The decoder of the theorem, and what the theorem uses of it."""
        reads, answer, who = self.known(hit["reads"]), hit["answer"], hit["who"]
        self.bits.setdefault(answer, "what the decoder says")
        name = self.of.named
        text = f"{name}, or any D like it" if name else "every decoder D"
        if not name and step.more:
            text = "every D like this"
        marks = (*(Mark(w, "reads") for w in reads), Mark(answer, "writes"))
        yield Op(
            "decoder",
            marks,
            text,
            step.says,
            number,
            name * (name in self.opens),
            of=(f"decoder {who}",),
        )
        if step.more:
            promise = [x for x in step.more if not x.startswith(("an edge", "  "))]
            yield Cut(tuple(promise[:2]), "promise", "promise", "\n".join(step.more))

    # The picture

    def ways(self, said: str) -> Iterator[Flow]:
        """The logical operators in the event: the letter stands on the block at the end."""
        for name in dict.fromkeys(re.findall(r"([XYZ]̄(?:\[[^\]]*\])?\((\w+)\))", said)):
            if name[1] in self.blocks:
                yield Flow(name[0], {0: ("", {name[1]: name[0][0]})})

    def picture(self) -> Picture:
        of = self.of
        items = [*self.items()]
        claims, names = list[str](), [*of.where]
        for said in of.claims:
            one, more = short(said)
            claims.append(one)
            names += more
        note = "\n".join(
            [self.status, *(f"{a} ≔ {b}" for a, b in names)] if names else [self.status]
        )
        given = [x for x in (*of.range, of.given) if x]
        how = state(self.status)
        items.insert(0, Cut(tuple(given), "before", "given"))
        items.append(Cut(tuple(claims), "after", how, note))
        wires = [
            Wire(
                name,
                f"{name} : {self.types[name]}" if name in self.types else name,
                "block",
                name in self.there,
                self.about(name),
            )
            for name in self.blocks
        ]
        wires += [Wire(name, name, "bit", False, note) for name, note in self.bits.items()]
        rows = [(0, x) for x in of.text]
        for step in of.steps:
            rows = [(self.numbers[id(step)], x) if x == step.line else (n, x) for n, x in rows]
        return Picture(
            of.name,
            "theorem",
            tuple(wires),
            tuple(items),
            (),
            tuple(self.ways(" ".join(of.claims))),
            tuple(rows),
            self.status,
            how == "proved",
        )

    def about(self, name: str) -> str:
        """What the text says about a block."""
        for step in self.of.steps:
            for part in step.more:
                if part.startswith(f"{name} : ") and "⊨" not in part:
                    return part
        return ""


def _is_noise(line: str) -> bool:
    return bool(re.fullmatch(r"\w+\([^←≔]*\)", line)) and not line.startswith("no ")


class Body:
    """The text of a program, as steps in frames. Each program that it calls is a box with the noise."""

    def __init__(
        self, of: Drawer, lines: Sequence[str], step: Step, noise: str, number: int
    ) -> None:
        self.of, self.lines, self.step, self.noise, self.number = of, [*lines], step, noise, number

    def items(self) -> Iterator[Item]:
        while self.lines and not self.lines[0].strip().startswith("}"):
            line = self.lines.pop(0).strip()
            if hit := re.match(r"if (.*?) \{( … \})?$", line):
                reads = tuple(self.of.known(hit[1]))
                yield Frame(
                    "if",
                    line if hit[2] else f"if {hit[1]}",
                    () if hit[2] else tuple(self.items()),
                    reads,
                )
                if hit[2]:
                    continue
                if self.close().endswith("else {"):
                    yield Frame("else", "else", tuple(self.items()), reads)
                    self.close()
            elif hit := re.match(r"repeat (.*?)( for .*)?$", line):
                until = self.lines.pop(0).strip() if self.lines else ""
                yield Frame("loop", until, (self.one(hit[1]),))
            else:
                yield self.one(line)

    def close(self) -> str:
        return self.lines.pop(0).strip() if self.lines else ""

    def one(self, line: str) -> Item:
        """``q, a ← ShorRound(q)`` or ``u ← a``."""
        out, _, call = line.partition(" ← ")
        blocks, bits = self.of.outs(out)
        for name in bits:
            self.of.bits.setdefault(register(name), "")
        head = call.partition("(")[0]
        promise = next((x for x in self.step.more if x.startswith(f"{head}(") and "⊨" in x), "")
        says = "\n".join(filter(None, [line, promise]))
        if "(" not in call:
            reads = self.of.known(call)
            marks = (
                *(Mark(w, "dot") for w in reads),
                Mark(register(bits[0]), "⊕" if reads else "bit", "" if reads else call),
            )
            return Op("set", marks, "", says, self.number)
        marks = (
            *(Mark(register(w), "box", head) for w in blocks),
            *(Mark(register(b), "bit", b) for b in bits),
        )
        return Op(
            "program",
            marks,
            self.noise,
            says,
            self.number,
            head * (head in self.of.opens),
            self.noise,
        )


def _counting(x: Item, name: str) -> Item:
    """Each call of a program adds one to the counter."""
    if isinstance(x, Frame):
        return Frame(
            x.kind, x.label, tuple(_counting(y, name) for y in x.items), x.reads, x.line, x.opens
        )
    if isinstance(x, Op) and x.kind == "program":
        return Op(
            x.kind,
            (*x.marks, Mark(name, "bit", "+1")),
            x.text,
            x.says,
            x.line,
            x.opens,
            x.noise,
            x.of,
            x.name,
        )
    return x


def pictures(
    text: str, status: str = "", opens: Sequence[str] = ()
) -> list[tuple[Statement, Picture]]:
    """A picture for each statement in the text. `opens` are the names of the other pictures of the page."""
    return [(one, Drawer(one, status, opens).picture()) for one in read(text)]
