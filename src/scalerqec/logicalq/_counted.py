"""Programs that count, as with ``rounds ← rounds + 1``: a line such as ``2 ≤ rounds ≤ 4`` in the specification, and its proof.

The counter is no result of a measurement, and nothing in the program depends on it. So the circuit does not have it, and the text for
Lean says beside the circuit what each line adds to it. In every course of events the counter is between its least and its largest value,
and `LogicalQ.Counted.between` proves this.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from ..language.expressions import Binary, Expression, Name
from ._meaning import Count, Fork, Meaning, Row, Value, whole, wrong
from ._syntax import Def

COMMANDS = "\n#print axioms "
"""With this, the last lines of a text for Lean begin."""


class Bound(NamedTuple):
    """``low ≤ name ≤ high``, as the specification says it, and what the counter is."""

    says: Expression
    name: str
    low: int
    high: int
    of: Count

    @property
    def wrong(self) -> str:
        """Why it is not true, or ""."""
        if self.low <= self.of.least and self.of.most <= self.high:
            return ""
        return f"the specification says {self.says}, and the steps of the program allow {self.of.least} ≤ {self.name} ≤ {self.of.most}"


def bounds(definition: Def, made: Meaning) -> tuple[Bound, ...]:
    """The lines of the specification about counters."""
    return tuple(_bound(e, made.counts, made.outputs) for e in definition.bounds)


def _bound(e: Expression, counts: Mapping[str, Count], names: Mapping[str, Value]) -> Bound:
    parts = e.parts if isinstance(e, Binary) else ()
    at = [i for i, p in enumerate(parts) if isinstance(p, Name) and p.text in counts]
    form = "a line about a counter that the program returns is 2 ≤ rounds ≤ 4, rounds ≤ 4 or rounds = 3"
    if len(at) != 1 or not isinstance(e, Binary):
        raise wrong(form, e)
    (i,), values = at, [None if k in at else whole(p, names) for k, p in enumerate(parts)]
    before, after = values[:i], values[i + 1 :]
    if e.sign == "=" and len(parts) == 2:
        low = high = next(v for v in values if v is not None)
    elif e.sign == "≤" and len(after) == 1 and after[0] is not None and len(before) < 2:
        low, high = (before[0] if before else 0) or 0, after[0]
    else:
        raise wrong(form, e)
    name = str(parts[i])
    return Bound(e, name, low, high, counts[name])


def _adds(rows: Sequence[Row]) -> str:
    """What each line adds to the counter, as `Adds` in Lean."""
    found = ".done"
    for row in reversed(rows):
        if isinstance(row, Fork):
            found = f".decide ({_adds(row.yes)}) ({_adds(row.no)}) <| {found}"
        else:
            found = f".add {row.adds} <| {found}" if row.adds else f".pass <| {found}"
    return found


def shown(rows: Sequence[Row], name: str) -> list[str]:
    """What the program does to its counter. All other steps are …, as `Counted.shown` prints them."""
    found: list[str] = []
    for row in rows:
        if isinstance(row, Fork):
            no = shown(row.no, name)
            found += ["if … {", *(f"  {x}" for x in shown(row.yes, name))]
            found += ["} else {", *(f"  {x}" for x in no)] * bool(no) + ["}"]
        elif row.adds:
            found.append(f"{name} ← {name} + {row.adds}")
        elif row.commands and found[-1:] != ["…"]:
            found.append("…")
    return found


def lean(text: str, made: Meaning, found: Sequence[Bound]) -> str:
    """The text for Lean, with the counter and the proof of its lines."""
    if not found:
        return text
    start, end = text.rsplit(COMMANDS, 1)
    name = found[0].name
    rows = ",\n  ".join(f'"{x}"' for x in shown(made.own, name))
    own = [
        "",
        f"/-- The program with its counter `{name}` -/",
        f"def counted : Counted {len(made.qubits)} := .of circuit <| {_adds(made.own)}",
        "/-- Without the counter it is the circuit. -/",
        "theorem counted_right : counted.plain = circuit := Counted.of_plain _ _",
        "-- Lean prints what the program does to it.",
        f'#guard counted.shown "{name}" = [\n  {rows}]',
    ]
    for k, b in enumerate(found, 1):
        own += [
            f"/-- {b.says} -/",
            f"theorem bound{k} : counted.Between {b.low} {b.high} := Counted.between (by decide +kernel)",
        ]
    axioms = "".join(f"\n#print axioms bound{k}" for k in range(1, len(found) + 1))
    return f"import LogicalQ.CounterText\n{start}\n{chr(10).join(own)}\n{axioms}{COMMANDS}{end}"


__all__ = ["Bound", "bounds", "lean", "shown"]
