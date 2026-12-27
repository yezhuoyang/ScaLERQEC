"""What the promises of a noise model say, and what the model leaves open: for the person who reviews it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..language.expressions import Binary, Expression
from ..language.shown import Text, listed
from ._noise_places import names, ranges
from ._noise_rules import CASES, Case, words
from ._noise_syntax import CLASSES, Ideal, NoiseDef
from ._walk import KINDS, MEASURE_RESET

if TYPE_CHECKING:
    from ._noise import Noise


def review(of: Noise) -> Text:
    """The promises in words, which operations have no rule, and what no proof can say."""
    model = of.definition
    out = [str(of.spec), str(of.proof.status), ""]
    if within := ranges(model):
        out.append(f"• For all values ≥ 0 with {listed(within)}, every number is a probability.")
    for promise in model.promises:
        if said := _words(promise.of):
            out.append(f"• {promise.of}: {said}." + " ⚠ ASSUMED" * promise.assumed)
    if model.promises:
        out.append("")
    if lost := _without(model):
        out.append(f"No rule: {lost}. A circuit with one of them is refused.")
    out += _resting(model)
    marks = [r.where.names[0] for r in model.rules if r.where.kind == "at"]
    out += [
        f"The circuit has to say where the noise at '{mark}' is, with I_ERROR[{mark}]."
        for mark in dict.fromkeys(marks)
    ]
    out.append("A measurement that also resets counts as two operations.")
    out.append("That a machine has this noise is an assumption. No proof is about that.")
    return Text("\n".join(out), prose=True)


def _words(of: Expression | Ideal) -> str:
    """The meaning of a promise."""
    if isinstance(of, Ideal):
        return "then nothing happens anywhere"
    name = str(of).split()[0]
    if isinstance(of, Binary) and name in ("each", "total"):
        bound = of.parts[1]
        if name == "total":
            return f"on average, there is something at {bound} places of the circuit at most"
        more = ", where w is the number of its qubits" if "w" in names(bound) else ""
        return (
            "at each operation, and at each qubit that rests in a time step, something happens with probability "
            f"{bound} at most{more}"
        )
    return {
        "independent": "what happens at one place says nothing about the others, and does not depend on results",
        "local": "what happens at a place acts only on the qubits of its operation",
        "Pauli": "whatever happens is a Pauli operator or a wrong result",
    }.get(name, "")


def _without(model: NoiseDef) -> str:
    """The operations that no rule names: classes, and single operations of the others."""
    named = {
        name
        for rule in model.rules
        if rule.where.kind == "operation" and not rule.where.beside
        for name in rule.where.names
    }

    def is_lost(case: Case) -> bool:
        half, name, size = case
        return named.isdisjoint(words(name, size, half))

    out = []
    for kind in CLASSES:
        own = [
            (half, name, size)
            for name, size in CASES
            for half in (("measure", "reset") if KINDS[name] == MEASURE_RESET else ("",))
            if size < 3 and kind in words(name, size, half)
        ]
        lost = list(dict.fromkeys(name for half, name, size in own if is_lost((half, name, size))))
        if len(lost) == len({name for _, name, _ in own}):
            out.append(f"{kind} ({', '.join(lost)})" if len(lost) < 5 else kind)
        else:
            out += lost
    return listed(dict.fromkeys(out))


def _resting(model: NoiseDef) -> list[str]:
    """What happens to qubits without an operation."""
    rules = [r for r in model.rules if r.where.kind in ("idle", "wait")]
    if not rules:
        return ["A qubit without an operation has no noise."]
    return [
        "A qubit without an operation has noise: " + "; ".join(map(str, rules)) + ".",
        "'wait' is for a qubit while others are measured or reset, and adds to 'idle'."
        if any(r.where.kind == "wait" for r in rules)
        else "",
        "Time steps end with TICK. Without TICKs, there is no such noise.",
    ]


__all__ = ["review"]
