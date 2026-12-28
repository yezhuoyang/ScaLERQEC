"""What the promises of a noise model say, and what the model leaves open: for the person who reviews it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..language.expressions import Binary, Expression
from ..language.shown import Text, listed, many
from ._noise_places import OTHER, is_rest, names, ranges
from ._noise_proof import how_much, said
from ._noise_rules import CASES, Case, words
from ._noise_syntax import BOUNDS, CLASSES, Equal, Ideal, NoiseDef, report_of
from ._walk import KINDS, MEASURE_RESET

if TYPE_CHECKING:
    from ._noise import Noise


def review(of: Noise) -> Text:
    """The promises in words, which operations have no rule, and what no proof can say."""
    model = of.definition
    out = [of.spec.text, of.proof.status.text, ""]
    if within := ranges(model):
        out.append(f"• For all values ≥ 0 with {listed(within)}, every number is a probability.")
    reports = any(report_of(channel) for rule in model.rules for channel in rule.channels)
    for promise in model.promises:
        if isinstance(promise.of, Equal):
            means = _exactly(promise.of, is_rest(model, promise.of), reports)
        else:
            means = _words(promise.of, reports)
        if means:
            shown = said(model, promise.of)
            out.append(f"• {shown}: {means}." + " ⚠ ASSUMED" * promise.assumed)
    if model.promises:
        out += ["", *how_much(model), ""]
    if reports:
        out.append(
            "An erasure leaves all qubits of its operation completely mixed, and there is one report for them. "
            "The report is one more result of the circuit, with a detector that has the tag 'herald'."
        )
        if not any(str(promise.of).startswith("unreported") for promise in model.promises):
            out.append("Nothing is promised about errors without a report.")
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


def _words(of: Expression | Ideal, reports: bool) -> str:
    """The meaning of a promise, for a model with or without reports."""
    if isinstance(of, Ideal):
        return "then nothing happens anywhere"
    name = str(of).split()[0]
    if isinstance(of, Binary) and name in BOUNDS:
        bound = of.parts[1]
        if name == "total":
            return f"on average, there is something at {bound} places of the circuit at most"
        more = ", where w is the number of its qubits" if "w" in names(bound) else ""
        silent = " without a report" * (name == "unreported")
        also = ". An erasure counts as one event" * (name == "each" and reports)
        return (
            f"at each operation, and at each qubit that rests in a time step, something happens{silent} with probability "
            f"{bound} at most{more}{also}"
        )
    return {
        "independent": "what happens at one place says nothing about the others, and does not depend on results",
        "local": "what happens at a place acts only on the qubits of its operation",
        "Pauli": "whatever happens is a Pauli operator or a flipped result"
        + ", and there can be a report" * reports,
    }.get(name, "")


_PLACES = {
    "gate₁": ("gate on one qubit", "gates on one qubit"),
    "gate₂": ("gate on two qubits", "gates on two qubits"),
    "reset": ("reset", "resets"),
    "measure": ("measurement", "measurements"),
    "joint": ("joint measurement", "joint measurements"),
    "idle": ("qubit that rests", "qubits that rest"),
    "wait": (
        "qubit that is not measured or reset while others are",
        "qubits that are not measured or reset while others are",
    ),
    "idle and wait": (
        "qubit that rests while others are measured or reset",
        "qubits that rest while others are measured or reset",
    ),
}
"""The places of an equation in words: one, and many."""


def _exactly(of: Equal, is_other: bool, reports: bool) -> str:
    """The meaning of ``gate₂ = p``, or of ``all other gate₂ = p``."""
    where, count = of.parts[-1], len(of.qubits)
    called = where.names if of.kinds == ("operation",) else (" and ".join(of.kinds),)
    if of.kinds == ("at",):
        mark = where.names[0]
        places = [(f"place with the mark {mark}", f"places with the mark {mark}")]
    else:
        places = [_PLACES.get(name, (name, name)) for name in called]
    said = listed(place[is_other] for place in places)
    if count and {*called} & {"joint", "MPP", "SPP", "SPP_DAG"}:
        said += f" on {many(count, 'qubit')}"
    more = ", where w is the number of its qubits" if "w" in names(of.right) else ""
    also = ". An erasure counts as one event" * reports
    return (
        f"at {OTHER if is_other else 'every'} {said}, something happens with probability {of.right}, "
        f"not more and not less{more}{also}"
    )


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
    out = ["A qubit without an operation has noise: " + "; ".join(map(str, rules)) + "."]
    if any(r.where.kind == "wait" for r in rules):
        out.append("'wait' is for a qubit while others are measured or reset, and adds to 'idle'.")
    return [*out, "Time steps end with TICK. Without TICKs, there is no such noise."]


__all__ = ["review"]
