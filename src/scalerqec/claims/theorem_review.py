"""What a theorem says in words, what it leaves open, and what one has to trust: for the person who reviews it."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from ..language.expressions import Apply, Index, Name, Number
from ..language.shown import Text, listed
from ..logicalq._meaning import Block
from .rates import NoRule, parts_of

if TYPE_CHECKING:
    from .rates import Experiment
    from .theorems import Theorem

SIGNS = {"=": "exactly ", "≤": "at most ", "≥": "at least "}


def review(of: Theorem) -> Text:
    """The theorem in words, line by line in the order of its text."""
    tree = of.tree
    head = [of.spec.text, of.proof.status.text, ""]
    try:
        e = of.experiment
    except NoRule as why:
        return Text("\n".join([*head, f"It cannot be read further: {why}."]), prose=True)
    c, qubits = tree.answer, listed(n for n, v in e.before.items() if isinstance(v, Block))
    ends = " and ".join(f"{SIGNS[sign]}{end}" for sign, end in tree.ends)
    numbers = f"every {e.parameter} with {', '.join(map(str, tree.range))}"
    if e.bits:
        numbers = f"every value of {listed(e.bits)} and {numbers}"
    out = [
        *head,
        f"• At the beginning: {'; '.join(_beginning(e))}. The theorem is about every such state.",
        f"• The run: {tree.program} returns {listed(tree.results)}, and {tree.decoder} returns {c}. The noise is {tree.noise}: its rule 'at round' acts once, on "
        f"{listed(map(str, tree.on)) if tree.on else f'the qubits of {qubits}'}, before the program.",
        f"• The event is about the end, when {c} is known: {tree.whole}. Its operators are measured there without noise.",
        *(
            f"• {tree.decoder.head} reads weights: {of.weighs}, whatever {e.parameter} is."
            for _ in range(bool(of.weighs))
        ),
        f"• If the decoder returns nothing, {c} is ⊥, and then each ≠ with {c} holds.",
        f"• For {numbers}, the probability of the event is {ends}. This is the probability of quantum mechanics (Born's rule), without samples.",
        "",
        *(f"Nothing is said about {listed(x)}." for x in [_unnamed(e)] if x),
        "That a machine has this noise is an assumption. No proof is about that.",
    ]
    return Text("\n".join(out), prose=True)


def _beginning(e: Experiment) -> Iterator[str]:
    """What is known at the beginning."""
    for typed in e.tree.inputs:
        for name in typed.names:
            if name in e.apart:
                yield f"{name} is one more qubit, which has no noise and which the program does not touch"
            else:
                yield f"all checks of {typed.type} on {name} are 1"
    if e.tree.known:
        yield listed(map(str, e.tree.known))


def _unnamed(e: Experiment) -> list[str]:
    """The logical operators of the blocks at the end that are not in the event."""
    named = {str(x) for x in parts_of(e.tree.whole) if isinstance(x, Apply)}
    out = []
    for name in e.tree.results:
        if isinstance(value := e.after[name], Block):
            size = len(value.code.X)
            for i in range(size):
                for bar in ("X̄", "Z̄"):
                    head = Name(bar) if size == 1 else Index(Name(bar), Number(i))
                    if (operator := str(Apply(head, (Name(name),)))) not in named:
                        out.append(operator)
    return out


__all__ = ["review"]
