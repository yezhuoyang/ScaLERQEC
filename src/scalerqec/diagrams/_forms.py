"""The diagram of a proved rate of any form: what is claimed, both ends as numbers, and behind the boxes the circuit with its noise, the code, the graph, and the decoder.

The first picture comes from the text of the statement, see `_statement`, so a new form of theorem has one at once. The others come from what the form
is about: a memory, a program, a round that is repeated, or a theorem that it makes sharper.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import Any

from . import _ends, _statement
from ._show import Diagram, Part, drawn, of_circuit, of_decoder, of_program, of_theorem, of_trial


def of_form(of: Any, status: str = "", says: str = "", code: Any = None) -> Diagram:
    """The pictures of a theorem.

    Args:
        of: The theorem, such as `scalerqec.claims.schemes.near.Near`.
        status: How it is known. Without a line that says so, the picture says that nobody has checked it.
        says: Its statement, if this is known. To write it can take a long search.
        code: The code of the block ``q``, for a program that makes this block itself.
    """
    statements = _statement.read(says or str(of.spec))
    found = replace(Diagram(of.name, ()), status=status)
    parts, good = list[Part](), _statement.state(status) == "proved"
    for name, made in _about(of, statements[0].heads, code):
        some = [_renamed(p, "main", name) for p in made.parts]
        parts += [p for p in some if p.name not in {x.name for x in parts}]
        found = found if found.play or found.codes else replace(made, status=status)
    decoder = _decoder(of, statements[0].named)
    parts += [replace(p, folded=True) for p in (decoder.parts if decoder else ())]
    opens = [p.name for p in parts]
    first = list[Part]()
    for i, one in enumerate(statements):
        picture = _statement.Drawer(one, status, opens).picture()
        first.append(drawn(picture, f"main {i}" if i else "main", f"theorem {one.name}"))
        if svg := _ends.svg(one, good, _points(of)):
            first.append(Part(f"ends {i}", "The numbers", svg, kind="ends"))
    return replace(found, title=of.name, parts=(*first, *parts), family=())


def ends_of(tree: Any, good: bool) -> list[Part]:
    """The numbers of a theorem that is given by its tree."""
    said = _statement.Statement(
        tree.name,
        range=[str(x) for x in tree.range],
        claims=[str(tree.says(tree.event))],
        where=[(f"{a}", f"{b}") for a, b in (*tree.sets, *tree.lets)],
    )
    svg = _ends.svg(said, good)
    return [Part("ends", "The numbers", svg, kind="ends")] if svg else []


def _points(of: Any) -> list[Fraction]:
    """The values of p that a theorem for every p has with numbers."""
    some = getattr(of, "points", None) or {}
    return sorted({Fraction(x.p) for x in some.values()})


def _renamed(part: Part, name: str, to: str) -> Part:
    """The picture with another name on its page. Its lines are called ``name:3``."""
    if part.name != name:
        return part

    def go(text: str) -> str:
        return text.replace(f'"{name}:', f'"{to}:').replace(f";{name}:", f";{to}:")

    return replace(part, name=to, svg=go(part.svg), text=tuple(map(go, part.text)))


def _about(of: Any, heads: Sequence[str], code: Any) -> Iterator[tuple[str, Diagram]]:
    """What a form is about, each part with the name of the program in the statement."""
    from ..claims.schemes.kept_exactly import KeptExactly
    from ..claims.theorems import Theorem
    from ..logicalq._noise import Noise
    from ..logicalq._program import Program
    from ..logicalq._trial import Trial

    name = heads[0] if heads else "circuit"
    noise = getattr(of, "noise", None)
    if noise is not None and (not isinstance(noise, Noise) or noise.missing):
        noise = noise(p=of.p)  # the largest p of a theorem about every p
    memory = getattr(of, "trial", None) or getattr(of, "memory", None)
    program = getattr(memory, "program", None) or getattr(of, "program", None)
    inner: Any = getattr(of, "of", None)
    if isinstance(memory, Trial):
        yield name, of_trial(memory, noise, code=code)
    elif isinstance(of, KeptExactly):  # the noise is on the qubits before the program
        title = f"{of.noisy.noise.name}, then {name}"
        yield f"{name} with noise", of_circuit(of.noisy, title)
        yield name, of_program(of.program, name)
    elif isinstance(program, Program) and noise is not None:
        yield name, of_trial(program.trial(unproved=True), noise, code=code)
    elif isinstance(program, Program):
        yield name, of_program(program)
    elif isinstance(inner, Theorem):
        yield name, _inside(of_theorem(inner))
    elif hasattr(inner, "round"):  # a round that is repeated
        head = inner.round.definition.name
        yield head, of_circuit(inner.noisy, f"{head} ∥ {inner.noise.name}")
        yield f"program {head}", of_program(inner.round, f"program {head}")
    elif hasattr(of, "stated"):
        made = _inside(of_theorem(of.stated(Fraction(0), Fraction(1))))
        yield name, replace(made, play={**(made.play or {}), "decoder": ""})
    checks = getattr(of, "checks", None)
    if isinstance(checks, Program):
        head = checks.definition.name
        yield head, Diagram(head, (replace(of_program(checks, head).parts[0], folded=True),))


def _inside(of: Diagram) -> Diagram:
    """A theorem without its own first picture, its numbers, and its decoder."""
    kinds = ("code", "graph")
    programs = [p for p in of.parts[1:] if p.kind == "circuit" and p.title.startswith("program")]
    return replace(of, parts=(*(p for p in of.parts if p.kind in kinds), *programs))


def _decoder(of: Any, name: str) -> Diagram | None:
    """The program of the decoder that a statement names, with its promise."""
    from .. import decoders

    if not name:
        return None
    own = getattr(of, "written", None)
    known = {d.name: d for d in decoders.ours()} | ({name: own} if own is not None else {})
    return of_decoder(known[name]) if name in known else None
