"""`diagram` makes the pictures of anything: a theorem, a program, a noise model, a decoder, a code, a circuit or the errors that a decoder sees.

In a notebook the pictures answer: the mouse on one part shows all that belongs to it, in every picture and in the text, and a click on a
qubit or on a star makes an error, whose way through the checks and the decoder one sees at once.
"""

from __future__ import annotations

import html
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import pages
from . import _code, _graph
from ._links import esc, linked, marked
from ._model import Picture
from ._svg import Layout, style

SHOWN = 6
"""The diagram of a decoder with more variables opens with a click on its box."""


@dataclass(frozen=True)
class Part:
    """One picture of a page.

    Attributes:
        name: How boxes in other pictures call it.
        title: What stands above it.
        svg: The drawing without its colors, which the page has once.
        text: The program as rows of HTML.
        notes: What the signs mean.
        folded: True if it opens only with a click on its box.
        kind: ``"circuit"``, ``"code"`` or ``"graph"``.
    """

    name: str
    title: str
    svg: str
    text: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    folded: bool = False
    kind: str = "circuit"

    @property
    def size(self) -> tuple[float, float]:
        found = re.match(r'<svg [^>]*?width="([\d.]+)" height="([\d.]+)"', self.svg)
        assert found
        return float(found[1]), float(found[2])


@dataclass(frozen=True)
class Diagram(pages.Shown):
    """The pictures of one thing.

    In a notebook they show themselves. `save` writes a page (.html), one drawing (.svg) or the data (.json).

    Attributes:
        title: Its name.
        parts: The pictures.
        status: What is proved, if there is something to prove.
        codes: For each block of a code, by its name, where its qubits and checks are.
        play: What the errors flip and what the decoder answers, see `scalerqec.diagram._event.play`.
    """

    title: str
    parts: tuple[Part, ...]
    status: str = ""
    codes: Mapping[str, Any] = field(default_factory=dict)
    play: Mapping[str, Any] | None = None
    _view = "diagram"

    @property
    def _title(self) -> str:  # type: ignore[override]
        return f"Diagram of {self.title}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "scalerqec diagram 1",
            "title": self.title,
            "status": self.status,
            "style": style("both"),
            "parts": [
                {
                    "name": p.name,
                    "title": p.title,
                    "kind": p.kind,
                    "folded": p.folded,
                    "svg": p.svg,
                    "text": [*p.text],
                    "notes": [*p.notes],
                }
                for p in self.parts
            ],
            "codes": dict(self.codes),
            "play": self.play,
        }

    def to_svg(self, theme: str = "light") -> str:
        """All open pictures below each other, as one drawing that needs nothing else.

        Args:
            theme: ``"light"``, ``"dark"``, or ``"both"`` for a page that can be either.
        """
        y, inside, across = 0.0, list[str](), 0.0
        for p in self.parts:
            if not p.folded:
                w, h = p.size
                inside.append(p.svg.replace("<svg ", f'<svg y="{y:.0f}" ', 1))
                y, across = y + h + 18, max(across, w)
        paper = '<rect width="100%" height="100%" style="fill:var(--paper)"/>'
        return (
            f'<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {across:.0f} {y:.0f}" width="{across:.0f}" height="{y:.0f}">'
            f"<style>{style(theme)}</style>{paper * (theme != 'both')}{''.join(inside)}</svg>"
        )

    def _repr_html_(self) -> str:
        high = 90 + sum(p.size[1] + 40 for p in self.parts if not p.folded)
        return (
            f'<iframe srcdoc="{html.escape(self.to_html())}" style="width:100%;height:{high:.0f}px;border:0" '
            f'title="{html.escape(self._title)}"></iframe>'
        )

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Writes a page (.html), one drawing (.svg) or the data (.json), and returns the path.

        Raises:
            ValueError: If the name of the file has another ending.
        """
        return pages.written(
            path, {".html": self.to_html, ".svg": self.to_svg, ".json": self.to_json}
        )

    def __repr__(self) -> str:
        return f"Diagram of {self.title}: {', '.join(p.title for p in self.parts)}"


def drawn(
    of: Picture,
    name: str,
    title: str,
    scope: str = "",
    outside: Mapping[str, str] | None = None,
    folded: bool = False,
) -> Part:
    """A picture with wires as a part of a page."""
    layout = Layout(of, name, scope, outside or {})
    rows = [
        f'<div class="row-of-text"{marked([f"{name}:{n}"] if n else [])}>{linked(line, layout.results, scope, "span")}</div>'
        for n, line in of.text
    ]
    return Part(name, title, layout.svg(""), tuple(rows), of.notes, folded)


def of_theorem(of: Any) -> Diagram:
    """The circuit with its noise and the assertions, the code with its logical operators and two examples of errors, the graph, and the decoder."""
    from . import _event, _theorem

    main, others = _theorem.pictures(of)
    parts = [drawn(main, "main", f"theorem {of.name}")]
    codes: dict[str, Any] = {}
    shown = _event.Shown(of)
    if drawing := shown.drawing():
        svg = _code.svg(drawing, shown.panels(), "", False)
        parts.append(Part("code", f"the code of {shown.name}", svg, kind="code"))
        codes[shown.name] = drawing.data()
    decoder = str(of.tree.decoder.head)
    graph = _event.graph(of)
    title = f"The graph that {decoder} gets"
    parts.append(
        Part("graph", title, _graph.svg(_graph.Drawing(graph), title, ""), kind="graph")
    )
    actual = {
        formal: str(a)
        for formal, a in zip(_formal(of.decoder), of.tree.decoder.arguments, strict=False)
    }
    for name, picture in others.items():
        scope, title = f"{name.partition(' ')[0]}:", f"{picture.about} {picture.title}"
        outside = actual if name == decoder else None
        folded = name != decoder or len(picture.wires) > SHOWN
        parts.append(drawn(picture, name, title, scope, outside, folded))
    return Diagram(of.name, tuple(parts), str(of.proof.status), codes, _event.play(of, graph))


def _formal(decoder: Any) -> list[str]:
    tree = getattr(decoder, "tree", None)
    return [tree.syndrome if tree is not None else "s"]


def of_decoder(of: Any) -> Diagram:
    from . import _decoder

    main, others = _decoder.pictures(of)
    parts = [drawn(main, of.name, f"decoder {of.name}")]
    parts += [drawn(p, name, p.title, folded=True) for name, p in others.items()]
    return Diagram(of.name, tuple(parts), main.status)


def of_program(of: Any) -> Diagram:
    from . import _logicalq

    main = _logicalq.picture(of)
    parts, codes = [drawn(main, of.name, f"program {of.name}")], {}
    for name, block in of.cases[0].inputs.items():
        if (sheet := getattr(block, "code", None)) is not None and len(codes) < 2:
            drawing = _code.Drawing(
                _code.of_sheet(sheet), f"{name} : {sheet.name} ⟦{sheet.n}, {sheet.k}⟧", block=name
            )
            svg = _code.svg(drawing, drawing.panels(), "", False)
            parts.append(Part(f"code {name}", f"the code of {name}", svg, kind="code"))
            codes[name] = drawing.data()
    return Diagram(of.name, tuple(parts), main.status, codes)


def of_code(of: Any) -> Diagram:
    drawing, good = _code.of_code(of)
    return _of_drawing(drawing, good)


def _of_drawing(drawing: _code.Drawing, good: bool) -> Diagram:
    svg = _code.svg(drawing, drawing.panels(), "", good)
    part = Part("code", drawing.title, svg, kind="code")
    return Diagram(drawing.of.name, (part,), drawing.status, {drawing.block: drawing.data()})


def of_checks(checks: Sequence[str], title: str = "a code") -> Diagram:
    """A code from its checks as words, such as ``["XZZXI", "IXZZX", …]``. The logical operators are found."""
    return _of_drawing(_code.Drawing(_code.of_words(checks, title)), False)


def of_circuit(of: Any) -> Diagram:
    from . import _circuit

    main = _circuit.picture(of)
    return Diagram(main.title, (drawn(main, "main", main.title),), main.status)


def of_model(of: Any, title: str = "The graph that a decoder sees") -> Diagram:
    graph = _graph.of_model(of)
    svg = _graph.svg(_graph.Drawing(graph), title, "")
    return Diagram(title, (Part("graph", title, svg, kind="graph"),), "", {}, _graph.play(graph))


def diagram(of: Any) -> Diagram:
    """The pictures of anything that ScaLERQEC has a program for.

    Args:
        of: A theorem, a program, a noise model on a circuit, a decoder, a code, a pair of check matrices, the checks of a code as
            words such as ``["XXXX", "ZZZZ"]``, a ``stim.DetectorErrorModel``, or a ``stim.Circuit`` with detectors.

    Raises:
        TypeError: If there is no picture for it.
    """
    import stim

    from ..claims.theorems import Theorem
    from ..logicalq._code import Code
    from ..logicalq._noise_on import NoisyCircuit
    from ..logicalq._program import Program
    from ..QEC.ldpc import CheckMatrices
    from ..specified import Specified

    kinds: list[tuple[type, Callable[[Any], Diagram]]] = [
        (Theorem, of_theorem),
        (Program, of_program),
        (Code, of_code),
        (Specified, of_decoder),
        (NoisyCircuit, of_circuit),
        (CheckMatrices, lambda x: _of_drawing(_code.Drawing(_code.of_matrices(x)), False)),
        (stim.DetectorErrorModel, of_model),
        (stim.Circuit, lambda x: of_model(x.detector_error_model(decompose_errors=True))),
    ]
    for kind, make in kinds:
        if isinstance(of, kind):
            return make(of)
    if isinstance(of, Sequence) and of and all(isinstance(x, str) for x in of):
        return of_checks(of)
    raise TypeError(f"there is no diagram of {type(of).__name__}")


__all__ = ["Diagram", "Part", "diagram", "esc"]
