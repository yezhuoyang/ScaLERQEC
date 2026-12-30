"""`diagram` makes the pictures of anything: a theorem, a program, a noise model, a decoder, a code, a circuit or the errors that a decoder sees.

In a notebook the pictures answer: the mouse on one part shows all that belongs to it, in every picture and in the text, and a click on a
qubit or on a star makes an error, whose way through the checks and the decoder one sees at once.
"""

from __future__ import annotations

import contextlib
import html
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .. import pages
from ..decoder_tree import Program as DecoderProgram
from ..language.shown import plain
from . import _code, _graph, _listing
from ._channels import Channel, cards
from ._links import esc, linked, marked
from ._model import Picture, Wire, state
from ._svg import Layout, style

WIRES, PROGRAM, LARGE, ROWS = 16, 24, 2500, 400
"""With more qubits than the first number, or the second for a program with a specification, each time step is a picture. More than the third are not drawn, and of a longer text only so many lines."""
MANY = 200
"""If a circuit has more detectors, its graph has only two of its rounds."""
QUICK = 300
"""A notebook draws only programs and codes with at most so many qubits without being asked."""
MOST = 6
"""So many different codes of a program are drawn, and so many joined ones."""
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
        kind: ``"circuit"``, ``"steps"``, ``"code"``, ``"graph"``, or ``"ends"`` for the two ends of a rate.
        cards: What the noise of a circuit can do, as tables in HTML.
    """

    name: str
    title: str
    svg: str
    text: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    folded: bool = False
    kind: str = "circuit"
    cards: str = ""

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
        play: What the errors flip and what the decoder answers, see `scalerqec.diagrams._event.play`.
        family: If the program or the code has an open number: the diagrams of some members, each with its name. The first ones that
            are drawn are `parts`.
        same: What the qubits of the circuit are in the pictures of the codes: ``{"3": "q[3]"}``.
        watch: A decoder that the page can run step by step, and its graph, see `scalerqec.diagrams._watch.data`.
    """

    title: str
    parts: tuple[Part, ...]
    status: str = ""
    codes: Mapping[str, Any] = field(default_factory=dict)
    play: Mapping[str, Any] | None = None
    family: tuple[tuple[str, Diagram], ...] = ()
    same: Mapping[str, str] = field(default_factory=dict)
    watch: Mapping[str, Any] | None = None
    _view = "diagram"

    @property
    def _needs(self) -> tuple[str, ...]:  # type: ignore[override]
        return ("decoder",) if self.watch or any(x.watch for _, x in self.family) else ()

    @property
    def _title(self) -> str:  # type: ignore[override]
        return f"Diagram of {self.title}"

    def to_dict(self) -> dict[str, Any]:
        if self.family:
            every = [{"label": name, **x.to_dict(), "style": ""} for name, x in self.family]
            return {
                "format": "scalerqec diagram 1",
                "title": self.title,
                "style": style("both"),
                "family": every,
            }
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
                    "cards": p.cards,
                }
                for p in self.parts
            ],
            "codes": dict(self.codes),
            "play": self.play,
            "same": dict(self.same),
            "watch": self.watch,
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
    noise: Iterable[Channel] = (),
) -> Part:
    """A picture with wires as a part of a page."""
    layout, noise = Layout(of, name, scope, outside or {}), [*noise]
    if of.language:
        color = _listing.python if of.language == "python" else _listing.clifford
        names = [w.name for w in of.wires if w.kind in ("bit", "block")]
        lines = color("\n".join(line for _, line in of.text), names)
    else:
        lines = [linked(line, layout.results, scope, "span") for _, line in of.text]
    rules = {x.rule for x in noise if x.rule}
    rows = [
        f'<div class="row-of-text"{marked([f"{name}:{n}"] if n else [], [f"rule {r}" for r in rules if r in said])}>{line}</div>'
        for (n, said), line in zip(of.text, lines, strict=True)
    ]
    return Part(
        name,
        title,
        layout.svg(""),
        tuple(rows),
        of.notes,
        folded,
        cards=cards(noise) if noise else "",
    )


def of_theorem(of: Any, status: str = "") -> Diagram:
    """The circuit with its noise and the assertions, the code with its logical operators and two examples of errors, the graph, and the decoder.

    ``status`` is for a proof with a record elsewhere.
    """
    from . import _event, _forms, _theorem

    main, others, noise = _theorem.pictures(of, status)
    parts = [drawn(main, "main", f"theorem {of.name}", noise=noise)]
    parts += _forms.ends_of(of.tree, main.ok)
    codes: dict[str, Any] = {}
    shown = _event.Shown(of)
    if drawing := shown.drawing():
        svg = _code.svg(drawing, shown.panels(), "", False)
        parts.append(Part("code", f"the code of {shown.name}", svg, kind="code"))
        codes[shown.name] = drawing.data()
    decoder = str(of.tree.decoder.head)
    graph = _event.graph(of)
    title = f"The graph that {decoder} gets"
    parts.append(Part("graph", title, _graph.svg(_graph.Drawing(graph), title, ""), kind="graph"))
    actual = {
        formal: str(a)
        for formal, a in zip(_formal(of.decoder), of.tree.decoder.arguments, strict=False)
    }
    for name, picture in others.items():
        scope, title = f"{name.partition(' ')[0]}:", f"{picture.about} {picture.title}"
        outside = actual if name == decoder else None
        folded = name != decoder or len(picture.wires) > SHOWN
        parts.append(drawn(picture, name, title, scope, outside, folded))
    status = status or str(of.proof.status)
    watch = watched(of.decoder, of.built.graph) if hasattr(of.built, "graph") else None
    return Diagram(of.name, tuple(parts), status, codes, _event.play(of, graph), watch=watch)


def _formal(decoder: Any) -> list[str]:
    tree = getattr(decoder, "tree", None)
    return [tree.syndrome if tree is not None else "s"]


def of_decoder(of: Any) -> Diagram:
    from . import _decoder

    main, others = _decoder.pictures(of)
    parts = [drawn(main, of.name, f"decoder {of.name}")]
    parts += [drawn(p, name, p.title, folded=True) for name, p in others.items()]
    return Diagram(of.name, tuple(parts), main.status)


def of_ours(of: Any) -> Diagram:
    """A decoder alone, at work on an example."""
    from . import _in_memory, _watch

    made = of_decoder(of)
    tree = isinstance(getattr(of, "tree", None), DecoderProgram)
    best, watch = (0, False), None
    for kind in _watch.EXAMPLES:
        example = _watch.example(*kind)
        run, said = _watch.asked(of, example, 1 if tree else 3)
        steps = None
        if said:
            steps = watched(of, example.model) if tree else _in_memory.data(of, run, said)
        rank = (_watch.solves(said, example), steps is not None)
        if rank[0] and rank > best:
            best, on, watch = rank, example, steps
        if best == (2, True):
            break
    if watch is None:
        return made
    part = Part("graph", on.name, _graph.svg(_graph.Drawing(on.graph), on.name, ""), kind="graph")
    play = {
        **_graph.play(on.graph),
        "decoder": of.name,
        "answer": "c",
        "answers": {},
        "event": "c ≠ L(T)",
        "none": False,
        "start": [*on.start],
    }
    return replace(made, parts=(part, *made.parts), play=play, watch=watch)


def watched(of: Any, on: Any, fired: Iterable[str] = ()) -> dict[str, Any] | None:
    """What a page needs to run this decoder step by step, if it can.

    Args:
        of: The decoder.
        on: The errors, or the graph that it gets.
        fired: For a decoder that gets a proof for each shot: the detectors of the shots, as ``"1,4"``. The page has the first ones.
    """
    from . import _decoder, _in_memory, _watch

    model = hasattr(on, "num_errors")
    try:
        if isinstance(getattr(of, "tree", None), DecoderProgram):
            data = _watch.data(of, of.graph(on) if model else on, *_decoder.numbered(of))
            return data and {**data, "holds": _holds(of), "state": state(of.proof.status)}
        if model and of.name in _in_memory.LAYOUTS:
            some = [tuple(map(int, x.split(","))) for x in fired if x]
            run = of.compile(unproved=True)(on)
            return _in_memory.data(of, run, [(), *some[: _in_memory.SHOTS]])
    except ValueError:  # the decoder is for other circuits
        pass
    return None


def _holds(of: Any) -> list[tuple[str, list[str], list[int]]]:
    """What holds in every turn of the loops of a decoder, for the page."""
    from . import _decoder

    def text(line: str) -> str:
        return linked(line, (), f"{of.name}:", "span")

    return [(text(head), [*map(text, facts)], own) for head, facts, own in _decoder.holds(of)]


def _family(
    of: Any, size: Callable[[Any], int], most: int, draw: Callable[[Any], Diagram]
) -> Diagram:
    """The diagram of something with open numbers."""
    from . import _family as family

    found = family.pictures(of, size, most, draw)
    return replace(found[0][1], title=of.name, family=tuple(found))


def _open(of: Any) -> bool:
    from ._family import open_numbers

    return bool(open_numbers(of))


def of_program(of: Any, page: str = "") -> Diagram:
    """A program in LogicalQ, and the codes that go in. Other pictures know it by the name ``page``."""
    from . import _logicalq

    if _open(of):
        return _family(of, lambda x: len(x.cases[0].qubits), 60, of_program)
    main, title = _logicalq.picture(of, PROGRAM), f"program {of.name}"
    qubits, page = [w.name for w in main.wires if w.kind == "qubit"], page or of.name
    if len(qubits) <= PROGRAM:
        parts = [drawn(main, page, title)]
    else:
        from . import _steps

        svg, left = _steps.svg(
            main.items, _steps.places(main.items, qubits, {}), qubits, title, page
        )
        text = replace(
            main, items=(), wires=main.wires[:1], bands=(), flows=(), notes=(*main.notes, *left)
        )
        parts = [replace(drawn(text, page, title), svg=svg, kind="steps")]
    codes = dict[str, Any]()
    for name, sheet, _ in _blocks(of.cases[0]):
        part, codes[name] = _of_block(name, sheet)
        parts.append(part)
    return Diagram(of.name, tuple(parts), main.status, codes)


def _blocks(case: Any, code: Any = None) -> list[tuple[str, Any, dict[int, int]]]:
    """At most two blocks of a program: the name, the code, and which qubit of the program is which one of the code.

    They go into the program. If none does, they come out of it, or it makes a block ``q`` of ``code`` and measures it.
    """
    for some in (case.inputs, case.outputs):
        found = [(n, b) for n, b in some.items() if getattr(b, "code", None) is not None]
        if found:
            return [(n, b.code, {q: i for i, q in enumerate(b)}) for n, b in found[:2]]
    if code is None:
        return []
    own = {f"q[{i}]": i for i in range(code.sheet.n)}
    left = [i for q, i in own.items() if q not in case.qubits]
    alone = [q for q in case.qubits if "[" not in q and "." not in q]
    if len(left) == len(alone) == 1:  # an injection prepares one qubit of the block by itself
        own[alone[0]] = left[0]
    return [("q", code.sheet, {n: own[q] for n, q in enumerate(case.qubits) if q in own})]


def _of_block(name: str, sheet: Any) -> tuple[Part, dict[str, Any]]:
    """The picture of the code of a block, and the data for the page."""
    title = f"{name} : {sheet.name} ⟦{sheet.n}, {sheet.k}⟧"
    drawing = _code.Drawing(_code.of_sheet(sheet), title, block=name)
    svg = _code.svg(drawing, drawing.panels(), "", False)
    return Part(f"code {name}", f"the code of {name}", svg, kind="code"), drawing.data()


def _called(noise: Any) -> str:
    """The name of a noise model with its strength, such as SI1000(p = 0.001)."""
    if name := getattr(noise, "name", ""):
        return name
    name, p = type(noise).__name__, getattr(noise, "error_rate", None)
    return f"{name.removesuffix('NoiseModel')}(p = {p:g})" if p else name


def of_trial(of: Any, noise: Any, decoder: Any = None, code: Any = None) -> Diagram:
    """An experiment as it is counted: the circuit with its noise, the graph of its detectors, the codes that go in, and the program itself.

    ``code`` is the one of a block ``q`` that the program makes and measures again.
    """
    from ..logicalq._trial import Trial
    from . import _errors, _logicalq, _steps

    program, title = of.program, f"{of.name} ∥ {_called(noise)}"
    # A picture is no result, so there is one without a proof, too. It says what is proved.
    of = Trial(program, of.repeat, of.observables, True, of.detectors)
    own = _logicalq.picture(program, PROGRAM)
    qubits = [w.name for w in own.wires if w.kind == "qubit"]
    names = {f"{i}": q for i, q in enumerate(program.cases[0].qubits) if q in qubits}
    blocks = _blocks(program.cases[0], code)
    if of.decides:
        circuit = None
        main = replace(of_dynamic(of.dynamic(), noise=noise, title=title, names=names), title=title)
    else:
        circuit = of.circuit(noise)
        at = _beside(circuit, [*map(int, names)], blocks) or _steps.places(
            own.items, [*names.values()], {}
        )
        main = of_stim(circuit, title, decoder, _steps.Board(names, at))
    parts, codes, same = [*main.parts], dict[str, Any](), dict[str, str]()
    for name, sheet, places in blocks:
        part, codes[name] = _of_block(name, sheet)
        parts.insert(len(codes), part)
        same.update({f"{q}": f"{name}[{i}]" for q, i in places.items()})
    play = main.play
    if codes and play and circuit is not None and any(":" in f"{e['on']}" for e in play["errors"]):
        few = _shortened(circuit)[0]
        ends = _errors.left(few, play["errors"])
        play = {**play, "errors": [{**e, "end": x} for e, x in zip(play["errors"], ends)]}
    if len(program.cases[0].qubits) <= PROGRAM:
        alone = of_program(program, "program")
        parts.append(replace(alone.parts[0], folded=False))
    status = str(of.proof.status)
    return replace(main, parts=tuple(parts), status=status, codes=codes, play=play, same=same)


def _beside(circuit: Any, qubits: Sequence[int], blocks: Sequence[Any]) -> Any:
    """Where the qubits stand if the program has one block of a code. Blocks whose checks have one qubit each, such as zeros, do not count."""
    from . import _steps

    shapes = [(_code.of_sheet(sheet), places) for _, sheet, places in blocks]
    shapes = [x for x in shapes if any(len(c) > 1 for c in x[0].checks)]
    if len(shapes) != 1 or len(shapes[0][1]) < shapes[0][0].n - 1:
        return None
    (shape, places) = shapes[0]
    found = _code.Drawing(shape).at
    return _steps.beside(circuit, qubits, places, found, shape.checks)


def _shortened(of: Any) -> tuple[Any, int, int]:
    """The circuit with its rounds in loops, and with only two of them if it has many detectors: these have all that there is to see."""
    from ._fold import folded, shortened

    of = folded(of)
    few, left, there = shortened(of) if of.num_detectors > MANY else (of, 0, 0)
    return few, left, there


def of_code(of: Any, status: str = "") -> Diagram:
    if _open(of):
        return _family(of, lambda x: 10**9 if x.sheet.wrong else x.sheet.n, 200, of_code)
    drawing, good = _code.of_code(of, status)
    return _of_drawing(drawing, good)


def _of_drawing(drawing: _code.Drawing, good: bool) -> Diagram:
    svg = _code.svg(drawing, drawing.panels(), "", good)
    part = Part("code", drawing.title, svg, kind="code")
    return Diagram(drawing.of.name, (part,), drawing.status, {drawing.block: drawing.data()})


def of_checks(checks: Sequence[str], title: str = "") -> Diagram:
    """A code from its checks as words, such as ``["XZZXI", "IXZZX", …]``. The logical operators are found."""
    return _of_drawing(_code.Drawing(_code.of_words(checks, title)), False)


def of_layers(of: Any) -> Diagram:
    """A code that is made of measurements: its checks, and what each layer measures."""
    title = f"a code of {len(of.layers)} layers of measurements ⟦{of.n}, {of.k}⟧"
    return _of_drawing(_code.Drawing(_code.of_layers(of), title), False)


def of_old(of: Any) -> Diagram:
    """A `StabCode`: its checks, and its logical operators if they are set."""
    shape = _code.of_stab(of)
    return _of_drawing(_code.Drawing(shape, f"{type(of).__name__} ⟦{shape.n}, {shape.k}⟧"), False)


def _reference(qubits: Iterable[int], names: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
    """The names for the wires of an experiment. The qubits that its program does not have are entangled with what goes in: a note says so."""
    others = [q for q in map(str, sorted(qubits)) if q not in names] * bool(names)
    if not others:
        return {**names}, []
    listed = ", ".join(others[:4]) + ", …" * (len(others) > 4)
    many = len(others) > 1
    note = (
        f"The reference {'qubits' if many else 'qubit'} {listed} {'are' if many else 'is'} entangled with what goes in, and {'have' if many else 'has'} "
        "no noise. So the last measurements say whether the lines of the specification hold"
    )
    return {**names, **{q: f"reference {q}" for q in others}}, [note]


def _main(
    lines: Sequence[Any],
    title: str,
    rows: Sequence[tuple[int, str]],
    notes: Sequence[str] = (),
    about: Mapping[str, Sequence[str]] | None = None,
    board: Any = None,
    matrices: Mapping[str, Any] | None = None,
    where: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[Part, tuple[Any, ...]]:
    """The lines of a circuit as a picture, and its steps: with a wire for each qubit, or with a picture for each time step if there are many qubits.

    Of some qubits one can know `where` they stand.
    """
    from . import _steps
    from ._text import Drawer

    names = {} if board is None else board.names
    d = Drawer(lines, about or {}, matrices or {})
    d.names, more = _reference(d.qubits, names)
    notes = [*notes, *more]
    if len(d.qubits) <= WIRES:
        main = d.picture(title, "circuit", rows, notes)
        return drawn(main, "main", title, noise=d.channels), main.items
    d = Drawer(lines, about or {}, matrices or {}, most=(LARGE, 60 * LARGE))
    qubits = [f"{q}" for q in sorted(d.shown)]
    items = d.items(lines)
    if board is None:
        known = {**_steps.coordinates(lines), **(where or {})}
        at = _steps.places(items, qubits, known, where is not None)
    else:
        qubits, at = [*names], board.at
    svg, left = _steps.svg(items, at, qubits, title, names=names)
    if len(d.qubits) > LARGE:
        left.append(f"Here are the first {LARGE} of {len(d.qubits)} qubits")
    left += [f"The text has {len(rows)} lines, and here are the first {ROWS}"] * (len(rows) > ROWS)
    text = Picture(
        title, "circuit", (Wire("q", "q"),), (), text=tuple(rows[:ROWS]), language="circuit"
    )
    listed = drawn(text, "main", title, noise=d.channels)
    return replace(listed, svg=svg, notes=(*notes, *left), kind="steps"), items


def of_circuit(of: Any, title: str = "", decoder: Any = None) -> Diagram:
    """A circuit with the noise of a model: each star knows its rule. With detectors it has their graph, too, and a click on a star shows what this error flips."""
    from . import _circuit
    from ._fold import folded

    status = str(of.proof.status)
    if len(short := folded(of.without)) < len(of.without):
        of = of.noise.on(short, of.resting or None)
    read = _circuit.Reader(of)
    title = title or f"a circuit ∥ {of.noise.name}"
    notes = _circuit.given(of.noise)
    circuit = None if of.why or of.noise.missing else of.circuit
    return replace(_linked(read.lines, circuit, title, read.rows, notes, decoder), status=status)


def _linked(
    lines: Sequence[Any],
    circuit: Any,
    title: str,
    rows: Sequence[tuple[int, str]],
    notes: Sequence[str] = (),
    decoder: Any = None,
    matrices: Mapping[str, Any] | None = None,
) -> Diagram:
    """The picture of these lines, and what the errors do in a ``stim.Circuit`` that says the same, if there is one with detectors."""
    from . import _circuit, _errors

    if circuit is None or not circuit.num_detectors:
        return Diagram(title, (_main(lines, title, rows, notes, matrices=matrices)[0],))
    less = _shortened(circuit) if circuit.num_detectors > MANY else (circuit, 0, 0)
    at = _circuit.same_places(lines, less[0])
    about = {at[k].place: v for k, v in _errors.places(less[0]).items() if k in at}
    main, items = _main(lines, title, rows, notes, about, matrices=matrices)
    return _seen(main, items, circuit, less, title, decoder, at)


def of_noise(of: Any) -> Diagram:
    """A noise model on a small circuit, with its rules."""
    from . import _circuit
    from ._text import Drawer, lines_of

    of, chosen = _circuit.example(of)
    circuit = _circuit.sample(of)
    if not hasattr(of, "on"):  # a model without a text
        noisy = of.apply(circuit)
        d = Drawer(lines_of(noisy))
        title = f"{_called(of)} on a small circuit"
        main = d.picture(title, "noise", [*enumerate(str(noisy).splitlines(), 1)])
        return Diagram(title, (drawn(main, "main", title, noise=d.channels),))
    title, rows = f"noise {of.title}", [(0, x) for x in str(of.program).splitlines()]
    if not len(circuit):
        note = "There is no small circuit for all rules of this model: they name qubits, or operations at the same time"
        empty = Drawer(()).picture(title, "noise", rows, [*_circuit.given(of), *chosen, note])
        return Diagram(
            of.title, (drawn(replace(empty, language=""), "main", title),), str(of.proof.status)
        )
    d = Drawer(_circuit.Reader(of.on(circuit)).lines)
    main = d.picture(
        title,
        "noise",
        rows,
        ["On a small circuit with an operation of each kind", *chosen, *_circuit.given(of)],
    )
    main = replace(main, items=(*main.items, *_circuit.promised(of)), language="")
    part = drawn(main, "main", title, noise=d.channels)
    return Diagram(of.title, (part,), str(of.proof.status))


def of_text(
    of: Any,
    title: str = "a circuit",
    matrices: Mapping[str, Any] | None = None,
    decoder: Any = None,
) -> Diagram:
    """A text in the language of Stim, also with leakage, rotations, ``IF`` and ``WHILE``. The ``matrices`` are those of ``LEVEL_TRANSITION``.

    With leakage it has the graph for the errors that a decoder takes the leaks for, and a click on a star shows what they flip.
    """
    import stim

    from ..leakage import folded
    from ._text import lines_of

    if isinstance(of, str):
        with contextlib.suppress(ValueError):
            return of_stim(stim.Circuit(of), title)
    rows, believed = [*enumerate(str(of).splitlines(), 1)], None
    with contextlib.suppress(
        ValueError
    ):  # it has gates or lines for which there is no such circuit
        believed = stim.Circuit(folded(f"{of}\n", matrices))
    return _linked(lines_of(of), believed, title, rows, (), decoder, matrices)


def of_experiment(of: Any) -> Diagram:
    """What an experiment samples: its circuit or its program with the noise, and what its decoder gets."""
    from ..feedback.experiment import ProgramExperiment
    from ..leakage import LeakageExperiment

    if isinstance(of, ProgramExperiment):
        return of_dynamic(of.counting.reading.program, noise=of.counting.reading.noise)
    title = "the circuit of an experiment"
    if not isinstance(of, LeakageExperiment):
        return of_text(of.text, title)
    return of_text(of.text, title, of.options["transitions"], of.decoder)


def of_stim(
    of: Any,
    title: str = "a circuit",
    decoder: Any = None,
    board: Any = None,
    where: Mapping[str, tuple[float, float]] | None = None,
) -> Diagram:
    """A circuit, and the graph of its detectors. A click on a star shows what this error flips, and what the decoder says."""
    from . import _errors
    from ._fold import folded
    from ._text import lines_of

    of = folded(of)
    less = _shortened(of)
    rows = [*enumerate(str(of).splitlines(), 1)]
    main, items = _main(lines_of(of), title, rows, (), _errors.places(less[0]), board, where=where)
    return _seen(main, items, of, less, title, decoder)


def _seen(
    main: Part,
    items: tuple[Any, ...],
    of: Any,
    less: tuple[Any, int, int],
    title: str,
    decoder: Any = None,
    at: Mapping[str, Any] | None = None,
) -> Diagram:
    """The picture of a circuit with the graph of its detectors, and what each error does.

    Args:
        main: The picture.
        items: Its steps.
        of: The circuit.
        less: What `_shortened` makes of it.
        title: Its name.
        decoder: Who answers.
        at: The step of the picture for each place of the circuit, if the picture has other lines.
    """
    from . import _errors

    few, left, there = less
    name = "The graph that a decoder sees" + f", with {left} of the {there} rounds" * bool(there)
    name += ", with leaks as errors" * any(x.leak for x in (at or {}).values())
    model, note = (
        _model(few)
        if of.num_detectors + of.num_observables and of.without_noise() != of
        else (None, "")
    )
    main = replace(main, notes=(note, *main.notes)) if note else main
    if model is None:
        return Diagram(title, (main,))
    every = _graph.of_model(model)
    graph = _graph.part(every)
    drawing = _graph.svg(_graph.Drawing(graph), name, "")
    parts = (main, Part("graph", name, drawing, kind="graph"))
    errors = _errors.happen(few) if graph is every else []
    if at is not None:
        errors = [
            {**e, "on": x.place, "name": "a leak, for the decoder " * x.leak + e["name"]}
            for e in errors
            if (x := at.get(e["on"]))
        ]
    if not errors:
        shown = _graph.play(graph)
        if decoder is not None:
            shown.update(_errors.answers(model, [e["d"] for e in shown["errors"]], decoder))
        return Diagram(title, parts, "", {}, shown)
    errors += _errors.silent(items, errors)
    return Diagram(title, parts, "", {}, _errors.play(errors, graph, model, decoder))


def _model(of: Any) -> tuple[Any, str]:
    """The errors of a circuit in parts, and what there is to say about them. None if Stim makes no graph of it."""
    parts = {"decompose_errors": True, "ignore_decomposition_failures": True}
    try:
        return of.detector_error_model(**parts), ""
    except ValueError:
        try:
            model = of.detector_error_model(**parts, approximate_disjoint_errors=True)
        except ValueError as error:
            return None, f"Stim makes no graph of it: {str(error).splitlines()[0]}"
    note = "Some errors exclude each other. The graph has them as if they were independent"
    return model, note


def of_wrapped(of: Any) -> Diagram:
    """A `scalerqec.Decoder`: what it promises if it has a specification, and its circuit or its graph with its answers."""
    source = of._source
    title = f"What {of.name} decodes"
    made = (
        of_model(source, title, of) if hasattr(source, "num_errors") else of_stim(source, title, of)
    )
    if of.specified is None:
        return made
    if not hasattr(source, "num_errors"):
        source = _model(_shortened(source)[0])[0]
    watch = None
    if made.play and source is not None and any(p.name == "graph" for p in made.parts):
        watch = watched(of.specified, source, made.play.get("answers", ()))
    return replace(made, parts=(*made.parts, *of_decoder(of.specified).parts), watch=watch)


def of_dynamic(
    of: Any,
    *args: Any,
    noise: Any = None,
    title: str = "",
    names: Mapping[str, str] | None = None,
) -> Diagram:
    """A `scalerqec.dynamic` program: its loops, both sides of each decision, and the programs that it calls behind their boxes.

    ``title`` and the ``names`` of its qubits are for one that comes from another program.
    """
    from . import _dynamic
    from ._text import Drawer

    (found, more), parts = _dynamic.lines_of(of, args, noise), list[Part]()
    for name, (source, lines) in found.items():
        first = not parts
        d = Drawer(
            lines,
            opens={n: n for n in found},
            rows={} if source else _dynamic.rows(of),
            counts=False,
        )
        d.names, notes = _reference(d.qubits, names or {})
        text = source.lines if source else of.text.splitlines()
        about = title if first and title else f"program {name}" if name != "program" else name
        rows = [*enumerate(text, 1)]
        while rows and not rows[0][1].strip():
            del rows[0]
        notes += more * first
        main = d.picture(about, "program", rows, notes, "python" if source else "circuit")
        scope = "" if first else f"{name}:"
        parts.append(drawn(main, name, about, scope, folded=not first, noise=d.channels))
    return Diagram(of.__name__, tuple(parts))


def of_blocks(of: Any, noise: Any = None, decoder: Any = None) -> Diagram:
    """A `scalerqec.Program`: its operations on whole blocks, the codes of the blocks, what a surgery and a scheme are, and its circuit."""
    from . import _blocks

    circuit, title = of.circuit(), "a program on blocks of a code"
    if noise is None:
        below = of_stim(circuit, "its circuit", decoder, where=_blocks.places(of))
    else:
        below = diagram(circuit, noise=noise, decoder=decoder)
    if not of.steps:
        return below
    found, steps = _blocks.picture(of.steps, title, of.scheme, notes=_blocks.observables(of))
    parts, codes, same = [drawn(found, "blocks", title)], dict[str, Any](), dict[str, str]()
    kinds = dict[str, list[tuple[str, Any]]]()
    shapes = dict[int, str]()
    since = dict[str, int]()
    for line, step in enumerate(of.steps, 1):
        for name, held in step.after.items():
            if id(code := held.code) not in shapes:
                shapes[id(code)] = repr(_code.of_matrices(code))
            some = kinds.setdefault(shapes[id(code)], [])
            since.setdefault(shapes[id(code)], line)
            if all(name != n for n, _ in some):
                some.append((name, held))
    for some in [*kinds.values()][:MOST]:
        name, held = some[0]
        shape = _code.of_matrices(held.code)
        while name in codes:  # the same block with another code
            name += "′"
        names = ", ".join(n for n, _ in some)
        new = f", new in line {since[shapes[id(held.code)]]}" * (name != some[0][0])
        drawing = _code.Drawing(shape, f"{names} : ⟦{shape.n}, {shape.k}⟧{new}", block=name)
        svg = _code.svg(drawing, drawing.panels(), "", False)
        parts.append(Part(f"code {name}", f"the code of {names}", svg, kind="code"))
        codes[name] = drawing.data()
        same |= {str(q): f"{name}[{i}]" for i, q in enumerate(held.qubits.tolist())}
    for name, joined in [*steps.joined.items()][:MOST]:
        block = "joined" + "′" * sum(x.startswith("joined") for x in codes)
        drawing, panels = _blocks.joining(joined, block)
        svg = _code.svg(drawing, panels, "", False)
        codes[block] = drawing.data()
        parts.append(Part(name, drawing.title, svg, kind="code", folded=True))
    parts += _opened(steps)
    return Diagram(
        title, (*parts, *below.parts), "", {**below.codes, **codes}, below.play, (), same
    )


def _opened(steps: Any) -> list[Part]:
    """What the boxes for rounds and for checks open: the circuit for one check, or a round on whole blocks with all that it opens itself."""
    from . import _blocks

    parts = dict[str, Part]()
    for name, (step, inside) in steps.rounds.items():
        scheme = _blocks.used(step, steps.scheme)
        title = f"a round of the scheme {scheme.name}"
        found, more = _blocks.picture(inside, title, scheme.gadgets, step.before)
        parts[name] = drawn(found, name, title, f"{name}:", folded=True)
        parts |= {p.name: p for p in _opened(more)}
    for name, (scheme, kind, weight) in steps.gadgets.items():
        parts[name] = _gadget(scheme, kind, weight, name)
    return [*parts.values()]


def _gadget(scheme: Any, kind: str, weight: int, name: str = "") -> Part:
    """How a scheme measures a check of this kind and weight."""
    from . import _blocks
    from ._text import Drawer, lines_of

    text, names, notes = _blocks.gadget(scheme, kind, weight)
    d = Drawer(lines_of(text))
    d.names = names
    title = f"how the scheme {scheme.name} measures {' and '.join('·'.join([letter] * weight) for letter in kind)}"
    main = d.picture(title, "circuit", [*enumerate(str(text).splitlines(), 1)], notes)
    return drawn(main, name or "main", title, f"{name}:" * bool(name), folded=bool(name))


def of_scheme(of: Any) -> Diagram:
    """How a scheme measures checks: the circuit for one of weight four, or a round on a block of the seven-qubit code."""
    from ..codes import color_code
    from ..logical import Program
    from ..schemes import OnBlocks

    title = f"the scheme {of.name}"
    if not isinstance(of, OnBlocks):
        kinds = ["XZ"] if of.x is None and of.both is not None else ["X", "Z"]
        parts = [_gadget(of, k, 4, f"{of.name} {k}4") for k in kinds]
        return Diagram(title, tuple(replace(p, folded=False) for p in parts))
    p = Program(scheme=of)
    p.idle(1, p.block(color_code(3), name="q"))
    made = of_blocks(p)
    first = next(x for x in made.parts if x.name.startswith("round "))
    others = (x for x in made.parts if x not in (first, made.parts[0]))
    return replace(made, title=title, parts=(replace(first, folded=False), *others))


def of_model(of: Any, title: str = "The graph that a decoder sees", decoder: Any = None) -> Diagram:
    from . import _errors

    graph = _graph.part(_graph.of_model(of))
    svg = _graph.svg(_graph.Drawing(graph), title, "")
    shown = _graph.play(graph)
    if decoder is not None:
        shown.update(_errors.answers(of, [e["d"] for e in shown["errors"]], decoder))
    return Diagram(title, (Part("graph", title, svg, kind="graph"),), "", {}, shown)


@plain()
def diagram(of: Any, *args: Any, noise: Any = None, decoder: Any = None) -> Diagram:
    """The pictures of anything that ScaLERQEC has a program for.

    Args:
        of: A theorem, a rate of `memory_rate` and its kind, a program, a noise model alone or on a circuit, a decoder, a code or a family of codes, a pair of check matrices, the
            checks of a code as words such as ``["XXXX", "ZZZZ"]``, a ``stim.DetectorErrorModel``, a ``stim.Circuit``, a text of a circuit, also with leakage,
            ``IF`` and ``WHILE``, a `scalerqec.dynamic` program, or an experiment with one of them.
        args: The arguments of a `scalerqec.dynamic` program.
        noise: A noise model for an experiment such as ``SurfaceRound(3).memory(3)``, a circuit, or a `scalerqec.dynamic` program.
        decoder: Who answers when a click on the diagram of a circuit or of its errors makes an error: whatever `scalerqec.Decoder` takes, such
            as ``"bposd"``. Otherwise it is PyMatching.

    Raises:
        TypeError: If there is no picture for it.
    """
    import stim

    from .. import decoding
    from ..claims.schemes.form import Form
    from ..claims.schemes.found import FoundRate
    from ..claims.theorems import Theorem
    from ..feedback.program import Dynamic, dynamic
    from ..language import clifford
    from ..logical import Program as Blocks
    from ..logicalq._code import Code
    from ..logicalq._noise import Noise
    from ..logicalq._noise_on import NoisyCircuit
    from ..logicalq._program import Program
    from ..logicalq._trial import Trial
    from ..proved import Entry
    from ..QEC.floquet import MeasurementCode
    from ..QEC.gadgets import Gadgets
    from ..QEC.ldpc import CheckMatrices
    from ..QEC.qeccircuit import StabCode
    from ..rare.experiment import Experiment
    from ..schemes import OnBlocks
    from ..specified import Specified

    if isinstance(of, Dynamic):
        return of_dynamic(of, *args, noise=noise)
    if args:
        raise TypeError("only a dynamic program has arguments")
    if noise is not None and isinstance(of, Trial):
        return of_trial(of, noise, decoder)
    if isinstance(of, Blocks):
        return of_blocks(of, noise, decoder)
    if noise is not None:
        if not isinstance(of, (str, stim.Circuit)):
            raise TypeError(
                "noise goes on an experiment such as SurfaceRound(3).memory(3), a circuit or a dynamic program, "
                f"not on {type(of).__name__}"
            )
        try:
            circuit = stim.Circuit(str(of))
        except ValueError:  # a text with IF, WHILE or names
            return of_dynamic(dynamic(str(of)), noise=noise)
        on = noise.on(circuit) if isinstance(noise, Noise) else None
        if on and decoder is not None and not on.why:
            return of_circuit(on, decoder=decoding.Decoder(on.circuit, decoder))
        of = on if on and decoder is None else noise.apply(circuit)
    if decoder is not None:
        if isinstance(of, str):
            of = stim.Circuit(of)
        if not isinstance(of, (stim.Circuit, stim.DetectorErrorModel)):
            raise TypeError("a decoder is asked about a circuit or a stim.DetectorErrorModel")
        of = decoding.Decoder(of, decoder)
    from ._forms import of_form

    kinds: list[tuple[type | tuple[type, ...], Callable[[Any], Diagram]]] = [
        (Theorem, of_theorem),
        (FoundRate, lambda x: of_form(x.by, str(x.proof.status), code=x.code)),
        (Form, of_form),
        (Program, of_program),
        (Trial, lambda x: of_program(x.program)),
        (Code, of_code),
        (Specified, of_ours),
        (decoding.Decoder, of_wrapped),
        (Experiment, of_experiment),
        (NoisyCircuit, of_circuit),
        (CheckMatrices, lambda x: _of_drawing(_code.Drawing(_code.of_matrices(x)), False)),
        (MeasurementCode, of_layers),
        (StabCode, of_old),
        ((Gadgets, OnBlocks), of_scheme),
        (stim.DetectorErrorModel, of_model),
        (stim.Circuit, of_stim),
        (Noise, of_noise),
        (clifford.Program, of_text),
        (Entry, lambda x: diagram(x.load())),
        (str, of_text),
    ]
    for kind, make in kinds:
        if isinstance(of, kind):
            return make(of)
    if isinstance(of, Sequence) and of and all(isinstance(x, str) for x in of):
        return of_checks(of)
    if hasattr(of, "apply"):
        return of_noise(of)
    raise TypeError(f"there is no diagram of {type(of).__name__}")


def shown(of: Any) -> str:
    """The diagram of something for a notebook that shows it, or "" if it is so large that it should not be drawn without being asked."""
    from ..decoding import Decoder
    from ..logical import Program as Blocks
    from ..logicalq._code import Code
    from ..logicalq._noise_on import NoisyCircuit
    from ..logicalq._program import Program
    from ..logicalq._trial import Trial
    from ..QEC.floquet import MeasurementCode
    from ..QEC.ldpc import CheckMatrices

    if isinstance(of, Trial):
        of = of.program
    if not _open(of):
        large = {
            Program: lambda: len(of.cases[0].qubits) > QUICK,
            Code: lambda: of.sheet.n > QUICK or of.sheet.wrong,
            NoisyCircuit: lambda: of.without.num_qubits > QUICK or len(of.without) > 20 * QUICK,
            CheckMatrices: lambda: of.n > QUICK,
            MeasurementCode: lambda: of.n > QUICK,
            Blocks: lambda: sum(b.code.n for b in of.blocks) > QUICK,
            Decoder: lambda: len(str(of._source)) > 1000 * QUICK,
        }
        if any(isinstance(of, kind) and too() for kind, too in large.items()):
            return ""
    return diagram(of)._repr_html_()


__all__ = ["Diagram", "Part", "diagram", "esc", "shown"]
