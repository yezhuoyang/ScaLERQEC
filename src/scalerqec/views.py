"""A view of a proof that people or their agent write, as a Python function that is read and not called::

    @view(Rep3Memory)
    def short(p):
        u = 3 * p**2 * (1 - p) + p**3
        fold(3, 5, 7)
        say(6, "The decoder sees the same d for T and for T·A, so it gives one answer. It fits only one of them.")
        example(6, T={X[0]})

* ``u = …`` is a short name for an expression in the lines;
* ``fold(3, 5)`` closes lines;
* ``say(6, "…")`` puts words below a line, in “ ”, and ``say("…")`` below the theorem. Nobody checks them;
* ``example(6, T={X[0]})`` runs the case with these errors, for a line of a theorem.

A view changes how a proof looks, and never what is proved. The theorem and its status always stand above it, and a line that is not proved
cannot be closed. ``short.python`` is the same function with a mark for each line that it speaks about::

    @view(Rep3Memory, of="3:6b1f0c 5:0a9d3e 6:c41d77 7:58be02")

If one of these lines later says something else, the view names it, and leaves out what it said about it.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
from typing import Any, NoReturn

from .claims.theorem_python import Reader
from .language.changes import Changes
from .language.lines import PAGE, Line
from .language.python import Function, quietly
from .language.shown import Text, listed
from .language.view import Tree, View, has, tree_of, wrapped
from .language.words import word

_BEFORE, _AFTER = r"(^|[=≤≥≠∧∨,;:(\[{]\s?)", r"(?=$|\s?[=≤≥≠∧∨,;:)\]}])"
"""What stands beside an expression that is a whole part of a line."""
WHOLE = "⊨"
"""The name of the whole proof, for its mark."""


def _only(what: str) -> NoReturn:
    raise ValueError(f"{what} can only stand in a function with @view")


@word
def fold(*lines: int | float | str) -> None:
    """Closes these lines of the proof. They are counted behind the ``▸`` of a line that needs them.

    Example: ``fold(3, 5)``, and ``fold("3a")`` for a line whose number has a letter.
    """
    _only("fold(...)")


@word
def say(line: int | float | str, words: str = "") -> None:
    """Puts words below a line, in “ ”. They are an explanation, and nobody checks them.

    Without a line, as in ``say("Two flips look like one.")``, they stand below the theorem, for the idea of the proof.
    """
    _only("say(...)")


@word
def example(line: int | float | str, T: Any) -> None:
    """Runs the case with these errors, and puts what comes out below a line of a theorem.

    Example: ``example(6, T={X[0], X[2]})``, or ``T={X(q[0]), Z(r)}`` if there is more than one register.
    """
    _only("example(...)")


class Written(View):
    """A view that people or their agent have written.

    Attributes:
        name: Its name.
        marks: A mark for each line that it speaks about, by its number. For the whole proof this is ⊨.
        gone: The lines that say something else than when it was written, and names for what is no longer there.
    """

    def __init__(self, function: Callable[..., Any], proof: Any, of: str, lines: int) -> None:
        self.source, self.proof, self.known = Function(function), proof, dict(_marks(of))
        self.name, self.marks, self.gone = self.source.name, dict[str, str](), list[str]()
        self._short, idea = dict[str, str](), list[str]()
        self._whole = tree = proof.tree
        self._plain = View(tree, lines)
        self._there = self._plain.line | {x.number: x for x in tree.every}
        shut, said = list[str](), list[tuple[str, str, Sequence[str]]]()
        others = (*self.source.requires, *(x.of for x in self.source.ensures))
        for part in (*others, self.source.result):
            if part:
                self.source.fail("a view has names, fold(...), say(...) and example(...)", part)
        for given in self.source.parameters:
            if not any(has(text, given.name) for text in _texts(tree)):
                self._lost(given.name, f"{given.name} is no name in this proof", given.node)
        for node in self.source.body:
            call = node.value if isinstance(node, ast.Expr) else node
            called = self.source.called(call)
            if found := self.source.assigned(node):
                tree = self._named(tree, *found)
            elif called is fold:
                assert isinstance(call, ast.Call)
                if call.keywords:
                    self.source.fail("write the numbers of the lines, as in fold(3, 5)", call)
                shut += [self._first(line) for x in call.args if (line := self._folded(x))]
            elif called is say:
                assert isinstance(call, ast.Call)
                words = self._words(call)
                if len(call.args) == 1:
                    idea += self._of_all(words)
                else:
                    said += self._told(call.args[0], words)
            elif called is example:
                assert isinstance(call, ast.Call)
                said += self._run(call)
            elif not isinstance(node, ast.Pass):
                self.source.refuse(node)
        ours = [n for n in tree.letters if n not in proof.tree.letters] + ["“ ”"] * bool(
            said or idea
        )
        head = tree.known
        if ours:
            are = "are" if said or idea or len(ours) > 1 else "is"
            head += f"\n  view {self.name}: {listed(ours)} {are} not from the proof"
        if self.gone:
            left = listed(self.gone)
            head += f"\n  ⚠ the proof has changed: left out is what the view says about {left}"
        tree = replace(tree, known=head)
        results = getattr(proof, "results", ())
        super().__init__(tree, lines, results, shut=tuple(shut), said=said, idea=idea)

    # The parts of the function

    def _lost(self, name: str, why: str, node: ast.AST) -> None:
        """Something in the function is not in the proof. This is a mistake, or the proof has changed since its marks were written."""
        if name not in self.known and not (self.known and isinstance(node, ast.arg)):
            self.source.fail(why, node)
        self.gone += [name] * (name not in self.gone)

    def _line(self, node: ast.expr) -> Line | None:
        """The line with this number. None if it says something else than its mark."""
        if not isinstance(node, ast.Constant) or not isinstance(node.value, (int, float, str)):
            self.source.fail('write the number of a line, such as 3 or "3a"', node)
        text = ast.get_source_segment(self.source.source, node) or ""  # 3.10 is not 3.1
        number = node.value if isinstance(node.value, str) else text
        found: Line | None = self._there.get(number)
        mark = _mark(self._whole, found) if found else ""
        if found is None or self.known.get(number, mark) != mark:
            there = listed(self._plain.open_)
            self._lost(number, f"there is no line {number}: open are {there}", node)
            return None
        self.marks[number] = mark
        return found

    def _folded(self, node: ast.expr) -> Line | None:
        """``fold(3)``"""
        found = self._line(node)
        shown = found and self._plain.of[self._first(found)]
        if found and (found.gap or shown in self._plain.proved):
            what = "is not proved" if found.gap else "says what is proved"
            self.source.fail(f"line {found.number} {what}: it stays open", node)
        return found

    def _first(self, line: Line) -> str:
        """The number of the first line of the proof that this one stands for, often its own."""
        there = {x.number for x in self._whole.every}
        return next(n for n in line.numbers if n in there)

    def _of_all(self, words: list[str]) -> list[str]:
        """These rows about the whole proof. None if it is another one than when they were written."""
        mark = _whole(self._whole)
        if self.known.get(WHOLE, mark) != mark:
            self.gone.append("the whole proof")
            return []
        self.marks[WHOLE] = mark
        return words

    def _told(
        self, node: ast.expr, rows: Sequence[str] | Callable[[Line], Sequence[str]]
    ) -> list[tuple[str, str, Sequence[str]]]:
        """These rows for the line with this number."""
        found = self._line(node)
        try:
            told = found and (rows(found) if callable(rows) else rows)
            return [(self._first(found), found.number, told)] if found and told else []
        except ValueError as error:
            self.source.fail(str(error), node)

    def _words(self, node: ast.Call) -> list[str]:
        """The rows for the words of ``say(6, "…")`` or ``say("…")``."""
        words = node.args[-1] if len(node.args) in (1, 2) and not node.keywords else None
        if not isinstance(words, ast.Constant) or not isinstance(words.value, str):
            self.source.fail('write the line and the words, as in say(6, "…")', node)
        text = " ".join(words.value.translate(str.maketrans("“”▸▾", "‘’››")).split())
        return [*wrapped("“", f"{text}”", PAGE - 20)]

    def _run(self, node: ast.Call) -> list[tuple[str, str, Sequence[str]]]:
        """``example(6, T={X[0]})``"""
        run = getattr(self.proof, "example", None)
        if run is None:
            self.source.fail(
                "example(...) runs a case of a theorem, and this proof is of something else", node
            )
        if len(node.args) != 1 or [k.arg for k in node.keywords] != ["T"]:
            self.source.fail("write the line and the errors, as in example(6, T={X[0]})", node)
        errors = node.keywords[0].value
        if ast.unparse(errors) in ("{}", "set()"):
            errors = ast.Set([])
        if not isinstance(errors, ast.Set):
            self.source.fail("write the errors as a set, as in T={X[0], X[2]}", errors)
        names = [*map(ast.unparse, errors.elts)]
        return self._told(node.args[0], lambda line: run(line, names))

    def _named(self, tree: Tree, to: ast.expr, value: ast.expr) -> Tree:
        """``u = …``: the lines with this name for the expression."""
        if not isinstance(to, ast.Name):
            self.source.fail("write one name for an expression, as in u = 3 * p**2", to)
        name, text = to.id, str(Reader(self.source).read(value))
        lines = tuple(_with(line, _put(name, text)) for line in tree.lines)
        if any(has(x, name) for x in _texts(tree)):
            self._lost(name, f"{name} stands in this proof already: take another name", to)
        elif lines == tree.lines:
            self._lost(name, f"no line has {text} as a whole part", value)
        else:
            ours = {k: v for k, v in tree.letters.items() if k in self._short}
            self.marks[name], self._short[name] = _digest(text), text
            return replace(tree, lines=lines, letters={**ours, name: text, **tree.letters})
        return tree

    @property
    def python(self) -> Text:
        """The function with a mark for each line that it speaks about."""
        return self._written(self.source.source.split("\n"), self.marks)

    def _written(self, rows: Sequence[str], marks: Mapping[str, str]) -> Text:
        """The function with these rows and these marks."""
        of = [f'of="{" ".join(f"{k}:{v}" for k, v in marks.items())}"'] * bool(marks)
        above = f"# for @view(…): {''.join(of)}"
        for call in self.source.tree.decorator_list:
            if isinstance(call, ast.Call):
                given = [*call.args, *(k for k in call.keywords if k.arg != "of")]
                texts = [ast.get_source_segment(self.source.source, x) or "" for x in given]
                above = f"@{ast.unparse(call.func)}({', '.join([*texts, *of])})"
        return Text("\n".join([above, *rows[self.source.tree.lineno - 1 :]]).rstrip())

    @property
    def _proof(self) -> Tree:
        return self._whole

    def changes(self, new: Any) -> Changes:
        """What has changed from the proof of this view to another one. ``.python`` of it is this function for the new proof."""
        found = super().changes(new)
        lines, marks = {x.number: x for x in found.new.every}, dict[str, str]()
        here = dict[str, str]()
        rows, body = self.source.source.rstrip().split("\n"), len(self.source.body)

        def moved(node: ast.expr) -> str:
            """The number of the same line in the new proof, as it is written, or ""."""
            text = ast.get_source_segment(self.source.source, node) or ""
            to = found.same.get(text.strip("\"'"), "")
            if to in lines:
                here[to] = _mark(found.new, lines[to])
            return to if re.fullmatch(r"(\d+(\.\d+)?)?", to) else f'"{to}"'

        for node in reversed(self.source.body):  # the rows before it stay where they are
            first, last = node.lineno - 1, node.end_lineno or node.lineno
            here = {}
            own, room = rows[first:last], " " * node.col_offset
            again = [f"{room}# {'write again: ' * (not k)}{x.strip()}" for k, x in enumerate(own)]
            if to := self.source.assigned(node):
                name = ast.unparse(to[0])
                put = _put(name, self._short.get(name, name))
                if any(put(x.text) != x.text for x in lines.values()):
                    here[name] = _digest(self._short[name])
                    again = own
            elif self.source.called(node.value) is fold:  # type: ignore[attr-defined]
                each = {ast.unparse(x): moved(x) for x in node.value.args}  # type: ignore[attr-defined]
                kept, gone = [x for x in each.values() if x], [k for k, x in each.items() if not x]
                again = [f"{room}fold({', '.join(kept)})"] * bool(kept)
                again += [f"{room}# write again: fold({', '.join(gone)})"] * bool(gone)
            elif len(node.value.args) == 1 and self.source.called(node.value) is say:  # type: ignore[attr-defined]
                if _whole(found.new) == _whole(found.old):
                    here[WHOLE], again = _whole(found.new), own
            elif number := moved(x := node.value.args[0]):  # type: ignore[attr-defined]
                own[0] = f"{own[0][: x.col_offset]}{number}{own[0][x.end_col_offset :]}"
                again = own
            body -= all(x.strip().startswith("#") for x in again)
            rows[first:last], marks = again, here | marks
        rows += ["    pass"] * (not body)
        found.python = self._written(rows, marks)
        return found


def _put(name: str, text: str) -> Callable[[str], str]:
    """Writes a name where the expression with this text is a whole part."""
    part = f"{_BEFORE}{re.escape(text)}{_AFTER}"
    return lambda x: re.sub(part, lambda m: f"{m[1]}{name}", x)


def _texts(tree: Tree) -> list[str]:
    """All texts of a proof in which a name can be."""
    return [tree.head, *(x.text for x in tree.every), *tree.letters, *tree.letters.values()]


def _with(line: Line, put: Callable[[str], str]) -> Line:
    """The same line and body, with other texts."""
    parts = line.parts and (put(line.parts[0]), put(line.parts[1]), put(line.parts[2]))
    return replace(
        line,
        rows=tuple(replace(row, text=put(row.text)) for row in line.rows),
        under=tuple(_with(x, put) for x in line.under),
        parts=parts,
    )


def _mark(tree: Tree, line: Line) -> str:
    """A short mark of what a line says, and of what it speaks about."""
    says = [part for row in line.rows for part in (row.text, row.by, row.why)]
    about = tree.speaks(line)
    return _digest(*says, *about, *about.values())


def _whole(tree: Tree) -> str:
    """A short mark of a whole proof: what it proves, about what, and all lines."""
    says = (part for x in tree.every for row in x.rows for part in (row.text, row.by, row.why))
    return _digest(tree.head, *tree.about.values(), *says)


def _digest(*texts: str) -> str:
    return sha256("\n".join(texts).encode()).hexdigest()[:6]


def _marks(of: str) -> list[tuple[str, str]]:
    found = re.findall(r"(\S+):([0-9a-f]{6})", of)
    if len(found) != len(of.split()):
        raise ValueError('of="…" has marks that ScaLERQEC writes: see .python of the view')
    return found


def view(
    proof: Any, /, *, of: str = "", lines: int = 12
) -> Callable[[Callable[..., Any]], Written]:
    """Reads a view of a proof from the function below it, see :mod:`scalerqec.views`.

    Args:
        proof: A proof with lines, or something that has one: a theorem, a decoder, a program, or both ends of an error rate.
        of: A mark for each line that the view speaks about. ``.python`` of the view writes them.
        lines: So many lines are open at most, if the view does not say otherwise.

    Raises:
        LanguageError: If there is a mistake in the function, with its place.
        ValueError: If there is no such proof, or no source of the function.
    """
    tree_of(proof)
    _marks(of)
    found = getattr(proof, "proof", proof)
    return lambda function: quietly(Written, function, found, of, lines)


__all__ = ["Written", "example", "fold", "say", "view"]
