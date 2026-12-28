"""A view of a proof that people or their agent write, as a Python function that is read and not called::

    @view(Rep3Memory)
    def short(p):
        u = 3 * p**2 * (1 - p) + p**3
        fold(3, 5, 7)
        say(6, "The decoder sees the same d for T and for T·A, so it gives one answer. It fits only one of them.")
        example(6, T={X[0]})

* ``u = …`` is a short name for an expression in the lines;
* ``fold(3, 5)`` closes lines;
* ``say(6, "…")`` puts words below a line, in “ ”. Nobody checks them;
* ``example(6, T={X[0]})`` runs the case with these errors, for a line of a theorem.

A view changes how a proof looks, and never what is proved. The theorem and its status always stand above it, and a line that is not proved
cannot be closed. ``short.python`` is the same function with a mark for each line that it speaks about::

    @view(Rep3Memory, of="3:6b1f0c 5:0a9d3e 6:c41d77 7:58be02")

If one of these lines later says something else, the view names it, and leaves out what it said about it.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from hashlib import sha256
from typing import Any, NoReturn

from .claims.theorem_python import Reader
from .language.lines import PAGE, Line
from .language.python import Function, quietly
from .language.shown import Text, listed
from .language.view import Tree, View, has, wrapped
from .language.words import word

_BEFORE, _AFTER = r"(^|[=≤≥≠∧∨,;:(\[{]\s?)", r"(?=$|\s?[=≤≥≠∧∨,;:)\]}])"
"""What stands beside an expression that is a whole part of a line."""


def _only(what: str) -> NoReturn:
    raise ValueError(f"{what} can only stand in a function with @view")


@word
def fold(*lines: int | float | str) -> None:
    """Closes these lines of the proof. They are counted behind the ``▸`` of a line that needs them.

    Example: ``fold(3, 5)``, and ``fold("3a")`` for a line whose number has a letter.
    """
    _only("fold(...)")


@word
def say(line: int | float | str, words: str) -> None:
    """Puts words below a line, in “ ”. They are an explanation, and nobody checks them."""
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
        marks: A mark for each line that it speaks about, by its number.
        gone: The lines that say something else than when it was written, and names for what is no longer there.
    """

    def __init__(self, function: Callable[..., Any], proof: Any, of: str, lines: int) -> None:
        self.source, self.proof, self.known = Function(function), proof, dict(_marks(of))
        self.name, self.marks, self.gone = self.source.name, dict[str, str](), list[str]()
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
            elif called is say or called is example:
                assert isinstance(call, ast.Call)
                said += (self._said if called is say else self._run)(call)
            else:
                self.source.refuse(node)
        ours = [n for n in tree.letters if n not in proof.tree.letters] + ["“ ”"] * bool(said)
        head = tree.head
        if ours:
            are = "are" if said or len(ours) > 1 else "is"
            head += f"\n  view {self.name}: {listed(ours)} {are} not from the proof"
        if self.gone:
            left = listed(self.gone)
            head += f"\n  ⚠ the proof has changed: left out is what the view says about {left}"
        tree = replace(tree, head=head)
        super().__init__(tree, lines, getattr(proof, "results", ()), shut=tuple(shut), said=said)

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

    def _told(
        self, node: ast.expr, rows: Callable[[Line], Sequence[str]]
    ) -> list[tuple[str, str, Sequence[str]]]:
        """These rows for the line with this number."""
        found = self._line(node)
        try:
            return [(self._first(found), found.number, rows(found))] if found else []
        except ValueError as error:
            self.source.fail(str(error), node)

    def _said(self, node: ast.Call) -> list[tuple[str, str, Sequence[str]]]:
        """``say(6, "…")``"""
        words = node.args[-1] if len(node.args) == 2 and not node.keywords else None
        if not isinstance(words, ast.Constant) or not isinstance(words.value, str):
            self.source.fail('write the line and the words, as in say(6, "…")', node)
        text = " ".join(words.value.translate(str.maketrans("“”▸▾", "‘’››")).split())
        return self._told(node.args[0], lambda _: [*wrapped("“", f"{text}”", PAGE - 20)])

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

        def put(x: str) -> str:
            return re.sub(f"{_BEFORE}{re.escape(text)}{_AFTER}", lambda m: f"{m[1]}{name}", x)

        lines = tuple(_with(line, put) for line in tree.lines)
        if any(has(x, name) for x in _texts(tree)):
            self._lost(name, f"{name} stands in this proof already: take another name", to)
        elif lines == tree.lines:
            self._lost(name, f"no line has {text} as a whole part", value)
        else:
            self.marks[name] = _digest(text)
            return replace(tree, lines=lines, letters={name: text, **tree.letters})
        return tree

    @property
    def python(self) -> Text:
        """The function with a mark for each line that it speaks about."""
        whole, tree = self.source.source, self.source.tree
        marks = [f'of="{" ".join(f"{k}:{v}" for k, v in self.marks.items())}"'] * bool(self.marks)
        above = f"# for @view(…): {''.join(marks)}"
        for call in tree.decorator_list:
            if isinstance(call, ast.Call):
                given = [*call.args, *(k for k in call.keywords if k.arg != "of")]
                texts = [ast.get_source_segment(whole, x) or "" for x in given]
                above = f"@{ast.unparse(call.func)}({', '.join([*texts, *marks])})"
        return Text("\n".join([above, *whole.split("\n")[tree.lineno - 1 :]]).rstrip())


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
    """A short mark of what a line says, and of what its letters mean."""
    says = [part for row in line.rows for part in (row.text, row.by, row.why)]
    letters = tree.meanings([line.text])
    return _digest(*says, *letters, *letters.values())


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
    found = getattr(proof, "proof", proof)
    if not isinstance(getattr(found, "tree", None), Tree):
        raise ValueError(
            "a view needs a proof with lines, or something that has one, such as a theorem"
        )
    _marks(of)
    return lambda function: quietly(Written, function, found, of, lines)


__all__ = ["Written", "example", "fold", "say", "view"]
