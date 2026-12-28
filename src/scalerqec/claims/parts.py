"""What the names in the text of a test mean, and how objects of Python are written in it.

A circuit is written with all its lines, and SD6, SI1000, EM3 and SID with their strength. Everything else that Python made,
such as a function or a decoder of your own, has only a name in the text. Who reads the text again gives it under this name.
"""

from __future__ import annotations

import inspect
import os
import re
from collections.abc import Callable, Mapping
from fractions import Fraction
from functools import partial
from itertools import count
from typing import Any

import stim

from ..expressions import NOISE, functions
from ..feedback.program import Dynamic
from ..inputs import DECIDES
from ..language.expressions import Apply, Binary, Expression, Index, Name, Number, Typed, Unary
from ..language.source import LanguageError
from ..logical import Program
from ..logicalq import Noise, Trial, library, rounds
from ..logicalq import Program as Specified
from ..postselection import ALL, Discard, _GapBelow, _more_than
from ..postselection import listed as conditions
from ..QEC import noisemodel
from ..sampling import circuit_text
from .syntax import SIGNS, Block, Written, block, fraction, number

GIVEN = "{}"
"""The name of a circuit that was given as an object: its text has only six digits of every number."""


def known() -> dict[str, Any]:
    """What everybody can use without giving it: codes and their memories, noise models, decoders, and conditions."""
    return {
        **library.LIBRARY,
        **{name: x for name, x in vars(rounds).items() if isinstance(x, Specified)},
        **{name: f for name, f in functions().items() if name[0].islower()},
        "memory": lambda code, *numbers: code.memory(*numbers),
        "stability": lambda code, *numbers: code.stability(*numbers),
        **NOISE,
        "NoiseModel": noisemodel.NoiseModel,
        **{letter: letter for letter in "XZ"},
        **{
            name: name
            for name in (
                "pymatching",
                "correlated",
                "correlated_by_basis",
                "bposd",
                "separate_xz",
                "none",
            )
        },
    }


def value(of: Expression | Block, names: Mapping[str, Any]) -> Any:
    """What a part of a test is in Python.

    Raises:
        LanguageError: If a name is not known.
    """
    if isinstance(of, Block):
        if GIVEN in names:
            return names[GIVEN]
        if names and DECIDES.search(of.text):
            from ..feedback import dynamic

            return dynamic(of.text, functions=names)
        return of.text
    if isinstance(of, (Name, Apply)):
        name = of if isinstance(of, Name) else of.head
        every = {**known(), **names}
        if str(name) not in every:
            raise _missing(name)
        found = every[str(name)]
        return found if isinstance(of, Name) else found(*(value(x, names) for x in of.arguments))
    exact = fraction(of)
    return int(exact) if exact.denominator == 1 else float(exact)


def unknown(tree: Written, names: Mapping[str, Any]) -> None:
    """An error if the text has a name that nothing explains."""
    every = {*known(), *names, *tree.names}
    todo: list[Any] = [tree.program, tree.noise, tree.decoder]
    todo += [x.head for x in tree.discard if isinstance(x, Apply)]
    while todo:
        of = todo.pop(0)
        if isinstance(of, Name) and of.text not in every:
            raise _missing(of)
        if isinstance(of, (Apply, Binary, Unary)):
            parts = [x if isinstance(x, tuple) else (x,) for x in vars(of).values()]
            todo = [x for part in parts for x in part] + todo


def _missing(name: Name | Index) -> LanguageError:
    return LanguageError(
        f"{name} is not known here: give it, as in test(text, {name}=...)", name.place
    )


def numeral(x: float | Fraction | str) -> Expression:
    """A number of Python, as people write it: ``0.001``, ``1.5·10⁻⁷``, ``1/3``, or a text with a number."""
    if isinstance(x, str):
        return number(x)
    if x < 0:
        return Unary("−", numeral(-x))
    if x == int(x):
        return Number(int(x))
    if isinstance(x, Fraction):
        return Binary("/", (Number(x.numerator), Number(x.denominator)))
    digits, _, power = repr(float(x)).partition("e")
    if not power:
        return Number(Fraction(digits))
    ten = Binary("^", (Number(10), Number(int(power))))
    return ten if digits == "1" else Binary("·", (numeral(float(digits)), ten))


class Parts:
    """Writes objects of Python as parts of the text of a test, and keeps those that have only a name there.

    Attributes:
        names: These objects.
    """

    def __init__(self, parameters: tuple[Typed, ...]) -> None:
        self.parameters = {name for typed in parameters for name in typed.names}
        self.names: dict[str, Any] = {}

    def program(self, of: Any) -> Expression | Block:
        """What is tested."""
        if isinstance(of, Dynamic):
            return Block(block(of.text)) if of.text and of.wait is None else self.name(of)
        if isinstance(of, (Specified, Trial)):
            return self.specified(of)
        if _function(of):
            return self.applied(of, "program")
        if isinstance(of, (str, os.PathLike)):
            return Block(block(circuit_text(of)))
        circuit = of
        if isinstance(of, Program):
            circuit = of.circuit()
        elif hasattr(of, "construct_circuit") and not isinstance(of, type):
            of.construct_circuit()
            circuit = of.stimcirc
        if not isinstance(circuit, (stim.Circuit, stim.DetectorErrorModel)):
            return self.name(of)  # `scalerqec.inputs` says what is wrong with it
        self.names[GIVEN] = of
        return Block(block(str(circuit)))

    def specified(self, of: Specified | Trial) -> Expression:
        """A program with a specification: ``Merge(3)``, or ``memory(SurfaceRound(5), 20)``."""
        if isinstance(of, Trial):
            some = of.observables
            if (some is None or isinstance(some, str)) and of.detectors == "XZ":
                rest = (numeral(of.repeat), *(() if some is None else (Name(some),)))
                return Apply(Name("memory"), (self.specified(of.program), *rest))
            return self.name(of, "program")
        if known().get(of.title) != of._with({}):
            self.names[of.title] = of._with({})
        values = tuple(map(numeral, of.numbers.values()))
        return Apply(Name(of.title), values) if values else Name(of.title)

    def written(self, of: Noise) -> Expression:
        """A noise model with a specification: ``Flips(0.001)``. A rate without a value is a parameter of the test."""
        if unknown := next((name for name in of.missing if name not in self.parameters), None):
            raise ValueError(
                f"{of.name} needs a value for {unknown}, or a test with this parameter, as in "
                f"Test('Memory ({unknown} : Real)', ...)"
            )
        self.names[of.title] = of._with({})
        rates = (numeral(of.numbers[x]) if x in of.numbers else Name(x) for x in of.types)
        return Apply(Name(of.title), tuple(rates))

    def noise(self, of: Any, p: float | None) -> Expression | None:
        """A noise model, its class, or a function that makes it. `p` alone is short for SID."""
        if p is not None and of is None:
            of = noisemodel.SIDNoiseModel
        if p is None and isinstance(of, Noise) and {*of.types.values()} == {"ℝ"}:
            return self.written(of)
        kind = of if isinstance(of, type) else type(of)
        short = next((name for name, model in NOISE.items() if model is kind), None)
        if of is None:
            return None
        if isinstance(of, type):
            if short is None:
                short = self.name(of).text
            if p is None and "p" not in self.parameters:
                return Name(short)
            return Apply(Name(short), (Name("p") if p is None else numeral(p),))
        if p is not None:
            raise ValueError("the noise model has its own strength: give either p or noise")
        if short and of.rates == kind(of.error_rate).rates:
            return Apply(Name(short), (numeral(of.error_rate),))
        return self.applied(of, "noise") if _function(of) else self.name(of)

    def decoder(self, of: Any) -> Expression | None:
        """A decoder: its name, an object, or a function that makes it from an error model or from parameters."""
        if of is None or isinstance(of, str):
            return Name(of) if of else None
        if _function(of) and self.parameters.issuperset(inspect.signature(of).parameters):
            return self.applied(of, "decoder")
        return self.name(of)

    def discard(self, of: Any) -> tuple[Expression, ...]:
        """What discards a shot."""
        return tuple(map(self._condition, conditions(of)))

    def _condition(self, of: int | str | Discard) -> Expression:
        if isinstance(of, int):
            return Name(f"D{of}")
        if isinstance(of, str) and _word(of):
            return Name(of)
        if isinstance(of, _GapBelow):
            return Apply(Name("gap_below"), (numeral(of.gap),))
        rule, tag = getattr(of, "function", None), getattr(of, "detectors", None)
        if isinstance(rule, partial) and rule.func is _more_than and (not tag or _word(tag)):
            rest = (Name(tag),) if tag and tag != ALL else ()
            return Apply(Name("more_than"), (Number(rule.keywords["number"]), *rest))
        return self.name(of, getattr(rule, "__name__", "condition"))

    def applied(self, of: Callable[..., Any], other: str) -> Expression:
        """A function that gets those parameters of the test that it has."""
        wanted = [
            name
            for name, x in inspect.signature(of).parameters.items()
            if name in self.parameters or x.default is x.empty
        ]
        if unknown := next((name for name in wanted if name not in self.parameters), None):
            raise ValueError(
                f"{getattr(of, '__name__', other)} needs {unknown}, which is no parameter of the test. "
                f"Its parameters stand behind the name, as in Test('Memory ({unknown} : Real)', ...)"
            )
        return Apply(self.name(of, other), tuple(map(Name, wanted)))

    def name(self, of: Any, other: str = "") -> Name:
        """A name for an object, which is new for every other object."""
        own = getattr(of, "__name__", other or type(of).__name__)
        word = own if _word(own) else other or "program"
        every = (f"{word}{n if n > 1 else ''}" for n in count(1))
        free = (x for x in every if x not in self.parameters)
        return Name(next(x for x in free if self.names.setdefault(x, of) is of))


def _function(of: Any) -> bool:
    return callable(of) and not isinstance(of, type)


def _word(text: Any) -> bool:
    """Whether this can be a name in the text."""
    found = SIGNS.pattern.fullmatch(text) if isinstance(text, str) else None
    signs = {*SIGNS.words, *SIGNS.ascii}
    return bool(found) and found.lastgroup == "word" and text not in signs  # type: ignore[union-attr]


def condition(of: Expression, names: Mapping[str, Any]) -> Any:
    """What discards a shot, for `postselect=`."""
    if isinstance(of, Name):
        if of.text in names:
            return names[of.text]
        return int(of.text[1:]) if re.fullmatch(r"D\d+", of.text) else of.text
    if isinstance(of, Apply):
        tags = {x.text: x.text for x in of.arguments if isinstance(x, Name)}
        return value(of, {**tags, **names})
    raise LanguageError(
        f"{of} is no condition, such as flag, L0, D7 or more_than(1, flag)", of.place
    )


__all__ = ["GIVEN", "Parts", "condition", "known", "numeral", "unknown", "value"]
