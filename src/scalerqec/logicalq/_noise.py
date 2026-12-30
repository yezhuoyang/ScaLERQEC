"""Noise models with a specification: read from a text, or built in Python. Both give the same tree."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
from typing import Any, TypeVar

import numpy as np
import stim

from ..language.checked import Numbered, Unproved
from ..language.expressions import Binary, Expression, Name, Number, Type, Typed, Unary
from ..language.reader import part as part_of
from ..language.shown import Text, listed, with_comment
from ..language.source import LanguageError, here, placed
from ._noise_on import NoisyCircuit
from ._noise_places import names, ranges, within
from ._noise_proof import NoiseProof
from ._noise_review import review
from ._noise_rules import Rules, check, exact
from ._noise_syntax import (
    RESULTS,
    Channel,
    Choice,
    Happens,
    Let,
    NoiseDef,
    NoiseReader,
    Rule,
    paulis,
    with_subscript,
)
from ._walk import marked, walk

T = TypeVar("T")


def _read(text: str, part: Callable[[NoiseReader], T], what: str) -> T:
    """A part of a model from a text in Python."""
    return part_of(NoiseReader, text, part, what)


class Rate:
    """A number of a noise model whose value is given later: ``p = Rate("p")``, then ``p / 10`` or ``5 * p``.

    Args:
        of: Its name, or an expression as text, such as ``"g(a, b)"`` for an entry of a table. Or a number.
    """

    def __init__(self, of: str | float | Fraction | Expression) -> None:
        self.expression = _expression(of)

    def __repr__(self) -> str:
        return f"Rate({str(self.expression)!r})"

    def _with(self, sign: str, other: Any, *, turned: bool = False) -> Rate:
        parts = [self.expression, _expression(other)]
        left, right = parts[::-1] if turned else parts
        if isinstance(left, Binary) and left.sign == sign != "^":
            return Rate(Binary(sign, (*left.parts, right)))
        return Rate(Binary(sign, (left, right)))

    def __add__(self, other: Any) -> Rate:
        return self._with("+", other)

    def __radd__(self, other: Any) -> Rate:
        return self._with("+", other, turned=True)

    def __sub__(self, other: Any) -> Rate:
        return self._with("−", other)

    def __rsub__(self, other: Any) -> Rate:
        return self._with("−", other, turned=True)

    def __mul__(self, other: Any) -> Rate:
        return self._with("·", other)

    def __rmul__(self, other: Any) -> Rate:
        return self._with("·", other, turned=True)

    def __truediv__(self, other: Any) -> Rate:
        return self._with("/", other)

    def __rtruediv__(self, other: Any) -> Rate:
        return self._with("/", other, turned=True)

    def __pow__(self, other: Any) -> Rate:
        return self._with("^", other)

    def __neg__(self) -> Rate:
        return Rate(Unary("−", self.expression))


def _expression(of: Any) -> Expression:
    """A number, a `Rate`, a text or a part of a tree as an expression."""
    if isinstance(of, Rate):
        return of.expression
    if isinstance(of, str):
        return _read(of, NoiseReader.expression, "the expression")
    if not isinstance(of, (int, float, Fraction, Decimal, np.number)):
        return of  # it is one
    value = exact(of)
    if value < 0:
        return Unary("−", _expression(-value))
    if value.denominator == 1:
        return Number(int(value))
    rest = value.denominator
    for prime in 2, 5:
        while rest % prime == 0:
            rest //= prime
    if rest > 1:
        return Binary("/", (Number(value.numerator), Number(value.denominator)))
    return Number(value)


def depolarize(p: Any, *, tag: str = "") -> Channel:
    """With probability p, each qubit gets one of the errors X, Y and Z. The noise in the circuit has the tag."""
    return Channel("depolarize", _expression(p), tag=tag)


def depolarize2(p: Any, *, tag: str = "") -> Channel:
    """With probability p, the two qubits get one of the 15 pairs of errors."""
    return Channel("depolarize₂", _expression(p), tag=tag)


def flip(p: Any, *, tag: str = "") -> Channel:
    """The Pauli operator that the reset or the measurement notices: Z in the X basis, else X."""
    return Channel("flip", _expression(p), tag=tag)


def uniform(p: Any) -> Channel:
    """For a joint measurement: with probability p, one of all pairs (Pauli operator, right or wrong result)."""
    return Channel("uniform", _expression(p))


def erase(p: Any, *, tag: str = "") -> Channel:
    """With probability p, all qubits of the operation become completely mixed, and there is one report for them.

    The report is one more result in the circuit, with a detector that has the tag "herald". If there are other errors
    without a report, write ``pauli({"Z(a)": q}, erased=p)``.
    """
    return Channel("erase", _expression(p), tag=tag)


def pauli(
    rates: Mapping[str, Any] | None = None,
    *,
    others: Any = None,
    erased: Any = None,
    tag: str = "",
    **letters: Any,
) -> Choice:
    """At most one of these operators happens: ``pauli(X=p, Z=10 * p)`` or ``pauli({"Z(a)·Z(b)": p}, others=q)``.

    With `erased`, one of the events is an erasure with a report, as in `erase`.
    """
    parts = [(_expression(k), _expression(v)) for k, v in {**(rates or {}), **letters}.items()]
    for operator, _ in parts:
        if paulis(operator) is None:
            raise LanguageError(
                f"'{operator}' should be a Pauli operator such as Z, or Z(a)·Z(b)", here()
            )
    if not parts and others is None:
        raise LanguageError(
            "there is no operator" if erased is None else f"write erase({_expression(erased)})",
            here(),
        )
    rest, lost = (None if x is None else _expression(x) for x in (others, erased))
    return Choice(tuple(parts), rest, tag=tag, erased=lost)


class _Entries(dict[Any, Any]):
    """A table that is a function. It keeps the entries that were asked for."""

    def __init__(self, of: Callable[..., Any]) -> None:
        super().__init__()
        self.of = of

    def __missing__(self, at: Any) -> Any:
        self[at] = self.of(*at) if isinstance(at, tuple) else self.of(at)
        return self[at]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Entries) and self.of == other.of

    __hash__ = None


class Noise(Numbered):
    """A noise model: rules that say what happens at the places of a circuit, and what they promise.

    It is read by `noise`, or built here:

    .. code-block:: python

        p = Rate("p")
        n = Noise("SI1000", p)
        n.after("gate2", depolarize2(p))
        n.after("gate1", depolarize(p / 10))
        n.after("reset", flip(2 * p))
        n.before("measure", flip(5 * p))
        n.idle(depolarize(p / 10))
        n.wait(depolarize(2 * p))
        n.promise("p <= 1/5", "independent", "local", "each <= 5*p", "Pauli", "ideal if p = 0")

    The first rule that fits an operation counts, so special rules come before general ones.

    Args:
        name: The name of the model.
        parameters: A `Rate` for each number, or texts such as ``"g : 𝒬 × 𝒬 → ℝ"`` for a table.
    """

    def __init__(self, name: str, *parameters: Rate | str) -> None:
        typed: list[Typed] = []
        for given in parameters:
            if isinstance(given, Rate):
                if not isinstance(given.expression, Name):
                    raise TypeError(f"{given!r} is no name for a parameter")
                new = Typed((given.expression.text,), Type("ℝ"))
            else:
                new = _read(given, NoiseReader.typed, "the parameter")
            if typed and typed[-1].type == new.type:
                typed[-1] = Typed(typed[-1].names + new.names, new.type)
            else:
                typed.append(new)
        self._set(NoiseDef(name, tuple(typed), place=here()), {})

    _anyway = False  # if `compile` was called with unproved=True

    def _set(self, definition: NoiseDef, numbers: dict[str, Any]) -> None:
        self.definition, self.numbers = definition, numbers
        self.title, self.parameters = definition.name, definition.parameters
        for name in "rules", "found", "given":
            self.__dict__.pop(name, None)

    @classmethod
    def of(cls, definition: NoiseDef, numbers: Mapping[str, Any] | None = None) -> Noise:
        """The model with this tree."""
        made = cls.__new__(cls)
        made._set(definition, dict(numbers or {}))
        check(definition)
        return made

    # Built in Python

    def _add(self, where: str, channels: Iterable[Happens], side: str = "") -> None:
        place, found = here(), list[Happens]()
        to = _read(where, NoiseReader.where, "the place of the rule")
        for channel in channels:
            if isinstance(channel, str):
                channel = _read(channel, NoiseReader.happens, "the channel")
            own = "" if isinstance(channel, Channel) and channel.kind in RESULTS else side
            found.append(replace(placed(channel, place), side=own))
        rules = list(self.definition.rules)
        for k, rule in enumerate(rules):
            if rule.where == to:
                rules[k] = Rule(to, (*rule.channels, *found), place=rule.place)
                break
        else:
            rules.append(Rule(to, tuple(found), place=place))
        self._change(rules=tuple(rules))

    def _change(self, **parts: Any) -> None:
        old = self.definition
        have = {k: getattr(old, k) for k in ("name", "parameters", "promises", "lets", "rules")}
        new = NoiseDef(**{**have, **parts}, place=old.place)
        if new.rules:
            check(new)
        self._set(new, self.numbers)

    def before(self, where: str, *channels: Happens) -> None:
        """Noise before these operations, such as ``n.before("measure", flip(p))``."""
        self._add(where, channels, "before")

    def after(self, where: str, *channels: Happens) -> None:
        """Noise after these operations. What was said about the same operations before stays."""
        self._add(where, channels, "after")

    def flip_result(self, where: str, p: Any) -> None:
        """The probability that these measurements report the other result."""
        self._add(where, [Channel("flip_result", _expression(p))])

    wrong = flip_result
    """The name of `flip_result` in version 1.5.0."""

    def none(self, where: str) -> None:
        """No noise for these operations."""
        self._add(where, [])

    def idle(self, *channels: Happens, where: str = "idle") -> None:
        """Noise of a qubit without an operation in a time step. `where` can be ``"idle during measure"``."""
        self._add(where, channels)

    def wait(self, *channels: Happens) -> None:
        """Noise of a qubit that is not measured or reset while another one is. It adds to that of `idle`."""
        self._add("wait", channels)

    def at(self, mark: str, *channels: Happens) -> None:
        """Noise at the marks of the circuit: ``at("round", ...)`` is for ``I_ERROR[round] 0 1 2``."""
        self._add(f"at {mark}", channels)

    def rule(self, text: str) -> None:
        """A rule as text, such as ``"measure ↦ flip_result(p), depolarize(p) after"``."""
        rule = _read(text, NoiseReader.rule, "the rule")
        self._change(rules=(*self.definition.rules, rule))

    def let(self, name: str, value: Any) -> Rate:
        """An abbreviation, for the rules that come later."""
        name = with_subscript(name)
        new = Let(name, placed(_expression(value), here()), place=here())
        self._change(lets=(*self.definition.lets, new))
        return Rate(name)

    def promise(self, *promises: str) -> None:
        """What is proved about the model: ``"p <= 1/5"``, ``"independent"``, ``"each <= 5*p"``, ``"gate2 = p"``."""
        found = [_read(text, NoiseReader.promise, "the promise") for text in promises]
        self._change(promises=(*self.definition.promises, *found))

    # Values of the parameters

    def __call__(self, *values: Any, **numbers: Any) -> Noise:
        """The same with values for some parameters. ``T1=30`` is the value of T₁."""
        return super().__call__(*values, **{with_subscript(k): v for k, v in numbers.items()})

    def _with(self, numbers: dict[str, Any]) -> Noise:
        made = Noise.of(self.definition, numbers)
        made.found, made.given = self.found, self.given  # they are about all values
        made._anyway = self._anyway
        return made

    @property
    def types(self) -> dict[str, str]:
        """The type of every parameter."""
        return {name: t.type.name for t in self.parameters for name in t.names}

    @property
    def missing(self) -> list[str]:
        """Parameters without a value."""
        return [name for name in self.types if name not in self.numbers]

    def _number(self, name: str, value: Any) -> Any:
        """A number ≥ 0 as a fraction, a table as a dictionary or a function, and a set as a set."""
        kind = self.types[name]
        if kind == "ℝ":
            if isinstance(value, (bool, str)) or not isinstance(
                value, (int, float, Fraction, Decimal, np.number)
            ):
                raise TypeError(f"{name} has to be a number, not {value!r}")
            if not 0 <= value < float("inf"):
                raise ValueError(f"{name} has to be a number ≥ 0, not {value}")
            return exact(value)
        if kind.startswith("Set"):
            return frozenset(tuple(map(int, x)) if "×" in kind else int(x) for x in value)
        if callable(value):
            return _Entries(value)
        if isinstance(value, Mapping):
            return dict(value)
        table = np.asarray(value)
        if table.ndim != 1 + ("×" in kind):
            raise TypeError(
                f"{name} : {kind} needs a dictionary, a function or a table for the qubits 0, 1, ..."
            )
        return {at if len(at) > 1 else at[0]: x.item() for at, x in np.ndenumerate(table)}

    @property
    def name(self) -> str:
        """With the values that are given, such as ``SI1000(p = 0.001)``."""
        given = [
            f"{k} = {_expression(v) if isinstance(v, Fraction) else '...'}"
            for k, v in self.numbers.items()
        ]
        return self.title + (f"({', '.join(given)})" if given else "")

    @property
    def said(self) -> str:
        """How results name this noise. They say so if a promise is not proved."""
        why = self.unproved if self._anyway else ""
        return self.name + (f", SPECIFICATION NOT PROVED: {why}" if why else "")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Noise):
            return NotImplemented
        return self.definition == other.definition and self.numbers == other.numbers

    __hash__ = None  # type: ignore[assignment]

    # What people read

    @property
    def spec(self) -> Text:
        """The name with its parameters, and what is promised. This is what people review."""
        return Text(self.definition.specification)

    @property
    def program(self) -> Text:
        """The rules."""
        return Text(self.definition.body)

    @property
    def proof(self) -> NoiseProof:
        """The proof of the promises, for all circuits. Lean checks it when it is printed or used, if there is no record."""
        return self.given or self.found  # type: ignore[return-value]  # `Given` has less

    @cached_property
    def found(self) -> NoiseProof:
        """The proof that was found here."""
        return NoiseProof(self)

    @property
    def review(self) -> Text:
        """What the promises say in words, and what the model leaves open."""
        return review(self)

    @property
    def python(self) -> Text:
        """The same model as a Python function with ``@noise``.

        Raises:
            ValueError: If a name in the text cannot be a name in Python.
        """
        from ._python.noise_text import in_python  # it needs this module

        return Text(in_python(self.definition))

    @property
    def text(self) -> str:
        """The whole model, and in a comment whether it is proved. `noise` reads it again."""
        return with_comment(str(self.definition), self.proof.status.text)

    # Use

    def compile(self, *, unproved: bool = False) -> Noise:
        """The same model, after a look at its proof. Without a proof this raises `Unproved`.

        Args:
            unproved: Also if a promise is not proved. Then `apply` does not refuse, and every result says after the
                name of the model that its specification is not proved.
        """
        if (why := self.unproved) and not unproved:
            raise Unproved(self.name, why)
        made = self._with(self.numbers)
        made._anyway = unproved
        return made

    @cached_property
    def rules(self) -> Rules:
        """The rules with the values of the parameters."""
        if self.missing:
            raise ValueError(
                f"{self.name} needs values for {listed(self.missing)}: "
                f"{self.title}({', '.join(f'{n}=...' for n in self.missing)})"
            )
        check(self.definition)
        return Rules(self.definition, self.numbers)

    def apply(
        self,
        circuit: stim.Circuit,
        *,
        data: Iterable[int] | None = None,
        idle_qubits: Iterable[int] | None = None,
        waiting: Collection[int] = (),
        unproved: bool = False,
    ) -> stim.Circuit:
        """A noisy copy of a circuit.

        Noise that is already there is kept and is no operation, so apply a model once. Loops stay loops.
        ``R[ideal] 0`` has no noise. Noise of idle qubits needs TICKs. The last time step has none.

        Args:
            circuit: The circuit without noise.
            data: The data qubits, for a model with the rule ``at round``, if the circuit has no marks. A round begins
                in the time step in which the first other qubit is reset.
            idle_qubits: The qubits that have noise while they are idle or wait. By default all.
            waiting: If this is only a part of a circuit: the qubits of the other parts. They are idle here.
            unproved: Also if a promise of the model is not proved.

        Raises:
            Unproved: If a promise is not proved.
            ValueError: If there is no rule for an operation, or a number is no probability.
        """
        if not isinstance(circuit, stim.Circuit):
            raise TypeError("a noise model is for a stim.Circuit")
        rules, unproved = self.rules, unproved or self._anyway
        marks = self.marks
        if data is not None:
            if "round" not in marks:
                raise ValueError(
                    f"{self.name} has no rule 'at round', so it does not need the data qubits"
                )
            circuit = marked(circuit, data)
        rules.marks.clear()
        if not unproved and (why := self.unproved):
            if (
                not self.outside and not self.proof.gap
            ):  # perhaps it has no record because a rule is missing
                walk(circuit, rules, idle_qubits, waiting)
            raise Unproved(self.name, why)
        found = walk(circuit, rules, idle_qubits, waiting)
        if self.outside and not unproved:  # an entry of a function
            raise Unproved(self.name, self.outside)
        if lost := [m for m in dict.fromkeys(marks) if m not in rules.marks]:
            raise ValueError(
                f"{self.name} has noise at the mark {lost[0]}, and the circuit has no I_ERROR[{lost[0]}]"
                + (
                    ": give the data qubits, or use memory(..., marks=True)"
                    if lost[0] == "round"
                    else ""
                )
            )
        warn(found.reused)
        return found.circuit

    def on(
        self,
        circuit: stim.Circuit,
        *,
        data: Iterable[int] | None = None,
        idle_qubits: Iterable[int] | None = None,
    ) -> NoisyCircuit:
        """A circuit with this noise, and the proof that it is this noise. Parameters can stay open.

        Args:
            circuit: The circuit without noise.
            data: The data qubits, for a model with the rule ``at round``, if the circuit has no marks.
            idle_qubits: The qubits that have noise while they are idle or wait. By default all.
        """
        if not isinstance(circuit, stim.Circuit):
            raise TypeError("a noise model is for a stim.Circuit")
        return NoisyCircuit(self, circuit if data is None else marked(circuit, data), idle_qubits)

    @property
    def marks(self) -> list[str]:
        """The names of the marks at which this model has noise, such as "round" for ``at round``."""
        return [r.where.names[0] for r in self.definition.rules if r.where.kind == "at"]

    @property
    def unproved(self) -> str:
        """Why the promises are not proved for these values, or "". A model without a specification promises nothing."""
        if not self.definition.promises:
            return ""
        return self.outside or self.proof.missing

    @property
    def outside(self) -> str:
        """Which value is not in the range of the text, or "". Nothing is known about parameters without a value."""
        kinds = self.types
        for of in ranges(self.definition):
            if any(name in names(of) for name in self.missing):
                continue
            own = [n for n in self.numbers if n in names(of)]
            tables = [n for n in own if "→" in kinds[n] and n in names(of.parts[0])]
            places: list[Any] = [
                None,
                *dict.fromkeys(at for n in tables for at in self.numbers[n]),
            ]
            for at in places:
                row = {n: self.numbers[n].get(at, 0) for n in tables}
                if within(of, self.numbers, row):
                    continue
                key = ", ".join(map(str, at)) if isinstance(at, tuple) else at
                given = [f"{n} = {self.numbers[n]}" for n in own if kinds[n] == "ℝ"]
                given += [f"{n}({key}) = {row[n]}" for n in tables if at is not None]
                return f"{listed(given)} is not in the range {of}"
        return ""


def warn(reused: set[int]) -> None:
    """Says that idle noise is too small, if qubits have several operations in one time step."""
    if reused:
        warnings.warn(
            f"{len(reused)} qubits (for example {min(reused)}) have several operations "
            "between two TICKs. Idle noise treats this as one time step, so there is too "
            "little of it. Put a TICK after every layer of simultaneous operations.",
            stacklevel=3,
        )


__all__ = ["Noise", "Rate", "depolarize", "depolarize2", "erase", "flip", "pauli", "uniform"]
