"""What users write: a function with `if` and `while` on measurement results.

`Machine` is its first argument. It has several kinds: `reading.Recorder` finds out what the function
does on every path, `single.Single` runs one shot with real results, and the tests have one with
density matrices.
"""

from __future__ import annotations

import ast
import functools
import inspect
import sys
import textwrap
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path
from traceback import walk_stack
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import stim

from ..language.clifford import Program
from ..postselection import REPORT
from ..sampling import CircuitLike, circuit_text, clifford_circuit
from .source import Call, Places, last_line, placed

if TYPE_CHECKING:
    from ..diagrams import Diagram

LONGEST = 10_000_000  # operations in one text without its loops
MOST_ASKED = 10_000  # decisions on one path
ENDS = ("fail", "discard", "go on")
DEFAULTS = (100, "fail", 0)  # most, then and wait
FEEDBACK = {"CX": "X", "CY": "Y", "CZ": "Z", "XCZ": "X", "YCZ": "Y"}  # Paulis with rec[-1]
FOREIGN = (
    "a result of another @dynamic function, or of an earlier run, is used here. Give results to such a "
    "function as arguments, and return what is needed later"
)


class Stop(BaseException):
    """The shot ends here. It is no Exception, so that `except Exception` in a program lets it pass."""

    def __init__(self, how: str, limit: bool = False):
        super().__init__(how)
        self.how, self.limit = how, limit


class Decodes(BaseException):
    """The program asks a decoder for something, which only the machine `paths.Log` can do."""


class Bit:
    """A classical bit of a program: a measurement result, or something calculated from results.

    `if` and `while` ask for its value, and so do `and`, `or`, `not`, `int` and the index of a list.
    `^`, `&`, `|`, `~` and `==` calculate a new bit and ask for nothing, so they make no new paths.
    """

    # The value is the parity of the variables in `form` (an integer with one bit for each), plus
    # `flip`. Without variables it is known. A negative form is that of a bit that cannot be used.
    __slots__ = ("__weakref__", "flip", "form", "machine")

    def __init__(self, machine: Machine, form: int, flip: bool):
        self.machine, self.form, self.flip = machine, form, bool(flip)

    def __bool__(self) -> bool:
        return self.machine._ask(self)

    def __int__(self) -> int:
        return int(bool(self))

    __index__ = __int__

    def __hash__(self) -> int:  # so that a tuple of bits finds its entry in a dict
        return hash(bool(self))

    def _with(self, other: Any) -> Bit | None:
        """The other operand as a bit, or None if it is none."""
        self.machine._mine(self)
        return self.machine._bit(other) if isinstance(other, Bit) or _is_binary(other) else None

    def __xor__(self, other: Any) -> Bit:
        if (b := self._with(other)) is None:
            return NotImplemented
        return self.machine._new(self.form ^ b.form, self.flip ^ b.flip)

    __rxor__ = __xor__

    def __invert__(self) -> Bit:
        return self ^ True

    def __and__(self, other: Any) -> Bit:
        if (b := self._with(other)) is None:
            return NotImplemented
        for known, rest in ((self, b), (b, self)):
            if not known.form:
                return rest ^ False if known.flip else self.machine._new(0, False)
        if self.form == b.form:
            return self ^ False if self.flip == b.flip else self.machine._new(0, False)
        return self.machine.compute(_both, self, b)

    __rand__ = __and__

    def __or__(self, other: Any) -> Bit:
        if (b := self._with(other)) is None:
            return NotImplemented
        return ~(~self & ~b)

    __ror__ = __or__

    def __eq__(self, other: object) -> Any:
        return NotImplemented if self._with(other) is None else ~(self ^ other)

    def __ne__(self, other: object) -> Any:
        return NotImplemented if self._with(other) is None else self ^ other

    def __add__(self, other: Any) -> Any:  # for sum(bits)
        return int(self) + other

    __radd__ = __add__

    def __repr__(self) -> str:
        return "Bit(differs from shot to shot)" if self.form else f"Bit({int(self.flip)})"


def numbers(form: int) -> list[int]:
    """The variables in a parity: the places of the ones, from the lowest on."""
    found = []
    while form:
        found.append((form & -form).bit_length() - 1)
        form &= form - 1
    return found


def _both(values: np.ndarray) -> np.ndarray:
    return values.all(axis=1)


def _is_binary(value: Any) -> bool:
    return isinstance(value, (bool, int, np.bool_, np.integer)) and value in (0, 1)


class Detector(NamedTuple):
    """The numbers of its results in the text, and what Stim says about it."""

    results: tuple[int, ...]
    coordinates: tuple[float, ...]
    tag: str
    line: str


class Used(NamedTuple):
    """The qubits that a program has used until now."""

    busy: frozenset[int] = frozenset()
    ideal: frozenset[int] = frozenset()  # only in operations with the tag "ideal"


class Text(NamedTuple):
    """A piece of a circuit that was given as text. Its results are numbered with the reports, but in `detectors` and
    `observables` as they are without them.
    """

    circuit: stim.Circuit  # with its noise, without loops, detectors and observables
    results: int
    detectors: tuple[Detector, ...]
    observables: tuple[tuple[int, tuple[int, ...]], ...]
    controls: tuple[int, ...]  # results that it uses itself, as in CX rec[-1] 0
    used: Used  # after it
    replaced: bool = False  # whether it had noise, and a noise model has taken its place
    reports: tuple[
        int, ...
    ] = ()  # results that the noise model has added, such as those of erasures

    @property
    def noisy(self) -> bool:
        """Whether there is any noise."""
        return self.circuit != self.circuit.without_noise()


def read(circuit: CircuitLike, noise: Any, used: Used) -> Text:
    """The text that a program runs, with the noise of a noise model instead of its own, if given.

    With a noise model every text ends a time step. All qubits that were used until then wait in the
    steps in which they have nothing to do.
    """
    source = clifford_circuit(circuit, "a @dynamic program", "Dynamic circuits have none yet")
    if source.num_sweep_bits:
        raise ValueError("a @dynamic program has no sweep bits")
    if (size := _operations(source)) > LONGEST:
        raise ValueError(f"the text has {size} operations, which is too much for one path")
    plain, results = stim.Circuit(), 0
    detectors, observables, controls = [], [], set[int]()
    for op in source.flattened():
        targets = op.targets_copy()
        back = [-t.value for t in targets if t.is_measurement_record_target]
        if back and max(back) > results:
            raise ValueError(
                f"rec[{-max(back)}] in {str(op)!r} is a result from before this text. The call that "
                "measured it has returned it: use that, for example in c.x(3, when=result) or "
                "c.detector(a, b)"
            )
        if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            if len(back) < len(targets):
                raise ValueError(f"{str(op)!r}: here an observable can only consist of results")
            numbers = tuple(results - k for k in back)
            if op.name == "DETECTOR":
                detectors.append(Detector(numbers, tuple(op.gate_args_copy()), op.tag, str(op)))
            else:
                observables.append((int(op.gate_args_copy()[0]), numbers))
        elif op.name not in ("SHIFT_COORDS", "QUBIT_COORDS"):
            plain.append(op)
            controls.update(results - k for k in back)
            results += op.num_measurements
    lists = tuple(detectors), tuple(observables), tuple(sorted(controls))
    text = Text(plain, results, *lists, used)
    if noise is None:
        return text
    noisy, used = _with_noise(plain, noise, used)
    circuit, reports = _reports(noisy)
    if circuit.num_measurements != results + len(reports):
        raise ValueError(
            f"the noise model adds a result that is no report: behind a report stands DETECTOR[{REPORT}] rec[-1]"
        )
    own = [r for r in range(circuit.num_measurements) if r not in reports]
    return text._replace(
        circuit=circuit,
        results=circuit.num_measurements,
        controls=tuple(own[r] for r in text.controls),
        used=used,
        replaced=text.noisy,
        reports=reports,
    )


def _reports(noisy: stim.Circuit) -> tuple[stim.Circuit, tuple[int, ...]]:
    """The circuit without the detectors of the noise model, and the results that these are."""
    circuit, reports = stim.Circuit(), []
    for op in noisy:
        if op.name == "DETECTOR" and op.tag == REPORT:
            reports += [circuit.num_measurements + t.value for t in op.targets_copy()]
        else:
            circuit.append(op)
    return circuit, tuple(reports)


def _operations(circuit: stim.Circuit) -> int:
    return sum(
        op.repeat_count * _operations(op.body_copy())
        if isinstance(op, stim.CircuitRepeatBlock)
        else 1
        for op in circuit
    )


def _qubits(circuit: stim.Circuit) -> frozenset[int]:
    return frozenset(t.qubit_value for op in circuit for t in op.targets_copy()) - {None}


def _with_noise(plain: stim.Circuit, noise: Any, used: Used) -> tuple[stim.Circuit, Used]:
    from ..logicalq._walk import operands

    plain = plain.without_noise()
    touched = _qubits(plain)
    busy = used.busy | operands(plain)
    after = Used(busy, (used.ideal | touched) - busy)
    if len(plain) and plain[-1].name != "TICK":
        plain.append("TICK", [])
    noisy = noise.apply(plain, waiting=used.busy)
    if spare := _qubits(noisy) - touched - used.busy:  # some channels need a qubit of their own
        if spare & after.ideal:
            raise ValueError(
                f"the noise model needs qubit {min(spare)} for itself: give the ideal qubits the "
                "lowest numbers"
            )
        noisy.append("R", sorted(spare))
    return noisy, after


class Machine:
    """The first argument of a program: it runs text in Stim's language and returns the results.

    ``c("M 0")`` returns one `Bit`, and a text with any other number of measurements a tuple.
    ``rec[-1]`` in a text means a result of the same text.
    """

    def __init__(self, noise: Any = None, texts: dict[Any, Text] | None = None):
        self.noise, self.used = noise, Used()
        self._texts = {} if texts is None else texts  # what `read` said, for all runs
        self._asked, self._settings = 0, DEFAULTS

    # What each kind of machine does in its own way

    def _run(self, text: Text) -> list[Bit]:
        raise NotImplementedError

    def _value(self, bit: Bit) -> bool:
        raise NotImplementedError

    def _flip(self, pauli: str, qubit: int, bit: Bit) -> None:
        raise NotImplementedError

    def _calculate(self, function: Any, bits: list[Bit], size: int) -> list[Bit]:
        raise NotImplementedError

    def _observe(self, number: int, bit: Bit) -> None:
        raise NotImplementedError

    def _count(self, name: str, amount: int) -> None:
        raise NotImplementedError

    def _detect(self, bit: Bit, coordinates: tuple[float, ...], tag: str, where: str) -> None:
        pass  # only a decoder needs it

    def _report(self, bit: Bit, where: str) -> None:
        pass  # a decoder sees it, but it alone needs none

    def _syndrome(self, bit: Bit) -> None:
        pass

    def _decode(self, bit: Bit, decoder: Any) -> Bit:
        raise Decodes

    def _call(self, function: Dynamic, args: tuple, options: dict[str, Any]) -> Any:
        return function.inside(self, args, options)

    def _join(self, when: tuple, variables: Any, items: list[Any]) -> None:
        pass

    def _new(self, form: int, flip: bool) -> Bit:
        return Bit(self, form, flip)

    # What all have in common

    def _mine(self, bit: Bit) -> None:
        if bit.machine is not self or bit.form < 0:
            raise ValueError(FOREIGN)

    def _bit(self, value: Any) -> Bit:
        if isinstance(value, Bit):
            self._mine(value)
            return value
        if _is_binary(value):
            return Bit(self, 0, bool(value))
        raise TypeError(f"expected a result, True or False, not {value!r}")

    def __call__(self, text: CircuitLike) -> Any:
        """Runs a piece of a circuit, and returns its result, or a tuple if it has none or several."""
        key = text if isinstance(text, str) else circuit_text(text), self.used
        if (got := self._texts.get(key)) is None:
            got = self._texts[key] = read(key[0], self.noise, self.used)
        bits = self._run(got)
        self.used = got.used
        if got.reports:
            for r in got.reports:
                self._report(bits[r], f"the noise of the text at {_line()}")
            bits = [bit for r, bit in enumerate(bits) if r not in got.reports]
        for d in got.detectors:
            total, where = (
                self._sum(bits[i] for i in d.results),
                f"{d.line!r} in the text at {_line()}",
            )
            self._detect(total, d.coordinates, d.tag, where)
        for number, results in got.observables:
            self.observable(number, *(bits[i] for i in results))
        return bits[0] if len(bits) == 1 else tuple(bits)

    def _ask(self, bit: Bit) -> bool:
        self._mine(bit)
        self._asked += 1
        if self._asked > MOST_ASKED:
            raise ValueError(
                f"the program makes more than {MOST_ASKED} decisions on one path. A `while` has a "
                "maximum only in a @dynamic function whose source Python can find, not in other "
                "functions that it calls"
            )
        for _ in range(self._settings[2]):
            self("TICK")
        return self._value(bit)

    def _pauli(self, name: str, qubits: int | Iterable[int], when: Any) -> None:
        places = [qubits] if isinstance(qubits, (int, np.integer)) else list(qubits)
        conditions = [when] * len(places)
        if isinstance(when, (Sequence, np.ndarray)):
            conditions = list(when)
            if len(conditions) != len(places):
                raise ValueError(
                    f"{len(places)} qubits need as many conditions, not {len(conditions)}"
                )
        for q, condition in zip(places, conditions):
            if not (isinstance(q, (int, np.integer)) and q >= 0):
                raise ValueError(f"a qubit is a number from 0 on, not {q!r}")
            self._flip(name, int(q), self._bit(condition))

    def x(self, qubits: int | Iterable[int], when: Any = True) -> None:
        """X on these qubits if `when` is 1. `when` can also have a condition for each qubit.

        This is no gate, but a change of the Pauli frame: it takes no time, has no noise, and makes
        no new path.
        """
        self._pauli("X", qubits, when)

    def y(self, qubits: int | Iterable[int], when: Any = True) -> None:
        """As `x`, with Y."""
        self._pauli("Y", qubits, when)

    def z(self, qubits: int | Iterable[int], when: Any = True) -> None:
        """As `x`, with Z."""
        self._pauli("Z", qubits, when)

    def compute(self, function: Any, *bits: Any) -> Any:
        """Any function of results, such as a table with the corrections, without a new path.

        `function` is a dict or an array that is indexed by the bits, or a Python function. This one
        gets a bool array with a row for every shot and a column for every bit, and returns one bool
        for each row, or a row of them. These may depend on nothing but the row.
        """
        got = [self._bit(b) for b in bits]
        values = np.array([[b.flip for b in got]], bool)
        if any(b.form for b in got):
            if hasattr(function, "items"):  # an entry for 0 0 0... may be missing
                size = len(np.atleast_1d(next(iter(function.values()))))
            elif not (size := getattr(function, "outputs", 0)):
                size = looked_up(function, values & False).shape[1]
            out = self._calculate(function, got, size)
        else:
            out = [self._new(0, v) for v in looked_up(function, values)[0]]
        return out[0] if len(out) == 1 else tuple(out)

    def detector(self, *bits: Any, coordinates: Sequence[float] = (), tag: str = "") -> None:
        """A sum of results that is always the same on this path if there are no faults.

        The decoder sees it. Usually `syndrome` is enough, which finds the detectors itself.
        """
        self._detect(self._sum(bits), tuple(map(float, coordinates)), tag, _line())

    def syndrome(self, *bits: Any) -> None:
        """The results of checks of a code, which the decoder may see.

        Each one can be random. What the decoder gets are the sums of them that are always the same
        without faults, such as the sum of the same check in two rounds. A program that names no
        syndrome and no detector corrects its errors itself.
        """
        for bit in map(self._bit, bits):
            self._syndrome(bit)

    def decode(self, *bits: Any, decoder: Any = None) -> Bit:
        """The value that the sum of these results would have without faults, as far as a decoder can
        tell now: it sees the syndrome that was measured until now on this path.

        This is a decoder in the loop. Usually the results are a logical measurement, which may be
        random, and the program goes on with ``if c.decode(a, b, d):`` or
        ``c.x(5, when=c.decode(a, b, d))``.

        `decoder` is as in `logical_error_rate`. Default: the one that decodes at the end.
        """
        return self._decode(self._sum(bits), decoder)

    def observable(self, number: int, *bits: Any) -> None:
        """Adds results to the logical observable with this number.

        A shot fails if an observable has not the value in the end that it has in the shots without
        faults. It must be the same in all of these.
        """
        if not (isinstance(number, (int, np.integer)) and 0 <= number < 64):
            raise ValueError(f"the number of an observable is 0 to 63, not {number!r}")
        self._observe(int(number), self._sum(bits))

    def _sum(self, bits: Iterable[Any]) -> Bit:
        form, flip = 0, False
        for b in map(self._bit, bits):
            form, flip = form ^ b.form, flip ^ b.flip
        return self._new(form, flip)

    def count(self, name: str, amount: int = 1) -> None:
        """Counts something, such as rounds: the answer has the mean of its sum over a shot."""
        if not isinstance(name, str) or not isinstance(amount, (int, np.integer)):
            raise TypeError('count takes a name and an integer, such as c.count("rounds")')
        self._count(name, int(amount))

    def fail(self, when: Any = True) -> None:
        """The shot ends as a failure, if `when` is 1. This is a decision, as `if` is."""
        self._end("fail", when)

    def discard(self, when: Any = True) -> None:
        """The shot ends and does not count, if `when` is 1. This is a decision, as `if` is."""
        self._end("discard", when)

    def _end(self, how: str, when: Any) -> None:
        bit = self._bit(when)
        if self._ask(bit) if bit is when else bit.flip:
            raise Stop(how)


class Where(NamedTuple):
    """A place in the source of a program."""

    file: str
    first: int  # line of the function
    line: int
    last: int  # line of the same expression


def where(error: BaseException | None = None) -> Where:
    """Where the program calls the machine, or asks for the value of a bit, or where it has raised
    this error.
    """
    frames: Iterable[tuple[types.FrameType, int, int]] = (
        ((f, line, 0) for f, line in walk_stack(sys._getframe(1)))
        if error is None
        else reversed([(t.tb_frame, t.tb_lineno, t.tb_lasti) for t in links(error.__traceback__)])
    )
    for frame, line, at in frames:
        if not str(frame.f_globals.get("__name__")).startswith(__package__):
            code = frame.f_code
            if hasattr(code, "co_positions"):  # Python 3.11
                here = next(islice(code.co_positions(), (at or frame.f_lasti) // 2, None))
                last = here[1] or 0
            else:
                last = last_line(code.co_filename, line)
            return Where(code.co_filename, code.co_firstlineno, line, max(line, last))
    raise AssertionError("a program was called by nobody")


def links(traceback: types.TracebackType | None) -> Iterator[types.TracebackType]:
    """The frames of a traceback, the last call at the end."""
    while traceback:
        yield traceback
        traceback = traceback.tb_next


def _line() -> str:
    here = where()
    return f"line {here.line} of {Path(here.file).name}"


def looked_up(function: Any, values: np.ndarray) -> np.ndarray:
    """What `Machine.compute` gives for every row, always as an array with two axes."""
    if isinstance(function, np.ndarray):
        size = values.shape[1]
        if not size <= function.ndim <= size + 1 or set(function.shape[:size]) - {2}:
            raise ValueError(
                f"a table for {size} bits has one axis of length 2 for each, and at most "
                f"one more, not the shape {function.shape}"
            )
        out = function[tuple(values.T.astype(np.intp))]
    elif hasattr(function, "items"):
        try:
            out = np.array([function[tuple(row)] for row in values.astype(int).tolist()])
        except KeyError as error:
            raise KeyError(f"the table has no entry for the results {error.args[0]}") from None
    else:
        out = np.asarray(function(values))
    if out.ndim not in (1, 2) or len(out) != len(values):
        raise ValueError(
            "a function for `compute` gets an array with a row for every shot, and returns a bool or "
            f"a row of them for each: for {len(values)} rows it gave the shape {out.shape}"
        )
    if not np.isin(out, (0, 1)).all():
        raise ValueError("a function for `compute` must return bools, or 0 and 1")
    return out.reshape(len(values), -1).astype(bool)


class Dynamic:
    """A program with decisions, made by `dynamic`."""

    __name__: str

    def __init__(
        self,
        function: Callable,
        most: int | None,
        then: str | None,
        wait: int | None,
        *,
        inner: ast.FunctionDef | None = None,
        name: str = "",
    ):
        """`inner`: the source of the function, if Python cannot find it. `name`: another name."""
        functools.update_wrapper(self, function)
        self.__name__ = name or getattr(function, "__name__", "program")
        self.function, self.most, self.then, self.wait = function, most, then, wait
        self.text = ""  # if it was one
        # then its tree, which lines run together, and what cannot run with others, see `feedback.text`
        self.tree: Any = None
        self.pieces: tuple[Any, ...] = ()
        self.flips: Mapping[int, Any] = {}
        self._places = Places(lambda how: Stop(how, limit=True))
        self._placed = placed(function, self._places, inner) or function

    def diagram(self, *args: Any, noise: Any = None) -> Diagram:
        """The pictures of this program, see `scalerqec.diagram`.

        Args:
            args: Its arguments, such as the number of rounds.
            noise: A noise model whose errors the circuit shows.
        """
        from ..diagrams import diagram

        return diagram(self, *args, noise=noise)

    def _repr_html_(self) -> str | None:
        """What a notebook shows: the diagram, if the program needs no arguments."""
        try:
            return self.diagram()._repr_html_()
        except Exception:
            return None

    @property
    def source(self) -> str:
        """The text of the function, or the text that `dynamic` has read."""
        if self.text:
            return self.text
        try:
            return textwrap.dedent(inspect.getsource(self.function)).rstrip()
        except (OSError, TypeError):  # Python cannot find it
            return repr(self)

    def settings(self, most: int, then: str, wait: int) -> tuple[int, str, int]:
        """The own ones, and those of the caller for the others."""
        return (
            most if self.most is None else self.most,
            then if self.then is None else self.then,
            wait if self.wait is None else self.wait,
        )

    def inside(self, machine: Machine, args: tuple, options: dict[str, Any]) -> Any:
        """Runs the function on a machine."""
        before = machine._settings
        machine._settings = most, then, _ = self.settings(*before)
        self._places.calls.append(Call(machine, most, then))
        try:
            return self._placed(machine, *args, **options)
        finally:
            self._places.calls.pop()
            machine._settings = before

    def __call__(self, machine: Any, *args: Any, **options: Any) -> Any:
        """Part of another program: it runs on the same machine."""
        if not isinstance(machine, Machine):
            raise TypeError(
                f"{self.__name__} is a @dynamic program: give it to logical_error_rate, or call it "
                f"in another one, as {self.__name__}(c)"
            )
        return machine._call(self, args, options)

    def __repr__(self) -> str:
        return f"<dynamic program {self.__name__}>"


def dynamic(
    function: Any = None,
    *,
    most: int | None = None,
    then: str | None = None,
    wait: int | None = None,
    functions: Mapping[str, Any] | None = None,
) -> Any:
    r"""Makes a program with decisions out of a function, as ``@dynamic`` or ``@dynamic(most=20)``.

    It also takes a text in Stim's language with ``IF`` and ``WHILE`` (see `scalerqec.language.clifford`),
    as in ``dynamic("M 0\nIF rec[-1] {\nX 0\n}")``.

    Args:
        function: Its first argument is a `Machine`.
        most: So often a `while` in it may run its body, counted anew each time that the program
            comes to this `while`. Default: 100.
        then: What happens to a shot that needs more. "fail": it is a failure. "discard": it does not count.
            "go on": the loop ends, and the program goes on with what it has. Default: "fail".
        wait: The time steps that every decision takes. All qubits wait in them, with the noise of
            the noise model. Default: 0.
        functions: Only for a text: what the names after ``CALL`` and ``DECODE`` mean.

    A program that another one calls takes over from it what it does not say itself.
    """
    if most is not None and not (isinstance(most, (int, np.integer)) and most >= 1):
        raise ValueError(f"most is how often a loop may run its body, at least 1, not {most!r}")
    if then is not None and then not in ENDS:
        raise ValueError(f'then must be "fail", "discard" or "go on", not {then!r}')
    if wait is not None and not (isinstance(wait, (int, np.integer)) and wait >= 0):
        raise ValueError(f"wait is a number of time steps, not {wait!r}")
    if isinstance(function, (str, Program)):
        from .text import from_text

        if most is not None or then is not None:
            raise ValueError("in a text, every WHILE says itself: WHILE bad MAX 10 THEN DISCARD {")
        return from_text(function, functions, wait=wait)
    if functions is not None:
        raise ValueError("functions is only for a text: a Python function can call them itself")
    if function is None:
        return lambda f: dynamic(f, most=most, then=then, wait=wait)
    if not callable(function) or isinstance(function, (type, Dynamic)):
        raise TypeError(f"dynamic is for functions, not for {function!r}")
    return Dynamic(function, most, then, wait)
