"""Programs with their decoder inside.

`Log` is a machine that runs a program on another machine, and follows its path meanwhile. So it can
make the decoder for all that has happened, and ask it with `compute`: when the program calls
`c.decode()`, and at the end (`decoded`). Then the program corrects itself, and everything that can
run programs can run it. But all results are kept until the end, so paths do not join. `fast` does
without this if the decoder is asked only at the end.
"""

from __future__ import annotations

from collections import Counter
from copy import copy
from functools import reduce
from operator import xor
from typing import Any

import numpy as np

from ..postselection import REPORT
from .paths import Judge, Mark, Trail
from .program import DEFAULTS, Bit, Dynamic, Machine, Text, numbers
from .reading import Reading


class Log(Machine):
    """Runs a program on another machine, and follows its path with all its results.

    A bit has the form of a sum of results of the path.
    """

    def __init__(self, machine: Machine, judges: Judges):
        super().__init__(judges.noise)
        self.machine, self.judges, self.trail = machine, judges, Trail()
        self.record: list[Bit] = []  # as bits of the other machine

    def _outer(self, bit: Bit) -> Bit:
        """The same as a bit of the other machine."""
        start = self.machine._bit(bit.flip)
        return reduce(xor, (self.record[r - 1] for r in numbers(bit.form)), start)

    def _given(self, new: Any, sums: list[int]) -> list[Bit]:
        self.record += new if isinstance(new, tuple) else [new]
        return [Bit(self, s, False) for s in sums]

    def _run(self, text: Text) -> list[Bit]:
        return self._given(self.machine(text.circuit), self.trail.run(text))

    def _value(self, bit: Bit) -> bool:
        answer = bool(self._outer(bit))
        self.trail.asked.append(bit.form | bit.flip ^ answer)
        return answer

    def _calculate(self, function: Any, bits: list[Bit], size: int) -> list[Bit]:
        out = self.machine.compute(function, *map(self._outer, bits))
        return self._given(out, self.trail.table([b.form for b in bits], size))

    def _decode(self, bit: Bit, decoder: Any) -> Bit:
        verdict = self.judges.of(self.trail, bit.form, decoder)
        out = self.machine.compute(verdict, *self.record)
        return bit ^ self._given(out, self.trail.table([], 1))[0]

    def _flip(self, pauli: str, qubit: int, bit: Bit) -> None:
        self.machine._flip(pauli, qubit, self._outer(bit))
        self.trail.flip(pauli, qubit, bit.form | bit.flip)

    def _observe(self, number: int, bit: Bit) -> None:
        self.trail.observe(number, bit.form | bit.flip)

    def _detect(self, bit: Bit, coordinates: tuple[float, ...], tag: str, where: str) -> None:
        self.trail.marks.append(Mark(bit.form | bit.flip, coordinates, tag, where))

    def _report(self, bit: Bit, where: str) -> None:
        self._detect(bit, (), REPORT, where)

    def _syndrome(self, bit: Bit) -> None:
        self.trail.syndrome.append(bit.form | bit.flip)

    def _count(self, name: str, amount: int) -> None:
        self.machine._count(name, amount)


class Verdict:
    """What a decoder says about rows of results. There is one object for each path."""

    def __init__(self, judge: Judge, middle: bool, clean: bool):
        self.judge, self.middle, self.clean = judge, middle, clean
        self.outputs = 1 + max(judge.observables)

    def __call__(self, bits: np.ndarray) -> np.ndarray:
        """What `compute` asks: which observables are wrong, or flipped in the middle."""
        if self.middle:
            return self.judge.flipped(bits)
        return self.judge.wrong(bits, np.full(len(bits), self.clean), may_guess=True)

    def missed(self, flips: list[int]) -> list[bool]:
        """In which shots the decoder is wrong in the middle. An integer says what the faults of a shot
        have flipped: a bit for each detector, and then the value that the decoder is asked for.
        """
        size = len(self.judge.detectors)
        truth = [f >> size & 1 for f in flips]
        if self.judge.told is not None:
            return [False] * len(flips)
        if not self.judge.decoder:
            return [bool(x) for x in truth]
        rows = b"".join((f & (1 << size) - 1).to_bytes((size + 7) // 8, "little") for f in flips)
        said = self.judge.decoder(np.frombuffer(rows, np.uint8).reshape(len(flips), -1))
        return [bool(x & 1) != bool(y) for x, y in zip(said[:, 0].tolist(), truth)]

    def __reduce__(self) -> Any:
        raise TypeError("a decoder of a path is not copied")


class Judges:
    """The decoders of a program that runs them itself."""

    def __init__(
        self,
        noise: Any,
        decoder: Any,
        *,
        clean: bool = False,
        counts: Counter[str] | None = None,
    ):
        """`clean`: only for shots without faults, which show whether detectors are certain. `counts` is
        for all of the decoders, see `Decoder.counts`.
        """
        self.noise, self.decoder, self.clean = noise, decoder, clean
        self.counts: Counter[str] = Counter() if counts is None else counts
        self.found: dict[Any, Verdict] = {}

    def of(self, trail: Trail, s: int | None = None, decoder: Any = None) -> Verdict:
        """The one for what has happened until now: for a sum of results in the middle of the program,
        or for all observables at its end.
        """
        t = trail
        lists = (t.lines, t.marks, t.syndrome, t.asked, t.used, t.observables.items())
        key = s, id(decoder), *(tuple(x) for x in lists)
        if key not in self.found:
            here = copy(trail)
            if middle := s is not None:
                here.observables = {0: s}
            judge = Judge(here, decoder or self.decoder, middle=middle, counts=self.counts)
            self.found[key] = Verdict(judge, middle, self.clean)
        return self.found[key]

    __reduce__ = Verdict.__reduce__


def decoded(program: Dynamic, judges: Judges) -> Dynamic:
    """The program with its decoder inside: it corrects itself.

    At the end `compute` asks the decoder of the path which observables are wrong, and these are the
    new observables. For shots that are `clean`, the observables stay as they are.
    """

    def with_decoder(c: Machine) -> None:
        log = Log(c, judges)
        program(log)
        if not (observables := log.trail.observables):
            return
        out = c.compute(judges.of(log.trail), *log.record)
        wrong = out if isinstance(out, tuple) else (out,)
        for k, s in observables.items():
            c.observable(k, log._outer(Bit(log, s & ~1, bool(s & 1))) if judges.clean else wrong[k])

    with_decoder.__name__ = program.__name__
    return Dynamic(with_decoder, *program.settings(*DEFAULTS))


def inside(reading: Reading, judges: Judges) -> Reading:
    """What is known about the program with its decoder inside: nothing yet."""
    return Reading(decoded(reading.program, judges), join=False)
