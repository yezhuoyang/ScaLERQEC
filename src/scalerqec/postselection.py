"""Which shots are discarded: post-selection on detectors, on flags, on conditions of your own, and
on the confidence of the decoder.

    from scalerqec import codes, logical_error_rate, postselection
    from scalerqec.QEC.noisemodel import SD6NoiseModel

    circuit = codes.color_code(3).memory(rounds=3, scheme="flag")
    answer = logical_error_rate(circuit, noise=SD6NoiseModel(0.001), postselect=postselection.more_than(1, "flag"))
    print(answer.ler, answer.kept)     # the logical error rate of the shots that are kept, and their share with its 95 % interval

`postselect=` takes one of these, or a list of them, each of which discards shots:

    12                      the number of a detector (in a list): if it fires
    "L2"                    an observable: if the decoder predicts it wrongly
    "flag"                  a tag: if any detector with this tag fires, such as DETECTOR[flag](0, 0, 1, 0) rec[-1]
    more_than(1, "flag")    if more than one of the detectors with this tag fires
    gap_below(10)           if the next logical outcome is less than 10 dB (10 times) less likely than the best one
    function                if it says so: it gets the detection events, a bool array shots x detectors, and returns one bool for every shot
    Discard(function, "flag")   the same for a function that wants to see only some of the detectors
    "detectors"             if any detector fires

A detector with the tag "herald" is the report of an error, such as an atom that is lost and noticed, and no check that is
violated. So "detectors" and `more_than` without a tag do not count it. Name the tag to discard a shot with a report.
"""

from __future__ import annotations

import operator
import pickle
import re
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .decoding import Decoder

__all__ = ["Discard", "detectors_with", "gap_below", "more_than"]

BLOCK = 100_000_000  # bytes: so many detection events at most are given to a condition at a time
OBSERVABLE = re.compile(r"L\d+")
ALL, REPORT = "detectors", "herald"  # all detectors but the reports, and the tag of these
# tells of bit-packed detection events which shots are discarded
Rule = Callable[[NDArray[np.uint8]], NDArray[np.bool_]]


class Discard:
    """A condition that discards shots: those for which ``function`` returns True.

    The function gets the detection events of many shots, a bool array with one row for every shot
    and one column for every detector, and returns one bool for every shot. It must judge each of
    them by itself, and always alike: the methods for rare events, unlike plain Monte Carlo, judge
    equal shots only once. With more than one worker it must be defined at the top level of a
    module.

    Args:
        function: Says which shots are discarded.
        detectors: Which detectors it gets, and in which order: their numbers or a tag. None: all, with the reports of errors.
            If it needs only some of them, say so: detectors that neither the decoder nor the
            post-selection looks at are left out of the simulation, and the exact method can treat
            larger circuits.
        name: For the answer, which says what the post-selection was.
    """

    decodes = False  # whether it needs the decoder, and so takes longer

    def __init__(
        self,
        function: Callable[[NDArray[np.bool_]], Any],
        detectors: str | Iterable[int] | None = None,
        name: str = "",
    ):
        if not callable(function):
            raise TypeError(
                "a condition must be a function that gets the detection events of many shots and "
                f"says which of them are discarded, not {function!r}"
            )
        self.function, self.name = (
            function,
            name or f"the condition {getattr(function, '__name__', type(function).__name__)}",
        )
        self.detectors = (
            detectors
            if detectors is None or isinstance(detectors, str)
            else tuple(map(operator.index, detectors))
        )

    def on(self, circuit: str, decoder: Decoder) -> tuple[Rule, NDArray[np.bool_]]:
        """The condition for one circuit, and which detectors it looks at.

        It is tried with random events, to refuse what cannot work before the first shot.
        """
        size = decoder.num_detectors
        numbers = (
            range(size)
            if self.detectors is None
            else detectors_with(circuit, ALL)
            if self.detectors == ALL
            else _numbers(self.detectors, circuit)
            if isinstance(self.detectors, str)
            else self.detectors
        )
        if not all(0 <= d < size for d in numbers):
            raise ValueError(
                f"{self.name} looks at a detector that does not exist: the circuit has {size}"
            )
        columns = np.array(numbers, np.int64)
        chances = np.array([0, 1, 0.5, 0.1, 0.02])[:, None]
        some = np.repeat(chances, 12, axis=0) > np.random.default_rng(0).random((60, len(columns)))
        self._check(some, self._ask(some))
        return partial(self._discards, columns, [0]), np.isin(np.arange(size), columns)

    def _discards(
        self, columns: NDArray[np.int64], calls: list[int], det: NDArray[np.uint8]
    ) -> NDArray[np.bool_]:
        out = np.zeros(len(det), bool)
        step = BLOCK // max(len(columns), 1) + 1
        for first in range(0, len(det), step):
            block = det[first : first + step]
            events = (block[:, columns >> 3] >> (columns & 7).astype(np.uint8) & 1).astype(bool)
            out[first : first + step] = answer = self._ask(events)
            calls[0] += 1
            if calls[0] & calls[0] - 1 == 0:  # the first, second, fourth, eighth ... call
                self._check(events[-60:], answer[-60:])
        return out

    def _ask(self, events: NDArray[np.bool_]) -> NDArray[np.bool_]:
        answer = np.asarray(self.function(events.copy()))  # it may change its array
        if answer.dtype != bool or answer.shape != (len(events),):
            raise TypeError(
                f"{self.name} must return one bool for every shot, so an array of shape "
                f"({len(events)},) here, not {answer.dtype} {answer.shape}"
            )
        return answer

    def _check(self, events: NDArray[np.bool_], answer: NDArray[np.bool_]) -> None:
        """Ask again for some of the shots, in the opposite order."""
        some = slice(None, None, -2)
        if (self._ask(events[some]) != answer[some]).any():
            raise TypeError(
                f"{self.name} must judge every shot by itself, and always alike: it said something "
                "else about the same shots among others"
            )

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"<Discard: {self.name}>"

    def __reduce__(self) -> tuple:
        try:
            pickle.dumps(self.function)
        except Exception as error:
            raise TypeError(
                f"{self.name} cannot be sent to another process ({error}). Define the function at "
                "the top level of a module, or use workers=1"
            ) from error
        return Discard, (self.function, self.detectors, self.name)


class _GapBelow(Discard):
    decodes = True

    def __init__(self, gap: float):
        self.gap, self.name = float(gap), f"a gap below {gap:g} dB"

    def on(self, circuit: str, decoder: Decoder) -> tuple[Rule, NDArray[np.bool_]]:
        # refuses decoders that do not know it
        decoder.gap(np.zeros((1, (decoder.num_detectors + 7) // 8), np.uint8))
        return lambda det: decoder.gap(det) < self.gap, decoder.sees

    def __reduce__(self) -> tuple:
        return _GapBelow, (self.gap,)


def more_than(number: int, detectors: str | Iterable[int] | None = None) -> Discard:
    """Discards a shot if more than this number of the detectors fire: of those with a tag, such as
    "flag", of those with these numbers, or of all that are not only the report of an error.
    """
    of = (
        "the detectors"
        if detectors in (None, ALL)
        else f'the detectors with the tag "{detectors}"'
        if isinstance(detectors, str)
        else f"{len(detectors := tuple(detectors))} detectors"
    )
    rule = partial(_more_than, number=operator.index(number))
    return Discard(rule, ALL if detectors is None else detectors, f"more than {number} of {of}")


def _more_than(events: NDArray[np.bool_], number: int) -> NDArray[np.bool_]:
    return events.sum(axis=1) > number


def gap_below(gap: float) -> Discard:
    """Discards a shot if the decoder is not sure enough: if the best explanation of the detection
    events with another logical outcome is less than `gap` dB less likely than the best one of all.
    10 dB are a factor of 10, 20 dB a factor of 100. This is the complementary gap, which plain
    matching and BP+OSD know, and decoders of your own with a method ``gap``: see
    `scalerqec.decoding.Decoder.gap`. `gap_below(0)` discards nothing, so that a curve can begin
    there.
    """
    if not gap >= 0:
        raise ValueError(f"the gap must be a number of dB, and not negative, not {gap!r}")
    return _GapBelow(gap)


# What `postselect=` was given


def listed(postselect: Any) -> tuple[int | str | Discard, ...]:
    """The entries of `postselect=`: numbers of detectors, then observables, tags and conditions.

    Functions become a `Discard`. None: nothing.
    """
    if postselect is None:
        return ()
    special = lambda x: isinstance(x, (str, Discard)) or callable(x)
    try:
        given = (postselect,) if special(postselect) else tuple(postselect)
        numbers = np.asarray([x for x in given if not special(x)])
        entries = (
            *map(operator.index, numbers.tolist()),
            *(
                str(x) if isinstance(x, str) else x if isinstance(x, Discard) else Discard(x)
                for x in given
                if special(x)
            ),
        )
    except TypeError:
        raise TypeError(
            'postselect must be a list of detector numbers, observables such as "L0", tags of '
            f'detectors such as "flag", and conditions, not {postselect!r}'
        ) from None
    if len(numbers) and numbers.dtype in (bool, np.uint8) or len({*entries}) < len(entries):
        raise ValueError(
            "postselect wants the numbers of detectors, each of them once, and no mask: "
            "np.flatnonzero(mask), "
            "or np.flatnonzero(np.unpackbits(mask, bitorder='little')) if its bits are packed"
        )
    return entries


def resolved(postselect: Any, circuit: str) -> tuple[int | str | Discard, ...]:
    """The same for one circuit, with the numbers of its detectors in place of their tags, and
    without conditions that discard nothing.
    """
    entries = [x for x in listed(postselect) if not (isinstance(x, _GapBelow) and x.gap == 0)]
    return tuple(
        dict.fromkeys(
            y
            for x in entries
            for y in (
                _numbers(x, circuit) if isinstance(x, str) and not OBSERVABLE.fullmatch(x) else (x,)
            )
        )
    )


def renumbered(postselect: tuple, before: str, after: str) -> tuple[int | str | Discard, ...]:
    """The same for a circuit to which a noise model has added reports of errors. The other detectors keep their order, but
    get other numbers, and a function still sees only them.
    """
    old, new = detectors_with(before, ALL), detectors_with(after, ALL)
    if len(old) != len(new):
        raise ValueError(
            f"the noise model adds detectors without the tag {REPORT!r}, so nobody knows which of them discard a shot"
        )
    now = dict(zip(old, new))

    def number(x: int) -> int:
        if x not in now:
            raise ValueError(
                f"postselect names the detector {x}, which does not exist or is only the report of an error: such a one "
                f"has no number before the noise is in the circuit, but its tag {REPORT!r}"
            )
        return now[x]

    def moved(x: int | str | Discard) -> int | str | Discard:
        if isinstance(x, int):
            return number(x)
        seen = getattr(x, "detectors", ALL)
        if isinstance(seen, str) or not isinstance(x, Discard):
            return x
        return Discard(x.function, new if seen is None else map(number, seen), x.name)

    return tuple(map(moved, postselect))


def only_reports(postselect: Iterable[Any], circuit: str) -> int:
    """How many detectors do not count because they only report an error, though all others do."""
    reports, others = set(detectors_with(circuit, REPORT)), detectors_with(circuit, ALL)
    entries = [*postselect]
    numbers = {x for x in entries if isinstance(x, int)}
    every = bool(others) and numbers.issuperset(others) and numbers.isdisjoint(reports)
    return len(reports) * (every or any(getattr(x, "detectors", None) == ALL for x in entries))


def _numbers(tag: str, circuit: str) -> list[int]:
    if not (found := detectors_with(circuit, tag)):
        raise ValueError(
            f"postselect names {tag!r}, but no detector of the circuit has this tag, and an "
            'observable has a name such as "L0"'
        )
    return found


def detectors_with(circuit: Any, tag: str) -> list[int]:
    """The numbers of the detectors that have this word in their tag, such as "flag" in
    ``DETECTOR[flag](3, 0, 1, 0) rec[-1]``. The word "detectors" means all of them but those with
    the tag "herald", which only report an error. The circuit is one of Stim, or its text.
    """

    def walk(lines: Iterator[str]) -> tuple[int, NDArray[np.int64]]:
        """The number of detectors up to the end of the block, and those with the tag."""
        count, found = 0, [np.empty(0, np.int64)]
        for line in lines:
            if match := re.match(r"\s*DETECTOR(?:\[([^\]]*)\])?", line):
                tags = (match[1] or "").split()
                if tag in tags or (tag == ALL and REPORT not in tags):
                    found.append(np.array([count]))
                count += 1
            elif match := re.match(r"\s*REPEAT(?:\[[^\]]*\])?\s+(\d+)", line):
                size, inside = walk(lines)
                found.append((count + size * np.arange(int(match[1]))[:, None] + inside).ravel())
                count += size * int(match[1])
            elif line.strip() == "}":
                break
        return count, np.concatenate(found)

    return walk(iter(str(circuit).splitlines()))[1].tolist()
