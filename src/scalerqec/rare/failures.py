"""Failing shots, as they occur at the noise of the experiment: the raw material of a diagnosis.

If failures are frequent, they are the failing ones among ordinary shots. If they are rare, they
come from `splitting`: its lists of faults are followed from strong noise down to the noise of the
experiment, and at the end they are a sample from the law P(faults | failure), family by family.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse

from .experiment import Experiment
from .splitting import FAMILIES, splitting
from .strata import TooLittleTime

ENOUGH = 200  # so many failures of ordinary shots are a good sample
FEW = 20  # with fewer nothing can be said


@dataclass(eq=False)
class Sample:
    """Shots of one sort, such as the failing ones, with all their faults.

    Attributes:
        events: The faults of all shots, one after the other: columns of the fault table of the
            experiment.
        counts: How many faults each shot has.
        seeds: What else decides the outcome of a shot, or None (see `Experiment.fails`).
        weights: The part of every shot in all shots of this sort. They add up to 1.
        family: Shots with the same number may depend on each other. The differences between the
            families give the errors.
        method: "monte_carlo" or "splitting".
        shots: How many ordinary shots were looked at, and how many of them are of this sort. (0, 0)
            with splitting.
    """

    events: np.ndarray
    counts: np.ndarray
    seeds: np.ndarray | None
    weights: np.ndarray
    family: np.ndarray
    method: str
    shots: tuple[int, int] = (0, 0)

    def __len__(self) -> int:
        return len(self.counts)

    @cached_property
    def rows(self) -> np.ndarray:
        """The shot of every event."""
        return np.repeat(np.arange(len(self.counts)), self.counts)

    @cached_property
    def ends(self) -> np.ndarray:
        """Where the faults of every shot begin in `events`, and the end of the last one."""
        return np.append(0, np.cumsum(self.counts, dtype=np.int64))

    def shot(self, i: int) -> slice:
        """The faults of shot i in `events`."""
        return slice(self.ends[i], self.ends[i + 1])

    @cached_property
    def effective(self) -> float:
        """The number of independent shots with equal weights that would say as much.

        With splitting, shots of a family have common ancestors. Then it is the number that fits to
        the error of the mean number of faults.
        """
        most = float(1 / (self.weights**2).sum())
        if self.method != "splitting":
            return most
        faults = self.counts.astype(float)
        mean, error = (float(x[0]) for x in self.mean(faults))
        spread = float(self.weights @ (faults - mean) ** 2)
        return min(most, max(1.0, spread / error**2)) if error > 0 else most

    def total(self, values: np.ndarray) -> np.ndarray:
        """What every shot has if a fault of the column c counts as values[c]."""
        return np.bincount(self.rows, values[self.events], len(self))

    def mean(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The mean of a value for every shot (or of a row of values), and its standard error."""
        values = np.asarray(values, float).reshape(len(self), -1)
        size = int(self.family.max()) + 1
        return self._jackknife(
            np.stack(
                [np.bincount(self.family, self.weights * column, size) for column in values.T],
                axis=1,
            )
        )

    def faults(self, kinds: sparse.csr_array) -> tuple[np.ndarray, np.ndarray]:
        """How many faults of every kind a shot has on average, and the standard errors. kinds[c, k]
        says how much a fault of the column c counts as one of the kind k.
        """
        return self._jackknife((self._by_family(kinds.shape[0]) @ kinds).toarray())

    def _by_family(self, columns: int) -> sparse.csr_array:
        return sparse.csr_array(
            (self.weights[self.rows], (self.family[self.rows], self.events)),
            (int(self.family.max()) + 1, columns),
        )

    def _jackknife(self, total: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The sum over the families, and how much it varies if one of them is left out."""
        size, whole = len(total), total.sum(axis=0)
        weight = np.bincount(self.family, self.weights, size)
        without = (whole - total) / np.maximum(1 - weight, 1e-12)[:, None]
        return whole, np.sqrt(
            (size - 1) / size * ((without - without.mean(axis=0)) ** 2).sum(axis=0)
        )


def failing_shots(
    experiment: Experiment, *, size: int = 5000, seconds: float = 30.0, seed: int = 0
) -> Sample:
    """A sample of about `size` failing shots.

    Raises `TooLittleTime` if fewer than FEW are found.
    """
    start, found = time.perf_counter(), []
    if _ordinary(experiment, "fails", size, 0.9 * seconds, seed, found, 0.15 * seconds):
        return _joined(found)
    kept: list[tuple] = []
    # not the random numbers of `splitting` for the logical error rate with this seed: then the errors
    # of both would not be independent
    own = int(np.random.default_rng([seed, 0xFA11]).integers(2**31))
    try:
        splitting.__wrapped__(
            experiment,
            seconds=max(1.0, seconds - (time.perf_counter() - start)),
            seed=own,
            keep=kept,
        )
    except TooLittleTime as error:  # then ordinary shots must do
        _ordinary(experiment, "fails", ENOUGH, seconds - (time.perf_counter() - start), seed, found)
        if (number := sum(len(part[1]) for part in found)) >= FEW:
            return _joined(found)
        shots = sum(part[3] for part in found)
        needs = min(
            1.2 * (error.seconds + 0.2 * seconds),
            1.5 * seconds * ENOUGH / number if number else np.inf,
        )
        raise TooLittleTime(
            f"finding failing shots (there were {number} among {shots})", needs, "stronger noise"
        ) from None
    events, counts, seeds, log = zip(*kept)
    logs = np.concatenate(log)
    weights = np.exp(logs - logs.max())
    each = sum(map(len, counts)) // len(logs)
    return Sample(
        np.concatenate(events),
        np.concatenate(counts),
        None if seeds[0] is None else np.concatenate(seeds),
        np.repeat(weights, each) / weights.sum() / each,
        np.repeat(np.arange(len(logs)), each),
        "splitting",
    )


def kept_shots(
    experiment: Experiment, *, size: int = 5000, seconds: float = 10.0, seed: int = 0
) -> Sample:
    """A sample of shots that survive the post-selection.

    Raises a ValueError if fewer than FEW are found in this time.
    """
    found: list[tuple] = []
    _ordinary(experiment, "accepts", size, seconds, seed, found)
    if (number := sum(len(part[1]) for part in found)) < FEW:
        raise ValueError(
            f"the post-selection kept only {number} of {sum(part[3] for part in found)} shots in "
            f"{seconds:g} s: give more time"
        )
    return _joined(found)


def _ordinary(
    e: Experiment,
    what: str,
    size: int,
    seconds: float,
    seed: int,
    found: list[tuple],
    patience: float = np.inf,
) -> bool:
    """Adds ordinary shots of this sort to `found`, up to a number of `size`, and says whether there
    are enough. After `patience` seconds it gives up if there will not be enough of them in time.
    """
    start, shots, good, made = (
        time.perf_counter(),
        sum(part[3] for part in found),
        sum(len(part[1]) for part in found),
        len(found),
    )
    # the clock for the pace starts with the first result: worker processes may need seconds until
    # then
    pace, first = 0.0, None

    def jobs() -> Iterator[tuple]:
        step, number = 500, made
        while good < size:
            yield what, (seed, number), int(step)
            number += 1
            wanted = 1.2 * (size - good) * max(shots, 1) / max(good, 1) / e.workers
            step = np.clip(
                min(4 * step, 0.05 * seconds / pace if pace else step, max(wanted, 100)),
                20,
                200_000,
            )

    for part in e.map(_some, jobs(), start + seconds):
        found.append(part)
        shots, good, now = shots + part[3], good + len(part[1]), time.perf_counter()
        if first is None:
            first = now, shots, good
            continue
        spent, more = now - first[0], good - first[2]
        pace = spent * e.workers / (shots - first[1])
        if (
            spent > patience
            and good + (more + 2 * more**0.5 + 2) * max(0.0, start + seconds - now) / spent < ENOUGH
        ):
            return False
    return good >= ENOUGH


def _some(
    e: Experiment, what: str, seed: tuple[int, int], shots: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
    """The shots of this sort among so many ordinary ones: their faults, how many each has, and
    their seeds.
    """
    rng = np.random.default_rng([*seed, 0xFA11])
    counts = rng.poisson(e.total_rate, shots)
    events = e.draw(rng, int(counts.sum()))
    seeds = rng.integers(0, 2**64, shots, np.uint64) if e.seeded else None
    yes = getattr(e, what)(events, counts, seeds)
    return events[np.repeat(yes, counts)], counts[yes], None if seeds is None else seeds[yes], shots


def _joined(found: list[tuple]) -> Sample:
    events, counts, seeds, shots = zip(*found)
    number = sum(map(len, counts))
    return Sample(
        np.concatenate(events),
        np.concatenate(counts),
        None if seeds[0] is None else np.concatenate(seeds),
        np.full(number, 1 / number),
        np.arange(number) * min(number, 2 * FAMILIES) // number,
        "monte_carlo",
        (sum(shots), number),
    )
