"""The logical error rate of circuits with T gates in which every detector discards the shot, such
as magic state cultivation.

A T gate turns an error that anticommutes with its Z into a superposition of two errors. So a shot
with a few faults can take very many courses, and nobody can add up all faults as `Elimination` does
for Clifford circuits. But in the usual codes only the faults of one sector, the X-like ones, split
up at T gates. All others only flip what they would flip in a Clifford circuit. So this method
treats the two sectors differently:

1. The first sector are the detectors that only X-like faults flip. A shot is discarded unless it
   leaves all of them quiet. This happens with few sets of faults, and they are drawn with their
   true probabilities. The likeliest sets, which carry most of the logical error rate, are not left
   to chance: they are found once and added up. Faults count as the same if they flip the same
   detectors here and meet the same T gates, the final ones included, up to products of faults that
   do nothing at all to the state.
2. For each of these sets, everything else is exact. The state after the T gates is simulated, not a
   Clifford circuit in its place. All faults of the second sector and all courses of the shot are
   added up as in `Elimination`.

Nothing here is proved to hold for every circuit. So before the first result, random sets of faults
of both sectors are simulated directly, each together with a random half of the products that should
do nothing. If one of these probabilities differs from what was predicted, no such products are
used, and if one still differs then, the method refuses the circuit.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .. import _engine
from .estimate import NOTHING_SEEN, Estimate, Share, divide, gamma_interval, sensible
from .experiment import Experiment
from .orders import MOST, Plan, plan
from .strata import TooLittleTime, imprecise

ALWAYS = 2**31 - 1  # the owner of a fault that is always there, for the engine
CLASSES = 6  # sets with so many different faults of the first sector, or more, are one stratum
# bytes for the two tables of the first sector, and for the tables of all threads in the second one
MEMORY = 2 << 30
WIDEST = 24  # at most so many open detectors in the second sector
OBSERVABLES = 6
# sets of coins whose errors cancel, at most, for a set of faults: with r of them it needs 2^r
# simulations
RELATIONS = 16
PORTION = 1 << 17  # so many simulations at a time, or a single set of faults
# simulated probabilities that are kept in case the same faults come again with others
KEPT = 1 << 23
# at most so many products of faults that do nothing are used: with fewer, the result is the same,
# but there are more sets
GROUP = 1 << 16
TESTS = 200  # random sets of faults that are simulated directly
ROUNDING = 1e-12  # so much can be missing from a sum of all probabilities
SAME = 1e-9  # largest difference between a predicted and a simulated probability
FIRST = 1 << 14  # draws from every stratum, to find the likeliest sets
# about so many cases in which one class has an even number of faults are looked at, too
PAIRS = 1 << 11
# of the likeliest sets of every stratum, as many plain draws, and three times as many flat ones:
# they tell where the time is needed
PILOT = 12
# seconds for one draw, about: without and with classes that have an even number of faults
DRAW = 5e-6, 5e-5
# of the logical error rate: strata that are less likely than this, all together, only count in its
# upper limit
IGNORED = 1e-4
REPAIRS = 3  # at most so many times after every round, a stratum with too few draws gets more
CHUNKS = 8  # the draws of the main run are evaluated in so many parts, so that it can end in time

FAULTS = 50_000  # more of them take too long to sort
LATE = 0.25  # after so much more than its time, a round is given up
# If the time is too short, what it has taken so far tells how much is needed. It asks for so many
# times more, because the later steps take longer
MARGIN = 10
SLICE = 0.25  # seconds between two looks at the clock while many shots are simulated

Fired = tuple[int, ...]  # classes
Numbers = tuple[float, float, float]  # of the cases that are added up, and of plain and flat draws
# the classes that fire, and what all other faults of the first sector flip in the second one:
# nearly always nothing
Case = tuple[Fired, int]


class Sectors:
    """What does not depend on the noise scale: the sectors, the classes of equal faults, and the
    order of the exact sums.

    Attributes:
        first, second: The detectors of the two sectors.
        widths: How many detectors are open at the same time in each of them.
    """

    def __init__(self, experiment: Experiment, tests: int = TESTS, end: float = np.inf):
        self.experiment, self.end, self._began = experiment, end, time.perf_counter()
        self._pace = 0.0  # seconds for one simulation, the last time
        self._read(experiment)
        self._split()
        self._find_harmless()
        self._look_at_the_clock()
        try:
            self._prepare(tests)
        except _Unfit:
            if not self._harmless:
                raise
            # A product of faults that does nothing alone can do harm together with other faults.
            # Without these products there are more classes, but each has equal faults for sure.
            self._forget_products()
            self._prepare(tests)

    def _prepare(self, tests: int) -> None:
        self._classify()
        self._look_at_the_clock()
        self._order()
        self._look_at_the_clock()
        self._results: dict[float, _Scaled] = {}
        self._test(tests)

    def _look_at_the_clock(self) -> None:
        if (now := time.perf_counter()) > self.end:
            raise _Late(MARGIN * (now - self._began))

    # What every fault flips

    def _read(self, experiment: Experiment) -> None:
        detectors, observables = experiment.model.num_detectors, experiment.model.num_observables
        if not _every_detector_discards(experiment):
            raise ValueError("this method needs circuits in which every detector discards the shot")
        if len(experiment.rates) > FAULTS:
            raise ValueError(
                f"{len(experiment.rates)} faults are too many for this method (limit {FAULTS})"
            )
        if observables > OBSERVABLES:
            raise ValueError(
                f"{observables} observables are too many for this method (limit {OBSERVABLES})"
            )
        model = getattr(experiment, "unselected", None)
        if model is None:
            raise ValueError("this method is for circuits with T gates: `exact` can do the others")
        self.model, self.sampler = model, model.sampler
        start, bits, place, angle = self.sampler.paths()
        if not len(angle):
            raise ValueError("this method is for circuits with T gates: `exact` can do the others")
        if (np.abs(np.abs((4 * angle) % 2) - 1) > 1e-9).any():
            raise ValueError(
                "this method can deal with T gates, but not with rotations by other angles"
            )
        if self.sampler.group.any():
            raise ValueError("this method needs faults that are independent of each other")
        self.rates, self.places = self.sampler.rate, self.sampler.place
        self.names = [
            [piece for piece in self.sampler.describe(i).split("*") if piece != "nothing"]
            for i in range(len(self.rates))
        ]
        events, self._gates = len(self.rates), place
        rows = np.zeros((self.sampler.record_offset + len(angle), len(start) - 1), bool)
        rows[bits, np.repeat(np.arange(len(start) - 1), np.diff(start).astype(np.int64))] = True
        self._detectors, meets = rows[:detectors], rows[self.sampler.record_offset :]
        self._observables = rows[8 * self.sampler.layout.det_bytes :][:observables]
        # which faults meet which T gates; the columns of the errors that the gates add
        self._meets, self._after = meets[:, :events], slice(events, None)
        self._row_bits = np.array(
            [
                *range(detectors),
                *(8 * self.sampler.layout.det_bytes + k for k in range(observables)),
            ],
            np.uint32,
        )
        self._usual = np.unpackbits(model.reference, bitorder="little")[self._row_bits]
        # The verdict on every pattern of the observables, if no detector fires
        patterns = np.zeros((2**observables, 8 * experiment.words), np.uint8)
        patterns[:, self.sampler.layout.det_bytes] = np.arange(2**observables)
        self.fails, self.keeps = experiment._verdicts(patterns.view(np.uint64))

    # Two sectors

    def _split(self) -> None:
        """X and Z errors on the same qubit at the same time belong to different sectors, and so do
        an error that a T gate splits up and the one that the gate adds to it. This tells the sector
        of all detectors that are flipped by such single errors. A detector that both sectors flip
        belongs to the second one.
        """
        single: dict[tuple[int, str], dict[str, int]] = defaultdict(dict)
        for i, (pieces, place) in enumerate(zip(self.names, self.places.tolist())):
            if len(pieces) == 1:
                (piece,) = pieces
                single[(place, piece[1:]) if piece[0] in "XYZ" else (place, piece)][piece[0]] = i
        sides, node = _Sides(), {}
        for where, errors in single.items():
            for letter in errors.keys() - {"Y"}:
                node[errors[letter]] = (*where, letter)
            if {"X", "Z"} <= errors.keys():
                sides.join((*where, "X"), (*where, "Z"), True)
        added, one = "the errors that T gates add", np.array(sorted(node), np.int64)
        for i in one[self._meets[:, one].any(axis=0)].tolist():
            sides.join(node[i], added, True)
        flipped = [
            [
                *(node[i] for i in one[row[one]].tolist()),
                *([added] if row[self._after].any() else []),
            ]
            for row in self._detectors
        ]
        shown: dict[int, Any] = {}
        for d in sorted(range(len(flipped)), key=lambda d: len(flipped[d])):
            if flipped[d] and sides.agree(flipped[d]):
                shown[d] = flipped[d][0]
                for other in flipped[d]:
                    sides.join(shown[d], other, False)
        first = np.array(
            [d in shown and sides.apart(shown[d], added) is True for d in range(len(flipped))], bool
        )
        self.first, self.second = np.flatnonzero(first), np.flatnonzero(~first)
        self._x_like = np.array(
            [
                all(
                    piece[0] != "Y"
                    and sides.apart((*_where(piece, place), piece[0]), added) is True
                    for piece in pieces
                )
                for pieces, place in zip(self.names, self.places.tolist())
            ],
            bool,
        )
        # The final T gates are those whose errors no detector sees: only the reading of the state
        # is after them. What they do to the observables does not depend on the second sector.
        events, last = len(self.rates), ~self._detectors[:, self._after].any(axis=0)
        gates, final = np.flatnonzero(~last), np.flatnonzero(last)
        self._a = _numbers(self._detectors[first][:, :events])
        self._x = _numbers(self._meets[np.concatenate([gates, final])])
        # of each observable: which of the final T gates flip it
        self._readout = _numbers(self._observables[:, self._after][:, final].T)
        b = _numbers(np.concatenate([self._detectors[~first], self._observables]))
        self._b, self._z, self._coins, self._final = (
            b[:events],
            [b[events + t] for t in gates.tolist()],
            len(gates),
            len(final),
        )
        self._low = (1 << len(self.second)) - 1

    # Products of faults that do nothing

    def _forget_products(self) -> None:
        self._harmless: list[list[int]] = []  # the products that were chosen, as lists of faults
        self._group: list[tuple[int, int]] = [(0, 0)]
        self._last: list[tuple[int, int]] = []

    def _find_harmless(self) -> None:
        """Between two layers of T gates, X-like faults whose product flips no detector of the first
        sector can be a stabilizer of the state: then the product does nothing at all, although the
        T gates split it up. The simulation tells whether this is so. `_group` has all products of
        these products: the T gates that they meet, and what they flip. `_last` has those that meet
        only final T gates: they are too many for a list of their products, and need none.
        """
        self._splits = (1 << self._coins) - 1  # all T gates but the final ones
        self._forget_products()
        part, tests = np.searchsorted(np.unique(self._gates), self.places), {}
        for number in np.unique(part).tolist():
            kinds: dict[tuple[int, int], int] = {}
            mine = np.flatnonzero(part == number)
            for i in mine[np.argsort(~self._x_like[mine], kind="stable")].tolist():
                if self._x_like[i]:
                    kinds.setdefault((self._a[i], self._x[i]), i)
            events = list(kinds.values())
            for relation in _relations([self._a[i] for i in events]):
                product = [events[k] for k in _members(relation)]
                if x := _sum(self._x[i] for i in product):
                    tests.setdefault(x, (product, _sum(self._b[i] for i in product)))
        quiet = np.zeros((1, len(self._row_bits)), np.uint8)
        likely = self._chances(
            [product for product, _ in tests.values() for _ in range(2)],
            np.repeat(quiet, 2 * len(tests), axis=0),
        ).reshape(-1, 2)
        # An echelon form: each product begins with a T gate that no other one of the list meets, and
        # those that meet only final gates come last.
        chosen: dict[int, tuple[int, int]] = {}
        for (x, (product, b)), chance in zip(tests.items(), likely.min(axis=1)):
            if chance < 1 - SAME:
                continue
            while x and (first := x & -x) in chosen:
                x, b = x ^ chosen[first][0], b ^ chosen[first][1]
            if x and (first >> self._coins or len(self._group) < GROUP):
                chosen[first] = x, b
                self._harmless.append(product)
                if not first >> self._coins:
                    self._group += [(x ^ other, b ^ flips) for other, flips in self._group]
        self._last = [chosen[first] for first in sorted(chosen) if first >> self._coins]

    def _reduce(self, x: int, b: int) -> tuple[int, int]:
        """The same error times one of the products that do nothing: the one that meets the fewest T
        gates, not counting the final ones. Equal errors always become the same one.
        """
        if x not in self._reduced:
            others = self._group_words ^ _words(x & self._splits, self._group_words.shape[1])
            weight = np.bitwise_count(others).sum(axis=1, dtype=np.int64)
            fewest = np.flatnonzero(weight == weight.min()).tolist()
            other, flips = self._group[min(fewest, key=lambda i: others[i].tolist())]
            other ^= x
            for final, more in self._last:
                if other & final & -final:
                    other, flips = other ^ final, flips ^ more
            self._reduced[x] = other, flips
        x, flips = self._reduced[x]
        return x, b ^ flips

    # Classes

    def _classify(self) -> None:
        """Faults that flip the same detectors of the first sector and meet the same T gates are a
        class. `members`: what they flip in the second sector, and their rates. `pure`: the same for
        the faults that belong to the second sector alone.
        """
        number: dict[tuple[int, int], int] = {}
        self.members, self.shown, self.pure = [], [], defaultdict(float)
        self._events: list[list[int]] = []  # of each class
        self._pure_events: dict[int, int] = {}
        # of every fault: its class or -1, and what it flips in the second sector
        self._own: list[tuple[int, int]] = []
        words = max(1, (self._coins + 63) // 64)
        gates = b"".join((x & self._splits).to_bytes(8 * words, "little") for x, _ in self._group)
        self._group_words = np.frombuffer(gates, np.uint64).reshape(-1, words)
        self._reduced: dict[int, tuple[int, int]] = {}
        for i, rate in enumerate(self.rates.tolist()):
            x, b = self._reduce(self._x[i], self._b[i])
            if not self._a[i] and not x:
                self.pure[b] += rate
                self._pure_events.setdefault(b, i)
                self._own.append((-1, b))
                continue
            c = number.setdefault((self._a[i], x), len(number))
            if c == len(self.members):
                self.members.append(defaultdict(float))
                self.shown.append((i, x, b))  # the fault that stands for its class
                self._events.append([])
            self.members[c][b] += rate
            self._events[c].append(i)
            self._own.append((c, b))
        self.pure.pop(0, None)
        self._classes = list(number)

    def _order(self) -> None:
        own = len(self.first)
        # what the final T gates that an error meets do to each observable: only their parity counts
        # for the strata
        self._ends = [
            sum(
                ((x >> self._coins & gates).bit_count() & 1) << k
                for k, gates in enumerate(self._readout)
            )
            for _, x in self._classes
        ]
        self._plan = self._search(
            [a | end << own for (a, _), end in zip(self._classes, self._ends)], own, MOST
        )
        self._faults: list[tuple[int, int]] = [(b, ALWAYS) for b in self.pure]
        self._faults += [(b, c) for c, flips in enumerate(self.members) for b in flips if b]
        self._faults += [(b, -1 - t) for t, b in enumerate(self._z)]
        self._sum_plan = self._search([b for b, _ in self._faults], len(self.second), WIDEST)
        self.widths = self._plan.width, self._sum_plan.width
        if self.widths[1] > WIDEST:
            if not self._sum_plan.searched:
                raise _Late(MARGIN * (time.perf_counter() - self._began))
            raise ValueError(
                f"{self.widths[1]} detectors of the second sector are open at the same time: these "
                f"are too many (limit {WIDEST})"
            )
        self._sum_plan = _together(self._sum_plan, self._faults)

    def _search(self, faults: list[int], detectors: int, most: int) -> Plan:
        """The order in which the detectors of a sector are closed. The observables stay."""
        rows = range(detectors, detectors + len(self._observables))
        try:
            return plan([[b] for b in faults], range(detectors), rows, most, quick=0, end=self.end)
        except TooLittleTime as error:
            raise _Late(error.seconds) from None

    # Exact simulation

    def _chances(
        self,
        sets: Sequence[Sequence[int]],
        flips: np.ndarray,
        times: Sequence[int] | int = 1,
        seed: int = 0,
    ) -> np.ndarray:
        """For every set of faults, the probability that a shot with exactly these faults has these
        flips of all detectors and observables: a row for each set, or `times` rows.

        This is right only if random results that no detector and no observable reads do not matter.
        Every row has other ones, and so has every `seed`. Raises `_Late` after `self.end`.
        """
        if not len(sets):
            return np.zeros(0)
        times = np.broadcast_to(times, len(sets))
        counts, events = (
            np.repeat([len(s) for s in sets], times).astype(np.uint32),
            np.concatenate(
                [np.tile(np.array(sorted(s), np.uint32), n) for s, n in zip(sets, times.tolist())]
            ),
        )
        seeds = np.arange(len(counts), dtype=np.uint64) + np.uint64(seed << 32)
        places = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
        # In slices, for the clock: a simulation takes a few microseconds, or some milliseconds if
        # many T gates act at the same time
        found, done, start = np.zeros(len(counts)), 0, time.perf_counter()
        while done < len(counts):
            now, few = time.perf_counter(), 16 if not done else 16 * done
            if done and now > self.end:
                raise _Late(MARGIN * (now - start) * len(counts) / done)
            size = few if not self._pace else int(min(few, max(16, SLICE / self._pace)))
            rows = slice(done, min(done + size, len(counts)))
            found[rows] = self.sampler.chance(
                counts[rows],
                events[places[rows.start] : places[rows.stop]],
                seeds[rows],
                self._row_bits,
                flips[rows] ^ self._usual,
                self.experiment.workers,
            )
            self._pace = (time.perf_counter() - now) / (rows.stop - rows.start)
            done = rows.stop
        return found

    def case(self, fired: Sequence[int]) -> _Case:
        """What does not depend on the rates if exactly these classes fire (an odd number of their
        faults happen).
        """
        x = _sum(self.shown[c][1] for c in fired)
        whole = _sum(self.shown[c][2] for c in fired)
        x, b = self._reduce(x, whole)
        coins = list(_members(x & (1 << self._coins) - 1))
        relations = _relations([self._z[t] & self._low for t in coins])
        if len(relations) > RELATIONS:
            raise ValueError(
                "the T gates split some errors up in too many ways that no detector tells apart "
                f"for this method: 2^{len(relations)} (limit 2^{RELATIONS})"
            )
        # For every parity of the coins with the relations: coins that have it, so what they flip
        solved: list[tuple[int, int, int]] = []  # position, relation, sum of the original ones
        for i, relation in enumerate(relations):
            which = 1 << i
            for position, other, names in solved:
                if relation >> position & 1:
                    relation, which = relation ^ other, which ^ names
            position = relation.bit_length() - 1
            solved = [
                (p, r ^ relation if r >> position & 1 else r, n ^ which if r >> position & 1 else n)
                for p, r, n in solved
            ] + [(position, relation, which)]
        return _Case(
            tuple(fired),
            whole,
            b,
            coins,
            relations,
            [
                _sum(self._z[coins[p]] for p, _, names in solved if names >> k & 1)
                for k in range(len(relations))
            ],
        )

    def laws(self, cases: Sequence[_Case]) -> list[np.ndarray]:
        """For every case, how likely the simulation finds each pattern of the flips: a row for
        every parity of the coins, a column for the observables.
        """
        size, second, observables = len(self._row_bits), len(self.second), len(self._observables)
        rows = []
        for case in cases:
            parities = (
                np.arange(1 << len(case.relations))[:, None] >> np.arange(len(case.relations)) & 1
            )
            turned = (
                parities @ _bits(case.flips, second + observables)
                + _bits([case.b & self._low], second + observables)
            ) % 2
            row = np.zeros((len(parities), 2**observables, size), np.uint8)
            row[:, :, self.second] = turned[:, None, :second]
            row[:, :, size - observables :] = turned[:, None, second:] ^ _bits(
                range(2**observables), observables
            )
            rows.append(row.reshape(-1, size))
        found = self._chances(
            [[self.shown[c][0] for c in case.fired] for case in cases],
            np.concatenate(rows),
            [len(row) for row in rows],
        ).reshape(-1, 2**observables)
        laws = np.split(found, np.cumsum([1 << len(case.relations) for case in cases])[:-1])
        for case, law in zip(cases, laws):
            # as many sets of coins for every parity, and 2^relations of them flip the same detectors
            if abs(law.sum() * 2.0 ** (len(case.coins) - 2 * len(case.relations)) - 1) > SAME:
                raise _Unfit
        return laws

    # The test

    def _test(self, number: int) -> None:
        """Random sets of faults: those that the sectors predict must be those that the simulation
        gives.
        """
        rng, scaled = np.random.default_rng(0), self.at(1.0)
        size, second, observables = len(self._row_bits), len(self.second), len(self._observables)
        strata = [s for s in scaled.strata if s.n <= 4 and not s.even]
        sets = [
            fired
            for s in strata
            for (fired, _), n in scaled.draw(
                s, number // len(strata) + 1, int(rng.integers(2**62))
            ).items()
            for _ in range(n)
        ]
        sets = [sets[i] for i in rng.permutation(len(sets))[:number]]
        cases, laws, start = [self.case(fired) for fired in sets], [], time.perf_counter()
        for part in _portions(cases):
            laws += self.laws(part)
            if time.perf_counter() > self.end:
                raise _Late(MARGIN * (time.perf_counter() - start) * len(cases) / len(laws))
        pure = [(b, i) for b, i in self._pure_events.items() if b & self._low]
        events, rows, predicted = [], [], []
        for case, law in zip(cases, laws):
            faults = [int(rng.choice(self._events[c])) for c in case.fired]
            # If two products do nothing, but both together do, then half of them at random show it
            quiet = [i for product in self._harmless if rng.random() < 0.5 for i in product]
            chosen = int(rng.integers(1 << len(case.coins)))
            turned = _sum(self._z[case.coins[k]] for k in _members(chosen))
            # Other faults that lead to a kept shot with exactly these coins, if there are any
            more = _solve(
                [pure[k] for k in rng.permutation(len(pure))],
                (_sum(self._own[i][1] for i in faults) ^ case.whole ^ case.b ^ turned) & self._low,
                self._low,
            )
            if more is None:
                continue
            flipped = (_sum(self._own[i][1] for i in faults + more) ^ turned ^ case.whole) >> second
            parity = sum(
                ((relation & chosen).bit_count() & 1) << k
                for k, relation in enumerate(case.relations)
            )
            for pattern in range(2**observables):
                row = np.zeros(size, np.uint8)
                row[size - observables :] = pattern >> np.arange(observables) & 1
                rows.append(row)
                events.append([i for i, n in Counter(faults + more + quiet).items() if n % 2])
                predicted.append(law[parity, pattern ^ flipped])
        # with other random results than `laws` had
        found = self._chances(events, np.array(rows, np.uint8).reshape(-1, size), seed=1)
        self.tested = len(found)
        if len(found) and np.abs(found - predicted).max() > SAME:
            raise _Unfit

    def at(self, scale: float) -> _Scaled:
        """The probabilities of the classes and strata with all rates times `scale`."""
        if scale not in self._results:
            self._results = {scale: _Scaled(self, scale)}  # only the last one, for the memory
        return self._results[scale]


def _every_detector_discards(experiment: Experiment) -> bool:
    return bool(
        np.unpackbits(
            experiment._discard, count=experiment.model.num_detectors, bitorder="little"
        ).all()
    )


def suits(experiment: Experiment) -> bool:
    """Whether `sectors` is made for such a circuit. This takes no time, but it can still refuse."""
    return getattr(experiment, "unselected", None) is not None and _every_detector_discards(
        experiment
    )


def sectors(
    experiment: Experiment,
    *,
    seconds: float | None = None,
    rel_err: float | None = None,
    scales: Sequence[float] = (1.0,),
    seed: int = 0,
) -> Estimate:
    """Logical error rate of a circuit with T gates in which every detector discards the shot, from
    exact sums over most faults (see the module).

    It ends after `seconds`, or when the relative standard error is `rel_err` (default: 5 %). The
    curve of the result has all noise `scales`.
    """
    start = time.perf_counter()
    sensible(scales, seconds=seconds, rel_err=rel_err, seed=seed)
    rel_err = 0.05 if seconds is None and rel_err is None else rel_err
    curve: list[Estimate] = []
    try:
        if "_sectors" not in experiment.__dict__:
            experiment._sectors = Sectors(
                experiment, end=np.inf if seconds is None else start + seconds
            )
        # one after the other, each with an equal share of the time that is left
        for i, scale in enumerate(scales):
            now = time.perf_counter()
            end = np.inf if seconds is None else now + (start + seconds - now) / (len(scales) - i)
            experiment._sectors.end = end + LATE * max(end - now, 1.0)
            curve.append(_Sum(experiment._sectors.at(scale), seed + i, end).run(end, rel_err))
    # It tells what its own part needs, and the parts before have taken time, too. As what was given
    # was not enough, less than twice as much is no good advice
    except TooLittleTime as error:
        needed = time.perf_counter() - start + error.seconds
        raise TooLittleTime(error.what, max(needed, 2 * (seconds or 0)), error.instead) from None
    result = replace(
        curve[0], curve=tuple(curve), max_scale=max(scales), seconds=time.perf_counter() - start
    )
    result.warnings += imprecise(experiment, result, scales, rel_err)
    return result


class _Sum:
    """The logical error rate at one scale.

    In every stratum, all cases that are known are added up, and new draws tell what the others
    contribute.

    A part of the draws has the true probabilities ("plain"), and others make rare faults more
    frequent ("flat"): some cases that fail far more often than most have rare faults, and plain
    draws do not meet them. The weights of both are those of one mixture, so none can be larger than
    that of a plain draw. Everything that was drawn is known from then on, and only the draws after
    that count.
    """

    def __init__(self, at: _Scaled, seed: int, end: float = np.inf):
        self.at, start = at, time.perf_counter()
        self._seeds = np.random.SeedSequence([seed, 77])
        met = {
            (s.n, s.end): self._sorted(s, at.draw(s, FIRST, self._seed()))
            for s in at.strata
            if not s.even
        }
        # The likeliest cases tell how likely a failure is at least, so which strata do not matter
        first, likeliest = (
            [],
            [(s, *case) for s in at.strata if not s.even for case in met[s.n, s.end][:PILOT]],
        )
        for s, p, case in likeliest:
            first.append(s.share * p * at.evaluate([case])[0, 1])
            if time.perf_counter() > end:
                raise _Late(MARGIN * (time.perf_counter() - start) * len(likeliest) / len(first))
        rarest = sorted(at.strata, key=lambda s: s.share)
        dropped = rarest[
            : int(np.searchsorted(np.cumsum([s.share for s in rarest]), IGNORED * sum(first)))
        ]
        self.ignored, self.strata = (
            sum(s.share for s in dropped),
            [s for s in at.strata if s not in dropped],
        )
        # the cases that are added up, with their probabilities in the stratum
        self.known: list[dict[Case, float]] = [{} for _ in self.strata]
        # other cases that were met, the likeliest first. If more classes have an even number of
        # faults, no probability is known
        self.likely: list[list[tuple[float, Case]]] = []
        for s in self.strata:
            likely = met[s.n, s.end]
            if s.even:  # the cases without that, with the likeliest pairs of faults
                likely = (
                    self._sorted(
                        s,
                        [
                            (fired, b)
                            for _, (fired, _) in likely[: 1 + PAIRS // len(at.pairs)]
                            for b in at.pairs
                        ],
                    )
                    if s.even == 1
                    else []
                )
            self.likely.append(likely)
        self.cost = np.zeros(len(self.strata))  # seconds for a new case
        self.drawn = np.zeros((len(self.strata), 2), np.int64)  # plain and flat draws that count
        # what `_estimate` tells, and the probability of all that was not known when they were drawn
        self.estimates, self.rests = np.zeros((len(self.strata), 3, 2)), np.ones(len(self.strata))
        # the largest probability to fail, by the number of classes
        self._worst: dict[tuple[int, int], float] = defaultdict(float)
        # what was drawn a single time in the last round tells what there is still to find: weight,
        # failures, and the two odds
        self.once = [np.zeros((0, 4))] * len(self.strata)

    def _seed(self) -> int:
        return int(self._seeds.spawn(1)[0].generate_state(1, np.uint64)[0])

    def _sorted(self, s: _Stratum, cases: Iterable[Case]) -> list[tuple[float, Case]]:
        return sorted(((self.at.odds(s, case)[0], case) for case in cases), reverse=True)

    def run(self, end: float, rel_err: float | None) -> Estimate:
        """Round after round, each with more cases that are known.

        The last one is the result. A round that would take much longer than there is time does not
        count.
        """
        start = time.perf_counter()
        self.late = end + LATE * max(end - start, 1.0)
        try:
            result, took = (
                self.round([(PILOT, PILOT, 3 * PILOT)] * len(self.strata), end, first=True),
                0.0,
            )
        except _Late:
            raise _Late(MARGIN * (time.perf_counter() - start)) from None
        budget = (
            max(1.0, 2 * (time.perf_counter() - start))
            if rel_err is not None
            else 0.4 * (end - time.perf_counter())
        )
        # else everything is known
        while self.rests.any() and (rel_err is None or result.rel_err > rel_err):
            now = time.perf_counter()
            left = end - now
            # too little for a better result
            if left <= 0 or left < took and np.isfinite(result.rel_err):
                break
            seconds = max(budget if budget < 0.5 * left else 0.8 * left, 0.0)
            try:
                result = self.round(self.plan(seconds), end)
            except _Late:
                break
            took = time.perf_counter() - now
            # many cases at the same time are faster than the few of the first round
            self.cost *= min(max(took / max(seconds, 1e-3), 0.3), 3.0)
            for _ in range(REPAIRS):
                if not (
                    plans := self.repair(
                        end - time.perf_counter(),
                        0.0 if rel_err is None else rel_err * result.ler * result.kept,
                    )
                ):
                    break
                try:
                    result = self.round(plans, end)
                except _Late:
                    return result
            budget *= max(
                2.0,
                min(
                    8.0,
                    1.2 * (result.rel_err / rel_err) ** 2
                    if rel_err and np.isfinite(result.rel_err)
                    else 8.0,
                ),
            )
        return result

    def repair(self, seconds: float, aim: float) -> list[Numbers | None]:
        """If the worst case is worse than the round had known, a stratum with few draws can
        dominate the upper limit. Such a stratum gets new draws, and the old ones do not count.
        """
        risks = np.array(
            [
                s.share * min(rest, 1 / m[0]) * self.worst(s)
                for s, m, rest in zip(self.strata, self.drawn, self.rests)
            ]
        )
        aim = max(aim / 4, np.sqrt(self.estimates[:, 2, 1].sum()) / 2)
        if not aim or risks.max() <= 1.5 * aim:
            return []
        more = np.where(risks > aim, self.drawn[:, 0] * risks / aim, 0)
        cost = more @ (self.cost * self.rests + np.array([DRAW[s.even > 0] for s in self.strata]))
        more *= min(1.0, 0.6 * seconds / cost)
        plans = [
            (0.0, plain, float(m[1])) if plain > 1.5 * m[0] else None
            for plain, m in zip(more.tolist(), self.drawn)
        ]
        return plans if any(plans) else []

    def worst(self, s: _Stratum) -> float:
        """The largest probability to fail among all cases that were met with so many faults, one
        more, or fewer. An even number are at least two. (One more, because a few rare cases can
        fail much more often than all others of their stratum, and with more faults such cases are
        frequent.) If none of them can fail, nothing is known about the others: 1.
        """
        near = (x for (n, even), x in self._worst.items() if n + 2 * even <= s.n + 2 * s.even + 1)
        return max(near, default=0.0) or 1.0

    def plan(self, seconds: float) -> list[Numbers]:
        """How many of the likely cases are added up in every stratum, and how many plain and flat
        draws it gets. All begin with a few, and then there are more where this helps most.
        """
        likely, worst = (
            [np.array([p for p, _ in cases]) for cases in self.likely],
            [self.worst(s) for s in self.strata],
        )
        # if so many of the likely ones are added up
        left = [
            1 - sum(known.values()) - np.append(0, np.cumsum(more))
            for known, more in zip(self.known, likely)
        ]

        def expect(i: int, numbers: Numbers) -> tuple[float, float]:
            """Seconds, and the variance that is left, with one more case as in `round`."""
            s, sure, (_, plain, flat), (weight, fails, odds, other) = (
                self.strata[i],
                int(numbers[0]),
                numbers,
                self.once[i].T,
            )
            rest = max(float(left[i][sure]), 0.0)
            variance = s.share**2 * float(
                (weight * fails**2 * odds / (plain * odds + flat * other)).sum()
            )
            return (sure + plain * rest + flat) * self.cost[i] + (plain + flat) * DRAW[
                s.even > 0
            ], variance + (s.share * min(rest, 1 / plain) * worst[i]) ** 2

        plans: list[Numbers] = [(0.0, 1.0 * PILOT, 1.0 * PILOT) for _ in likely]
        now, steps = [expect(i, plan) for i, plan in enumerate(plans)], {}
        while sum(seconds for seconds, _ in now) < seconds:
            for i, (sure, plain, flat) in enumerate(plans):
                if i not in steps:
                    next_sure = min(1.5 * sure + PILOT, len(likely[i]))
                    more = [
                        (next_sure, plain, flat),
                        (sure, 1.5 * plain, flat),
                        (sure, plain, 1.5 * flat),
                        (next_sure, 1.5 * plain, 1.5 * flat),
                    ]
                    tried = [(plan, expect(i, plan)) for plan in more if sum(plan) < 5e6]
                    steps[i] = max(
                        (
                            ((now[i][1] - e[1]) / max(e[0] - now[i][0], 1e-9), plan, e)
                            for plan, e in tried
                        ),
                        default=(0.0, plans[i], now[i]),
                    )
            i = max(steps, key=lambda i: steps[i][0])
            gain, plan, expected = steps.pop(i)
            if not gain > 0:
                break
            plans[i], now[i] = plan, expected
        return plans

    def round(self, plans: Sequence[Numbers | None], end: float, first: bool = False) -> Estimate:
        """A result whose draws are independent of all earlier ones.

        These have only told what is known, and how to distribute the time. None: what this stratum
        has got stays.
        """
        start, met = time.perf_counter(), [Counter() for _ in plans]
        chosen = [i for i, plan in enumerate(plans) if plan]
        self.learn(
            [
                [case for _, case in likely[: int(plan[0])]] if plan else []
                for likely, plan in zip(self.likely, plans)
            ]
        )
        self.drawn[chosen] = 0
        for _ in range(1 if first else CHUNKS):
            for i in chosen:
                now, new = time.perf_counter(), len(self.at.done)
                for flat, number in enumerate(plans[i][1:]):
                    number = int(np.ceil(number if first else number / CHUNKS))
                    found = self.at.draw(self.strata[i], number, self._seed(), bool(flat))
                    met[i].update(
                        {(case, flat): n for case, n in found.items() if case not in self.known[i]}
                    )
                    self.drawn[i, flat] += number
                if first:  # one after the other, for the clock
                    try:
                        self.at.evaluate((case for case, _ in met[i]), end)
                    except _Late:
                        spent = time.perf_counter() - start
                        raise _Late(3 * spent * len(plans) / (i + 1)) from None
                    self.cost[i] = (time.perf_counter() - now) / max(1, len(self.at.done) - new)
            self.at.evaluate(
                (case for cases in met for case, _ in cases), np.inf if first else self.late
            )
            if time.perf_counter() > end:
                break
        for i in chosen:
            s = self.strata[i]
            values = self.at.evaluate([*self.known[i], *(case for case, _ in met[i])])
            self._worst[s.n, s.even] = max(self._worst[s.n, s.even], values[:, 1].max(initial=0.0))
            self.estimates[i] = self._estimate(i, met[i])
            rest = 1 - sum(self.known[i].values())
            self.rests[i] = rest if rest > ROUNDING else 0.0
        self.learn(
            [
                [] if s.even > 1 else [case for case, _ in cases]
                for s, cases in zip(self.strata, met)
            ]
        )
        # One more draw could have met a case that is as bad as the worst one
        more = [
            s.share * min(rest, 1 / m[0]) * np.array([1, self.worst(s)])
            for s, m, rest in zip(self.strata, self.drawn, self.rests)
        ]
        return self._result(*self.estimates.sum(axis=0), np.max(more, axis=0))

    def learn(self, cases: Sequence[Sequence[Case]]) -> None:
        """From now on, these cases are added up."""
        self.at.evaluate((case for new in cases for case in new), self.late)
        for i, (s, new) in enumerate(zip(self.strata, cases)):
            self.known[i] |= {case: self.at.odds(s, case)[0] for case in new}
            self.likely[i] = [case for case in self.likely[i] if case[1] not in self.known[i]]

    def _estimate(self, i: int, met: Counter) -> np.ndarray:
        """Probabilities (to be kept, and to be kept and fail) from what is known, the same from the
        draws, and their variances.
        """
        s, known, drawn = self.strata[i], self.known[i], self.drawn[i]
        cases, flat, times = (
            [case for case, _ in met],
            np.array([which for _, which in met], bool),
            np.array([*met.values()], np.int64),
        )
        odds, found, all_times = (
            np.array([self.at.odds(s, case) for case in cases]).reshape(-1, 2),
            self.at.evaluate(cases),
            Counter(),
        )
        for case, n in zip(cases, times.tolist()):
            all_times[case] += n
        weight = odds[:, 0] / (odds @ drawn)
        self.once[i] = np.column_stack([weight, found[:, 1], odds])[
            np.array([all_times[case] == 1 for case in cases], bool)
        ]
        each = s.share * weight[:, None] * found
        square = sum(
            np.maximum(times[g] @ each[g] ** 2 - (times[g] @ each[g]) ** 2 / n, 0)
            for g, n in zip((~flat, flat), drawn)
        )
        return np.array(
            [s.share * np.array([*known.values()]) @ self.at.evaluate(known), times @ each, square]
        )

    def _result(
        self, added: np.ndarray, mean: np.ndarray, square: np.ndarray, more: np.ndarray
    ) -> Estimate:
        ends = [gamma_interval(*x) for x in zip(mean, square, more)]
        kept, failing = (
            (a + v, a + low, a + high + self.ignored)
            for a, v, (low, high) in zip(added, mean, ends)
        )
        kept = tuple(min(1.0, x) for x in kept)
        ler, low, high = divide(failing, kept)
        error = (
            np.hypot(
                np.hypot(np.sqrt(square[1]), more[1] + self.ignored) / kept[0],
                ler * np.sqrt(square[0]) / kept[0],
            )
            if kept[0]
            else np.inf
        )
        details = {
            "kept": Share(*kept),
            "added up": sum(map(len, self.known)),
            "exact share": float(added[1] / failing[0]) if failing[0] else 1.0,
        }
        return Estimate(
            ler,
            low,
            high,
            "sectors",
            float(error),
            int(self.drawn.sum()),
            len(self.at.done),
            details=details,
            warnings=(NOTHING_SEEN,) if ler == 0 < high else (),
            scale=self.at.scale,
        )


def _where(piece: str, place: int) -> tuple[int, str]:
    return (place, piece[1:]) if piece[0] in "XYZ" else (place, piece)


@dataclass(frozen=True)
class _Case:
    """A set of classes of the first sector that fire.

    whole, b: what the faults that stand for them flip in the second sector, and the same after
        `_reduce`.
    coins: the T gates that split the error up. relations: sets of coins whose added errors flip no
    detector together. flips: for each of them, a set of coins that has an odd number in common with
    this one only: what it flips.
    """

    fired: tuple[int, ...]
    whole: int
    b: int
    coins: list[int]
    relations: list[int]
    flips: list[int]


@dataclass
class _Stratum:
    """Shots in which n classes fire, with a given effect on the final T gates."""

    n: int
    end: int
    # how many other classes have an even number of faults, but not zero: none, one, or 2 for more
    even: int
    share: float  # its probability


def _portions(cases: Iterable[_Case]) -> Iterable[list[_Case]]:
    """The same cases in lists that need about `PORTION` simulations each."""
    part, size = [], 0
    for case in cases:
        if size and size + (1 << len(case.relations)) > PORTION:
            yield part
            part, size = [], 0
        part.append(case)
        size += 1 << len(case.relations)
    if part:
        yield part


class _Unfit(ValueError):
    """The simulation does not agree with the two sectors."""

    def __str__(self) -> str:
        return (
            "the test of this method failed for this circuit: its faults do not fall into two "
            "sectors as they should, or a random result that no detector reads decides what they do"
        )


class _Late(TooLittleTime):
    """There is no time left for the cases at hand."""

    def __init__(self, seconds: float = 0.0):
        super().__init__("the sum over sectors", seconds, "`monte_carlo`")


class _Scaled:
    """The two sums at one noise scale."""

    def __init__(self, sectors: Sectors, scale: float):
        self.sectors, self.scale = sectors, scale
        odds = lambda rates: -np.expm1(-2 * scale * np.asarray(rates, float)) / 2
        members = [np.array([*flips.values()]) for flips in sectors.members]
        self._odds = odds([m.sum() for m in members])  # that a class fires
        steps = _steps(
            sectors._plan,
            [a | end << len(sectors.first) for (a, _), end in zip(sectors._classes, sectors._ends)],
            len(sectors._observables),
        )
        flat = np.sqrt(self._odds)  # rare classes are more frequent, but as many fire as usual
        # for the plain draws and for the flat ones: the odds that every class fires, and all sets
        self._tables = []
        for each in (self._odds, flat * self._odds.sum() / max(flat.sum(), 1e-300)):
            try:
                fired = _engine.FiredSets(
                    steps.grow,
                    steps.close,
                    steps.counts,
                    steps.masks,
                    each[steps.faults],
                    steps.faults.astype(np.uint32),
                    CLASSES,
                    MEMORY // 2,
                )
            except ValueError as error:
                raise ValueError(
                    f"the first sector is too large for this method: {error}"
                ) from None
            self._tables.append((np.log(each) - np.log1p(-each), np.log1p(-each).sum(), fired))
        self._end_places = steps.places
        # The second sector
        flips = [b for b, _ in sectors._faults]
        second = _steps(sectors._sum_plan, flips, len(sectors._observables))
        rate = [*sectors.pure.values(), *(r for f in sectors.members for b, r in f.items() if b)]
        each = np.append(odds(rate), np.full(len(sectors._z), 0.5))
        owners = np.array([owner for _, owner in sectors._faults], np.int64).astype(np.int32)
        still = [float(odds(f.get(0, 0.0))) for f in sectors.members]
        self._sum = _engine.SectorSum(
            second.grow,
            second.close,
            second.rows,
            second.counts,
            second.masks,
            each[second.faults],
            owners[second.faults],
            still,
            len(sectors.second),
        )
        self._turn = np.array(
            [self._spread(z, second.places) for z in range(2 ** len(sectors._observables))]
        )
        # classes that flip nothing in the second sector: the engine does not know of them
        self._alone = np.array([not any(f) for f in sectors.members])
        # A class that does not fire can have an even number of faults. What they flip together,
        # with its probability
        self._even = [_even(flips, odds([*flips.values()])) for flips in sectors.members]
        # that there are such faults, independently for every class
        again = np.array([sum(flips.values()) for flips in self._even])
        self._one = again / (1 - again)  # the odds of this
        self._left = np.append(1.0, np.cumprod(1 - again))  # that none of the first classes has any
        # that a class is the first one which has, and that there are more
        two = again * self._left[:-1] * (1 - self._left[-1] / self._left[1:])
        self._evens = self._left[-1], self._left[-1] * self._one.sum(), two.sum()
        self._first = two / max(two.sum(), 1e-300)
        # if one class has, up to a factor: what is flipped, the likeliest first
        self.pairs: dict[int, float] = defaultdict(float)
        for one, flips in zip(1 / (1 - again), self._even):
            for b, p in flips.items():
                self.pairs[b] += one * p
        self.pairs = dict(sorted(self.pairs.items(), key=lambda pair: -pair[1]))
        shares = self._tables[0][2].probability.reshape(CLASSES + 1, -1)
        self.strata: list[_Stratum] = [
            _Stratum(n, end, even, share)
            for n in range(CLASSES + 1)
            for end in range(shares.shape[1])
            for even, part in enumerate(self._evens)
            if (share := float(shares[n, self._spread(end, steps.places)] * part)) > 0
        ]
        self.done: dict[tuple, tuple[float, float]] = {}
        self._cases: dict[tuple, tuple[_Case, np.ndarray]] = {}

    @staticmethod
    def _spread(pattern: int, places: Sequence[int]) -> int:
        return sum((pattern >> k & 1) << place for k, place in enumerate(places))

    def draw(self, s: _Stratum, number: int, seed: int, flat: bool = False) -> Counter[Case]:
        """What happens in the first sector in so many independent shots of this stratum, and how
        often each of these cases is met. `flat`: rare classes are more frequent.
        """
        counts, classes = self._tables[flat][2].draw(
            s.n,
            self._spread(s.end, self._end_places),
            number,
            seed,
            self.sectors.experiment.workers,
        )
        table = np.full((number, int(counts.max(initial=0))), -1, np.int64)
        table[np.arange(table.shape[1]) < counts[:, None]] = classes
        table.sort(axis=1)
        rng, others = np.random.default_rng(seed), defaultdict(int)
        for shot, classes in enumerate(self._again(s.even, number, rng)):
            for c in classes:
                # then the number of faults is odd, and it does not matter how many there are
                if c not in table[shot]:
                    others[shot] ^= int(
                        rng.choice(
                            np.array([*self._even[c]], object),
                            p=np.array([*self._even[c].values()]) / sum(self._even[c].values()),
                        )
                    )
        usual = np.ones(number, bool)
        usual[[shot for shot, flips in others.items() if flips]] = False
        rows, times = (
            np.unique(table[usual], axis=0, return_counts=True)
            if table.shape[1]
            else (table[:1], [int(usual.sum())])
        )
        found = Counter(
            {
                (tuple(c for c in row if c >= 0), 0): n
                for row, n in zip(rows.tolist(), map(int, times))
                if n
            }
        )
        found.update(
            (tuple(c for c in table[shot].tolist() if c >= 0), flips)
            for shot, flips in others.items()
            if flips
        )
        return found

    def _again(self, even: int, number: int, rng: np.random.Generator) -> list[list[int]]:
        """For so many shots, the classes that have an even number of faults, but not zero."""
        if not even:
            return []
        if even == 1:
            return rng.choice(len(self._one), (number, 1), p=self._one / self._one.sum()).tolist()
        shots = []
        for c in rng.choice(len(self._first), number, p=self._first).tolist():
            # there is a second one, so what is drawn next must be larger than this
            found, low = [c], self._left[-1] / self._left[c + 1]
            while (
                c := int(
                    np.searchsorted(
                        -self._left, -(low + (1 - low) * rng.random()) * self._left[c + 1]
                    )
                )
                - 1
            ) < len(self._one):
                found.append(c)
                low = 0.0
            shots.append(found)
        return shots

    def odds(self, s: _Stratum, case: Case) -> tuple[float, float]:
        """The probability of a case in its stratum, for the two kinds of draws; up to a factor if
        more than one class has an even number of faults.
        """
        (fired, others), pattern = (
            case,
            s.n * self._tables[0][2].probability.size // (CLASSES + 1)
            + self._spread(s.end, self._end_places),
        )
        chosen, part = [*fired], 1.0
        if s.even == 1:
            part = (
                self.pairs.get(others, 0.0)
                - sum(self._even[c].get(others, 0.0) * (1 + self._one[c]) for c in fired)
                + (0.0 if others else self._one[chosen].sum())
            )
            part = max(part, 0.0) / self._one.sum()
        return tuple(
            part * float(np.exp(odds[chosen].sum() + none) / table.probability[pattern])
            for odds, none, table in self._tables
        )

    def evaluate(self, sets: Iterable[Case], late: float = np.inf) -> np.ndarray:
        """A row (probability that the shot is kept, that it is kept and fails) for each of these
        cases, exactly. Raises `_Late` if this takes until after `late`.
        """
        sets = list(sets)
        new = [s for s in dict.fromkeys(sets) if s not in self.done]
        for i in range(0, len(new), 1000):  # not all at once, for the memory and for the clock
            some = new[i : i + 1000]
            cases = {
                fired: self._cases[fired][0] if fired in self._cases else self.sectors.case(fired)
                for fired in dict.fromkeys(fired for fired, _ in some)
            }
            for part in _portions(cases.values()):
                if time.perf_counter() > late:
                    raise _Late
                fired = {case.fired for case in part}
                self._evaluate(
                    [case for case in part if case.fired not in self._cases],
                    [s for s in some if s[0] in fired],
                )
        return np.array([self.done[s] for s in sets]).reshape(-1, 2)

    def _evaluate(self, cases: list[_Case], new: list[Case]) -> None:
        sectors, threads = self.sectors, self.sectors.experiment.workers
        self._cases |= {
            case.fired: (case, law)
            for case, law in zip(cases, sectors.laws(cases) if cases else [])
        }
        detectors, observables = len(sectors.second), len(sectors._observables)
        rows, turned, tags, coins = [], [], [], []
        for fired, others in new:
            case = self._cases[fired][0]
            # what is left for the other faults and the coins
            shift = (case.whole ^ case.b ^ others) & sectors._low
            values = [(shift & row).bit_count() & 1 for row in sectors._sum_plan.rows]
            rows.append([i for i in range(detectors) if values[i]])
            turned.append(sum(value << k for k, value in enumerate(values[detectors:])))
            coins.append(case.coins)
            tags.append(
                [
                    sum((relation >> k & 1) << i for i, relation in enumerate(case.relations))
                    for k in range(len(case.coins))
                ]
            )
        queries = (
            *_flat([[c for c in fired if not self._alone[c]] for fired, _ in new]),
            *_flat(coins),
            _flat(tags)[1],
            np.array([len(self._cases[fired][0].relations) for fired, _ in new], np.uint32),
            *_flat(rows),
        )
        try:
            found = self._sum.run(*queries, threads, MEMORY)
        except ValueError as error:
            raise ValueError(
                "the T gates split some errors up in too many ways while many detectors are open: "
                f"{error}"
            ) from None
        patterns, at = np.arange(2**observables), 0
        for (fired, others), turn in zip(new, turned):
            case, law = self._cases[fired]
            size = 1 << len(case.relations) + observables
            sums = found[at : at + size].reshape(1 << len(case.relations), -1)[
                :, self._turn[patterns ^ turn]
            ] / np.prod(self._odds[[c for c in fired if not self._alone[c]]])
            at += size
            # by what the other faults flip, and what the simulation finds
            joint = 2.0 ** (len(case.coins) - len(case.relations)) * sums.T @ law
            pattern = patterns[:, None] ^ patterns ^ (case.whole ^ others) >> detectors
            self.done[fired, others] = (
                float(joint[sectors.keeps[pattern]].sum()),
                float(joint[sectors.fails[pattern]].sum()),
            )
        if sum(law.size for _, law in self._cases.values()) > KEPT:
            self._cases.clear()


@dataclass
class _Steps:
    """A plan in the language of the engine. faults: their numbers in the order of the steps.
    places: where the rows that stay are at the end.
    """

    grow: list[int]
    close: list[int]
    rows: list[int]
    counts: np.ndarray
    masks: np.ndarray
    faults: np.ndarray
    places: list[int]


def _together(order: Plan, faults: Sequence[tuple[int, int]]) -> Plan:
    """The same plan, but the faults of a class come as soon after each other as possible.

    As long as some of them have still to come, the sum over the second sector has two numbers for
    every pattern. In the plan, every fault comes when the first of its rows is closed. It can also
    come earlier, when all of them are open.
    """
    flips, opened, last = [order.flips(b) for b, _ in faults], {}, {}
    for k, (_closed, new) in enumerate(order.steps):
        for i in new:
            last[i] = k
            for row in _members(flips[i]):
                opened.setdefault(row, k)
    begin: dict[int, int] = {}
    for i, k in last.items():
        begin[faults[i][1]] = min(k, begin.get(faults[i][1], k))
    steps = [(closed, [i for i in new if faults[i][1] == ALWAYS]) for closed, new in order.steps]
    for i in last:
        if faults[i][1] != ALWAYS:
            steps[max(begin[faults[i][1]], *(opened[row] for row in _members(flips[i])), 0)][
                1
            ].append(i)
    return replace(order, steps=steps)


def _steps(order: Plan, faults: Sequence[int], staying: int) -> _Steps:
    flips, places = [order.flips(b) for b in faults], []
    grow, close, rows, masks = [], [], [], []
    for closed, new in order.steps:
        opened = (
            sum(1 << row for row in range(len(order.rows) - staying, len(order.rows)))
            if closed is None
            else 1 << closed
        )
        for i in new:
            opened |= flips[i]
        fresh = [row for row in _members(opened) if row not in places]
        places += fresh
        at = {row: 1 << k for k, row in enumerate(places)}
        grow.append(len(fresh))
        masks += [sum(at[row] for row in _members(flips[i])) for i in new]
        close.append(-1 if closed is None else places.index(closed))
        rows.append(closed or 0)
        if closed is not None:
            places.remove(closed)
    where = [places.index(row) for row in range(len(order.rows) - staying, len(order.rows))]
    return _Steps(
        grow,
        close,
        rows,
        np.array([len(new) for _, new in order.steps], np.uint32),
        np.array(masks, np.uint64),
        np.array([i for _, new in order.steps for i in new], np.int64),
        where,
    )


class _Sides:
    """Things that are on the same side or on different ones."""

    def __init__(self) -> None:
        self._parent: dict[Any, tuple[Any, bool]] = {}

    def _find(self, a: Any) -> tuple[Any, bool]:
        way = []
        while a in self._parent:
            way.append(a)
            a = self._parent[a][0]
        turned = False
        for step in reversed(way):  # from now on, the way is short
            turned ^= self._parent[step][1]
            self._parent[step] = a, turned
        return a, turned

    def apart(self, a: Any, b: Any) -> bool | None:
        """Whether they are on different sides, or None if nothing is known."""
        (a, x), (b, y) = self._find(a), self._find(b)
        return x ^ y if a == b else None

    def agree(self, things: Iterable[Any]) -> bool:
        """Whether all of them can be on one side."""
        seen: dict[Any, bool] = {}
        return all(seen.setdefault(a, x) == x for a, x in map(self._find, things))

    def join(self, a: Any, b: Any, apart: bool) -> None:
        """If they were joined before, that stays."""
        (a, x), (b, y) = self._find(a), self._find(b)
        if a != b:
            self._parent[a] = b, x ^ y ^ apart


def _even(flips: Iterable[int], odds: Iterable[float]) -> dict[int, float]:
    """What an even number of these faults flips, not zero, if their number is even: every pattern
    with its probability.
    """
    even, odd = {0: 1.0}, {}  # what the faults so far flip, if their number is even or odd
    none = 1.0
    for b, p in zip(flips, odds):
        none *= 1 - p
        even, odd = (
            {
                x: (1 - p) * same.get(x, 0.0) + p * other.get(x ^ b, 0.0)
                for x in same.keys() | {y ^ b for y in other}
            }
            for same, other in ((even, odd), (odd, even))
        )
        if len(even) > GROUP:
            raise ValueError(
                "there are too many ways to flip the same detectors for this method (limit "
                f"{GROUP})"
            )
    total = sum(even.values())
    even[0] -= none
    return {x: p / total for x, p in even.items() if p > 1e-15 * total}


def _flat(lists: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    return np.array([len(x) for x in lists], np.uint32), np.array(
        [i for x in lists for i in x], np.uint32
    )


def _sum(numbers: Iterable[int]) -> int:
    total = 0
    for number in numbers:
        total ^= number
    return total


def _members(mask: int) -> list[int]:
    return [i for i in range(mask.bit_length()) if mask >> i & 1]


def _numbers(rows: np.ndarray) -> list[int]:
    """The columns as binary numbers."""
    packed = np.packbits(rows, axis=0, bitorder="little")
    return [int.from_bytes(packed[:, i].tobytes(), "little") for i in range(packed.shape[1])]


def _bits(numbers: Iterable[int], size: int) -> np.ndarray:
    """A row with the lowest bits of each number."""
    return np.array(
        [[number >> k & 1 for k in range(size)] for number in numbers], np.int64
    ).reshape(-1, size)


def _words(number: int, words: int) -> np.ndarray:
    return np.frombuffer(number.to_bytes(8 * words, "little"), np.uint64)


def _relations(vectors: Sequence[int]) -> list[int]:
    """A basis of the sets of vectors that add up to 0, as binary numbers."""
    basis: list[tuple[int, int, int]] = []
    found = []
    for i, vector in enumerate(vectors):
        which = 1 << i
        for position, other, names in basis:
            if vector >> position & 1:
                vector, which = vector ^ other, which ^ names
        if vector:
            basis.append((vector.bit_length() - 1, vector, which))
        else:
            found.append(which)
    return found


def _solve(vectors: Iterable[tuple[int, int]], target: int, low: int) -> list[int] | None:
    """Names of vectors (vector, name) that add up to the target in the bits of `low`."""
    if not target:
        return []
    basis: list[tuple[int, int, set[int]]] = []
    for vector, name in vectors:
        vector, names = vector & low, {name}
        for position, other, more in basis:
            if vector >> position & 1:
                vector, names = vector ^ other, names ^ more
        if not vector:
            continue
        basis.append((vector.bit_length() - 1, vector, names))
        left, used = target, set()
        for position, other, more in basis:
            if left >> position & 1:
                left, used = left ^ other, used ^ more
        if not left:
            return sorted(used)
    return None
