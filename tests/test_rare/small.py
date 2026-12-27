"""Small circuits for the tests of scalerqec.rare, with answers that do not come from the package."""

import time
from itertools import combinations, pairwise, product
from math import comb

import numpy as np
import stim
from pymatching import Matching

from scalerqec.postselection import Discard
from scalerqec.rare import Experiment
from scalerqec.rare.strata import TooLittleTime


def generated(task, distance, rounds, p):
    return stim.Circuit.generated(
        task,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def repetition(distance, rounds, p):
    return generated("repetition_code:memory", distance, rounds, p)


def surface(distance, rounds, p):
    return generated("surface_code:rotated_memory_z", distance, rounds, p)


def exclusive(distance, rounds, p):
    """A repetition code whose two-qubit gates cause IX or XI, never both: exclusive faults."""
    text = str(repetition(distance, rounds, p).flattened())
    return stim.Circuit(
        text.replace(
            f"DEPOLARIZE2({p:g})", f"PAULI_CHANNEL_2({p / 2},0,0,{p / 2},0,0,0,0,0,0,0,0,0,0,0)"
        )
    )


def coin_toss(distance, rounds, p):
    """A repetition code in which one measurement result is random."""
    text = str(repetition(distance, rounds, p).flattened()).split("\n")
    text.insert(next(i for i, line in enumerate(text) if line.startswith("MR")), "X_ERROR(0.5) 1")
    return stim.Circuit("\n".join(text))


def burst(circuit, rate, qubits):
    """The circuit with one more fault: X on all these qubits at the same time, after the first
    resets.
    """
    lines = str(circuit.flattened()).split("\n")
    lines.insert(
        next(i for i, line in enumerate(lines) if line.startswith("TICK")),
        f"E({rate}) " + " ".join(f"X{q}" for q in qubits),
    )
    return stim.Circuit("\n".join(lines))


def crosstalk(circuit, rate):
    """The circuit with more faults: every two gates that follow each other in a layer flip all
    their four qubits with this probability.
    """
    noisy = stim.Circuit()
    for step in circuit.flattened():
        noisy.append(step)
        targets = [t.value for t in step.targets_copy()] if step.name == "CX" else []
        for i in range(0, len(targets) - 3, 4):
            noisy.append("E", [stim.target_x(q) for q in targets[i : i + 4]], rate)
    return noisy


# Two exclusive faults, so frequent that lists often have both. Then the first one counts, and only
# one of them does harm.
ORDER = stim.Circuit(
    "R 0 1\nE(0.4) X0\nELSE_CORRELATED_ERROR(0.75) X1\nM 0 1\nDETECTOR "
    "rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
)


class Lookup:
    """A decoder with an arbitrary, but fixed, answer to every syndrome."""

    def __init__(self, detectors, observables, seed):
        self.answer = (
            np.random.default_rng(seed)
            .integers(0, 2, (1 << detectors, observables))
            .astype(np.uint8)
        )

    def decode_batch(self, det):
        return self.answer[det.astype(int) @ (1 << np.arange(det.shape[1]))]


class Hidden:
    """Minimum-weight matching that does not look like it: nothing can be proven about this decoder."""

    def __init__(self, circuit):
        matching = Matching.from_detector_error_model(
            circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        )
        self.decode_batch = matching.decode_batch


class Quiet:
    """Predicts that no observable is flipped."""

    def decode_batch(self, det):
        return np.zeros((len(det), 1), np.uint8)


class SevenOrMost:
    """Reports a failure if the first seven detectors fire, or 13 of all."""

    def decode_batch(self, det):
        return (det[:, :7].all(axis=1) | (det.sum(axis=1) >= 13)).astype(np.uint8)[:, None]


class Moody:
    """Is wrong if only detector 1 fired, or more than three of the detectors 1 to 7.

    Detector 0 sees the coin.
    """

    def decode_batch(self, det):
        flips = det[:, 1:].sum(axis=1)
        return (det[:, 0] ^ (det[:, 1] & (flips == 1)) ^ (flips > 3)).astype(np.uint8)[:, None]


class ExactlyOne:
    """Is wrong if exactly one detector fired."""

    def decode_batch(self, det):
        return (det.sum(axis=1) == 1).astype(np.uint8)[:, None]


class Table:
    """A condition with an arbitrary, but fixed, answer to every pattern of detection events."""

    def __init__(self, detectors, seed, share=0.3):
        self.answer = np.random.default_rng([seed, 7]).random(1 << detectors) < share

    def __call__(self, events):
        return self.answer[events.astype(int) @ (1 << np.arange(events.shape[1]))]


class RandomCase:
    """Bits that are flipped by random faults, exclusive faults, coins and constants, and a random
    decoder.

    Bit i of an outcome is detector i; the observables follow the detectors.
    """

    def __init__(self, seed, coins=False, postselect=False, conditions=False):
        rng = np.random.default_rng(seed)
        self.detectors, self.observables = int(rng.integers(1, 5)), int(rng.integers(1, 3))
        self.bits = self.detectors + self.observables
        subset = lambda: np.flatnonzero(rng.random(self.bits) < 0.5).tolist() or [0]
        text = [f"R {' '.join(map(str, range(self.bits)))}"]
        self.parts = []  # each a list of (probability, flipped bits): at most one of them happens
        flip = lambda bits: " ".join(f"X{q}" for q in bits)
        for _ in range(rng.integers(1, 5)):
            self.parts.append([(rng.uniform(0.01, 0.3), subset())])
        for _ in range(rng.integers(0, 3)):
            self.parts.append([(q, subset()) for q in rng.uniform(0.01, 0.25, rng.integers(2, 4))])
        for part in self.parts:
            left = 1.0
            for q, bits in part:
                text.append(
                    f"{'E' if left == 1 else 'ELSE_CORRELATED_ERROR'}({q / left}) {flip(bits)}"
                )
                left -= q
        self.coins = [subset() for _ in range(rng.integers(1, 3) if coins else 0)]
        text += [f"E(0.5) {flip(bits)}" for bits in self.coins]
        self.constant = subset() if rng.random() < 0.3 else []
        text += [f"E(1) {flip(self.constant)}"] if self.constant else []
        text.append(f"M {' '.join(map(str, range(self.bits)))}")
        text += [f"DETECTOR rec[{i - self.bits}]" for i in range(self.detectors)]
        text += [
            f"OBSERVABLE_INCLUDE({i}) rec[{i - self.observables}]" for i in range(self.observables)
        ]
        self.circuit = stim.Circuit("\n".join(text))
        self.decoder = Lookup(self.detectors, self.observables, seed)
        self.postselect = (
            tuple(np.flatnonzero(rng.random(self.detectors) < 0.3).tolist()) if postselect else ()
        )
        if postselect and self.observables == 2 and rng.random() < 0.6:
            self.postselect += (f"L{rng.integers(2)}",)
        # of all detectors, or of some in any order
        for i in range(rng.integers(1, 3) if conditions else 0):
            some = (
                rng.permutation(self.detectors)[: rng.integers(1, self.detectors + 1)].tolist()
                if rng.random() < 0.6
                else None
            )
            self.postselect += (Discard(Table(len(some or range(self.detectors)), seed + i), some),)

    def law(self):
        """The probability of every outcome, from the text of the circuit: one independent part
        after the other.
        """
        number = lambda bits: sum(1 << b for b in bits)
        coins = [[(0.5, number(bits))] for bits in self.coins]
        return _convolve(
            self.bits,
            number(self.constant),
            coins + [[(q, number(bits)) for q, bits in part] for part in self.parts],
        )

    def scaled_law(self, table, scale):
        """The same from a fault table whose rates are multiplied by `scale`."""
        masks, coins, constant = column_masks(table)
        parts = [[(0.5, coin)] for coin in coins]
        for mask, rate, group in zip(masks, table.rate, table.group):
            if not group:  # an odd number of events happens
                parts.append([(-np.expm1(-2 * scale * rate) / 2, mask)])
        # at least one event happens, and the first one counts
        for g in set(table.group.tolist()) - {0}:
            total = table.rate[table.group == g].sum()
            parts.append(
                [
                    (-np.expm1(-scale * total) * rate / total, mask)
                    for mask, rate, group in zip(masks, table.rate, table.group)
                    if group == g
                ]
            )
        return _convolve(self.bits, constant, parts)

    def outcomes(self):
        """For every outcome, whether it is kept, and whether it is kept and fails."""
        x = np.arange(1 << self.bits)
        syndrome = x & (1 << self.detectors) - 1
        wrong = (
            self.decoder.answer[syndrome] @ (1 << np.arange(self.observables)) ^ x >> self.detectors
        )
        checks = [int(name[1:]) for name in self.postselect if isinstance(name, str)]
        events = syndrome[:, None] >> np.arange(self.detectors) & 1 == 1
        found = [
            c.function(
                events[:, list(range(self.detectors) if c.detectors is None else c.detectors)]
            )
            for c in self.postselect
            if isinstance(c, Discard)
        ]
        kept = ~np.any(
            [syndrome >> d & 1 for d in self.postselect if isinstance(d, int)]
            + [wrong >> i & 1 for i in checks]
            + found
            or [0 * x],
            axis=0,
        ).astype(bool)
        return kept, kept & np.any(
            [wrong >> i & 1 for i in range(self.observables) if i not in checks], axis=0
        ).astype(bool)

    def rates(self, law):
        """(probability that a shot is kept, logical error rate of the kept shots)."""
        kept, fails = self.outcomes()
        return law[kept].sum(), law[fails].sum() / law[kept].sum() if law[kept].any() else np.nan


class SlowComputer:
    """An experiment on a computer that needs 0.2 ms for every judged shot and as much again for
    every fault in it. All clocks go by that.
    """

    def __init__(self, monkeypatch, circuit, **options):
        computer, self.now, self.stop, self.patience = self, 0.0, np.inf, 3

        def work(faults):
            computer.now += 2e-4 * faults
            assert computer.now < computer.stop, (
                "the method goes on, although its time was over long ago"
            )

        class Slow(Experiment):
            def fails(self, events, counts, seeds=None):
                work(len(counts) + np.sum(counts, dtype=np.int64))
                return super().fails(events, counts, seeds)

            def judge(self, events, counts, seeds=None):
                work(len(counts) + np.sum(counts, dtype=np.int64))
                return super().judge(events, counts, seeds)

            def failures(self, *job):
                before = self.decoder.decoded  # ordinary shots, those of Monte Carlo
                result = super().failures(*job)
                work((self.decoder.decoded - before) * (2 + self.total_rate))
                return result

        self.experiment = Slow(circuit, **options)
        monkeypatch.setattr(time, "perf_counter", lambda: self.now)

    def seconds(self, method, **options):
        """The result, or the refusal, and how long it took."""
        start, self.stop = self.now, self.now + self.patience * options.get("seconds", np.inf)
        try:
            return method(self.experiment, **options), self.now - start
        except TooLittleTime as refusal:
            return refusal, self.now - start


class SlowTeam(SlowComputer):
    """The same with several processes that work side by side.

    They are there `start` seconds after the first job was given to them.
    """

    def __init__(self, monkeypatch, circuit, workers, start=0.0, **options):
        super().__init__(monkeypatch, circuit, workers=workers, **options)
        # `free`: when every process has done its work, `took`: the seconds of every job
        self.start, self.free, self.took = start, [], []
        if workers > 1:
            self.experiment._workers = lambda: self

    def submit(self, *call):
        """The process that is free first does it, at its own time.

        The clock of the main process goes on when it waits for the result.
        """
        function, job = call[-2:]
        given = self.now
        self.free = sorted(self.free or [given + self.start] * self.experiment.workers)
        self.now = begin = max(given, self.free[0])
        try:
            outcome = function(self.experiment, *job)
        except TooLittleTime as refusal:
            outcome = refusal
        self.free[0], ended, self.now = self.now, self.now, given
        self.took.append(ended - begin)
        return _Outcome(self, ended, outcome, ended - begin)


class _Outcome:
    def __init__(self, team, ended, outcome, seconds):
        self.team, self.ended, self.outcome, self.seconds = team, ended, outcome, seconds

    def result(self):
        self.team.now = max(self.team.now, self.ended)
        if isinstance(self.outcome, TooLittleTime):
            raise self.outcome
        return self.outcome, self.seconds, {}  # this process has counted the shots itself

    def cancel(self):
        pass


def _convolve(bits, constant, parts):
    x, p = np.arange(1 << bits), np.zeros(1 << bits)
    p[constant] = 1
    for part in parts:
        p = (1 - sum(q for q, _ in part)) * p + sum(q * p[x ^ mask] for q, mask in part)
    return p


def column_masks(table):
    """The flipped bits of every fault, and of every coin, as numbers; and the constant flips."""

    def masks(start, bits):
        return [sum(1 << int(b) for b in bits[int(i) : int(j)]) for i, j in pairwise(start)]

    return (
        masks(table.start, table.bits),
        masks(table.coin_start, table.coin_bits),
        sum(1 << int(b) for b in table.constant),
    )


def spectrum(case, table, top):
    """f(n) for n = 0 ... top by going through all lists of n events and all results of the coins."""
    masks, coins, constant = column_masks(table)
    q, group, fails = table.rate / table.rate.sum(), table.group.tolist(), case.outcomes()[1]
    tosses = [constant]
    for coin in coins:
        tosses += [x ^ coin for x in tosses]
    f = []
    for n in range(top + 1):
        total = 0.0
        for events in product(range(len(masks)), repeat=n):
            x, seen = 0, set()
            for c in events:
                if not group[c] or group[c] not in seen:
                    x ^= masks[c]
                seen.add(group[c])
            total += np.prod(q[list(events)]) * np.mean([fails[x ^ toss] for toss in tosses])
        f.append(total)
    return np.array(f)


def failing_sets(experiment, n):
    """All sets of n faults, at most one of every exclusive group, that make the decoder fail."""
    group = experiment.table.group.tolist()
    sets = [
        s
        for s in combinations(range(len(group)), n)
        if len({group[c] for c in s if group[c]}) == sum(group[c] > 0 for c in s)
    ]
    sets = np.array(sets, np.uint32).reshape(len(sets), n)
    return sets[experiment.fails(sets.ravel(), np.full(len(sets), n, np.uint32))]


def toric(width, height, p):
    """Bit flips on a torus with perfect syndrome: no boundary, two observables, different
    distances.
    """
    n = width * height
    edge = lambda x, y, k: x % width + width * (y % height) + k * n  # k = 0 to the right, 1 upwards
    checks = [
        [edge(x, y, 0), edge(x - 1, y, 0), edge(x, y, 1), edge(x, y - 1, 1)]
        for y in range(height)
        for x in range(width)
    ]
    cuts = [[edge(0, y, 0) for y in range(height)], [edge(x, 0, 1) for x in range(width)]]
    records = lambda qubits: " ".join(f"rec[{q - 2 * n}]" for q in qubits)
    every = " ".join(map(str, range(2 * n)))
    text = [f"R {every}", f"X_ERROR({p}) {every}", f"M {every}"] + [
        f"DETECTOR {records(check)}" for check in checks
    ]
    return stim.Circuit(
        "\n".join(text + [f"OBSERVABLE_INCLUDE({i}) {records(cut)}" for i, cut in enumerate(cuts)])
    )


def faulty_checks(distance, rounds, data, checks):
    """A repetition code whose data qubits flip with probability `data` before every round, and the
    results of its checks with probability `checks`.
    """
    q, a = range(distance), range(distance, 2 * distance - 1)
    names = lambda qubits: " ".join(map(str, qubits))
    text = [f"R {names([*q, *a])}"]
    for r in range(rounds):
        text += [
            f"X_ERROR({data}) {names(q)}",
            *(
                f"CX {names(x for i in q[:-1] for x in (i + side, distance + i))}"
                for side in (0, 1)
            ),
        ]
        text += [f"X_ERROR({checks}) {names(a)}", f"MR {names(a)}"]
        text += [
            f"DETECTOR rec[{i - distance + 1}]" + f" rec[{i - 2 * distance + 2}]" * (r > 0)
            for i in q[:-1]
        ]
    text += [
        f"M {names(q)}",
        *(
            f"DETECTOR rec[{i - distance}] rec[{i + 1 - distance}] rec[{i - 2 * distance + 1}]"
            for i in q[:-1]
        ),
        "OBSERVABLE_INCLUDE(0) rec[-1]",
    ]
    return stim.Circuit("\n".join(text))


def loops(*blocks):
    """Many repetition codes side by side that share one observable, and their logical error rate as
    a function of the noise scale. A block is (how many equal codes, (number of qubits, p), ...).
    The decoder takes the weighted majority of every code, so the answer is a formula.
    """
    text, detectors, first, ends = [], [], [], 0
    for copies, *parts in blocks:
        for _ in range(copies):
            first.append(ends)
            for number, p in parts:
                text.append(f"X_ERROR({p}) {' '.join(map(str, range(ends, ends + number)))}")
                ends += number
            detectors += range(first[-1], ends - 1)
    qubits = " ".join(map(str, range(ends)))
    text = [
        f"R {qubits}",
        *text,
        f"M {qubits}",
        *(f"DETECTOR rec[{i - ends}] rec[{i + 1 - ends}]" for i in detectors),
    ]

    def fails(parts, scale):
        """That the qubits that flipped weigh more than the others.

        The weights are those for scale 1.
        """
        weight = np.array([np.log((1 - p) / p) for _, p in parts])
        flips = [-np.expm1(scale * np.log1p(-2 * p)) / 2 for _, p in parts]
        total = 0.0
        for k in product(*(range(number + 1) for number, _ in parts)):
            if weight @ k > sum(number * w for (number, _), w in zip(parts, weight)) / 2 * (
                1 + 1e-9
            ):
                total += np.prod(
                    [
                        comb(number, i) * q**i * (1 - q) ** (number - i)
                        for (number, _), i, q in zip(parts, k, flips)
                    ]
                )
        return total

    def rate(scale=1.0):  # an odd number of the codes fails
        return (
            -np.expm1(sum(copies * np.log1p(-2 * fails(parts, scale)) for copies, *parts in blocks))
            / 2
        )

    return stim.Circuit(
        "\n".join([*text, "OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{i - ends}]" for i in first)])
    ), rate
