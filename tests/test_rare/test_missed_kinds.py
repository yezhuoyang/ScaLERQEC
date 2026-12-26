"""Two kinds of failure: the one that decides at the wanted noise is too rare to be met where a
method begins.
"""

import re
import sys
from math import comb

import numpy as np
import pytest

from scalerqec.rare import Experiment, ansatz, importance, ladder, splitting
from scalerqec.rare.importance import _learn
from scalerqec.rare.strata import TooFewShots


def bits(rates):
    """Every bit flips with a probability of its own, and has a detector of its own.

    The observable is never flipped.
    """
    n = len(rates)
    flips = "".join(f"X_ERROR({p}) {q}\n" for q, p in enumerate(rates))
    return (
        f"{flips}M {' '.join(map(str, range(n + 1)))}\n"
        + "".join(f"DETECTOR rec[{i - n - 1}]\n" for i in range(n))
        + "OBSERVABLE_INCLUDE(0) rec[-1]"
    )


def at_least(m, n, p):
    """P(at least m of n bits are flipped)."""
    return sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(m, n + 1))


class Rows:
    """45 rows of nine bits.

    A shot fails if five bits of a row are flipped, or the first two bits of all. These flip 20
    times more rarely, so among long lists of faults their pair is hardly ever met, but at the usual
    noise it causes nearly all failures.
    """

    rates = np.array([5e-5, 5e-5] + [1e-3] * 403)

    def decode_batch(self, det):
        return (
            (det.reshape(len(det), 45, 9).sum(axis=2) >= 5).any(axis=1) | det[:, 0] & det[:, 1]
        ).astype(np.uint8)[:, None]

    @staticmethod
    def truth(p, q):
        first = q * q + 2 * q * (1 - q) * at_least(4, 7, p) + (1 - q) ** 2 * at_least(5, 7, p)
        return -np.expm1(44 * np.log1p(-at_least(5, 9, p)) + np.log1p(-first))


class ManyFaults(Rows):
    """The same with four faults in a shot.

    Then about half of the runs meet no list with the pair, and all f(n) of an unseen kind add up.
    """

    rates = np.array([1.6e-3, 1.6e-3] + [1e-2] * 403)


class ThreeOrPair:
    """400 bits. A shot fails if any three are flipped, or the first two: one pair of 79,800."""

    rates = np.full(400, 1e-6)

    def decode_batch(self, det):
        return ((det.sum(axis=1) >= 3) | det[:, 0] & det[:, 1]).astype(np.uint8)[:, None]

    @staticmethod
    def truth(p, q):
        return q * q + 2 * q * (1 - q) * at_least(2, 398, p) + (1 - q) ** 2 * at_least(3, 398, p)


def test_the_check_of_the_ladder_allows_for_kinds_that_it_has_not_met():
    """150 bits, and any three flips are a failure, or the first two.

    The few shots of the check met the pair, no sweep did, and the ladder refused, although it says
    itself that there could be such failures. (With the seeds 4 and 5; the others are here in case
    the random numbers change.)
    """
    experiment = Experiment(bits(np.full(150, 1e-4)), ThreeOrPair())
    for seed in range(10):
        ladder(experiment, shots=20_000, scales=(1.0, 0.1), seed=seed)


def test_importance_sampling_does_not_draw_too_many_faults_at_once(monkeypatch):
    """If failures are frequent only with thousands of faults, the learning needs shots with as
    many. It drew 50,000 of them at once, which took 4 GB.
    """

    class First400(ThreeOrPair):
        def decode_batch(self, det):
            return super().decode_batch(det[:, :400])

    class Counting(Experiment):
        def fails(self, events, counts, seeds=None):
            drawn.append(len(events))
            return super().fails(events, counts, seeds)

    monkeypatch.setattr(sys.modules["scalerqec.rare.importance"], "MANY", 1e5)
    drawn, budget = [], 60_000
    # ten bits flip all the time and are harmless
    experiment = Counting(bits(np.append(np.full(400, 1e-4), np.full(10, 0.37))), First400())
    law, *_ = _learn(experiment, np.random.default_rng(0), np.array([1.0]), budget, 0.0, None)
    # the second law is that of the circuit at the noise where failures are frequent
    assert law[1].sum() * budget / 12 > 3e5 and max(drawn) < 1.3e5


def could_add(result, scale):
    """What failures with fewer faults than those that were met could add at this noise scale, if
    the result has a warning about it.
    """
    for warning in result.warnings:
        if found := re.search(
            "nothing excludes .* at noise scale (.*) they could add up to (.*), which is not in "
            "the interval",
            warning,
        ):
            return float(
                dict(zip(*(numbers.split(" and ") for numbers in found.groups()))).get(
                    f"{scale:g}", 0
                )
            )
    return 0.0


@pytest.mark.parametrize(
    "method, case, shots",
    [
        (ladder, Rows, 200_000),
        (splitting, Rows, 30_000),
        (ladder, ManyFaults, 400_000),
        (importance, ThreeOrPair, 20_000),
        (splitting, ThreeOrPair, 20_000),
        (ladder, ThreeOrPair, 20_000),
    ],
)
def test_a_kind_of_failure_that_is_hardly_ever_met(method, case, shots):
    """`ladder` gave 0.002 of the logical error rate of `Rows`, and an interval that ended at 0.05
    of it. `importance` gave half of the rate of `ThreeOrPair` at a tenth of the noise, with a
    claimed error of 5 %. Neither said so. Now faults as rare as those of `Rows` and `ManyFaults`
    get shots of their own. All faults of `ThreeOrPair` are alike, and only a run that tries all
    pairs can find the one that fails: others have to say what they do not know. The ladder asks for
    more shots if it begins with long lists.
    """
    experiment = Experiment(bits(case.rates), case())
    scales = (1.0, 0.1)
    truths = [
        case.truth(*(-np.expm1(s * np.log1p(-2 * p)) / 2 for p in (case.rates[-1], case.rates[0])))
        for s in scales
    ]
    wrong, refused = 0, 0
    for seed in range(4):
        try:
            result = method(experiment, shots=shots, scales=scales, seed=seed)
        except TooFewShots:
            refused += 1
            continue
        for scale, truth in zip(scales, truths):
            here = result.at(scale)
            more = could_add(here, scale)
            wrong += (
                not here.low * 0.999 <= truth <= here.high + (more if case is ThreeOrPair else 0)
            )
            assert (
                here.ler > 0.7 * truth
                or more
                or any("only the upper limit" in warning for warning in here.warnings)
            )
    assert wrong <= 1 and refused <= (3 if method is ladder else 0)


QUIET = [(5, 1e-3)] * 10 + [(25, 0.05)]  # distance and error rate of repetition codes


def quiet_codes():
    """Ten small codes with little noise and a large one with much, and one observable for all.

    Nearly every failure is one of a small code, with three faults, but where failures are frequent
    the large one causes them. A small code needs 4 % of the faults, so its faults are no class of
    their own.
    """
    qubits, faults, checks, logical = 0, [], [], []
    for d, p in QUIET:
        faults.append(f"X_ERROR({p}) {' '.join(str(qubits + i) for i in range(d))}")
        checks += [(qubits + i, qubits + i + 1) for i in range(d - 1)]
        logical.append(qubits)
        qubits += d
    detectors = [f"DETECTOR rec[{a - qubits}] rec[{b - qubits}]" for a, b in checks]
    return "\n".join(
        [
            *faults,
            f"M {' '.join(map(str, range(qubits)))}",
            *detectors,
            "OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{q - qubits}]" for q in logical),
        ]
    )


def quiet_truth(scale):
    odd = 1.0
    for d, p in QUIET:
        odd *= 1 - 2 * at_least(d // 2 + 1, d, -np.expm1(scale * np.log1p(-2 * p)) / 2)
    return (1 - odd) / 2


def test_importance_sampling_allows_for_quiet_codes():
    """Failures of the small codes do occur at the strong noise, but there always together with so
    many other faults that they count for nothing at the noise that is wanted. The upper limit took
    them for seen, and was too low in all of 12 runs.
    """
    result = importance(Experiment(quiet_codes()), shots=1_000_000, seed=15)
    assert result.ler < 0.01 * quiet_truth(1.0) < quiet_truth(
        1.0
    ) < result.high and "kinds of failure that were not met may decide" in "".join(result.warnings)


def test_a_curve_says_which_strata_nobody_looked_at():
    """f(1) and f(2) are known, and the next failures were seen with 12 faults.

    The curve does not begin there, and what is in between counted as zero without a word.
    """
    result = ansatz(Experiment(quiet_codes()), shots=100_000, scales=(1.0, 0.1), seed=0)
    assert (
        result.ler < 0.01 * quiet_truth(1.0)
        and "Failures of 3 to " in result.warnings[0]
        and "were not looked for" in result.warnings[0]
    )
    assert all(result.at(scale).high > quiet_truth(scale) for scale in (1.0, 0.1))
