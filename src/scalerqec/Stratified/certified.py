"""Logical error rates measured to a requested accuracy, with intervals that are valid when the
sampling stops. They are confidence intervals: each run can miss with probability 1 - confidence. No
number here is a proved bound.

1. All histories with few faults are judged, without sampling (`few_faults`). A pilot of random
   histories, which are not used for anything else, says how far this pays.
2. Of the other histories random ones are drawn, exactly, from a mixture of their distributions at
   several p (`conditional`). A failure counts P_p(h) / (its probability in the mixture), for all
   requested p at the same time. The pilot also says at which p it is best to draw, and how often at
   each of them.
3. The largest possible weight is computed. After 32, 40, 50, ... shots an interval is
   made for every p; all looks up to `max_shots` and all p share the error probability 1 -
   confidence equally. The sampling ends when all intervals are as narrow as requested.

So the statement "with probability `confidence` every rate lies in its interval" needs no assumption
about failures that were not seen, and it stays true although the data decide when to stop. The
proof is in docs/accuracy_control.md.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from time import perf_counter

import numpy as np

from .conditional import ConditionalTable
from .confidence import ROUNDING, bounded_interval
from .few_faults import FewFaults, GivenUp, Pace, group, judge_few_faults
from .general_noise import (
    RELIABLE,
    GeneralNoiseEstimate,
    LinearNoiseModel,
    Records,
    covered,
    estimates_at,
    moments,
    points,
    unseen_failures,
)
from .noise_polynomial import LERPolynomial, integer, log_rest

FIRST_LOOK, GROWTH = 32, 1.25
MOST_ANCHORS = 100  # p at which histories are drawn
PILOT = 10_000  # shots that only help to decide, at most (the last step may go beyond it)
SMALLEST = 1e-290  # smaller probabilities are not told from zero


@dataclass(frozen=True)
class AccuracyEstimate:
    """The logical error rate at one p, and an interval that holds with the wanted confidence."""

    p: float
    ler: float  # not outside of the interval
    lower: float
    upper: float
    error_bound: float  # the larger distance from `ler` to an end of the interval
    accuracy_met: bool
    # 0: exact. nan: no random histories, or failures that they did not hit could add more than a
    # tenth
    standard_error: float = math.nan


@dataclass(frozen=True)
class _Mixture:
    """Shares of the distributions at the p in `anchors`, each given that there are at least `need`
    faults.
    """

    model: LinearNoiseModel
    need: int
    anchors: np.ndarray
    shares: np.ndarray
    log_parts: np.ndarray  # log(share / probability of at least `need` faults) for every anchor

    def log_density(self, log_ratios: np.ndarray) -> np.ndarray:
        """log(q(h) / P_reference(h)), from log(P_a(h) / P_reference(h)) for the anchors a."""
        return np.logaddexp.reduce(log_ratios + self.log_parts, axis=1)

    def log_weights(self, keys: np.ndarray, ps: np.ndarray) -> np.ndarray:
        """log(P_p(h) / q(h))"""
        ratios = self.model._log_ratio(keys, np.append(ps, self.anchors))
        return ratios[:, : len(ps)] - self.log_density(ratios[:, len(ps) :])[:, None]

    def largest(self, ps: np.ndarray, top: int) -> np.ndarray:
        """The largest log(P_p(h) / q(h)) that a history with 0, 1, ..., top - 1, or more faults can
        have. Infinite if there may be histories that the mixture never draws.
        """
        best = np.full((len(ps), top + 1), np.inf)
        for a, part in zip(self.anchors, self.log_parts):  # q(h) >= P_a(h) exp(part)
            if _inside(self.model, a):  # there every history is possible
                best = np.minimum(best, self.model._largest_ratio(ps, a, None, top)[:, 0] - part)
            best[ps == a] = np.minimum(best[ps == a], -part)
        return best


def _inside(model, ps):
    return (ps > 0) & np.isfinite(log_rest(model.rates.max(initial=0) * ps))


@dataclass(frozen=True)
class AccuracyControlledProfile:
    """Rates with intervals for the requested p, and an estimate for every other p.

    The rates are measured. With probability `confidence` all intervals in `estimates` hold at the
    same time. This is not so for anything else: neither for `curve` and the polynomial at other p,
    nor for the numbers per Pauli weight.
    """

    status: str  # accuracy_met, budget_exhausted, numerical_limit or inconsistent_bounds
    reason: str
    estimates: tuple[AccuracyEstimate, ...]
    confidence: float
    relative_error: float
    absolute_error: float
    shots: int  # random histories
    exact_histories: int  # histories that were judged without sampling ...
    exact_faults: int  # ... which are all with at most this many faults (-1: none)
    proposal_probabilities: tuple[float, ...]  # the p at which the random histories were drawn ...
    proposal_shares: tuple[float, ...]  # ... and how often at each of them
    seconds: float
    # number of faults, Pauli weight, shots, failures
    joint_counts: tuple[tuple[int, int, int, int], ...]
    _model: LinearNoiseModel = field(repr=False)
    _few: FewFaults = field(repr=False)
    _mixture: _Mixture | None = field(repr=False)
    _records: tuple[np.ndarray, ...] = field(repr=False)  # keys, shots, failures, see `thinned`

    @property
    def converged(self) -> bool:
        """Whether all requested p have the wanted accuracy."""
        return self.status == "accuracy_met"

    @property
    def sample_counts(self) -> dict[int, int]:
        """The number of random histories of every Pauli weight."""
        counts: dict[int, int] = {}
        for _, weight, shots, _ in self.joint_counts:
            counts[weight] = counts.get(weight, 0) + shots
        return dict(sorted(counts.items()))

    def curve(self, probabilities: Iterable[float]) -> list[GeneralNoiseEstimate]:
        """Estimates with standard errors at any p, from the same histories.

        `confidence` does not hold for them.
        """
        keys, _, failures = self._records
        return estimates_at(
            self._model,
            probabilities,
            self._curve,
            int(failures.sum()),
            len(keys) + len(self._few.keys) + 1000,
        )

    def _curve(self, ps: np.ndarray):
        keys, shots, failures = self._records
        ler, none = self._few.total(self._model, ps), np.zeros(len(ps))
        if self._mixture is None or not len(keys):
            left = (
                none
                if self._few.complete
                else self._model._law(ps, None, self._few.most + 1)[:, 0, -1]
            )
            return ler, none, left, none, np.where(left > 0, 0.0, np.inf)
        logs, top = self._mixture.log_weights(keys, ps), int(keys[:, 1].max()) + 1
        peak, mean, error, ess = moments(logs, shots, failures)
        masses = self._model._law(ps, None, top)[:, 0]
        masses[:, : self._few.most + 1] = 0
        unseen = unseen_failures(
            logs, keys, shots, failures, self._mixture.largest(ps, top), masses
        )
        return (
            ler + np.exp(peak) * mean,
            np.exp(peak) * error,
            none,
            unseen,
            np.where(masses.sum(axis=1) > 0, ess, np.inf),
        )

    @cached_property
    def _terms(self) -> tuple[np.ndarray, np.ndarray]:
        """Keys of all failing histories, and the logarithms of their contributions at the reference
        p.
        """
        keys, shots, failures = self._records
        keys, counts = keys[failures > 0], failures[failures > 0]
        logs = np.zeros(0)
        if self._mixture is not None:
            logs = (
                np.log(counts)
                - math.log(shots.sum())
                - self._mixture.log_density(self._model._log_ratio(keys, self._mixture.anchors))
            )
        merged = group(
            [self._few.keys, keys],
            len(self._model.rates),
            logs=np.concatenate([self._few.logs, logs]),
        )
        return merged[0], merged[1]

    @cached_property
    def _polynomial(self) -> LERPolynomial:
        requested = [e.p for e in self.estimates]
        control = {
            "status": self.status,
            "confidence": self.confidence,
            "relative_error": self.relative_error,
            "absolute_error": self.absolute_error,
            "certified_p_values": requested if self.converged else [],
            "requested_p_values": requested,
            "lower": [e.lower for e in self.estimates],
            "upper": [e.upper for e in self.estimates],
            "shots": self.shots,
            "exact_histories": self.exact_histories,
            "exact_up_to_faults": self.exact_faults,
            "meaning": "Measured. The confidence holds for the listed p only, not for other p.",
        }
        ranges = None if self._few.complete else covered(self._model, self.curve)
        # and where the requested accuracy was met, even if that was a modest one
        if ranges is not None:
            met = [
                e.p
                for e in self.estimates
                if e.accuracy_met and not any(a <= e.p <= b for a, b in ranges)
            ]
            ranges = tuple(sorted([*ranges, *zip(met, met)]))
        return self._model._polynomial(
            *self._terms,
            ranges,
            _reached(self.converged) | {"accuracy_control": control},
        )

    def to_polynomial(self, *, allow_unconverged: bool = False) -> LERPolynomial:
        """The estimate as a function of p.

        A run that has not converged is refused unless that is allowed. `metadata` says whether it
        has, as `accuracy_reached`.
        """
        if not self.converged and not allow_unconverged:
            raise RuntimeError(f"Accuracy target was not met: {self.reason}")
        return self._polynomial

    def weight_polynomial(self, weight: int, *, allow_unconverged: bool = False) -> LERPolynomial:
        """Only the failures of one Pauli weight: an estimate of P(failure and W = weight), for
        which `confidence` does not hold.
        """
        whole, (keys, logs) = self.to_polynomial(allow_unconverged=allow_unconverged), self._terms
        chosen, metadata = keys[:, 0] == integer(weight, "weight"), whole.metadata
        metadata.update(_reached(False), pauli_weight=int(weight))
        return self._model._polynomial(keys[chosen], logs[chosen], whole.covered, metadata)


def _reached(accuracy: bool) -> dict[str, bool]:
    """For the metadata of a polynomial, with the older name of the same."""
    return {"accuracy_reached": accuracy, "accuracy_certified": accuracy}


def sample_until_accuracy(
    model: LinearNoiseModel,
    decoder,
    probabilities: Iterable[float],
    *,
    relative_error: float = 0.1,
    absolute_error: float = 0.0,
    confidence: float = 0.99,
    max_shots: int = 10_000_000,
    max_seconds: float | None = 60.0,
    exact_budget: int = 2_000_000,
    batch_size: int = 8192,
    seed: int | None = None,
) -> AccuracyControlledProfile:
    """Judge histories until the logical error rates at all requested p are known to the requested
    accuracy.

    With probability `confidence` all intervals hold, whatever the status is. If they do and the
    status is "accuracy_met", ``|estimate - LER|`` is at most absolute_error + relative_error * LER
    at every requested p. `estimates` has every requested p once, in increasing order.

    The decoder is the same one for all p, and it must be deterministic unless exact_budget=0. Make
    it for the smallest p, `Decoder(model.circuit_at(p))`: one that was made for a high p can fail
    several times as often at a low p.

    `exact_budget` limits the calls of the decoder for the histories with few faults, `max_shots`
    the random ones, `max_seconds` the time (looked at between batches), and `batch_size` the
    syndromes that the decoder gets at once. A run that reaches a limit returns what it has, with
    intervals that are valid but wider than requested, and says so in `status` and `reason`. The
    same `seed` gives the same result if there is time enough for every step that pays; with
    max_seconds=None that is always so.
    """
    started = perf_counter()
    ps = _grid(model, probabilities)
    relative_error, absolute_error, confidence = (
        float(relative_error),
        float(absolute_error),
        float(confidence),
    )
    if not (
        0 <= relative_error < 1
        and 0 <= absolute_error < math.inf
        and relative_error + absolute_error > 0
    ):
        raise ValueError(
            "Accuracy tolerances must be finite, nonnegative, and not both zero, and "
            "relative_error below 1: 0.1 means 10 %."
        )
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one.")
    if max_seconds is not None and not (math.isfinite(max_seconds) and max_seconds > 0):
        raise ValueError("max_seconds must be positive and finite, or None.")
    max_shots, exact_budget = integer(max_shots, "max_shots"), integer(exact_budget, "exact_budget")
    batch_size, rng = integer(batch_size, "batch_size", 1), np.random.default_rng(seed)
    seconds, looks = max_seconds or math.inf, _number_of_looks(max_shots)
    # of everything, and of the histories with few faults
    end, deadline = started + seconds, started + seconds / 2
    rest: _Rest | None = None

    def pilot(rest: _Rest, few: FewFaults, calls: float = math.inf) -> tuple[float, float]:
        """How many shots are needed, and how many if the histories with one more fault were judged
        as well, with so many `calls`? Some random histories tell, about a tenth of what will be
        needed, in a tenth of the time that is left. They are not used for anything else, so
        everything that is decided here is fixed before the first shot that counts.
        """
        mass, log_delta = rest.mass[rest.at], math.log(4 * len(rest.at) * looks / (1 - confidence))
        known, beyond = few.total(model, rest.ps) / mass, rest.beyond()

        def needed(means: np.ndarray) -> np.ndarray:
            """For every p, if they are drawn from its own distribution, and if these are the shares
            of the histories that fail, and of those that fail and have still more faults.
            """
            tolerance = absolute_error / mass + relative_error * (known + means[0])
            return _shots_needed(means, tolerance, log_delta) * [np.ones(len(mass)), beyond]

        if (absolute_error / mass + relative_error * known >= 1).all():
            return 0.0, 0.0  # it is accurate enough already
        rest.needs = needed(np.ones((2, len(mass))))[0]
        rest.share(rest.needs)
        scale, sums = np.exp(rest.log_scale) / mass, np.zeros((2, len(mass)))
        without, after, done, now = math.inf, 0.0, 0, perf_counter()
        while done < min(
            without, calls + after, max_shots, 10 * PILOT
        ) / 10 and perf_counter() < now + 0.1 * (end - now):
            keys, failed, weights = rest.draw(min(done + 1, batch_size), rng)
            sums += weights.sum(axis=0), weights[keys[failed, 1] > rest.need].sum(axis=0)
            done += len(keys)
            # as if at least one had failed
            rest.needs, fewer = needed(np.minimum(np.maximum(sums, 1) * scale / done, 1))
            without, after = rest.cheapest(rest.needs)[0], rest.cheapest(fewer)[0]
        return without, after

    def worth(few: FewFaults, calls: int) -> bool:
        """Do the histories with one more fault take fewer calls of the decoder than the random ones
        that they save?
        """
        nonlocal rest
        rest = _Rest(model, decoder, ps, few.most + 1)
        if not len(rest.at):
            return False
        without, after = pilot(rest, few, calls)
        return calls < without - after or without > max_shots

    few = judge_few_faults(model, decoder, exact_budget, deadline, worth, batch_size)
    if rest is None or rest.need != few.most + 1:
        rest = _Rest(model, decoder, ps, few.most + 1)
        if len(rest.at) > 1:  # for a single p there is nothing to decide
            pilot(rest, few)
    if len(rest.at):
        rest.share(np.minimum(rest.needs, max(1, max_shots)))
    log_exact, left, sampled = few.log_total(model, ps), rest.mass, rest.at
    exact = np.exp(log_exact)

    # Values below the range of floating-point numbers, and tolerances below their resolution
    tiny = (ps > 0) & (
        np.isfinite(log_exact) & (exact < SMALLEST) | (not few.complete) & (left < SMALLEST)
    )
    lost = tiny & (SMALLEST > absolute_error + relative_error * (exact + left))
    hopeless = lost | (ROUNDING * exact > absolute_error + relative_error * exact)

    mean, variance, scale = np.zeros(len(ps)), np.zeros(len(ps)), np.zeros(len(ps))
    # of the part that is sampled
    low, high = np.zeros(len(ps)), np.where(left >= SMALLEST, left, 0)
    if len(sampled):
        scale[sampled] = np.exp(rest.log_scale)
    # for `curve`, and by number of faults and weight
    records, joint = Records(len(model.rates), thin=True), Records(0)
    sums, apart = np.zeros((2, len(sampled))), np.zeros(len(sampled), bool)
    shots, goal, pace = 0, FIRST_LOOK, Pace(0, end, batch_size)
    while True:
        lower, upper = (
            (exact + low) * (1 - ROUNDING) - SMALLEST * tiny,
            (exact + high) * (1 + ROUNDING) + SMALLEST * tiny,
        )
        lower, upper = np.where(lost, 0, lower.clip(0)), np.where(lost, 1, upper.clip(None, 1))
        # what `curve` and the polynomial say, which must be as accurate as `value`
        raw = exact + scale * mean
        value = np.clip(raw, lower, upper)
        met = (
            (np.maximum(raw - lower, upper - raw) <= absolute_error + relative_error * lower)
            & ~hopeless
            & (not apart.any())
        )
        hopeless |= (left < SMALLEST) & ~met  # no random shot can help there
        goal = min(goal, max_shots)
        if apart.any():
            status, reason = (
                "inconsistent_bounds",
                "The intervals of different looks contradict each other. Is the decoder "
                "deterministic?",
            )
        elif met.all():
            status, reason = "accuracy_met", "The requested accuracy is met at all requested p."
        elif (met | hopeless).all():
            status = "numerical_limit"
            reason = (
                "The logical error rate is too small for floating-point numbers."
                if lost.any()
                else "Floating-point resolution prevents establishing the requested tolerance."
            )
        elif shots >= max_shots:
            status, reason = (
                "budget_exhausted",
                "Maximum sample count reached before establishing the accuracy.",
            )
        elif (new := rest.look(goal - shots, pace, rng)) is None:
            status, reason = (
                "budget_exhausted",
                "Time budget exhausted before establishing the accuracy.",
            )
        else:
            records.join(new[0])
            joint.join(new[1])
            sums, shots = sums + new[2], goal
            mean[sampled] = np.minimum(sums[0] / shots, 1)
            variance[sampled] = (
                np.maximum(sums[1] / shots - mean[sampled] ** 2, 0) * shots / max(shots - 1, 1)
            )
            a, b = bounded_interval(
                mean[sampled], variance[sampled], shots, (1 - confidence) / (len(sampled) * looks)
            )
            a, b, old_a, old_b = a * scale[sampled], b * scale[sampled], low[sampled], high[sampled]
            # then the interval that has both of them in it is returned
            apart = (a > old_b) | (b < old_a)
            low[sampled] = np.where(apart, np.minimum(old_a, a), np.maximum(old_a, a))
            high[sampled] = np.where(apart, np.maximum(old_b, b), np.minimum(old_b, b))
            goal = _next_look(goal)
            continue
        break

    # failures of probability 3 / shots can be missed (at 95 % confidence)
    with np.errstate(divide="ignore", invalid="ignore"):
        errors = np.where(
            3 * scale / shots <= RELIABLE * value, scale * np.sqrt(variance / shots), np.nan
        )
    errors = np.where(lost, np.nan, np.where(left >= SMALLEST, errors, 0))
    mixture = rest.mixture if shots else None
    columns = (
        x.tolist()
        for x in (ps, value, lower, upper, np.maximum(value - lower, upper - value), met, errors)
    )
    return AccuracyControlledProfile(
        status,
        reason,
        tuple(AccuracyEstimate(*row) for row in zip(*columns)),
        confidence,
        relative_error,
        absolute_error,
        shots,
        few.histories,
        few.most,
        *((), ())
        if mixture is None
        else (tuple(mixture.anchors.tolist()), tuple(mixture.shares.tolist())),
        perf_counter() - started,
        tuple((k, w, n, f) for (k, w), n, f in zip(*(x.tolist() for x in joint.merged()))),
        model,
        few,
        mixture,
        records.merged(),
    )


class _Rest:
    """The histories with at least `need` faults, which were not judged one by one: random ones from
    a mixture.
    """

    def __init__(self, model: LinearNoiseModel, decoder, ps: np.ndarray, need: int):
        self.model, self.decoder, self.need = model, decoder, need
        self.mass = model._law(ps, None, need)[:, 0, need]  # their probability at every p
        self.at = np.flatnonzero(self.mass >= SMALLEST)  # where it is not negligible
        self.ps, self._log_mass = ps[self.at], np.log(self.mass[self.at])
        if len(self.at):
            self._steep = model._log_ratio(_steepest(model, need), self.ps)[0] - self._log_mass
            self.needs = np.ones(len(self.at))  # shots, if each p had its own ones: the pilot tells
            # shots that an anchor costs in the plan; more if it has too many of them
            self.fee = 1.0

    def cheapest(self, needs: np.ndarray) -> tuple[float, list[int], np.ndarray]:
        """See `_cheapest_plan`."""
        while (
            len((plan := _cheapest_plan(self._steep, np.maximum(needs, 1), self.fee))[1])
            > MOST_ANCHORS
        ):
            self.fee *= 4
        return plan

    def share(self, needs: np.ndarray) -> None:
        """Choose the mixture, and calculate the logarithm of the largest weight P_p(h) / q(h) of
        any history, for every p.
        """
        _, anchors, costs = self.cheapest(needs)
        # a part is shared equally, in case the pilot was wrong
        shares = costs / costs.sum() + 0.1 / len(costs)
        shares /= shares.sum()
        parts = np.log(shares) - self._log_mass[anchors]
        self.mixture = _Mixture(self.model, self.need, self.ps[anchors], shares, parts)
        self._table: ConditionalTable | None = None  # made with the first shot
        self.log_scale = np.full(len(needs), np.inf)
        for a, share in zip(anchors, shares):
            self.log_scale[: a + 1] = np.minimum(
                self.log_scale[: a + 1],
                self._log_mass[: a + 1] + _log_extra(self._steep, a) - math.log(share),
            )

    def draw(
        self, shots: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Keys, whether the decoder fails, and for the failures what they count at every p: P_p(h)
        / q(h) as a share of the largest value that it can have.
        """
        if self._table is None:
            self._table = ConditionalTable(self.model, self.mixture.anchors, self.need)
        histories = self._table.sample(
            np.repeat(
                np.arange(len(self.mixture.shares)), rng.multinomial(shots, self.mixture.shares)
            ),
            rng,
        )
        keys, failed = (
            self.model._keys(histories),
            self.model._judge(self.decoder, self.model._flips(histories)),
        )
        weights = np.exp(
            np.minimum(0.0, self.mixture.log_weights(keys[failed], self.ps) - self.log_scale)
        )
        return keys, failed, weights

    def look(self, shots: int, pace: Pace, rng: np.random.Generator) -> tuple | None:
        """So many shots: their records, those by number of faults and weight, and the sums of the
        weights and of their squares. None if there is no time for all of them; then those that were
        drawn are not used, because the intervals are only valid at the looks.
        """
        records, joint, sums, pace.left = (
            Records(len(self.model.rates), thin=True),
            Records(0),
            np.zeros((2, len(self.at))),
            shots,
        )
        try:
            pace.check()
            while pace.left:
                keys, failed, weights = self.draw(pace.size, rng)
                records.add(keys, failed)
                joint.add(keys[:, 1::-1], failed)
                sums += weights.sum(axis=0), (weights * weights).sum(axis=0)
                pace.step(len(keys))
        except GivenUp:
            return None
        return records.merged(), joint.merged(), sums

    def beyond(self) -> np.ndarray:
        """The probability of more than `need` faults, as a share of `mass`."""
        return self.model._law(self.ps, None, self.need + 1)[:, 0, -1] / self.mass[self.at]


def _shots_needed(mean: np.ndarray, tolerance: np.ndarray, log_delta: float) -> np.ndarray:
    """About how many shots make an interval as narrow as `tolerance`.

    Both are shares of the largest weight, for which the radius of the interval after n shots is
    about sqrt(2 mean x) + x with x = log_delta / n.
    """
    root = 2 * tolerance / (np.sqrt(2 * mean) + np.sqrt(2 * mean + 4 * tolerance))
    return log_delta / np.maximum(root, 1e-150) ** 2


def _grid(model, probabilities) -> np.ndarray:
    ps = points(probabilities)
    if ps.ndim != 1 or not 0 < len(ps) <= 1024:
        raise ValueError("probabilities must contain between 1 and 1024 p values.")
    return np.unique([model._validate_p(p) for p in ps])


def _next_look(goal: int) -> int:
    return math.ceil(goal * GROWTH)


def _number_of_looks(max_shots: int) -> int:
    looks, goal = 1, FIRST_LOOK
    while goal < max_shots:
        looks, goal = looks + 1, _next_look(goal)
    return looks


def _steepest(model: LinearNoiseModel, need: int) -> np.ndarray:
    """The key of the history h for which P_p(h) / P_a(h) is the largest one of all with at least
    `need` faults, for any p <= a. A fault at a trial of rate c changes this ratio by the factor (p
    / a) (1 - c a) / (1 - c p) <= 1, and by (1 - c' a) / (1 - c' p) <= 1 for every later trial of
    its chain, which is not made any more. So h has `need` faults, each at the last trial of its
    location, where the rates are the smallest.
    """
    faults = model._possible
    last = faults[np.append(np.diff(model._owner[faults]) > 0, True)[: len(faults)]]
    return model._keys(
        last[np.argsort(model._removed[model._row[last], 0], kind="stable")[:need]][None, :]
    )


def _log_extra(steep: np.ndarray, a: int) -> np.ndarray:
    """How many times as many shots the p number 0, 1, ..., a need if they are drawn at number a and
    not at p itself, as a logarithm. `steep` is log P_p(h) for the history of `_steepest`, given
    that there are at least `need` faults. More than exp(500) times as many: then nothing is learned
    about this p, whatever the exact number is.
    """
    # inf: h cannot happen at a
    extra = (
        np.minimum(steep[: a + 1] - steep[a], 500)
        if np.isfinite(steep[a])
        else np.full(a + 1, np.inf)
    )
    extra[a] = 0
    return extra


def _cheapest_plan(
    steep: np.ndarray, needs: np.ndarray, fee: float
) -> tuple[float, list[int], np.ndarray]:
    """The fewest shots with which all p get what they need, the numbers of the p at which they are
    drawn, and how many at each of them. An anchor serves the smaller p down to the next anchor; for
    larger p a history can count far too much. The p are in increasing order, so the best plan for
    the first ones is a part of the best plan for more. Every anchor costs `fee` shots.
    """
    totals, begins, costs = np.zeros(len(needs) + 1), [], []
    for a in range(len(needs)):
        with np.errstate(over="ignore"):
            # for all p from here to a
            cost = np.maximum.accumulate((needs[: a + 1] * np.exp(_log_extra(steep, a)))[::-1])[
                ::-1
            ]
        begins.append(int(np.argmin(totals[: a + 1] + cost)))
        costs.append(cost[begins[a]])
        totals[a + 1] = totals[begins[a]] + costs[a] + fee
    anchors, rest = [], len(needs)
    while rest:
        anchors.append(rest - 1)
        rest = begins[rest - 1]
    anchors.reverse()
    return float(totals[-1]), anchors, np.array([costs[a] for a in anchors])


CertifiedProfile = BernsteinProfile = AccuracyControlledProfile  # the names in earlier versions
