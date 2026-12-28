"""Logical error rates as a function of p, for noise whose probabilities are all proportional to p.

A *history* says what every noise location did: nothing, or one of its outcomes (a *fault*). A
channel with total probability c p and outcomes in the proportions f_1, f_2, ... gives

    P_p(h) = product over the faults (c p f_a) * product over the other locations (1 - c p),

so L(p), the sum of P_p(h) over all histories that the decoder gets wrong, is a polynomial in p.
Histories that were judged once give an estimate of L(p) for every p. The derivation is in
docs/general_noise_math.md.
"""

from __future__ import annotations

import itertools
import json
import math
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import stim

from .. import _engine
from ..decoding import Decoder
from ..sampling import CircuitLike, circuit_text, clifford_circuit
from .conditional import ConditionalTable
from .few_faults import FewFaults, group, judge_few_faults
from .noise_polynomial import (
    CERTAIN,
    LERPolynomial,
    Ranges,
    arrays_in,
    covered_ranges,
    integer,
    log_rest,
)

_MEASUREMENTS = {"M", "MX", "MY", "MR", "MRX", "MRY", "MXX", "MYY", "MZZ", "MPP", "MPAD"}
_PAULIS_2 = [a + b for a in "IXYZ" for b in "IXYZ" if a + b != "II"]
_CHANNELS = {  # the outcomes, in the order of the arguments
    "X_ERROR": ["X"],
    "Y_ERROR": ["Y"],
    "Z_ERROR": ["Z"],
    "DEPOLARIZE1": list("XYZ"),
    "PAULI_CHANNEL_1": list("XYZ"),
    "HERALDED_ERASE": list("IXYZ"),
    "HERALDED_PAULI_CHANNEL_1": list("IXYZ"),
    "DEPOLARIZE2": _PAULIS_2,
    "PAULI_CHANNEL_2": _PAULIS_2,
}
# an estimate is called reliable if what no sample has shown can change it by at most this share
RELIABLE = 0.1
# of a circuit with all REPEAT blocks written out; a run needs about 4 kB for every noise location
MOST_TARGETS = 4_000_000
MOST_REMOVED = 50_000_000  # different faults times the length of the longest chain
MOST_QUIET = 10_000  # records without a failure with which curves are calculated, for every weight
MOST_LOOSE = 10_000_000  # numbers in the keys of records that are not put together yet


def points(probabilities) -> np.ndarray:
    """One p or many, as an array."""
    if not (np.isscalar(probabilities) or isinstance(probabilities, np.ndarray)):
        probabilities = list(probabilities)  # it may be a generator
    return np.atleast_1d(np.array(probabilities, dtype=float))


def _targets(circuit: stim.Circuit) -> int:
    """How many targets the circuit has with all REPEAT blocks written out."""
    return sum(
        op.repeat_count * _targets(op.body_copy())
        if isinstance(op, stim.CircuitRepeatBlock)
        else len(op.targets_copy())
        for op in circuit
    )


def _instruction(name, targets, args=(), tag=""):
    return stim.CircuitInstruction(name, targets, args, tag=tag)


def _pauli_targets(pauli, qubits):
    factories = {"X": stim.target_x, "Y": stim.target_y, "Z": stim.target_z}
    return [factories[a](q) for a, q in zip(pauli, qubits) if a != "I"]


def _pauli_weight(targets):
    # Repeated factors at one location multiply, disregarding global phase.
    support: dict[int, int] = {}
    for t in targets:
        axis = 1 if t.is_x_target else 3 if t.is_y_target else 2
        support[t.value] = support.get(t.value, 0) ^ axis
    return sum(v != 0 for v in support.values())


@dataclass
class _Factor:
    """One noise location. Outcome 0 is "nothing happened".

    An ordinary channel is one trial of probability rates[0] * p, whose outcomes 1, 2, ... have the
    shares `fractions`. In a chain (E, then ELSE_CORRELATED_ERROR) trial r is made only if the
    trials before it did not fire, and it leads to outcome r + 1.
    """

    rates: tuple[float, ...]
    fractions: np.ndarray
    weights: np.ndarray  # Pauli weight of every outcome
    # place in the circuit and instruction: one, or one per trial
    sources: list[tuple[int, stim.CircuitInstruction]]
    chain: bool = False

    def logs(self, ps) -> np.ndarray:
        """Logarithms of the probabilities of all outcomes, on the last axis."""
        ps = np.asarray(ps, float)[..., None]
        with np.errstate(divide="ignore"):
            fires = np.log(self.rates) + np.log(ps)
            rests = log_rest(np.asarray(self.rates) * ps)
            if not self.chain:
                return np.concatenate([rests, fires + np.log(self.fractions)], axis=-1)
        rests = np.cumsum(rests, axis=-1)
        before = np.concatenate([np.zeros_like(ps), rests[..., :-1]], axis=-1)
        return np.concatenate([rests[..., -1:], before + fires], axis=-1)

    def probabilities(self, p) -> np.ndarray:
        return np.exp(self.logs(p))

    def forced(self, outcome: int) -> tuple[int, stim.CircuitInstruction]:
        """The place, and the instruction with which this outcome happens for certain."""
        place, op = self.sources[outcome - 1 if self.chain else 0]
        name, targets, args = op.name, op.targets_copy(), [1.0]
        if name.startswith("HERALDED"):
            name, args = "HERALDED_PAULI_CHANNEL_1", [float(a == outcome - 1) for a in range(4)]
        elif name in _CHANNELS:
            name, targets = (
                "E",
                _pauli_targets(_CHANNELS[name][outcome - 1], [t.value for t in targets]),
            )
        return place, _instruction(name, targets, args, op.tag)


class LinearNoiseModel:
    """A Stim circuit whose noise arguments q stand for (q / reference_p) * p.

    All noise probabilities, including measurement flips and the conditional probabilities of
    ELSE_CORRELATED_ERROR, are scaled together. Every stochastic Pauli channel of Stim is supported,
    with heralds, feedback and REPEAT blocks (which are written out). Detectors and observables that
    are random without noise are refused. The circuit is a stim.Circuit, circuit text or the path of
    a file.

    The Pauli weight of a history counts the non-identity Paulis that were inserted: an outcome XX
    of DEPOLARIZE2 is one fault of weight 2. Flips of measurement records and heralded identities
    have weight 0. Sweep bits are 0.
    """

    def __init__(self, circuit: CircuitLike, reference_p: float, *, compile_responses: bool = True):
        self.reference_p = float(reference_p)
        if not math.isfinite(self.reference_p) or self.reference_p <= 0:
            raise ValueError("reference_p must be finite and positive.")
        whole = clifford_circuit(circuit, "LinearNoiseModel")
        if (size := _targets(whole)) > MOST_TARGETS:
            raise ValueError(
                f"The circuit is too large: {size:,} targets with all REPEAT blocks written out. "
                f"LinearNoiseModel takes at most {MOST_TARGETS:,}."
            )
        self.circuit = whole.flattened()
        self.num_detectors = self.circuit.num_detectors
        self.num_observables = self.circuit.num_observables
        # without noise; None marks the place of a channel
        self._pieces: list[stim.CircuitInstruction | None] = []
        self._factors: list[_Factor] = []
        largest = self._read()
        self.max_p = 1 / largest if largest > 0 else math.inf
        self._merge_equal_rates()
        self.rates = np.unique([r for factor in self._factors for r in factor.rates if r > 0])
        if not len(self.rates):
            warnings.warn(
                "The circuit contains no noise, so p changes nothing. Is a noise model missing?",
                stacklevel=2,
            )
        self.max_weight = sum(int(f.weights.max()) for f in self._factors)
        self._number_outcomes()
        self.ideal_circuit = self._forced_circuit({})
        # raises if a detector or observable is random without noise
        self.ideal_circuit.detector_error_model()
        self._effects: tuple[np.ndarray, np.ndarray] | None = None
        if compile_responses:
            self.compile_responses()

    @classmethod
    def from_stabcode(cls, code, reference_p: float | None = None, **kwargs) -> LinearNoiseModel:
        """The memory experiment of a StabCode, with the noise model that is attached to it.

        p is the error rate of that noise model; reference_p need not be given, and must not say
        anything else.
        """
        if not hasattr(code, "noisemodel"):
            raise TypeError(
                f"from_stabcode needs a StabCode, not {type(code).__name__}. For a circuit use "
                "LinearNoiseModel(circuit, reference_p)."
            )
        if code.noisemodel is None:
            raise ValueError("The StabCode has no noise model; set code.noisemodel first.")
        rate = code.noisemodel.error_rate
        if reference_p is None:
            reference_p = rate
        elif rate and not math.isclose(reference_p, rate, rel_tol=1e-9):
            raise ValueError(
                f"reference_p is {reference_p}, but the noise model of the StabCode was made for p "
                f"= {rate}. "
                "For another meaning of p use LinearNoiseModel(code.stimcirc, reference_p)."
            )
        code.construct_circuit()
        if code.stimcirc is None:
            raise ValueError("StabCode did not produce a Stim circuit.")
        return cls(code.stimcirc, reference_p, **kwargs)

    # Stim's instructions cannot be pickled, and a pickled stim.Circuit has only six digits.
    def __getstate__(self):
        return circuit_text(self.circuit), self.reference_p, self._effects

    def __setstate__(self, state) -> None:
        circuit, reference_p, effects = state
        self.__init__(circuit, reference_p, compile_responses=False)  # type: ignore[misc]
        if effects is not None:
            self._set_effects(*effects)

    # Reading the circuit

    def _read(self) -> float:
        """Split the circuit into pieces and noise locations; every location owns the pieces that it
        can change. Returns the largest rate of all channels, also of those that do nothing.
        """
        chain: _Factor | None = None
        largest = 0.0
        for op in self.circuit:
            name, targets, args, tag = op.name, op.targets_copy(), op.gate_args_copy(), op.tag
            is_noise = stim.gate_data(name).is_noisy_gate or name == "MPAD"
            if is_noise:
                largest = max(largest, math.fsum(args) / self.reference_p)
                if largest * self.reference_p > CERTAIN:
                    raise ValueError(
                        "All noise probabilities must be below 1 at reference_p, but this noise "
                        f"is certain: {str(op)[:80]}"
                    )
            if name in {"E", "ELSE_CORRELATED_ERROR"}:
                source, rate, weight = (
                    (self._add_piece(None), _instruction("E", targets, args, tag)),
                    args[0] / self.reference_p,
                    _pauli_weight(targets),
                )
                if name == "E":
                    chain = _Factor((rate,), np.empty(0), np.array([0, weight]), [source], True)
                    self._factors.append(chain)
                elif chain is None:
                    raise ValueError("ELSE_CORRELATED_ERROR has no preceding E.")
                else:
                    chain.rates += (rate,)
                    chain.weights = np.append(chain.weights, weight)
                    chain.sources.append(source)
            elif name in _CHANNELS:
                paulis, size = _CHANNELS[name], len(_CHANNELS[name][0])
                shares, total = (
                    (args[0:1] * len(paulis), args[0])
                    if len(args) == 1
                    else (args, math.fsum(args))
                )
                herald = _instruction("MPAD", [0]) if name.startswith("HERALDED") else None
                weights = [sum(a != "I" for a in pauli) for pauli in paulis]
                for start in range(0, len(targets), size):
                    self._add_channel(
                        total,
                        shares,
                        weights,
                        herald,
                        _instruction(name, targets[start : start + size], args, tag),
                    )
            elif name in _MEASUREMENTS:
                for group_ in self._measurement_groups(name, targets):
                    quiet = _instruction(name, group_, (), tag)
                    if args:
                        self._add_channel(
                            args[0], [1.0], [0], quiet, _instruction(name, group_, args, tag)
                        )
                    else:
                        self._add_piece(quiet)
            elif name in {"I_ERROR", "II_ERROR"}:
                pass
            elif is_noise:
                raise NotImplementedError(f"Unsupported Stim noise instruction: {name}")
            else:
                self._add_piece(op)
        return largest

    def _add_piece(self, piece) -> int:
        self._pieces.append(piece)
        return len(self._pieces) - 1

    def _add_channel(self, total, shares, weights, quiet, noisy) -> None:
        fractions = np.asarray(shares) / math.fsum(shares) if total else np.zeros(len(shares))
        self._factors.append(
            _Factor(
                (total / self.reference_p,),
                fractions,
                np.array([0] + weights),
                [(self._add_piece(quiet), noisy)],
            )
        )

    @staticmethod
    def _measurement_groups(name, targets):
        if name == "MPP":
            groups: list[list] = []
            for target in targets:
                if target.is_combiner or (groups and groups[-1][-1].is_combiner):
                    groups[-1].append(target)
                else:
                    groups.append([target])
            return groups
        size = 2 if name in {"MXX", "MYY", "MZZ"} else 1
        return [targets[i : i + size] for i in range(0, len(targets), size)]

    def _merge_equal_rates(self) -> None:
        """Rates that differ only by rounding, such as 3 * (p / 3) / p and 1, become one."""
        same: dict[float, float] = {}
        last = -1.0
        for value in np.unique([r for factor in self._factors for r in factor.rates]).tolist():
            last = same[value] = last if value - last <= 1e-12 * value else value
        for factor in self._factors:
            factor.rates = tuple(same[r] for r in factor.rates)

    def _number_outcomes(self) -> None:
        """Outcomes that are faults get numbers 1, 2, ... in the order of the circuit; 0 means "no
        fault".
        """
        # many locations are alike: calculate everything once per kind
        numbers: dict[tuple, int] = {}
        kinds = [
            numbers.setdefault(
                (f.rates, f.fractions.tobytes(), f.weights.tobytes(), f.chain), len(numbers)
            )
            for f in self._factors
        ]
        self._kind = np.array(kinds, np.int64)
        # so many locations of every kind
        _, examples, self._numbers = np.unique(self._kind, return_index=True, return_counts=True)
        self._kinds = [self._factors[i] for i in examples]
        none, width = len(self.rates), max((len(f.rates) for f in self._kinds), default=1)
        sizes = np.array([len(f.weights) - 1 for f in self._kinds], np.int64)[self._kind]
        self._first = np.cumsum(np.append(1, sizes))  # number of the first fault of every location
        self._owner = np.append(-1, np.repeat(np.arange(len(sizes)), sizes))
        # rows of `_removed` for "no fault" and for every kind
        begin = np.cumsum([0, 1, *(len(f.weights) - 1 for f in self._kinds)])
        if begin[-1] * width > MOST_REMOVED:
            raise ValueError(
                f"The circuit is too large: {begin[-1] - 1:,} different faults, with chains of up "
                f"to {width:,} correlated errors."
            )
        # The trials that a fault takes out of the product of the (1 - c p): the one that fired, and
        # in a chain also the later ones, which are not made. The number of rates marks an empty
        # place.
        self._removed = np.full((begin[-1], width), none, np.min_scalar_type(none))
        # row, Pauli weight, log(P(fault) / P(nothing))
        tables = [(np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1))]
        trials, quiet = np.zeros(none + 1, np.int64), []
        for factor, logs, number, a, b in zip(
            self._kinds,
            self._outcome_logs(self.reference_p),
            self._numbers.tolist(),
            begin[1:],
            begin[2:],
        ):
            index = np.where(
                np.array(factor.rates) > 0, np.searchsorted(self.rates, factor.rates), none
            )
            np.add.at(trials, index, number)
            quiet.append(number * logs[0, 0])
            for r, row in enumerate(self._removed[a:b]):
                gone = index[r:] if factor.chain else index
                row[: len(gone)] = gone
            tables.append((np.arange(a, b), factor.weights[1:], logs[0, 1:] - logs[0, 0]))
        self._trials, self._log_quiet = trials[:none], math.fsum(quiet)
        places = [0, *(self._kind + 1).tolist()]
        self._row, self._weight, self._log_odds = (
            np.concatenate([tables[k][i] for k in places]) for i in range(3)
        )
        # the faults that can happen
        self._possible = 1 + np.flatnonzero(np.isfinite(self._log_odds[1:]))

    def _outcome_logs(self, ps) -> list[np.ndarray]:
        """For every kind of location, the logarithms of the probabilities of its outcomes, shape
        (p, outcomes).
        """
        return [factor.logs(np.atleast_1d(ps)) for factor in self._kinds]

    # What the faults do

    def compile_responses(self, *, method: str = "auto") -> None:
        """Find the detectors and observables that every fault flips.

        "auto" reads them off the fault table of the compiled engine. "forced" simulates the circuit
        once for every fault with Stim: slow, but independent of our compiler; the tests compare
        both.
        """
        if method not in {"auto", "forced"}:
            raise ValueError("Unknown response compilation method.")
        faults, bits = self._engine_effects() if method == "auto" else self._forced_effects()
        order = np.lexsort((bits, faults))
        self._set_effects(
            np.searchsorted(faults[order], np.arange(self._first[-1] + 1)), bits[order]
        )

    def _set_effects(self, start: np.ndarray, bits: np.ndarray) -> None:
        """Fault i flips bits[start[i] : start[i + 1]]: numbers of detectors and, counted on from
        them, of observables.
        """
        self._effects = start.astype(np.uint64), bits.astype(np.uint32)
        table = _engine.FaultTable(
            self.num_detectors,
            self.num_observables,
            *self._effects,
            np.ones(len(start) - 1),
            [],
            [0],
            [],
            [],
        )
        self._renderer = _engine.EventSampler(table)

    def _engine_effects(self) -> tuple[np.ndarray, np.ndarray]:
        """Pairs of a fault and a detector or observable that it flips."""
        noisy = {}
        for first, factor in zip(self._first.tolist(), self._factors):
            for r, (place, op) in enumerate(factor.sources):
                noisy[place] = first + r, op
        lines, base = [], [0]  # lines are counted from 1
        for place, piece in enumerate(self._pieces):
            if place in noisy:
                # The size of the probabilities does not matter here: small and equal ones avoid
                # special cases. An ELSE_CORRELATED_ERROR has become an E of its own, which has the
                # same effect if it happens.
                first, op = noisy[place]
                args = op.gate_args_copy()
                lines.append(
                    str(
                        _instruction(
                            op.name,
                            op.targets_copy(),
                            [0.01 / len(args) if a > 0 else 0.0 for a in args],
                        )
                    )
                )
                # the engine's number of the first outcome
                base.append(first - (4 if op.name.startswith("HERALDED") else 1))
            elif piece is not None:
                lines.append(str(piece))
                base.append(0)
        text = "\n".join(lines)
        table, sites = _engine.compile_circuit(text, merge=False), _engine.sites(text)
        fault = np.array(base)[sites["line"]] + sites["outcome"]
        return np.repeat(fault, np.diff(table.start.astype(np.int64))), table.bits.astype(np.int64)

    def _forced_effects(self) -> tuple[np.ndarray, np.ndarray]:
        faults, bits = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
        for fault in self._possible:
            # Not a measurement sampler with a converter: that ignores Pauli targets in
            # OBSERVABLE_INCLUDE.
            j = int(self._owner[fault])
            sampler = self._forced_circuit(
                {j: int(fault - self._first[j]) + 1}
            ).compile_detector_sampler(seed=0)
            first, second = sampler.sample(2, append_observables=True)
            if not np.array_equal(first, second):
                raise ValueError("Fault response is not deterministic for this circuit.")
            bits.append(np.flatnonzero(first))
            faults.append(np.full(len(bits[-1]), fault))
        return np.concatenate(faults), np.concatenate(bits)

    def _unpack(self, rows: np.ndarray) -> np.ndarray:
        """bool[histories, detectors + observables]"""
        cut = (self.num_detectors + 7) // 8
        det = np.unpackbits(rows[:, :cut], axis=1, count=self.num_detectors, bitorder="little")
        obs = np.unpackbits(rows[:, cut:], axis=1, count=self.num_observables, bitorder="little")
        return np.concatenate([det, obs], axis=1).astype(bool)

    @property
    def _signatures(self) -> np.ndarray:
        """What every single fault flips, as rows of `_flips`.

        For audits of small circuits: nearly all of it is zero.
        """
        return self._flips(np.arange(self._first[-1])[:, None])

    @property
    def _responses(self) -> list[np.ndarray] | None:
        """For every location, what each outcome flips. For audits of small circuits."""
        if self._effects is None:
            return None
        bits = self._unpack(self._signatures)
        return [np.concatenate([bits[:1], bits[a:b]]) for a, b in zip(self._first, self._first[1:])]

    # Histories: int64[histories, k], the numbers of the faults from the left, then zeros

    def _flips(self, histories: np.ndarray) -> np.ndarray:
        """What the histories flip: rows of bytes with the detectors and then, from a new byte on,
        the observables.
        """
        if self._effects is None:
            self.compile_responses()
        numbers, events, layout = (
            np.full(len(histories), histories.shape[1], np.uint32),
            histories.astype(np.uint32),
            self._renderer.layout,
        )
        return self._renderer.render(numbers, events.ravel(), threads=1).view(np.uint8)[
            :, : layout.det_bytes + layout.obs_bytes
        ]

    def _outcomes(self, histories: np.ndarray) -> np.ndarray:
        """The outcome of every location. For audits."""
        outcomes = np.zeros((len(histories), len(self._factors)), np.int64)
        for faults in histories.T:
            live = np.flatnonzero(faults)
            owner = self._owner[faults[live]]
            outcomes[live, owner] = faults[live] - self._first[owner] + 1
        return outcomes

    def _judge(self, decoder, rows: np.ndarray) -> np.ndarray:
        """Whether the decoder gets any observable wrong, for rows as from `_flips`."""
        if not self.num_observables:
            raise ValueError("The circuit has no observable, so it cannot fail.")
        cut = (self.num_detectors + 7) // 8
        det, obs = rows[:, :cut], rows[:, cut:]
        if isinstance(decoder, Decoder):
            if (decoder.num_detectors, decoder.num_observables) != (
                self.num_detectors,
                self.num_observables,
            ):
                raise ValueError(
                    "The Decoder was built for a circuit with other detectors or observables."
                )
            if decoder.doubt:  # these results do not name the decoder
                warnings.warn(decoder.doubt, stacklevel=3)
            return decoder.failures(det, obs)
        if (
            isinstance(decoder, type)
            or not callable(decoder)
            and not hasattr(decoder, "decode_batch")
        ):
            raise TypeError(
                "Decoder must be a function or an object (not a class) with a method decode_batch; "
                "scalerqec.decoding.Decoder wraps other kinds."
            )
        det = np.unpackbits(det, axis=1, count=self.num_detectors, bitorder="little").astype(bool)
        answer = decoder.decode_batch(det) if hasattr(decoder, "decode_batch") else decoder(det)
        try:
            predicted = np.asarray(answer)
        except ValueError:  # parts of different lengths, such as (predictions, weights)
            predicted = np.zeros(0)
        if predicted.ndim == 1 and self.num_observables == 1:
            predicted = predicted[:, None]
        if (
            predicted.shape != (len(rows), self.num_observables)
            or not np.isin(predicted, [0, 1]).all()
        ):
            raise ValueError("Decoder must return one binary prediction per shot and observable.")
        return (np.packbits(predicted.astype(bool), axis=1, bitorder="little") != obs).any(axis=1)

    def _keys(self, histories: np.ndarray) -> np.ndarray:
        """All that the likelihoods depend on: Pauli weight, number of faults, and the rates of the
        trials that the faults take out of the product (sorted, padded with the number of rates).
        """
        none = len(self.rates)
        removed = np.sort(
            self._removed[self._row[histories]].reshape(
                len(histories), self._removed.shape[1] * histories.shape[1]
            ),
            axis=1,
        )
        removed = removed[:, : int((removed < none).sum(axis=1).max(initial=0))]
        totals = np.stack(
            [self._weight[histories].sum(axis=1), np.count_nonzero(histories, axis=1)], axis=1
        )
        return np.concatenate([totals, removed], axis=1, dtype=np.int32, casting="unsafe")

    def _log_ratio(self, keys: np.ndarray, ps) -> np.ndarray:
        """log(P_p(h) / P_reference(h)), shape (histories, probabilities)."""
        ps = np.atleast_1d(np.asarray(ps, float))
        rates = np.append(self.rates, 0.0)  # the last one for empty places
        rest = log_rest(np.outer(rates, ps)) - log_rest(rates * self.reference_p)[:, None]
        certain = np.isneginf(rest)  # trials that must fire
        rest[certain] = 0
        faults, removed, positive = keys[:, 1, None], keys[:, 2:], ps > 0
        few_rates = len(self.rates) < removed.shape[1]
        if few_rates:  # then it is faster to count how often each of them is removed
            counts = np.stack(
                [np.count_nonzero(removed == r, axis=1) for r in range(len(self.rates))], axis=1
            )

        def made(values):
            """The sum of the values, one row for every rate, over the trials that did not fire."""
            total = np.tile(self._trials @ values[:-1], (len(keys), 1))
            if few_rates:
                return total - counts @ values[:-1]
            for index in removed.T:
                total -= values[index]
            return total

        logs = faults * (np.log(np.where(positive, ps, 1.0)) - math.log(self.reference_p)) + made(
            rest
        )
        logs[(faults > 0) & ~positive] = -np.inf
        if certain.any():
            logs[made(certain) > 0] = -np.inf
        return logs

    def _removals(self, keys: np.ndarray) -> Iterator[np.ndarray]:
        """For every rate, how many trials the faults take out of the product, for some keys at a
        time.
        """
        width = len(self.rates) + 1
        step = 1 + 4_000_000 // width
        for start in range(0, len(keys), step):
            part = keys[start : start + step, 2:]
            places = (np.arange(len(part))[:, None] * width + part).ravel()
            yield np.bincount(places, minlength=len(part) * width).reshape(len(part), width)[:, :-1]

    def _misses(self, keys: np.ndarray) -> np.ndarray:
        """For every rate, how many trials were made and did not fire."""
        small = np.min_scalar_type(int(self._trials.max(initial=0)))
        return np.concatenate(
            [
                np.zeros((0, len(self.rates)), small),
                *((self._trials - x).astype(small) for x in self._removals(keys)),
            ]
        )

    def _polynomial(
        self, keys: np.ndarray, logs: np.ndarray, ranges: Ranges | None, metadata: dict
    ) -> LERPolynomial:
        """The sum of exp(logs) P_p / P_reference over the keys."""
        return LERPolynomial(
            self.reference_p,
            self.rates,
            keys[:, 1],
            self._misses(keys),
            logs,
            max_p=self.max_p,
            metadata=metadata,
            covered=ranges,
        )

    # Probabilities of weights and of numbers of faults

    def _validate_p(self, p) -> float:
        p = float(p)
        if not math.isfinite(p) or p < 0 or p > self.max_p:
            raise ValueError(f"p must be finite and between 0 and {self.max_p}.")
        return p

    def weight_distribution(self, p: float, *, max_weight: int | None = None) -> np.ndarray:
        """The probabilities of the Pauli weights 0, 1, 2, ... (up to max_weight)."""
        limit = (
            self.max_weight
            if max_weight is None
            else min(integer(max_weight, "max_weight"), self.max_weight)
        )
        return self._law(self._validate_p(p), limit)[0, : limit + 1, 0]

    def _law(self, ps, limit: int | None = None, top: int = 0, *, log: bool = False) -> np.ndarray:
        """P(weight w and k faults), shape (probabilities, limit + 2, top + 1).

        The last weight stands for all larger ones, and the last number of faults for all numbers >=
        top. Without a limit weights are ignored. With `log` the result is the logarithm, also of
        probabilities that floating-point numbers cannot hold.
        """
        logs, points = self._outcome_logs(ps), np.size(ps)
        if log:
            return self._combine(logs, points, limit, top, np.logaddexp, np.add, -np.inf, 0.0)
        return self._combine(
            [np.exp(x) for x in logs], points, limit, top, np.add, np.multiply, 0.0, 1.0
        )

    def _largest_ratio(
        self, ps, reference_p: float, limit: int | None = None, top: int = 0
    ) -> np.ndarray:
        """The maximum of log(P_p(h) / P_reference_p(h)) over the histories h of every class of
        `_law`; histories that cannot happen at reference_p are left out.
        """
        ratios, points = [], np.size(ps)
        for logs, below in zip(self._outcome_logs(ps), self._outcome_logs(reference_p)):
            known = np.isfinite(below)
            ratios.append(np.where(known, logs - np.where(known, below, 0), -np.inf))
        if limit is not None:
            return self._combine(ratios, points, limit, top, np.maximum, np.add, -np.inf, 0.0)
        # If the weight does not matter, k faults are at the k locations where a fault gains most.
        quiet, fired = (
            np.array(x).reshape(-1, points)
            for x in ([x[:, 0] for x in ratios], [x[:, 1:].max(axis=1) for x in ratios])
        )
        quiet = quiet.clip(-1e4)  # not -inf: a location that must fire gains more than all others
        gains, numbers = fired - quiet, self._numbers
        best = -np.sort(-np.repeat(gains, np.minimum(numbers, top), axis=0), axis=0)[:top]
        none, never = np.zeros((1, points)), np.full((top - len(best), points), -np.inf)
        sums = numbers @ quiet + np.cumsum(np.concatenate([none, best, never]), axis=0)
        # and more faults than `top`, where they gain anything
        sums[top] += numbers @ gains.clip(0) - best.clip(0).sum(axis=0)
        return sums.T[:, None]

    def _combine(self, values, points, limit, top, plus, times, zero, one) -> np.ndarray:
        """`plus` over all histories of `times` over all locations, separately for every weight and
        number of faults. The values belong to the outcomes (last axis) of every kind of location,
        at several p (first axis).
        """
        steps = []
        for factor, x in zip(self._kinds, values):
            weights = (
                np.zeros_like(factor.weights)
                if limit is None
                else np.minimum(factor.weights, limit + 1)
            )
            shares = [
                (v, plus.reduce(x[:, 1:][:, weights[1:] == v], axis=1)[:, None, None])
                for v in np.unique(weights[1:]).tolist()
            ]
            steps.append((x[:, :1, None], shares))
        rows = 1 if limit is None else limit + 2
        state = np.full((points, rows, top + 1), zero)
        state[:, 0, 0] = one
        for kind in self._kind.tolist():
            quiet, shares = steps[kind]
            after, fired = times(state, quiet), state
            if top:  # one fault more
                fired = np.empty_like(state)
                fired[..., 0], fired[..., 1:] = zero, state[..., :-1]
                plus(fired[..., -1], state[..., -1], out=fired[..., -1])
            for v, share in shares:
                if v == 0:
                    plus(after, times(fired, share), out=after)
                else:
                    plus(after[:, v:-1], times(fired[:, : rows - 1 - v], share), out=after[:, v:-1])
                    plus(
                        after[:, -1],
                        times(plus.reduce(fired[:, rows - 1 - v :], axis=1), share[:, 0]),
                        out=after[:, -1],
                    )
            state = after
        return state

    # The circuit at other p, and with prescribed faults

    def circuit_at(self, p: float) -> stim.Circuit:
        """The Stim circuit at p, for example to build a decoder or for a comparison by Monte Carlo."""
        p = self._validate_p(p)
        result = stim.Circuit()
        for op in self.circuit:
            args = op.gate_args_copy()
            if p != self.reference_p and (
                stim.gate_data(op.name).is_noisy_gate or op.name == "MPAD"
            ):
                args = [min(1.0, a / self.reference_p * p) for a in args]
            result.append(_instruction(op.name, op.targets_copy(), args, op.tag))
        return result

    def _forced_circuit(self, outcomes: dict[int, int]) -> stim.Circuit:
        """The circuit in which these outcomes happen, and no other faults."""
        forced = dict(self._factors[j].forced(a) for j, a in outcomes.items() if a)
        result = stim.Circuit()
        for place, piece in enumerate(self._pieces):
            piece = forced.get(place, piece)
            if piece is not None:
                result.append(piece)
        return result

    # Estimates

    def sample_profile(
        self,
        decoder,
        *,
        shots_per_weight: int,
        max_weight: int | None = None,
        seed: int | None = None,
        batch_size: int = 4096,
        exact_budget: int | None = None,
        metadata: dict | None = None,
    ) -> GeneralNoiseProfile:
        """The same number of shots for every Pauli weight, to be evaluated at any p afterwards.

        Take at least 30: the standard errors from fewer shots are only guesses.

        Histories with few faults are all judged, not sampled, as long as this takes at most
        `exact_budget` calls of the decoder (default: as many as the random shots); see
        `few_faults`. The random shots have more faults. Weights above max_weight are not
        extrapolated: every estimate says how probable they are. The default is 100, or more if
        larger weights have a probability above 1e-12 at reference_p. Much larger p need larger
        weights: the sums of `weight_distribution(p)` show which. The decoder must be the same for
        all p, and deterministic unless exact_budget=0.
        """
        shots = integer(shots_per_weight, "shots_per_weight", 2)
        batch_size = integer(batch_size, "batch_size", 1)
        limit = (
            self._usual_weights()
            if max_weight is None
            else min(integer(max_weight, "max_weight"), self.max_weight)
        )
        exact_budget = (
            shots * (limit + 1) if exact_budget is None else integer(exact_budget, "exact_budget")
        )
        # what cannot be saved raises here, and not after all the decoding
        json.dumps(metadata, allow_nan=False)
        few = judge_few_faults(self, decoder, exact_budget, batch=batch_size)
        rng, records = np.random.default_rng(seed), Records(len(self.rates))
        if not few.complete:
            table = ConditionalTable(self, self.reference_p, few.most + 1, limit)
            for weight in np.flatnonzero(np.isfinite(table.logs[0, 0, :, -1])).tolist():
                for start in range(0, shots, batch_size):
                    histories = table.sample(min(batch_size, shots - start), rng, weight)
                    records.add(self._keys(histories), self._judge(decoder, self._flips(histories)))
        return GeneralNoiseProfile(self, few, *records.merged(), metadata=metadata)

    def _usual_weights(self) -> int:
        """The default of `sample_profile`."""
        limit = 100
        while (law := self._law(self.reference_p, limit)[0, :, 0])[-1] > 1e-12:  # P(W > limit)
            limit *= 2
        above = np.cumsum(law[::-1])[::-1][1:]  # P(W > w)
        return min(max(100, int(np.argmax(above <= 1e-12))), self.max_weight)

    def sample_until_accuracy(self, decoder, probabilities, **options):
        """Judge as many histories as the requested accuracy needs, with intervals that are valid at
        the end.

        Options: relative_error, absolute_error, confidence, max_shots, max_seconds, exact_budget,
        batch_size, seed. See `certified.sample_until_accuracy`. A run that hits a limit says that
        it has not converged.
        """
        from .certified import sample_until_accuracy

        return sample_until_accuracy(self, decoder, probabilities, **options)

    sample_bernstein_profile = sample_until_accuracy  # the name of a second method in version 1.1.0

    def enumerate_histories(self, decoder, p: float, *, max_histories: int = 1_000_000) -> dict:
        """The exact result for a small circuit, from all histories one by one, without any of the
        shortcuts.
        """
        p = self._validate_p(p)
        count = math.prod(len(f.weights) for f in self._factors)
        if count > integer(max_histories, "max_histories", 1):
            raise ValueError(f"Enumeration needs {count} histories.")
        if self._effects is None:
            self.compile_responses()
        responses, probabilities = self._responses, [f.probabilities(p) for f in self._factors]
        assert responses is not None
        mass = np.zeros(self.max_weight + 1)
        failure_mass = mass.copy()
        choices = itertools.product(*(range(len(f.weights)) for f in self._factors))
        while block := list(itertools.islice(choices, 4096)):
            outcomes = np.array(block, np.int64).reshape(len(block), len(self._factors))
            probability, weight = np.ones(len(block)), np.zeros(len(block), np.int64)
            bits = np.zeros((len(block), self.num_detectors + self.num_observables), bool)
            for j, factor in enumerate(self._factors):
                probability *= probabilities[j][outcomes[:, j]]
                weight += factor.weights[outcomes[:, j]]
                bits ^= responses[j][outcomes[:, j]]
            det, obs = (
                np.packbits(x, axis=1, bitorder="little")
                for x in np.split(bits, [self.num_detectors], axis=1)
            )
            failed = self._judge(decoder, np.concatenate([det, obs], axis=1))
            np.add.at(mass, weight, probability)
            np.add.at(failure_mass, weight[failed], probability[failed])
        return {
            "ler": float(failure_mass.sum()),
            "weight_mass": mass,
            "failure_mass": failure_mass,
            "conditional_ler": np.divide(
                failure_mass, mass, out=np.zeros_like(mass), where=mass > 0
            ),
        }


class Records:
    """Counts of shots and failures for every key (see `LinearNoiseModel._keys`).

    Equal keys share a record. With `thin` most records without a failure are left out (see
    `thinned`): else the memory grows with every shot if every place has its own rate.
    """

    def __init__(self, empty: int, *, thin: bool = False) -> None:
        self._empty, self._thin = empty, thin  # `empty` marks an empty place in a key
        self._parts: list[tuple[np.ndarray, ...]] = []
        self._loose = 0

    def add(self, keys: np.ndarray, failed: np.ndarray) -> None:
        """Add one shot for every row of `keys`."""
        self.join(group([keys], self._empty, np.ones(len(keys), np.int64), failed.astype(np.int64)))

    def join(self, part: tuple[np.ndarray, ...]) -> None:
        """Add what `merged` of other records gives."""
        self._parts.append(part)
        self._loose += part[0].size
        if self._loose > MOST_LOOSE + 2 * self._parts[0][0].size:
            self._parts, self._loose = [self.merged()], 0

    def merged(self) -> tuple[np.ndarray, ...]:
        """keys, shots and failures of all records"""
        counts = [
            np.concatenate([np.zeros(0, np.int64), *(part[i] for part in self._parts)])
            for i in (1, 2)
        ]
        records = group([part[0] for part in self._parts], self._empty, *counts)
        return thinned(*records) if self._thin else records


@dataclass(frozen=True)
class GeneralNoiseEstimate:
    """The logical error rate at one p.

    `standard_error` is statistical: it does not know of failures that no sample has hit. Those can
    add up to about `unseen_failure_bound` (at 95 % confidence, for each of the classes "weight w
    and k faults" in which no failure was seen, or only such that count little at this p), and
    weights that were not sampled up to `missing_probability_mass`. The first number also has 3 / n of
    every weight whose n shots all failed, because some of its histories may not fail. The estimate
    is `reliable` if both together are at most a tenth of it, and if it is not above 1.1: no rate
    is. `GeneralNoiseProfile.confidence_bounds` gives an interval that includes all. `minimum_ess`
    is the smallest effective number of samples of a weight after reweighting to this p, estimated
    from a part of the samples if there are very many.
    """

    p: float
    ler: float
    standard_error: float
    missing_probability_mass: float
    minimum_ess: float
    observed_failures: int
    unseen_failure_bound: float
    reliable: bool


def moments(logs: np.ndarray, shots: np.ndarray, failures: np.ndarray) -> tuple[np.ndarray, ...]:
    """Of the observations exp(logs) for histories that fail, and 0 for the others: a scale (as a
    logarithm), the mean and its standard error in this scale, and the effective number of samples.
    A scale of its own for the failures and no variance: the squares of tiny rates are too small for
    floating-point numbers.
    """

    def scaled(logs):
        peak = logs.max(axis=0, initial=-np.inf)
        return peak, np.exp(logs - np.where(np.isfinite(peak), peak, 0))

    n, failed, (_, relative) = shots.sum(), failures > 0, scaled(logs)
    used, (peak, counted), failures = shots @ relative**2, scaled(logs[failed]), failures[failed]
    mean = failures @ counted / n
    # Sums of squares around the mean: no cancellation if nearly all values are equal.
    squares = failures @ (counted - mean) ** 2 + (n - failures.sum()) * mean**2
    return (
        peak,
        mean,
        np.sqrt(squares / (n - 1) / n),
        (shots @ relative) ** 2 / np.where(used > 0, used, 1),
    )


def thinned(keys: np.ndarray, shots: np.ndarray, failures: np.ndarray) -> tuple[np.ndarray, ...]:
    """The same records for a curve, with at most MOST_QUIET that have no failure, and one more.

    If every place has a rate of its own, nearly every shot is a record. But only the effective
    number of samples depends on each of them: all other results depend on how many shots there
    were, whether one of them had no fault, and on the most faults.
    """
    quiet = np.flatnonzero(failures == 0)
    if len(quiet) <= MOST_QUIET:
        return keys, shots, failures
    ends = np.cumsum(shots[quiet])
    edges = np.arange(MOST_QUIET + 1) * ends[-1] // MOST_QUIET
    chosen, first = np.unique(np.searchsorted(ends, edges[:-1], side="right"), return_index=True)
    shots = np.where(failures > 0, shots, 0)
    # the first of so many shots stands for all of them
    shots[quiet[chosen]] = np.add.reduceat(np.diff(edges), first)
    kept = shots > 0
    kept[keys[:, 1].argmax()] = True  # "no fault" is the first record, which is always chosen
    return keys[kept], shots[kept], failures[kept]


def unseen_failures(
    logs: np.ndarray,
    keys: np.ndarray,
    shots: np.ndarray,
    failures: np.ndarray,
    largest: np.ndarray,
    masses: np.ndarray,
) -> np.ndarray:
    """How much failures that no sample has hit can add to the rate, for every p.

    A failure counts exp(logs), shape (records, p). For the histories with k faults, shape (p, k),
    `largest` is the logarithm of the most that one of them can count, and `masses` their
    probability, or more. If failures have a share q of the samples, all n miss these with
    probability (1 - q)^n, which is below 5 % for q > 3 / n. So a class can hide 3 / n times the
    largest value. It is safe if failures were seen in it that count at least a third of the largest
    value on average, because then the standard error tells what others can do; and so is "no
    fault", a single history. If all samples fail, the standard error knows nothing of histories
    that do not, and up to 3 / n may be such.
    """
    order = np.argsort(keys[:, 1], kind="stable")
    faults, first = np.unique(keys[order, 1], return_index=True)
    peak = np.where(np.isneginf(largest), 0, largest)[:, keys[order, 1]].T
    # in units of the largest value
    counted = np.add.reduceat(failures[order, None] * np.exp(logs[order] - peak), first)
    safe = np.zeros(masses.shape, bool)
    # exactly a third is common
    safe[:, faults] = (3.000001 * counted > np.add.reduceat(failures[order], first)[:, None]).T
    safe[:, 0] |= faults[0] == 0
    hidden = np.where(
        safe, 0, np.minimum(masses, 3 / shots.sum() * np.exp(np.minimum(largest, 700)))
    ).sum(axis=1)
    if (failures == shots).all():
        hidden += 3 / shots.sum() ** 2 * shots @ np.exp(np.minimum(logs, 700))
    return hidden


def estimates_at(
    model: LinearNoiseModel,
    probabilities: Iterable[float],
    curve: Callable,
    failures: int,
    size: int,
) -> list[GeneralNoiseEstimate]:
    """Calls `curve` for a few p at a time.

    It returns the estimates, their standard errors, the probabilities that were not sampled, the
    what failures that were not seen can add, and the effective numbers of samples.
    """
    ps = points(probabilities)
    if ps.ndim != 1 or not np.isfinite(ps).all() or (ps < 0).any() or (ps > model.max_p).any():
        raise ValueError(f"p must be a one-dimensional sequence in [0, {model.max_p}].")
    result, step = [], max(1, 2_000_000 // (size + 1))
    for start in range(0, len(ps), step):
        part = ps[start : start + step]
        with np.errstate(over="ignore", invalid="ignore"):  # far above the p of the samples
            ler, error, missing, unseen, ess = curve(part)
            reliable = (unseen + missing <= RELIABLE * ler) & (ler <= 1 + RELIABLE)
        for p, a, s, m, e, u, r in zip(
            part, ler, error, missing, ess, unseen, reliable, strict=True
        ):
            result.append(
                GeneralNoiseEstimate(
                    float(p), float(a), float(s), float(m), float(e), failures, float(u), bool(r)
                )
            )
    return result


def covered(
    model: LinearNoiseModel, curve: Callable[[np.ndarray], list[GeneralNoiseEstimate]]
) -> Ranges | None:
    """Where the samples determine the rate: reliable, with a standard error of at most a quarter."""
    return covered_ranges(
        model.reference_p,
        model.max_p,
        lambda ps: np.array(
            [e.reliable and e.standard_error <= e.ler / 4 for e in curve(ps)], bool
        ),
    )


@dataclass
class _Stratum:
    weight: int
    shots: int
    records: tuple[np.ndarray, ...]  # keys, shots and failures, see `thinned`


class GeneralNoiseProfile:
    """Judged histories of one circuit, noise family and decoder, to be evaluated at any p.

    `few` holds all histories with at most `few.most` faults, without statistical errors. The others
    are random samples, the same number for every Pauli weight. No decoder is stored, and nothing is
    sampled again.
    """

    def __init__(
        self,
        model: LinearNoiseModel,
        few: FewFaults,
        keys,
        shots,
        failures,
        *,
        metadata: dict | None = None,
    ):
        self.model = model
        self.few = few
        self.keys, self.shots, self.failures = (np.array(x) for x in (keys, shots, failures))
        self._validate()
        self.metadata: dict = json.loads(json.dumps(metadata or {}, allow_nan=False))
        for array in (self.keys, self.shots, self.failures):
            array.flags.writeable = False
        self.sampled_weights, first = np.unique(self.keys[:, 0], return_index=True)
        self.counts = np.add.reduceat(self.shots, first) if len(first) else np.zeros(0, np.int64)
        if (self.counts < 2).any():
            raise ValueError("Every sampled weight needs at least two shots.")
        limit = int(self.sampled_weights.max(initial=0))
        self._most = int(self.keys[:, 1].max(initial=0))  # faults in a sample
        # of the weights, if sampled
        self._log_mass = self.model._law(self.model.reference_p, limit, few.most + 1, log=True)[
            0, :, -1
        ]
        if not np.isfinite(self._log_mass[self.sampled_weights]).all():
            raise ValueError("Sampled an impossible weight.")
        self._strata = []
        for w, n, a, b in zip(
            self.sampled_weights.tolist(), self.counts.tolist(), first, [*first[1:], len(self.keys)]
        ):
            self._strata.append(
                _Stratum(w, n, thinned(self.keys[a:b], self.shots[a:b], self.failures[a:b]))
            )

    def _validate(self) -> None:
        model, keys = self.model, self.keys
        if any(
            x.dtype.kind not in "iu" or (x < 0).any() for x in (keys, self.shots, self.failures)
        ):
            raise ValueError("Counts and keys must be nonnegative integers.")
        if (
            keys.ndim != 2
            or keys.shape[1] < 2
            or self.shots.shape != (len(keys),)
            or self.failures.shape != (len(keys),)
        ):
            raise ValueError("Profile arrays have incompatible shapes.")
        if (self.failures > self.shots).any():
            raise ValueError("There are more failures than shots.")
        if (
            (keys[:, 0] > model.max_weight).any()
            or (keys[:, 1] > len(model._factors)).any()
            or (keys[:, 2:] > len(model.rates)).any()
        ):
            raise ValueError("Invalid profile statistics.")
        if (
            any((x > model._trials).any() for x in model._removals(keys))
            or (keys[:, 1] <= self.few.most).any()
        ):
            raise ValueError("A record contains faults that the circuit cannot have.")
        if len(keys) and (np.lexsort(keys.T[::-1]) != np.arange(len(keys))).any():
            raise ValueError("The records are not sorted.")

    def _masses(self, ps, limit: int) -> np.ndarray:
        """P(weight w) for the histories that were not judged exactly: shape (probabilities, limit +
        2).
        """
        return self.model._law(ps, limit, self.few.most + 1)[..., -1]

    @cached_property
    def _log_law(self) -> np.ndarray:
        """Log P(weight w and k faults) for them, at the reference p."""
        law = self.model._law(
            self.model.reference_p, len(self._log_mass) - 2, self._most + 1, log=True
        )[0]
        law[:, : self.few.most + 1] = -np.inf
        return law

    @property
    def num_likelihood_records(self) -> int:
        """Number of different (Pauli weight, number of faults, trials) among the random samples."""
        return len(self.keys)

    def evaluate(self, p: float) -> GeneralNoiseEstimate:
        """The estimate at one p."""
        return self.curve([self.model._validate_p(p)])[0]

    def curve(self, probabilities: Iterable[float]) -> list[GeneralNoiseEstimate]:
        """The estimates at many p, all from the same samples."""
        size = (
            sum(len(s.records[0]) for s in self._strata)
            + len(self.few.keys)
            + len(self._log_mass) * (self.few.most + 3)
        )
        return estimates_at(self.model, probabilities, self._curve, int(self.failures.sum()), size)

    def _curve(self, ps: np.ndarray):
        ler, error, unseen = self.few.total(self.model, ps), np.zeros(len(ps)), np.zeros(len(ps))
        ess, top, masses = (
            np.full(len(ps), np.inf),
            self._most + 1,
            self._masses(ps, len(self._log_mass) - 2),
        )
        # P_p / P_reference of any history with k faults is at most exp(largest[:, k]). To take the
        # largest one of every weight, and the exact probabilities of all classes at every p, would
        # be slow and changes little.
        largest, rare = (
            self.model._largest_ratio(ps, self.model.reference_p, None, top)[:, 0],
            self.model._law(ps, None, top)[:, 0, -1],
        )
        for s in self._strata:
            keys, shots, failures = s.records
            logs = self._log_mass[s.weight] + self.model._log_ratio(keys, ps)
            peak, mean, spread, number = moments(logs, shots, failures)
            ler = ler + np.exp(peak) * mean
            error = np.hypot(error, np.exp(peak) * spread)
            possible = masses[:, s.weight] > 0
            ess[possible] = np.minimum(ess, number)[possible]
            classes = np.exp(np.minimum(self._log_law[s.weight] + largest, 0))
            classes[:, -1] = np.minimum(classes[:, -1], rare)  # more faults than in any sample
            hidden = unseen_failures(
                logs, keys, shots, failures, self._log_mass[s.weight] + largest, classes
            )
            unseen += np.minimum(hidden, masses[:, s.weight])
        missing = np.delete(masses, self.sampled_weights, axis=1).sum(axis=1).clip(0, 1)
        return ler, error, missing, unseen, ess

    def confidence_bounds(self, p: float, *, confidence: float = 0.95):
        """An interval that includes failures which no sample has hit, and weights that were not
        sampled.

        It holds for one p that was chosen before looking at the samples; see
        `confidence.confidence_bounds`.
        """
        from .confidence import confidence_bounds

        return confidence_bounds(self, p, confidence=confidence)

    def to_polynomial(self) -> LERPolynomial:
        """The estimate as a function of p, without the errors.

        The result knows for which p the samples determine it (`covered`), and refuses other p
        unless it is told to extrapolate. Use this profile for errors and intervals.
        """
        failed = self.failures > 0
        weights = self.keys[failed, 0]
        logs = (
            self._log_mass[weights]
            + np.log(self.failures[failed])
            - np.log(self.counts[np.searchsorted(self.sampled_weights, weights)])
        )
        keys, logs = group(
            [self.few.keys, self.keys[failed]],
            len(self.model.rates),
            logs=np.concatenate([self.few.logs, logs]),
        )
        ranges = None if self.few.complete else covered(self.model, self.curve)
        metadata = {
            "profile_metadata": self.metadata,
            "sampled_weights": self.sampled_weights.tolist(),
            "max_pauli_weight": self.model.max_weight,
            "exact_up_to_faults": self.few.most,
            "meaning": "Estimated contribution of the histories that were judged; the profile "
            "gives errors and intervals.",
        }
        return self.model._polynomial(keys, logs, ranges, metadata)

    def save(self, path) -> None:
        """Write the profile, with the circuit, to a file that `load` reads."""
        few = self.few
        manifest = {
            "format": "scalerqec.general-noise-profile",
            "version": 2,
            "circuit": circuit_text(self.model.circuit),
            "reference_p": self.model.reference_p,
            "metadata": self.metadata,
            "exact": {
                "most": few.most,
                "complete": few.complete,
                "histories": few.histories,
                "decoded": few.decoded,
            },
        }
        with Path(path).open("wb") as file:
            np.savez_compressed(
                file,
                manifest=np.array(json.dumps(manifest, allow_nan=False)),
                rates=self.model.rates,
                keys=self.keys,
                shots=self.shots,
                failures=self.failures,
                exact_keys=few.keys,
                exact_logs=few.logs,
            )

    @classmethod
    def load(cls, path) -> GeneralNoiseProfile:
        """A profile from a file that `save` wrote, also one of version 1.1.0.

        Raises ValueError if the file holds something else.
        """
        with arrays_in(path) as data:
            manifest = json.loads(str(data["manifest"]))
            if manifest.get("format") != "scalerqec.general-noise-profile" or manifest.get(
                "version"
            ) not in (1, 2):
                raise ValueError("Unsupported general-noise profile format.")
            model = LinearNoiseModel(
                manifest["circuit"], manifest["reference_p"], compile_responses=False
            )
            if manifest["version"] == 2:
                if len(data["rates"]) != len(model.rates) or not np.allclose(
                    data["rates"], model.rates, rtol=1e-12, atol=0
                ):
                    raise ValueError("The circuit in this file does not fit its records.")
                few = FewFaults(
                    **manifest["exact"], keys=data["exact_keys"], logs=data["exact_logs"]
                )
                return cls(
                    model,
                    few,
                    data["keys"],
                    data["shots"],
                    data["failures"],
                    metadata=manifest["metadata"],
                )
            none = len(model.rates)
            keys = _keys_of_version_1(model, data["weights"], data["active"], data["misses"])
            records = group(
                [keys], none, np.ones(len(keys), np.int64), data["failures"].astype(np.int64)
            )
            return cls(model, FewFaults.nothing(), *records, metadata=manifest["metadata"])


def _keys_of_version_1(
    model: LinearNoiseModel, weights: np.ndarray, active: np.ndarray, misses: np.ndarray
) -> np.ndarray:
    """Files of version 1.1.0 have one entry per shot, and for every rate the number of trials that
    did not fire. Rates were kept apart there if they differed by rounding, such as 3 * (p / 3) and
    p, and the rate 0 had a column too.
    """
    old = []
    for factor in model._factors:
        for _, op in factor.sources:
            args, n = op.gate_args_copy(), 1 if factor.chain else len(factor.fractions)
            old.append(math.fsum(args if len(args) == n else [args[0] / n] * n) / model.reference_p)
    columns, none = np.unique(old), len(model.rates)
    if misses.shape != (len(weights), len(columns)):
        raise ValueError("The circuit in this file does not fit its records.")
    if none:
        # of every column
        rate = np.searchsorted((model.rates[1:] + model.rates[:-1]) / 2, columns[columns > 0])
        misses = np.add.reduceat(
            misses[:, columns > 0], np.searchsorted(rate, np.arange(none)), axis=1
        )
    else:
        misses = misses[:, :0]
    removed = model._trials - misses
    if (removed < 0).any():
        raise ValueError("The circuit in this file does not fit its records.")
    row, rate = np.nonzero(removed)
    row, rate = np.repeat(row, removed[row, rate]), np.repeat(rate, removed[row, rate])
    places = np.full((len(removed), int(removed.sum(axis=1).max(initial=0))), none)
    places[row, np.arange(len(row)) - np.searchsorted(row, row)] = rate
    return np.column_stack([weights, active, places]).astype(np.int32)
