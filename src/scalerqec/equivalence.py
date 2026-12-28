"""Is this circuit the experiment that I have in mind?

`protects` compares a circuit with a code, and `same_experiment` two noisy circuits with each
other::

    from scalerqec import codes, protects

    code = codes.bicycle_code("[[72,12,6]]")
    print(protects(my_circuit, code))    # right: the detectors watch all 36 X checks and all 36 Z checks, and the observables ...

What the detectors of a circuit watch at some moment is a set of Pauli operators, one for each
detector: its value changes if an error anticommutes with the operator. Between two rounds of a
memory experiment these must be the checks of the code, and what the observables watch must be its
logical operators. Stim derives the operators from the gates alone.

    from scalerqec import same_experiment

    match = same_experiment(my_circuit, stim.Circuit.from_file("published.stim"))
    print(match)                  # the same experiment: 1248 mechanisms and 24 detectors agree
    match.detectors               # number in the first -> number in the second

What a decoder sees of a circuit is its error model: a list of independent faults, each with a
probability, the detectors that it changes and the observables that it flips. Two circuits whose
lists agree have the same logical error rate with every decoder, whatever their gates are. The
detectors may have other numbers in the second circuit, so a renumbering is searched for. The answer
is a proof in both directions: a renumbering is checked fault by fault, and if there is none, a
property that does not depend on the numbering differs, or all possibilities were tried.

There is also a choice of logical operators. An operator times a check is as good as the operator
itself, and the observables may come in another order, or be products of each other. Then the
predictions of a decoder that looks for likely faults change in the same way as the observables, and
so it fails for the same shots. Such circuits are the same experiment, too, and the answer says so.

This is the way to check a circuit of your own against one that a paper has published.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import permutations
from numbers import Integral, Real
from typing import Any

import numpy as np
import stim

from .decoding import _random_bit
from .inputs import _doubtful, experiment
from .QEC.ldpc import CheckMatrices, _checked, _integers
from .QEC.tracking import Span
from .sampling import CircuitLike, clifford_circuit

Fault = tuple[frozenset[int], frozenset[int]]  # detectors, observables
Model = dict[Fault, float]


@dataclass(frozen=True)
class Match:
    """The answer of `same_experiment`. It is true if the experiments are the same."""

    detectors: dict[int, int] | None  # from the numbers of the first to those of the second
    reason: str

    def __bool__(self) -> bool:
        return self.detectors is not None

    def __str__(self) -> str:
        return self.reason


def same_experiment(
    a: Any, b: Any, *, tolerance: float = 1e-6, noise: Any = None, unproved: bool = False
) -> Match:
    """Look for a renumbering of the detectors that turns one error model into the other.

    The observables may differ by products with each other and with detectors.

    Args:
        a, b: Noisy circuits, detector error models, or anything else that `logical_error_rate`
            accepts.
        tolerance: Two probabilities are equal if they differ by at most this share of the larger
            one. Published circuits often have few digits.
        noise: A noise model for both, if the circuits have none.
        unproved: Whether a program or a noise model is also used if its specification is not proved.

    Raises:
        Unproved: If a specification is not proved, except with ``unproved=True``.
        ValueError: If one of the two has no noise, because then there is no error model to
            compare, or if it has T gates, other rotations or leakage.
    """
    if not (isinstance(tolerance, Real) and 0 <= tolerance < 1):
        raise ValueError(f"tolerance must be a number from 0 to less than 1, not {tolerance!r}")
    first, second = _model(a, noise, unproved), _model(b, noise, unproved)
    for name, model in ("first", first), ("second", second):
        if not model:
            raise ValueError(
                f"the {name} circuit has no noise that a detector or an observable sees, so there "
                "is no error model to compare: pass noise=..., such as SD6NoiseModel(0.001)"
            )
    sizes = [(len(m), len({d for f, _ in m for d in f})) for m in (first, second)]
    if sizes[0] != sizes[1]:
        return Match(
            None,
            "different: the first has {} mechanisms on {} detectors, the second {} on {}".format(
                *sizes[0], *sizes[1]
            ),
        )
    classes = _classes([*first.values(), *second.values()], tolerance)
    exact = [[(f, (classes[p], o)) for (f, o), p in m.items()] for m in (first, second)]
    loose = [[(f, (classes[p], frozenset())) for (f, _), p in m.items()] for m in (first, second)]
    agree = f"the same experiment: {len(first)} mechanisms and {sizes[0][1]} detectors agree"

    def near(p: float, q: float) -> bool:
        """Whether two probabilities are equal. Those of a class can lie in a long chain."""
        return abs(p - q) <= tolerance * max(p, q)

    rates = _rates(first), _rates(second)

    def fits(renumber: dict[int, int]) -> bool:
        """Whether the faults on the detectors that have a number already are as likely as their
        partners. If any order of them is, the sorted one is.
        """
        for f, mine in rates[0].items():
            if f <= renumber.keys():
                theirs = rates[1].get(frozenset(renumber[d] for d in f), [])
                if len(mine) != len(theirs) or not all(map(near, mine, theirs)):
                    return False
        return True

    def as_likely(renumber: dict[int, int]) -> bool:
        """The same for all faults, and with their observables."""
        return all(
            near(p, second[frozenset(renumber[d] for d in f), o]) for (f, o), p in first.items()
        )

    try:
        if not (reason := _counted(*exact, classes)):
            if (found := _search(*exact, {}, {}, fits, _limited(as_likely))) is not None:
                return Match(found, agree)
            reason = (
                "different: the mechanisms have the same sizes and probabilities, but they are "
                "connected in another way"
            )
        if not _counted(*loose, classes):
            ours, theirs = _flips(first, classes), _flips(second, classes)
            equivalent = _limited(lambda renumber: _equivalent(ours, theirs, renumber, near))
            if (found := _search(*loose, {}, {}, fits, equivalent)) is not None:
                return Match(
                    found,
                    f"{agree}, and the observables up to products with each other and with "
                    "detectors",
                )
    except _UndecidedError:
        return Match(
            None, "not decided: too many numberings of the detectors, or of equal faults, fit"
        )
    return Match(None, reason)


@dataclass(frozen=True)
class Verdict:
    """The answer of `protects`. It is true if the circuit is right."""

    right: bool
    reason: str

    def __bool__(self) -> bool:
        return self.right

    def __str__(self) -> str:
        return f"{'right' if self.right else 'wrong'}: {self.reason}"


def protects(
    circuit: CircuitLike, code: CheckMatrices, qubits: Sequence[int] | None = None
) -> Verdict:
    """Does this circuit measure the checks of this code, and are its observables logical operators?

    A TICK is good if everything that detectors watch there on the data qubits is a product of X
    checks or of Z checks, and what the observables watch are independent logical operators. The
    circuit is right if

    * every detector is watched at a good TICK,
    * at one of them the detectors watch all checks,
    * at every good TICK they watch all checks that an observable needs there: a logical Z operator
      needs all Z checks, a logical X operator all X checks, and a logical Y operator both. This
      finds detectors that are missing in one round, or after the last readout.

    So TICKs are needed after the preparation, between two rounds, and before the last measurement.
    In the middle of a round no TICK is good.

    If the detectors watch only X checks or only Z checks in the whole circuit, these are enough.
    Data qubits may be in a rotated basis, with X and Z exchanged, as in circuits with CZ gates. In
    a stability experiment the observables do not act on the data qubits, and the answer says so.
    The data qubits have to stay the same: a circuit that moves the state to other ones, such as that
    of ``scheme="knill"``, is not right in this sense.

    Args:
        circuit: An experiment of any origin, with or without noise, as a stim.Circuit, a text or a
            path.
        code: The check matrices, from `scalerqec.codes` or ``CheckMatrices(hx, hz)``.
        qubits: The numbers of the data qubits in the circuit, in the order of the columns. By
            default 0, 1, ..., n - 1.

    Raises:
        TypeError: If `code` is no ``CheckMatrices``.
        ValueError: If `qubits` do not fit to the code, or if the circuit has T gates, other
            rotations or leakage.
    """
    if not isinstance(code, CheckMatrices):
        raise TypeError(
            "protects compares a circuit with a code, such as codes.surface_code(3) or "
            f"CheckMatrices(hx, hz), not with {type(code).__name__}"
        )
    circuit = clifford_circuit(circuit, "protects")
    hx, hz = _checked(code.hx, code.hz)
    n = hx.shape[1]
    qubits = [*range(n)] if qubits is None else [*qubits]
    if not all(isinstance(q, Integral) and int(q) >= 0 for q in qubits):
        raise ValueError(
            f"qubits are the numbers of the data qubits in the circuit, not {qubits!r}"
        )
    if len(set(qubits)) != n:
        raise ValueError(f"this code has {n} data qubits, not {len(set(qubits))}")
    if not circuit.num_observables:
        return Verdict(False, "the circuit has no observable")
    checks = _integers(hx), _integers(hz)
    full = Span(checks[0]), Span(checks[1])
    try:
        regions = circuit.detecting_regions()
    except ValueError:
        return Verdict(
            False, _random_bit(circuit) or "a detector or an observable is random without noise"
        )
    size = max(circuit.num_qubits, max(qubits) + 1)
    found: dict[int, list[tuple[str, bool, stim.PauliString]]] = defaultdict(list)
    for target, at in sorted(
        regions.items(), key=lambda x: (x[0].is_logical_observable_id(), x[0].val)
    ):
        final = target.is_logical_observable_id()
        for tick, operator in at.items():
            found[tick].append(
                (f"{'observable' if final else 'detector'} {target.val}", final, operator)
            )
    watched: dict[int, list[_Watched]] = {}  # at every TICK
    for tick, rows in found.items():
        bits = np.zeros((2, len(rows), size), bool)
        for row, (_, _, operator) in enumerate(rows):
            bits[0, row, : len(operator)], bits[1, row, : len(operator)] = operator.to_numpy()
        xs, zs = (_integers(part[:, qubits]) for part in bits)
        watched[tick] = [
            (name, final, (x, z)) for (name, final, _), x, z in zip(rows, xs, zs) if x | z
        ]

    # the ranks of X and Z checks, and the numbers of logical X, Z and Y operators
    good: dict[int, tuple[list[int], list[int]]] = {}
    seen: set[str] = set()  # the detectors that are watched at a good TICK
    nearly = -1, ""  # how far the best of the other TICKs is right, and what is wrong there
    data = {*qubits}
    rotated = any(
        (gate := stim.gate_data(op.name)).is_unitary
        and gate.is_single_qubit_gate
        and any(t.value in data for t in op.targets_copy())
        for op in _instructions(circuit)
    )
    for tick, rows in watched.items():
        for turned in _frames(rows, n) if rotated else (0,):
            here = [
                (name, final, (x ^ ((x ^ z) & turned), z ^ ((x ^ z) & turned)))
                for name, final, (x, z) in rows
            ]
            number, wrong, ranks, logical = _compare(here, checks, full, n)
            if not wrong:
                good[tick] = ranks, logical
                seen |= {name for name, *_ in rows}
                break
            nearly = max(nearly, (number, f"{wrong} (at TICK {tick})"), key=lambda x: x[0])
    if any(not final and name not in seen for rows in watched.values() for name, final, _ in rows):
        return Verdict(False, nearly[1])
    used = [i for i in (0, 1) if any(ranks[i] for ranks, _ in good.values())]
    most = max(good, key=lambda t: (sum(good[t][0]), -abs(2 * t - circuit.num_ticks)), default=None)
    if most is None or not used:
        return Verdict(False, "no detector sees an error of a data qubit between two TICKs")
    ranks, logical = good[most]
    for i in used:
        if ranks[i] < full[i].rank:
            return Verdict(
                False,
                f"at no TICK the detectors watch all {'XZ'[i]} checks: at TICK {most} only "
                f"{ranks[i]} of {full[i].rank} independent ones",
            )
    for tick, (some, (*single, both)) in sorted(good.items()):
        for i in (0, 1):
            if some[i] < full[i].rank and single[i] + both:
                return Verdict(
                    False,
                    f"at TICK {tick} the detectors watch only {some[i]} of {full[i].rank} "
                    f"independent {'XZ'[i]} checks, and an observable needs all of them there: is "
                    "a DETECTOR missing?",
                )
    what = " and ".join(f"all {len(checks[i])} {'XZ'[i]} checks" for i in used)
    k = n - full[0].rank - full[1].rank
    operators = " and ".join(
        f"{number}{f' of {k}' * (number < k)} logical {x} operator{'s' * (k > 1)}"
        for x, number in zip("XZY", logical)
        if number
    )
    return Verdict(
        True,
        f"the detectors watch {what}, and the observables "
        f"{operators or 'do not act on the data qubits, as in a stability experiment'}",
    )


def _instructions(circuit: stim.Circuit) -> Iterable[stim.CircuitInstruction]:
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            yield from _instructions(op.body_copy())
        else:
            yield op


# the name, whether it is an observable, the X part and the Z part
_Watched = tuple[str, bool, tuple[int, int]]


def _frames(rows: list[_Watched], n: int) -> Iterable[int]:
    """Sets of qubits on which X and Z may be exchanged: none, or such that every detector watches
    only X or only Z.
    """
    yield 0
    supports = [
        ([q for q in range(n) if (x | z) >> q & 1], z) for _, final, (x, z) in rows if not final
    ]
    at: dict[int, list[int]] = defaultdict(list)
    for number, (support, _) in enumerate(supports):
        for q in support:
            at[q].append(number)
    for start in (0, 1):
        turned: dict[int, int] = {}
        for first in range(n):
            if first not in turned:
                turned[first] = start
                queue = [first]
                for q in queue:
                    for number in at[q]:
                        support, z = supports[number]
                        kind = (z >> q & 1) ^ turned[q]  # 1 for a Z check
                        for other in support:
                            if other not in turned:
                                turned[other] = (z >> other & 1) ^ kind
                                queue.append(other)
        yield sum(1 << q for q, yes in turned.items() if yes)


def _compare(
    rows: list[_Watched], checks: tuple[list[int], list[int]], full: tuple[Span, Span], n: int
) -> tuple[int, str, list[int], list[int]]:
    """How many rows are right, what is wrong with the next one, the ranks of the X and Z checks
    that are watched, and the numbers of logical X, Z and Y operators.
    """
    seen, logical, kinds = (Span(), Span()), Span(), [0, 0, 0]
    for number, (name, final, parts) in enumerate(rows):
        ranks = [s.rank for s in seen]
        if final:
            # an operator times a check is as good as the operator itself
            x, z = (span.reduce(part)[0] for span, part in zip(full, parts))
            commutes = all(
                (part & c).bit_count() % 2 == 0
                for part, others in ((x, checks[1]), (z, checks[0]))
                for c in others
            )
            if not commutes or not logical.add(x | z << n):
                wrong = f"{name} watches no logical operator, or a product of others"
                return number, wrong, ranks, kinds
            kinds[2 if x and z else 0 if x else 1] += 1
        elif any(span.add(part) and f.reduce(part)[0] for span, f, part in zip(seen, full, parts)):
            wrong = f"{name} watches an operator that is no product of checks"
            return number, wrong, ranks, kinds
    return len(rows), "", [s.rank for s in seen], kinds


def _model(source: Any, noise: Any, unproved: bool = False) -> Model:
    """All faults with an effect. Faults with the same effect are one."""
    name = "same_experiment"
    if isinstance(source, stim.Circuit):  # refused before anything is prepared
        source = clifford_circuit(source, name)
    if isinstance(source, stim.DetectorErrorModel):
        dem = source
    elif isinstance(source, stim.Circuit) and noise is None:
        dem = source.detector_error_model(approximate_disjoint_errors=True)
    else:
        e = experiment(source, noise=noise, unproved=unproved)
        _doubtful(getattr(e, "noise", ""))
        try:
            circuit = clifford_circuit(e.text, name)
        finally:
            e.close()
        dem = circuit.detector_error_model(approximate_disjoint_errors=True)
    model: dict[Fault, float] = defaultdict(float)
    for op in dem.flattened():
        if op.type == "error" and (p := op.args_copy()[0]) > 0:
            detectors: set[int] = set()
            observables: set[int] = set()
            for t in op.targets_copy():
                if t.is_relative_detector_id():
                    detectors ^= {t.val}
                elif t.is_logical_observable_id():
                    observables ^= {t.val}
            fault = frozenset(detectors), frozenset(observables)
            model[fault] = model[fault] * (1 - p) + p * (1 - model[fault])
    model.pop((frozenset(), frozenset()), None)
    return dict(model)


def _classes(values: list[float], tolerance: float) -> dict[float, int]:
    """Numbers for groups of probabilities that are equal within the tolerance."""
    classes, last, number = {}, 0.0, 0
    for p in sorted(set(values)):
        if p > last * (1 + tolerance):
            number += 1
        classes[p], last = number, p
    return classes


Faults = list[tuple[frozenset[int], tuple[int, frozenset[int]]]]


def _counted(a: Faults, b: Faults, classes: dict[float, int]) -> str:
    """A difference that is seen without looking for partners, if there is one."""
    ours, theirs = (Counter((len(f), len(o), p) for f, (p, o) in m) for m in (a, b))
    for x in ours - theirs:
        p = min(p for p, c in classes.items() if c == x[2])
        what = f"with probability {p:.4g} that change {x[0]} detector(s) and {x[1]} observable(s)"
        return f"different: the first has {ours[x]} mechanism(s) {what}, the second {theirs[x]}"
    return ""


MOST_CHOICES = 1000  # of partners for faults with equal detectors, and of whole numberings


class _UndecidedError(Exception):
    """There are too many choices to try them all."""


def _limited(accept: Callable[[dict[int, int]], bool]) -> Callable[[dict[int, int]], bool]:
    """The same function, which gives up after MOST_CHOICES numberings that are not accepted."""
    tried = 0

    def limited(renumber: dict[int, int]) -> bool:
        nonlocal tried
        if (tried := tried + 1) > MOST_CHOICES:
            raise _UndecidedError
        return accept(renumber)

    return limited


def _rates(model: Model) -> dict[frozenset[int], list[float]]:
    """The probabilities of the faults on every set of detectors, in rising order."""
    found: dict[frozenset[int], list[float]] = defaultdict(list)
    for (f, _), p in model.items():
        found[f].append(p)
    return {f: sorted(rates) for f, rates in found.items()}


Flips = dict[tuple[frozenset[int], int], list[tuple[frozenset[int], float]]]


def _flips(model: Model, classes: dict[float, int]) -> Flips:
    """The observables that faults with these detectors and this class of probability flip, and
    their probabilities.
    """
    found: Flips = defaultdict(list)
    for (f, o), p in model.items():
        found[f, classes[p]].append((o, p))
    return found


def _equivalent(
    ours: Flips, theirs: Flips, renumber: dict[int, int], near: Callable[[float, float], bool]
) -> bool:
    """Whether every observable of either model is a sum of observables and detectors of the other,
    with these partners. `near` says whether two probabilities are equal.
    """
    size = 1 + max(
        (o for m in (ours, theirs) for flips in m.values() for x, _ in flips for o in x), default=0
    )

    def bits(numbers: Iterable[int], shift: int) -> int:
        return sum(1 << (shift + n) for n in numbers)

    def right(span: Span) -> bool:
        """No sum of faults that no detector sees changes the observables of one model only."""
        rest = [v for v in span.basis() if v.bit_length() <= 2 * size]
        return all(
            Span(part).rank == len(rest)
            for part in ([v >> size for v in rest], [v & ((1 << size) - 1) for v in rest])
        )

    # A fault is a vector: its observables in the second model, those in the first one, and its
    # detectors.
    single: Span = Span()
    several: list[tuple[list[tuple[int, float]], list[tuple[int, float]]]] = []
    for (f, kind), mine in ours.items():
        partners = theirs[frozenset(renumber[d] for d in f), kind]
        first = [(bits(o, size) | bits(f, 2 * size), p) for o, p in mine]
        second = [(bits(o, 0), p) for o, p in partners]
        if len(mine) == 1:
            ((a, p),), ((b, q),) = first, second
            if not near(p, q):
                return False
            single.add(a | b)
        # faults with equal detectors and probabilities, of which any can be the partner of any
        else:
            several.append((first, second))
    tried = 0

    def extends(span: Span, number: int) -> bool:
        nonlocal tried
        if not right(span):
            return False
        if number == len(several):
            return True
        first, second = several[number]
        for order in permutations(second):
            if (tried := tried + 1) > MOST_CHOICES:
                raise _UndecidedError
            if all(near(p, q) for (_, p), (_, q) in zip(first, order)):
                more = Span([*span.basis(), *(a | b for (a, _), (b, _) in zip(first, order))])
                if extends(more, number + 1):
                    return True
        return False

    return extends(single, 0)


def _colours(faults: Faults, fixed: dict[int, int], names: dict[Any, int]) -> dict[int, int]:
    """Refine the colours of the detectors until the faults around them tell no more (Weisfeiler and
    Leman).

    `names` gives equal situations the same number in both models.
    """
    around = defaultdict(list)
    for i, (detectors, _) in enumerate(faults):
        for d in detectors:
            around[d].append(i)
    colour = {d: fixed.get(d, 0) for d in around}
    while True:
        seen = [
            names.setdefault((kind, tuple(sorted(colour[d] for d in f))), len(names) + 1)
            for f, kind in faults
        ]
        new = {
            d: names.setdefault((colour[d], tuple(sorted(seen[i] for i in mine))), len(names) + 1)
            for d, mine in around.items()
        }
        if len(set(new.values())) == len(set(colour.values())):
            return new
        colour = new


def _search(
    a: Faults,
    b: Faults,
    fixed_a: dict[int, int],
    fixed_b: dict[int, int],
    fits: Callable[[dict[int, int]], bool],
    accept: Callable[[dict[int, int]], bool],
) -> dict[int, int] | None:
    """A renumbering that turns a into b and is accepted. Parts of one that do not fit are not
    completed.
    """
    names: dict[Any, int] = {}
    ca, cb = _colours(a, fixed_a, names), _colours(b, fixed_b, names)
    if Counter(ca.values()) != Counter(cb.values()):
        return None
    groups: dict[int, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for side, colours in enumerate((ca, cb)):
        for d, c in colours.items():
            groups[c][side].append(d)
    several = [pair for pair in groups.values() if len(pair[0]) > 1]
    renumber = {x[0]: y[0] for x, y in groups.values() if len(x) == 1}
    if not fits(renumber):
        return None
    if not several:
        moved = Counter((frozenset(renumber[d] for d in f), kind) for f, kind in a)
        return renumber if moved == Counter(b) and accept(renumber) else None
    ones, others = min(several, key=lambda pair: len(pair[0]))
    mark = -1 - len(fixed_a)  # one detector gets a colour of its own, and so must its partner
    for other in others:
        found = _search(a, b, {**fixed_a, ones[0]: mark}, {**fixed_b, other: mark}, fits, accept)
        if found is not None:
            return found
    return None
