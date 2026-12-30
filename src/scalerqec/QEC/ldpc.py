"""Memory experiments for CSS codes that are given by two check matrices, such as qLDPC codes.

::

    circuit = css_memory(hx, hz, rounds=6)                       # any CSS code
    circuit = bicycle_code("[[144,12,12]]").memory(rounds=12)    # a published circuit
    circuit = hypergraph_product(h1, h2).memory(rounds=6, basis="X")

The circuits have no noise: put a model on them, for example ``SD6NoiseModel(0.001)``.

**Schedules.** The ancilla of an X check is the control of its CNOT gates, the ancilla of a
Z check is their target. So the gates of checks of one type may come in any order. If an X
check and a Z check share a qubit, their gates there do not commute. The two checks share an
even number of qubits, and both outcomes are right if, and only if, the X check goes first on
an even number of them. A schedule says in which time step 1, 2, ... every gate happens. It is
used only if this holds for all pairs of checks, and if no qubit has two gates in one step.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from itertools import count
from numbers import Integral, Real
from typing import Any, NamedTuple

import numpy as np
import stim
from numpy.typing import NDArray
from scipy.sparse import csr_array, issparse

from .._drawn import Drawn
from ..logicalq._walk import marked
from .gadgets import BARE, Cycle, Gadgets, Round, placed
from .groups import Group, Sum, cyclic
from .layout import beside, tiles
from .tracking import Span, operator_on, qubits, relations

Matrix = NDArray[Any]
Schedule = tuple[Matrix, Matrix]

# Table 3 of arXiv:2308.07915. The distances of the last two codes are upper bounds.
BICYCLES = {
    "[[72,12,6]]": (6, 6, "x^3 + y + y^2", "y^3 + x + x^2"),
    "[[90,8,10]]": (15, 3, "x^9 + y + y^2", "1 + x^2 + x^7"),
    "[[108,8,10]]": (9, 6, "x^3 + y + y^2", "y^3 + x + x^2"),
    "[[144,12,12]]": (12, 6, "x^3 + y + y^2", "y^3 + x + x^2"),
    "[[288,12,18]]": (12, 12, "x^3 + y^2 + y^7", "y^3 + x + x^2"),
    "[[360,12,24]]": (30, 6, "x^9 + y + y^2", "y^3 + x^25 + x^26"),
    "[[756,16,34]]": (21, 18, "x^3 + y^10 + y^17", "y^5 + x^3 + x^19"),
}
# Table 5: the steps in which X and Z checks use the terms A1, A2, A3 and B1, B2, B3.
BICYCLE_STEPS = ((6, 1), (2, 6), (7, 2)), ((4, 3), (3, 4), (5, 5))


class _Fields(NamedTuple):
    hx: Matrix
    hz: Matrix
    schedule: Schedule | None = None
    positions: Matrix | None = None


class CheckMatrices(_Fields, Drawn):
    """A CSS code: its check matrices and, if it is known, a schedule for their gates.

    ``code.memory(rounds)`` is a circuit without noise for a memory experiment,
    ``code.stability(rounds)`` one for a stability experiment, and
    ``code.phenomenological(rounds, "X_ERROR(0.01)", 0.01)`` and
    ``code.code_capacity("DEPOLARIZE1(0.1)")`` are noisy ones without gates.

    Args:
        hx: The X checks as rows of 0 and 1: nested lists, an array, or a matrix from
            scipy.sparse. As an attribute it is an array.
        hz: The Z checks.
        schedule: Two matrices with the time steps of the gates, see :func:`css_memory`.
        positions: Where the qubits are in pictures: a row (x, y) for every data qubit, every
            X check and every Z check.

    Raises:
        ValueError: If the matrices have other entries than 0 and 1 or different numbers of
            columns, if two checks do not commute, or if the schedule or the positions have
            another shape. Whether the schedule measures the checks is tested when a circuit is
            made.
    """

    __slots__ = ()

    def __new__(
        cls, hx: Any, hz: Any, schedule: Schedule | None = None, positions: Any = None
    ) -> CheckMatrices:
        """The code, after a look at its checks."""
        hx, hz = _commuting(hx, hz)
        if schedule is not None:
            schedule = _time_steps(hx, hz, schedule)
        if positions is not None:
            positions = _places(positions, hx.shape[1] + len(hx) + len(hz))
        return super().__new__(cls, hx.astype(np.uint8), hz.astype(np.uint8), schedule, positions)

    @property
    def n(self) -> int:
        """The number of data qubits."""
        return int(self.hx.shape[1])

    @property
    def k(self) -> int:
        """The number of logical qubits: n minus the ranks of the two check matrices."""
        return self.n - sum(self.n - len(_kernel(h)) for h in (self.hx, self.hz))

    @property
    def logicals(self) -> tuple[Matrix, Matrix]:
        """Logical X and logical Z operators, see :func:`logical_operators`."""
        return logical_operators(self.hx, self.hz)

    # A tuple would compare the arrays, and an array has no truth value. The positions do not count.
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CheckMatrices):
            return NotImplemented
        mine, others = ((x.hx, x.hz, *(x.schedule or ())) for x in (self, other))
        return len(mine) == len(others) and all(map(np.array_equal, mine, others))

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash(tuple((np.shape(h), np.asarray(h, bool).tobytes()) for h in (self.hx, self.hz)))

    def __repr__(self) -> str:
        shape = f"n = {self.n}, k = {self.k}, {len(self.hx)} X and {len(self.hz)} Z checks"
        depth = (
            "no schedule"
            if self.schedule is None
            else f"{max(s.max(initial=0) for s in self.schedule)} steps with gates"
        )
        return f"<CSS code with {shape}, {depth}>"

    def distance_bounds(self) -> tuple[int, int | None]:
        """Proven bounds ``(lower, upper)`` of the distance of the code.

        See :func:`scalerqec.QEC.distance_bounds`: ``upper`` is the weight of a logical
        operator that was found. The circuit can have a smaller distance than the code:
        ``distance_bounds(SD6NoiseModel(0.001).apply(code.memory(rounds)))``.
        """
        from .distance import distance_bounds

        found = [
            distance_bounds(self.code_capacity(f"{pauli}_ERROR(0.01)", basis))
            for pauli, basis in (("X", "Z"), ("Z", "X"))
        ]
        uppers = [upper for _, upper in found if upper is not None]
        return min(lower for lower, _ in found), min(uppers, default=None)

    def memory(self, rounds: int, basis: str = "Z", **options: Any) -> stim.Circuit:
        """:func:`css_memory` for this code, with its schedule."""
        options = {"schedule": self.schedule, "positions": self.positions, **options}
        return css_memory(self.hx, self.hz, rounds, basis, **options)

    def stability(self, rounds: int, basis: str = "Z", **options: Any) -> stim.Circuit:
        """:func:`css_stability` for this code, with its schedule."""
        options = {"schedule": self.schedule, "positions": self.positions, **options}
        return css_stability(self.hx, self.hz, rounds, basis, **options)

    def phenomenological(
        self, rounds: int, data: str, readout: float, basis: str = "XZ"
    ) -> stim.Circuit:
        """:func:`css_phenomenological` for this code."""
        return css_phenomenological(self.hx, self.hz, rounds, data, readout, basis)

    def code_capacity(self, data: str, basis: str = "XZ") -> stim.Circuit:
        """One layer of errors on the data qubits, and then perfect checks.

        ``data`` is a channel as in :func:`css_phenomenological`.
        """
        return css_phenomenological(self.hx, self.hz, 0, data, 0, basis)


def css_memory(
    hx: Any,
    hz: Any,
    rounds: int,
    basis: str = "Z",
    *,
    schedule: Schedule | None = None,
    detectors: str = "XZ",
    common_readout: bool | str = False,
    ideal: str = "",
    positions: Any = None,
    scheme: Any = "standard",
    marks: bool = False,
) -> stim.Circuit:
    """A memory experiment for any CSS code, without noise.

    All data qubits are prepared in the state 0 of the ``basis``, all checks are measured
    ``rounds`` times, and the data qubits are measured in the same basis. The observables
    are all k logical operators of this basis, see :func:`logical_operators`.

    The qubits are the n data qubits, then one ancilla for every row of ``hx``, then one
    for every row of ``hz``. A detector has the coordinates (row of the check, round,
    kind); the kind is 0 for an X check and 1 for a Z check. The last ones compare a check
    with the final measurement of the data qubits and have the round ``rounds``. Detectors
    are numbered by round, then by kind, then by row.

    Args:
        hx: Binary matrix, dense or from scipy.sparse, with a row for every X check and a
            column for every data qubit.
        hz: The same for the Z checks.
        rounds: How often all checks are measured.
        basis: "Z" is for the errors that flip logical Z, "X" for those that flip logical
            X. "XZ" shows both kinds of failures of the same shot: the 2 k observables are
            first the logical X and then the logical Z operators. Every logical qubit is
            entangled with a perfect reference qubit then, and perfect measurements of all
            checks come before the first and after the last round.
        schedule: Two matrices of the shapes of ``hx`` and ``hz`` with the time step 1, 2,
            ... of the gate at every 1 of the check matrix, and 0 elsewhere. By default
            all X checks go first and all Z checks second, each type in as few steps as
            possible: the largest number of ones in a row or column. A shorter schedule
            has less idle noise. The order also matters because a fault on an ancilla
            spreads to all data qubits that it meets afterwards: the circuit can have a
            smaller distance than the code.
        detectors: "XZ", or only the type of the ``basis``. The checks of the other type
            are measured in any case. As detectors they tell a decoder more about Y
            errors, but the error model becomes several times larger.
        common_readout: By default an ancilla is reset in the step before its first gate
            and measured in the step after its last one, while others have their gates.
            With True all ancillas are measured and reset together, in one more step, as
            in the circuits that Stim generates. This suits models such as SI1000, in
            which all other qubits wait during a measurement or a reset. With "two steps"
            the reset is a step of its own after the measurement.
        ideal: Which ends of the experiment stay perfect when a noise model is applied, as
            in many papers. With "start" the preparation of the data qubits has no noise.
            With "end" the last round is followed by perfect measurements of all checks
            and data qubits. "start end" is both, and with the basis "XZ" it is always
            both. These instructions have the tag "ideal", and noise models leave them
            alone.
        positions: Where the qubits are in pictures: a row (x, y) for every data qubit,
            every X check and every Z check.
        scheme: How the checks are measured: "standard" with one ancilla for each, "flag",
            "shor", "superdense", "steane", "knill", or a scheme of your own, see
            :mod:`scalerqec.schemes`. The schedule says in which order the checks meet each
            data qubit. The gates come as soon after each other as the scheme allows. Other
            outcomes that are certain, such as those of flags, are detectors with the tag
            "flag" and the coordinates (row of the check, round, kind, number), numbered 0,
            1, ... in every gadget. They follow the detectors of the checks of the same round.
        marks: Whether every round has the mark ``I_ERROR[round]`` on the data qubits. It does
            nothing. Noise models with the rule ``at round`` put their noise there, see
            `scalerqec.logicalq.noise`. It stands at the end of the time step that resets the
            first ancilla.

    Raises:
        ValueError: If the matrices do not define a CSS code with a logical qubit, or if
            the schedule does not measure its checks.
    """
    circuit = _experiment(
        hx, hz, rounds, basis, False, schedule, detectors, common_readout, ideal, positions, scheme
    )
    return marked(circuit, range(_checked(hx, hz)[0].shape[1])) if marks else circuit


def css_stability(
    hx: Any,
    hz: Any,
    rounds: int,
    basis: str = "Z",
    *,
    schedule: Schedule | None = None,
    detectors: str = "XZ",
    common_readout: bool | str = False,
    ideal: str = "",
    positions: Any = None,
    scheme: Any = "standard",
    marks: bool = False,
) -> stim.Circuit:
    """A stability experiment (arXiv:2204.13834) for any CSS code with redundant checks, without
    noise.

    It asks how well the product of many checks is known, as in lattice surgery. If a set of Z
    checks touches every data qubit an even number of times, then the product of their outcomes is
    +1, although each of them is random when the data qubits begin in the state +. A chain of wrong
    outcomes from the first to the last round flips the product without a trace. So the time
    ``rounds`` is the distance, and more rounds make the logical error rate smaller.

    Every such set gives an observable, up to sums of them: the product of the outcomes of its
    checks in the first round.

    Args:
        hx, hz, rounds, schedule, common_readout, ideal, positions, scheme, marks: As for
            :func:`css_memory`.
        basis: The type of the checks whose product is measured. The data qubits begin and end in
            the other basis.
        detectors: "XZ", or only the type of the ``basis``.

    Raises:
        ValueError: If no product of checks of this type is known, or as for :func:`css_memory`.
    """
    circuit = _experiment(
        hx, hz, rounds, basis, True, schedule, detectors, common_readout, ideal, positions, scheme
    )
    return marked(circuit, range(_checked(hx, hz)[0].shape[1])) if marks else circuit


def _experiment(
    hx: Any,
    hz: Any,
    rounds: int,
    basis: str,
    stability: bool,
    schedule: Schedule | None,
    detectors: str,
    common_readout: bool | str,
    ideal: str,
    positions: Any,
    scheme: Any,
) -> stim.Circuit:
    hx, hz = _checked(hx, hz)
    if not isinstance(rounds, Integral) or isinstance(rounds, bool) or rounds < 1:
        raise ValueError(f"rounds must be a positive integer, not {rounds!r}")
    if basis not in ("X", "Z", "XZ") or (stability and basis == "XZ"):
        names = '"X" or "Z"' if stability else '"X", "Z" or "XZ"'
        raise ValueError(f"basis must be {names}, not {basis!r}")
    if detectors not in ("XZ", basis):
        names = '"XZ" for both bases' if basis == "XZ" else f'"XZ" or "{basis}"'
        raise ValueError(f"detectors must be {names}, not {detectors!r}")
    both = basis == "XZ"
    if not isinstance(ideal, str) or not {*ideal.split()} <= {"start", "end"}:
        raise ValueError(f'ideal must be "", "start", "end" or "start end", not {ideal!r}')
    perfect = {"start", "end"} if both else {*ideal.split()}
    if common_readout not in (False, True, "two steps"):
        raise ValueError(
            f'common_readout must be False, True or "two steps", not {common_readout!r}'
        )
    from ..schemes import OnBlocks, named

    if isinstance(scheme := named(scheme), OnBlocks):
        if stability or detectors != "XZ" or ideal:
            raise ValueError(
                f"{scheme.name} works on whole blocks: there is only a memory experiment, with the "
                "detectors of all checks, and without `ideal`"
            )
        return scheme.memory(CheckMatrices(hx, hz, schedule), rounds, basis, common_readout)
    start, end = ("[ideal]" if part in perfect else "" for part in ("start", "end"))
    if stability:
        checked = (hx, hz)["XZ".index(basis)]
        # sets of checks whose product is the identity
        relations = _binary(_kernel(checked.T), len(checked))
        if not len(relations):
            raise ValueError(f"no product of {basis} checks is known: they are independent")
        logicals = np.zeros((0, hx.shape[1]), np.uint8)
        products = np.zeros((len(relations), len(hx) + len(hz)), np.uint8)
        products[:, slice(len(hx)) if basis == "X" else slice(len(hx), None)] = relations
        basis = "ZX"["XZ".index(basis)]  # of the data qubits, from here on
    else:
        operators = dict(zip("XZ", logical_operators(hx, hz)))
        logicals = np.vstack([operators[kind] for kind in basis])
        products = np.zeros((0, len(hx) + len(hz)), np.uint8)
        if not len(logicals):
            raise ValueError("this code has no logical qubit")
    checks, n = len(hx) + len(hz), hx.shape[1]
    steps, is_x = (
        _x_then_z(hx, hz) if schedule is None else _proven(hx, hz, schedule),
        np.arange(checks) < len(hx),
    )
    round_ = proven_round(
        steps,
        is_x,
        scheme,
        np.arange(n),
        n + np.arange(checks),
        lambda more: n + checks + np.arange(more),
    )
    begins_fixed = is_x if basis == "X" else ~is_x  # its first outcome is known
    cycle, ancillas = Cycle([round_], common_readout), len(round_.ancillas)
    size, reads, leaves = cycle.size, cycle.reads, cycle.leaves
    # Measured alone after the last round, if this is perfect: the checks that the readout of the
    # data qubits does not tell.
    others = (
        np.arange(checks)
        if both
        else np.flatnonzero(is_x != (basis == "X"))
        if end and detectors == "XZ"
        else []
    )
    # Every logical operator times the same operator of its reference qubit.
    pairs = (
        [
            f"{_pauli(kind, row)}*{kind}{n + ancillas + i}"
            for kind in basis
            for i, row in enumerate(operators[kind])
        ]
        if both
        else []
    )
    readout = len(pairs) if both else n
    final = readout + len(others)  # measurements after the last round
    turned = [
        cycle.turned(operator_on(kind, np.flatnonzero(row)))
        for kind, rows in (operators.items() if not stability else ())
        if kind in basis
        for row in rows
    ]
    lines = (
        []
        if positions is None
        else coordinates(
            range(n + ancillas),
            beside(_places(positions, n + checks), round_.targets, n + ancillas),
        )
    )

    def add(name: str, targets: Iterable[object]) -> None:
        """Add an instruction if it has targets. As text, because Stim is slow with lists."""
        words = " ".join(map(str, targets))
        if words:
            lines.append(f"{name} {words}")

    def detector(check: int, records: Iterable[int]) -> None:
        kind = int(~is_x[check])
        if "XZ"[kind] in detectors:
            row = check - kind * len(hx)
            add(f"DETECTOR({row}, 0, {kind})", (f"rec[{i}]" for i in records))

    def one_round(begins: bool, ends: bool) -> None:
        lines.extend(cycle.end() if ends else cycle.again())
        if ends:
            if end:
                lines.append("TICK")
                add(f"MPP{end}", (_pauli("ZX"[int(is_x[i])], steps[i]) for i in others))
            if both:
                add(f"MPP{end}", pairs)
            else:
                add(("MX" if basis == "X" else "M") + end, range(n))
        since = final if ends else 0
        for check, outcomes in enumerate(reads):
            now = [i - since for i in outcomes]
            if not begins or both:  # what is before the first round has the order of the checks
                detector(
                    check,
                    [
                        *now,
                        *(
                            [i - size - since for i in leaves[check]]
                            if not begins
                            else [check - checks - size - since]
                        ),
                    ],
                )
            elif begins_fixed[check]:
                detector(check, now)
        for check, number, outcomes in cycle.flags:
            # faults on the ancillas of an X check are X errors on its qubits, as those that Z
            # checks see
            if "ZX"[int(~is_x[check])] in detectors:
                add(
                    f"DETECTOR[flag]({check - len(hx) * int(~is_x[check])}, 0, "
                    f"{int(~is_x[check])}, {number})",
                    (f"rec[{i - since}]" for i in outcomes),
                )
        for k, product in enumerate(products if begins else ()):
            records = [i - since for check in np.flatnonzero(product) for i in reads[check]]
            add(f"OBSERVABLE_INCLUDE({k})", (f"rec[{i}]" for i in records))
        for k, outcomes in enumerate(turned):
            add(f"OBSERVABLE_INCLUDE({k})", (f"rec[{i - since}]" for i in outcomes))
        lines.append("SHIFT_COORDS(0, 1, 0)")

    if both:
        add(f"MPP{start}", [*pairs, *(_pauli("ZX"[int(x)], row) for x, row in zip(is_x, steps))])
    else:
        add(("RX" if basis == "X" else "R") + start, range(n))
    lines += cycle.begin()
    one_round(True, rounds == 1)
    if rounds > 2:
        lines.append(f"REPEAT {rounds - 2} {{")
        one_round(False, False)
        lines.append("}")
    if rounds > 1:
        one_round(False, True)
    for check in np.flatnonzero(begins_fixed & (not both)).tolist():
        data = np.flatnonzero(steps[check]) - n
        detector(check, [*data.tolist(), *(i - final for i in leaves[check])])
    for now, check in enumerate(others, -final):
        detector(check, [now, *(i - final for i in leaves[check])])
    for k, logical in enumerate(logicals):
        records = (
            (np.flatnonzero(logical) - n).tolist()
            if not both
            else [k - len(pairs), k - 2 * len(pairs) - 2 * checks - size * rounds]
        )
        add(f"OBSERVABLE_INCLUDE({k})", (f"rec[{i}]" for i in records))
    return stim.Circuit("\n".join(lines))


def coordinates(qubits: Iterable[int], positions: Any) -> list[str]:
    """The instructions that say where these qubits are."""
    qubits = [*qubits]
    return [
        f"QUBIT_COORDS({x:.10g}, {y:.10g}) {q}"
        for q, (x, y) in zip(qubits, (_places(positions, len(qubits)).round(3) + 0.0).tolist())
    ]


def _places(positions: Any, number: int) -> Matrix:
    where = _array(positions)
    if where.shape != (number, 2) or where.dtype.kind not in "biuf" or not np.isfinite(where).all():
        raise ValueError(
            f"positions must have a row of two numbers (x, y) for each of the {number} qubits"
        )
    return where.astype(float)


def proven_round(
    steps: Matrix,
    is_x: Matrix,
    scheme: Gadgets,
    data: Matrix,
    ancillas: Matrix,
    more: Callable[[int], Matrix],
) -> Round:
    """One round of checks, after the proof that it measures them and does nothing else.

    For the arguments see `gadgets.placed`.

    With one ancilla for each check, the condition on the schedule is the proof. For every other
    scheme, Stim's flows of the whole round are compared with the checks and with all logical
    operators.
    """
    found = placed(steps, is_x, scheme, data, ancillas, more)
    if scheme is BARE:
        return found
    cycle, size = Cycle([found], False), int(max(data.max(), found.ancillas.max(initial=0))) + 1
    circuit = stim.Circuit("\n".join([*cycle.begin(), *cycle.end(), f"I {size - 1}"]))

    def flow(operator: int, outcomes: list[int], after: bool) -> stim.Flow:
        pauli = stim.PauliString(size)
        for q in qubits(operator):
            pauli[q] = (0, 1, 3, 2)[operator >> 2 * q & 3]  # Stim has X, Y, Z in this order
        return stim.Flow(
            input=pauli,
            output=pauli if after else None,
            measurements=[r % cycle.size for r in outcomes],
        )

    logicals = [
        operator_on(kind, data[np.flatnonzero(row)])
        for kind, rows in zip("XZ", logical_operators(steps[is_x] > 0, steps[~is_x] > 0))
        for row in rows
    ]
    flows = [flow(check, outcomes, False) for check, outcomes in zip(found.checks, cycle.reads)] + [
        flow(x, cycle.turned(x), True) for x in found.checks + logicals
    ]
    flows += [
        stim.Flow(measurements=[r % cycle.size for r in outcomes]) for _, _, outcomes in cycle.flags
    ]
    if not circuit.has_all_flows(flows, unsigned=True):
        raise ValueError(
            f"with this schedule the gadgets of {scheme.name} disturb each other, although each of "
            "them alone measures its check"
        )
    return found


def css_phenomenological(
    hx: Any, hz: Any, rounds: int, data: str, readout: float, basis: str = "XZ"
) -> stim.Circuit:
    """A noisy memory experiment without gates: phenomenological noise, or code capacity.

    In each of ``rounds`` rounds, the channel ``data`` hits every data qubit, and then all
    checks are measured at once, each result being wrong with probability ``readout``. A
    perfect measurement of all checks comes before the first and after the last round. With
    ``rounds=0`` there is a single layer of errors between these two: the code capacity
    model.

    Args:
        hx: The X checks as a matrix, see :func:`css_memory`.
        hz: The Z checks.
        rounds: Number of noisy measurements of the checks.
        data: A channel of Stim for one qubit, such as ``"DEPOLARIZE1(0.01)"``,
            ``"X_ERROR(0.1)"`` or ``"PAULI_CHANNEL_1(0.001, 0.001, 0.01)"``.
        readout: The probability of a wrong result.
        basis: "Z" is for the errors that flip logical Z: only Z checks are measured. "X" is
            the same for X. With "XZ" all checks and all logical operators are measured, the
            2 k observables are first the logical X and then the logical Z operators, and a
            decoder can use that Y errors flip both. This takes k perfect qubits that are
            entangled with the logical ones.

    The detectors have the coordinates (row of the check, round, kind) with the kind 0 for X
    and 1 for Z checks.
    """
    hx, hz = _checked(hx, hz)
    if not isinstance(rounds, Integral) or isinstance(rounds, bool) or rounds < 0:
        raise ValueError(f"rounds must be an integer, at least 0, not {rounds!r}")
    if basis not in ("X", "Z", "XZ"):
        raise ValueError(f'basis must be "X", "Z" or "XZ", not {basis!r}')
    if not isinstance(readout, Real) or not 0 <= readout <= 1:
        raise ValueError(f"readout must be a probability, not {readout!r}")
    n = hx.shape[1]
    noise = _channel(data) + " " + " ".join(map(str, range(n)))
    lx, lz = logical_operators(hx, hz)
    k = len(lx)
    if not k:
        raise ValueError("this code has no logical qubit")
    both = basis == "XZ"
    checks = [
        (kind, row, _pauli(name, h[row]))
        for kind, (name, h) in enumerate((("X", hx), ("Z", hz)))
        if name in basis
        for row in range(len(h))
    ]
    logicals = [
        _pauli(name, l[i]) + (f"*{name}{n + i}" if both else "")
        for name, l in (("X", lx), ("Z", lz))
        if name in basis
        for i in range(k)
    ]
    m = len(checks)
    products = " ".join(p for *_, p in checks)
    wrong = f"({readout:.17g})" if readout else ""

    def compare(back: int) -> list[str]:
        return [
            f"DETECTOR({row}, 0, {kind}) rec[{i - m}] rec[{i - m - back}]"
            for i, (kind, row, _) in enumerate(checks)
        ] + ["SHIFT_COORDS(0, 1, 0)"]

    first = "MPP " + " ".join([*logicals, products])
    lines = [first, "TICK"]
    if rounds == 0:
        lines += [noise, "TICK"]
    body = [noise, f"MPP{wrong} {products}", *compare(m), "TICK"]
    if rounds > 1:
        lines += [f"REPEAT {rounds} {{", *body, "}"]
    elif rounds:
        lines += body
    # The last measurement: checks first, so that their records are where `compare` looks.
    lines += [f"MPP {products}", *compare(m), "MPP " + " ".join(logicals)]
    total = m * (rounds + 2) + 2 * len(logicals)
    for i in range(len(logicals)):
        now = i - len(logicals)
        lines.append(f"OBSERVABLE_INCLUDE({i}) rec[{now}] rec[{i - total}]")
    return stim.Circuit("\n".join(lines))


def _pauli(name: str, row: Any) -> str:
    """The product of Paulis at the places that are not 0, such as X0*X3."""
    return "*".join(f"{name}{q}" for q in np.flatnonzero(row).tolist())


def _channel(text: str) -> str:
    """The text of a channel for one qubit, after a look at what Stim makes of it."""
    try:
        (op,) = stim.Circuit(f"{text} 0")
        fits = len(op.targets_copy()) == 1 and stim.gate_data(op.name).is_noisy_gate
        if fits and not stim.gate_data(op.name).produces_measurements:
            return text.strip()
    except (ValueError, TypeError, IndexError):
        pass
    raise ValueError(f'{text!r} is no channel for one qubit: write for example "DEPOLARIZE1(0.01)"')


def logical_operators(hx: Any, hz: Any) -> tuple[Matrix, Matrix]:
    """Logical X and logical Z operators ``(lx, lz)`` of a CSS code.

    Both are binary matrices with k rows, one for every logical qubit. Row i of ``lx`` and
    row j of ``lz`` share an odd number of qubits if i = j, and an even number otherwise.
    They are not the operators with the smallest weight.
    """
    hx, hz = _checked(hx, hz)
    lx = _beyond(_integers(hx), _kernel(hz))
    lz = _beyond(_integers(hz), _kernel(hx))
    for i, z in enumerate(lz):  # combine X operators until only number i is odd with z
        odd = [j for j, x in enumerate(lx) if (x & z).bit_count() % 2]
        chosen = next(j for j in odd if j >= i)
        partner = lx[chosen]
        lx = [x ^ partner if j in odd else x for j, x in enumerate(lx)]
        lx[chosen], lx[i] = lx[i], partner
    return _binary(lx, hx.shape[1]), _binary(lz, hx.shape[1])


def bicycle_code(l: int | str, m: int = 0, a: str = "", b: str = "") -> CheckMatrices:
    """A bivariate bicycle code (Bravyi et al., arXiv:2308.07915) on 2 l m data qubits.

    ``bicycle_code("[[144,12,12]]")`` is a published code. The names are [[72,12,6]],
    [[90,8,10]], [[108,8,10]], [[144,12,12]], [[288,12,18]], [[360,12,24]] and
    [[756,16,34]]. The same code by its definition is
    ``bicycle_code(12, 6, "x^3 + y + y^2", "y^3 + x + x^2")``.

    x and y are cyclic shifts of l and of m elements, and the check matrices are
    hx = [A | B] and hz = [B^T | A^T]. If A and B have three terms each, the code has the
    published schedule: 7 steps with gates, 8 for a round. It depends on the order in
    which the terms are written.

    ``bicycle`` and ``bicycle_round`` of `scalerqec.logicalq` give the same code and the same
    gates as texts with a specification.
    """
    if isinstance(l, str):
        if (name := l.replace(" ", "")) not in BICYCLES:
            raise ValueError(f"{l!r} is unknown: the names are {', '.join(BICYCLES)}")
        return bicycle_code(*BICYCLES[name])
    for size in l, m:
        if not isinstance(size, Integral) or isinstance(size, bool) or size < 1:
            raise ValueError(f"l and m must be positive integers, not {size!r}")
    terms = _terms(a, l, m), _terms(b, l, m)
    published = len(terms[0]) == len(terms[1]) == 3
    half = l * m
    codes, steps = np.zeros((2, 2, half, 2 * half), np.uint8)
    row = np.arange(half)
    for polynomial, times, side in zip(terms, BICYCLE_STEPS, (0, half)):
        for i, (dx, dy) in enumerate(polynomial):
            column = (row // m + dx) % l * m + (row % m + dy) % m
            x, z = (0, row, side + column), (1, column, half - side + row)
            codes[x] = codes[z] = 1
            if published:
                steps[x], steps[z] = times[i]
    schedule = (steps[0], steps[1]) if published else None
    return CheckMatrices(
        codes[0], codes[1], schedule, tiles(np.stack([row // m, row % m], axis=1), (1, 1), (1, 1))
    )


def hypergraph_product(h1: Any, h2: Any) -> CheckMatrices:
    """The hypergraph product (Tillich and Zemor, arXiv:0903.0566) of two classical codes.

    ``h1`` and ``h2`` are their check matrices, of shapes (r1, n1) and (r2, n2). The
    quantum code has n1 n2 + r1 r2 data qubits, r1 n2 X checks and n1 r2 Z checks::

        hx = [h1 x 1 | 1 x h2^T]        hz = [1 x h2 | h1^T x 1]

    Two repetition codes give the surface code (not the rotated one), and two rings of
    checks give the toric code. This is :func:`lifted_product` with the group of one
    element, and has the same schedules: 4 steps for the toric code, and 8 instead of 14 if
    h1 and h2 have 4 ones in every row and 3 in every column. The order of the gates does
    not matter for the distance of the circuit: with these codes it is never smaller than
    the distance of the code (arXiv:2308.15520).
    """
    one = cyclic(1)
    h1, h2 = _matrix("h1", h1), _matrix("h2", h2)
    a, b = ([(i, j, 0) for i, j in np.argwhere(h).tolist()] for h in (h1, h2))
    return _product(one, a, h1.shape, b, h2.shape, "cardinal")


def lifted_product(a: Any, b: Any, schedule: Any = "cardinal") -> CheckMatrices:
    """The lifted product of two matrices of group algebra elements (arXiv:2012.04068).

    ``a`` and ``b`` are matrices, as nested lists, of sums of elements of one finite
    group, see :mod:`scalerqec.QEC.groups`. The group need not be abelian::

        x, = cyclic(16).generators
        powers = [[0, 0, 0, 0, 0], [0, 2, 4, 7, 11], [0, 3, 10, 14, 15]]
        a = [[x**i for i in row] for row in powers]
        b = [[x**-i for i in row] for row in powers]
        code = lifted_product(a, b)                                # [[544, 80, 12]]

    With one matrix for both, use the inverse elements for b as here: this is the code LP(a, a*) of
    many papers. The code lifted_product(a, a) has logical operators of weight r1 + c1.

    With the shapes (r1, c1) and (r2, c2), a group of m elements, L(g) for the matrix
    ``g.left()`` and R(g) for ``g.right()``, the code has m (c1 c2 + r1 r2) data qubits and

        hx = [L(a x 1) | R(1 x b*)]        hz = [R(1 x b) | L(a* x 1)]

    where b* is the transposed matrix of the inverse elements, and "x" is the Kronecker
    product. The checks commute for all a, b and groups, because left and right
    multiplication do (a theorem in verified/prob/ScalerProb/Families.lean). 1 x 1 matrices
    give the generalized and bivariate bicycle codes and the two-block group algebra codes;
    the group of one element gives the hypergraph product.

    Args:
        a: A matrix of sums of group elements; the numbers 0 and 1 are allowed, too.
        b: The same, with the same group.
        schedule: The order of the gates. All gates of one term, such as x^7 in row 2 and
            column 4 of ``a``, happen in the same time step.

            * "cardinal" (default): X and Z checks have their gates at the same time, as in
              arXiv:2109.14609. If a and b have at most D and E terms in a row or column,
              these are about D + E steps.
            * "coloration": first all X checks, then all Z checks, in 2 (D + E) steps
              (algorithm 2 of arXiv:2308.08648).
            * Four lists ``(xa, xb, za, zb)`` with the time steps 1, 2, ... of all terms of
              a and b, for the X checks and for the Z checks. The terms are counted row by
              row, and in an entry by the number of the group element. It is used only if it
              measures the checks.
    """
    group, (a, b) = _same_group(a, b)
    terms = [
        [(i, j, g) for i, row in enumerate(m) for j, s in enumerate(row) for g in s.terms]
        for m in (a, b)
    ]
    shapes = [(len(m), len(m[0])) for m in (a, b)]
    return _product(group, terms[0], shapes[0], terms[1], shapes[1], schedule)


Terms = list[tuple[int, int, int]]  # row, column, group element


def _product(
    group: Group,
    a: Terms,
    shape_a: tuple[int, int],
    b: Terms,
    shape_b: tuple[int, int],
    schedule: Any,
) -> CheckMatrices:
    (r1, c1), (r2, c2), m = shape_a, shape_b, group.order
    xa, xb, za, zb = _term_steps(a, b, schedule)
    left, h = m * c1 * c2, np.arange(m)
    hx = np.zeros((m * r1 * c2, left + m * r1 * r2), np.int32)
    hz = np.zeros((m * c1 * r2, left + m * r1 * r2), np.int32)
    for (i, j, g), x, z in zip(a, xa, za):
        gh = group.table[g]
        for k in range(c2):  # L(g): column h has its 1 in row g h
            hx[m * (i * c2 + k) + gh, m * (j * c2 + k) + h] = x
        for k in range(r2):  # L(g^-1)
            hz[m * (j * r2 + k) + h, left + m * (i * r2 + k) + gh] = z
    for (i, j, g), x, z in zip(b, xb, zb):
        hg = group.table[:, g]
        for k in range(c1):  # R(g): column h g has its 1 in row h
            hz[m * (k * r2 + i) + h, m * (k * c2 + j) + hg] = z
        for k in range(r1):  # R(g^-1)
            hx[m * (k * c2 + j) + hg, left + m * (k * r2 + i) + h] = x
    schedule = hx, hz
    return CheckMatrices(
        (hx > 0).astype(np.uint8),
        (hz > 0).astype(np.uint8),
        schedule,
        tiles(_table(group), shape_a, shape_b),
    )


def _table(group: Group) -> Matrix:
    """The elements of a group in columns and rows, (x, y) for each.

    The powers of the last generator, if there are several, are a row.
    """
    last, across = list(group.names.values())[-1], int(np.ceil(group.order**0.5))
    if len(group.names) > 1:
        power, across = last, 1
        while power:
            power, across = int(group.table[power, last]), across + 1
    return np.stack([np.arange(group.order) % across, np.arange(group.order) // across], axis=1)


def _term_steps(a: Terms, b: Terms, schedule: Any) -> list[NDArray[np.int64]]:
    """The time steps of the terms of a and b for the X checks, and then for the Z checks."""
    if isinstance(schedule, (tuple, list)):
        steps = [_array(s) for s in schedule]
        if [s.shape for s in steps] != [(len(t),) for t in (a, b, a, b)] or any(
            s.dtype.kind not in "iu" or (s < 1).any() for s in steps
        ):
            raise ValueError(
                "a schedule consists of four lists of time steps 1, 2, ... for the "
                f"{len(a)} terms of a, the {len(b)} terms of b, and again these of a and b"
            )
        return steps
    colours = [_edge_colours([(i, j) for i, j, _ in terms]) for terms in (a, b)]
    ca, cb = (np.array(c, np.int64) for c in colours)
    middle, both = (int(np.max(c, initial=0)) for c in (ca, cb))
    if schedule == "coloration":
        return [ca, middle + cb, middle + both + ca, 2 * middle + both + cb]
    if schedule != "cardinal":
        raise ValueError(
            f'the schedule must be "cardinal", "coloration" or four lists, not {schedule!r}'
        )
    # The gates of a come between two halves of those of b, and a Z check uses a term of b
    # in the other half than an X check. So of two checks that share the two qubits of a
    # term of a and a term of b, the same one is first on both.
    half = (both + 1) // 2
    late = cb > half
    xb = np.where(late, middle + cb, cb)
    zb = np.where(late, cb - half, half + middle + cb)
    return [half + ca, xb, half + ca, zb]


def _same_group(*matrices: Any) -> tuple[Group, list[list[list[Sum]]]]:
    """The group of the entries, and the matrices with sums in all places."""
    matrices = tuple(_nested(m) for m in matrices)
    entries = [s for m in matrices for row in m for s in row]
    group = next((s.group for s in entries if isinstance(s, Sum)), None)
    if group is None:
        raise ValueError(
            "no entry is a sum of group elements: for matrices of 0 and 1 use hypergraph_product"
        )
    return group, [[[group(s) for s in row] for row in m] for m in matrices]


def _nested(matrix: Any) -> list[list[Any]]:
    if isinstance(matrix, Sum):
        return [[matrix]]
    lists = (list, tuple, np.ndarray)
    rows = list(matrix) if isinstance(matrix, lists) else []
    rows = [[row] if isinstance(row, Sum) else row for row in rows]
    if (
        not rows
        or not all(isinstance(row, lists) and len(row) for row in rows)
        or len({len(row) for row in rows}) > 1
    ):
        raise ValueError(
            "a and b must be sums of group elements, or matrices of them: lists of rows of the "
            "same length"
        )
    return rows


# Reading and checking the input


def css_code(code: Any, user: str) -> CheckMatrices:
    """The code, if it is one: a TypeError says who needs it."""
    if not isinstance(code, CheckMatrices):
        raise TypeError(
            f"{user} needs a CSS code, such as codes.surface_code(3), not {type(code).__name__}"
        )
    return code


def is_permutation(numbers: Matrix, n: int) -> bool:
    """Whether an array has each of the numbers 0 to n - 1 once."""
    return (
        numbers.shape == (n,)
        and numbers.dtype.kind in "iu"
        and np.array_equal(np.sort(numbers), np.arange(n))
    )


def _array(given: Any) -> Matrix:
    """An array of what was given, without entries if this is no table of numbers."""
    try:
        return given.toarray() if issparse(given) else np.asarray(given)
    except ValueError:  # lists of different lengths
        return np.zeros(0)


def _matrix(name: str, h: Any) -> NDArray[np.bool_]:
    h = _array(h)
    if h.ndim != 2 or h.dtype.kind not in "biuf" or not np.isin(h, (0, 1)).all():
        raise ValueError(
            f"{name} must be a matrix of 0 and 1, with a row for every check and a column for "
            "every data qubit"
        )
    return h.astype(bool)


def _checked(hx: Any, hz: Any) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The two matrices as arrays of bools, if they define a CSS code that a circuit can measure."""
    hx, hz = _commuting(hx, hz)
    for kind, h in ("X", hx), ("Z", hz):
        empty = np.flatnonzero(~h.any(axis=1))
        if len(empty):
            raise ValueError(f"{kind} check {empty[0]} acts on no qubit")
    return hx, hz


def _commuting(hx: Any, hz: Any) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The same for any CSS code: products of classical codes can have checks without a qubit."""
    hx, hz = _matrix("hx", hx), _matrix("hz", hz)
    if hx.shape[1] != hz.shape[1]:
        raise ValueError(
            f"hx has {hx.shape[1]} columns and hz has {hz.shape[1]}, "
            "but both need one for every data qubit"
        )
    if not len(hx) + len(hz):
        raise ValueError("this code has no checks")
    odd = _first_odd(csr_array(hx).astype(int) @ csr_array(hz).astype(int).T)
    if odd:
        raise ValueError(
            "X check {} and Z check {} do not commute: ".format(*odd)
            + "they share an odd number of qubits"
        )
    return hx, hz


def _first_odd(numbers: csr_array) -> tuple[int, int] | None:
    """The row and the column of the first odd number."""
    numbers.data %= 2
    row, column = numbers.nonzero()
    return min(zip(row.tolist(), column.tolist()), default=None)


PLAIN = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-", " ·*")


def _terms(polynomial: str, l: int, m: int) -> list[tuple[int, int]]:
    """The powers of x modulo l and of y modulo m in every term, such as x^3, x³, x·y or 1."""
    if not isinstance(polynomial, str):
        raise ValueError(
            f"write a and b as polynomials such as 'x^3 + y + y^2', not {polynomial!r}"
        )
    terms = []
    for term in polynomial.translate(PLAIN).split("+"):
        if not re.fullmatch(r"1|([xy](\^?-?\d+)?)+", term):
            raise ValueError(
                f"cannot read the term {term!r} of {polynomial!r}: "
                "write a polynomial such as x^3 + y + y^2"
            )
        powers = {"x": 0, "y": 0}
        for variable, power in re.findall(r"([xy])\^?(-?\d+)?", term):
            powers[variable] += int(power or 1)
        terms.append((powers["x"] % l, powers["y"] % m))
    if len(set(terms)) < len(terms):
        raise ValueError(f"two terms of {polynomial!r} are the same shift, and cancel")
    return terms


# Schedules


def _x_then_z(hx: NDArray[np.bool_], hz: NDArray[np.bool_]) -> Matrix:
    """The shortest time steps for all X checks, and then for all Z checks."""
    x, z = _colours(hx), _colours(hz)
    return np.vstack([x, np.where(hz, z + x.max(initial=0), 0)])


def _colours(h: NDArray[np.bool_]) -> Matrix:
    """Numbers 1, 2, ... for the ones of a matrix, different in every row and column."""
    result = np.zeros(h.shape, np.int32)
    result[h] = _edge_colours(np.argwhere(h).tolist())
    return result


def _edge_colours(edges: Sequence[Sequence[int]]) -> list[int]:
    """Numbers 1, 2, ... for pairs (row, column), different in every row and column.

    The same pair may appear more than once. There are as few colours as possible: the
    largest number of pairs in a row or column (König's theorem). A new pair gets the
    colour a that is free in its row. If its column has a, but b is free there, a and b are
    exchanged along the chain of pairs with a, b, a, ... that begins in the column. The
    chain comes to other rows only with a, so it never comes to the row of the new pair.
    """
    at: dict[tuple[int, int], dict[int, int]] = {}  # (0, row) or (1, column): colour -> edge
    colours: list[int] = []
    for new, (row, column) in enumerate(edges):
        ends = at.setdefault((0, row), {}), at.setdefault((1, column), {})
        a = next(c for c in count(1) if c not in ends[0])
        b = next(c for c in count(1) if c not in ends[1])
        chain, side, place, colour = [], 1, column, a
        while colour in at[side, place]:
            chain.append(at[side, place][colour])
            side, place = 1 - side, edges[chain[-1]][1 - side]
            colour = a + b - colour
        for edge in chain:
            for end in enumerate(edges[edge]):
                del at[end][colours[edge]]
        for edge in chain:
            colours[edge] = a + b - colours[edge]
            for end in enumerate(edges[edge]):
                at[end][colours[edge]] = edge
        colours.append(a)
        for mine in ends:
            mine[a] = new
    return colours


def _time_steps(hx: NDArray[np.bool_], hz: NDArray[np.bool_], schedule: Any) -> Schedule:
    """The two matrices of a schedule, if they have a time step at every gate."""
    if not isinstance(schedule, (tuple, list)) or len(schedule) != 2:
        raise ValueError(
            f"a schedule consists of two matrices, for hx and for hz, not {schedule!r}"
        )
    x, z = (_steps(name, h, steps) for name, h, steps in zip(("hx", "hz"), (hx, hz), schedule))
    return x, z


def _steps(name: str, h: NDArray[np.bool_], given: Any) -> Matrix:
    steps = _array(given)
    if (
        steps.shape != h.shape
        or steps.dtype.kind not in "iu"
        or (steps < 0).any()
        or ((steps > 0) != h).any()
    ):
        raise ValueError(
            f"the schedule needs a time step 1, 2, ... at every 1 of {name}, and 0 elsewhere"
        )
    return steps.astype(np.int32)


def _proven(hx: NDArray[np.bool_], hz: NDArray[np.bool_], schedule: Schedule) -> Matrix:
    """The time steps of a schedule, X checks first, after the proof that it is right."""
    x, z = _time_steps(hx, hz, schedule)
    steps = np.vstack([x, z])
    depth = int(steps.max())
    for what, table in ("X check", x), ("Z check", z), ("qubit", steps.T):
        used = np.nonzero(table)[0] * (depth + 1) + table[table > 0]  # (row, step)
        used.sort()
        twice = used[1:][used[1:] == used[:-1]]
        if len(twice):
            i = twice[0] // (depth + 1)
            raise ValueError(f"{what} {i} has two gates in the same time step")
    x_first = sum(  # the number of qubits on which the X check goes before the Z check
        csr_array((x == t).astype(int)) @ csr_array((z > t).astype(int)).T
        for t in np.unique(x[x > 0]).tolist() or [1]
    )
    odd = _first_odd(x_first)
    if odd:
        raise ValueError(
            "the schedule makes the outcomes of X check {} and Z check {} random: ".format(*odd)
            + "each goes first on an odd number of the qubits that they share"
        )
    return steps


# Linear algebra modulo 2. A vector is an integer, and its bits are the entries.


def _integers(h: Matrix) -> list[int]:
    packed = np.packbits(h, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def _binary(vectors: list[int], n: int) -> Matrix:
    size = (n + 7) // 8
    data = b"".join(v.to_bytes(size, "little") for v in vectors)
    packed = np.frombuffer(data, np.uint8).reshape(-1, size)
    return np.unpackbits(packed, axis=1, count=n, bitorder="little")


def _kernel(h: Matrix) -> list[int]:
    """A basis of the vectors v with h v = 0: the sets of columns whose sum is zero."""
    return relations(_integers(h.T))


def _beyond(span: list[int], vectors: list[int]) -> list[int]:
    """The vectors that are no sum of vectors of the span and of those before them."""
    known = Span(span)
    return [v for v in vectors if known.add(v)]
