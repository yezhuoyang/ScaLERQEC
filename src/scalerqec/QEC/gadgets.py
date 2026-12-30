"""A round of checks, made of gadgets: circuits that measure one check each, with one ancilla or
with several.

A gadget for a check of weight w is a circuit on the data qubits 0 ... w - 1 and on the ancillas w,
w + 1, ... It is used only after a proof (`proven`): the stabilizer flows of Stim, which decide what
a circuit of Clifford gates and measurements does, must say that

* the product X0*X1*... of the check is the sum of some outcomes,
* every operator that commutes with it stays as it is, up to a sign that outcomes tell.

The proof finds these outcomes. It also finds the sums of outcomes that are certain whatever the
data qubits do. These are the flags. If a sign depends on an outcome, then this outcome says that a
Pauli operator has hit the data qubits, a `frame`. Nobody has to undo it: detectors and observables
contain this outcome.

`placed` gives all gates their time steps. A gate happens as early as its qubits are free, and what
prepares an ancilla as late as possible. At every data qubit the checks take turns as in the
schedule of the code, and this alone decides whether the checks disturb each other: in a round, and
from one round to the next. So rounds may overlap in time. `Cycle` writes the steps.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, NamedTuple

import numpy as np
import stim
from numpy.typing import NDArray

from .._drawn import Drawn
from ..sampling import clifford_circuit, closed
from .tracking import BITS, Span, clash, operator_on

Matrix = NDArray[Any]
# its turn, the number of its gadget, its name, its qubits, and whether some of them are data qubits
Operation = tuple[int, int, str, list[int], bool]
# as in a time step: gates, measurements in this order, resets
PAIRS, MEASURED = ("MXX", "MYY", "MZZ"), ("MRX", "MRY", "MR", "MX", "MY", "M")
# What a gate becomes if X and Z change places everywhere, up to signs. CX stays CX, with its qubits
# exchanged.
MIRROR = {
    "H": "H",
    "Y": "Y",
    "I": "I",
    "X": "Z",
    "S": "SQRT_X",
    "S_DAG": "SQRT_X_DAG",
    "SQRT_Y": "SQRT_Y_DAG",
    "H_XY": "H_YZ",
    "CZ": "XCX",
    "XCY": "CY",
    "YCX": "YCZ",
    "YCY": "YCY",
}
MIRROR |= {
    "SWAP": "SWAP",
    "R": "RX",
    "RY": "RY",
    "M": "MX",
    "MY": "MY",
    "MR": "MRX",
    "MRY": "MRY",
    "MXX": "MZZ",
    "MYY": "MYY",
}
MIRROR |= {b: a for a, b in MIRROR.items()} | {"CX": "CX", "XCZ": "CX"}


class Gadget(NamedTuple):
    """A circuit that was proved to measure a check.

    Its data qubits are 0 ... `weight` - 1, and its ancillas follow.

    Attributes:
        steps: The operations, each with its qubits.
        ancillas: The number of ancillas.
        reads: For every product that it measures, the outcomes whose sum is its value.
        flags: Sums of outcomes that are certain, whatever the state of the data qubits is.
        frames: Outcomes, each with the Pauli operator that has hit the data qubits if it is 1: two
            bits for every qubit, as in `tracking`.
    """

    steps: tuple[tuple[str, tuple[int, ...]], ...]
    ancillas: int
    reads: tuple[tuple[int, ...], ...]
    flags: tuple[tuple[int, ...], ...]
    frames: tuple[tuple[int, int], ...]


@cache
def proven(circuit: str, weight: int, kinds: str) -> Gadget:
    """The gadget, after the proof that it measures the product X0*X1*... or Z0*Z1*... of so many
    data qubits (`kinds` is "X" or "Z"), or both of them ("XZ"), and does nothing else but Pauli
    operators that outcomes tell.
    """
    checks = [_product(kind, range(weight)) for kind in kinds]
    name = "this is no gadget for " + " and ".join(checks)
    steps = []
    for op in clifford_circuit(circuit, "a scheme").flattened():
        gate = stim.gate_data(op.name)
        if op.name == "TICK":
            continue
        if (
            op.name in ("MPP", "SPP", "SPP_DAG", "MPAD")
            or op.gate_args_copy()
            or not (gate.is_unitary or gate.is_reset or gate.produces_measurements)
        ):
            raise ValueError(
                f"{name}: it contains {op}, but only gates, resets and measurements of one or two "
                "qubits can be in it, without noise and without detectors"
            )
        for group in op.target_groups():
            if not all(t.is_qubit_target and not t.is_inverted_result_target for t in group):
                raise ValueError(f"{name}: {op} acts on something else than a qubit")
            if sum(t.value < weight for t in group) > 1:
                raise ValueError(
                    f"{name}: {op} joins two data qubits, but every gate may touch only one of them"
                )
            steps.append((op.name, tuple(t.value for t in group)))
    text = "\n".join(f"{gate} {' '.join(map(str, places))}" for gate, places in steps)
    size = max(stim.Circuit(text).num_qubits, weight)
    whole = stim.Circuit(f"{text}\nI {size - 1}")
    outcomes, places = whole.num_measurements, 2 * size

    def number(pauli: stim.PauliString) -> int:
        xs, zs = pauli.to_numpy()
        return sum(1 << int(q) for q in np.flatnonzero(xs)) | sum(
            1 << size + int(q) for q in np.flatnonzero(zs)
        )

    # Outcomes at the lowest bits, so that `reduce` gets rid of all operators first, and leaves the
    # outcomes that tell the rest.
    known = Span()
    for flow in whole.flow_generators():
        records = sum(1 << r % outcomes for r in flow.measurements_copy())
        known.add(
            records
            | number(flow.output_copy()) << outcomes
            | number(flow.input_copy()) << outcomes + places
        )

    def told(before: str, after: str = "") -> int | None:
        """The outcomes whose sum tells what the operator `before` was, if it has become `after`.

        None: it has not.
        """
        rest = known.reduce(
            number(stim.PauliString(after)) << outcomes
            | number(stim.PauliString(before)) << outcomes + places
        )[0]
        return rest if rest < 1 << outcomes else None

    values = [told(check) for check in checks]
    for check, value in zip(checks, values):
        if value is None:
            raise ValueError(f"{name}: it does not measure {check}")
    frames = [0] * outcomes
    # all operators that commute with the checks are products of these
    for letter, other in ("XZ", "ZX"):
        together, sign = 2 if other in kinds else 1, 0
        for q in range(weight + 1 - together):
            operator = _product(letter, range(q, q + together))
            if (value := told(operator, operator)) is None:
                raise ValueError(f"{name}: it does not leave {operator} alone")
            # the signs of single qubits, if that of qubit 0 is no matter of outcomes
            sign = sign ^ value if together == 2 else value
            for i in _bits(sign):
                frames[i] |= BITS[other] << 2 * (q + together - 1)
    certain: list[int] = []  # independent sums, each with an outcome that no other one has
    for length in sorted(length for length in known.pivots if length <= outcomes):
        vector = known.pivots[length][0]
        for earlier in certain:
            # their highest outcomes are different, so this takes that of the other one away
            vector = min(vector, vector ^ earlier)
        certain.append(vector)
    return Gadget(
        tuple(steps),
        size - weight,
        tuple(_bits(value or 0) for value in values),
        tuple(map(_bits, certain)),
        tuple((i, x) for i, x in enumerate(frames) if x),
    )


def _product(kind: str, places: Iterable[int]) -> str:
    return "*".join(f"{kind}{q}" for q in places)


def _bits(number: int) -> tuple[int, ...]:
    return tuple(i for i in range(number.bit_length()) if number >> i & 1)


def mirrored(circuit: Any) -> str:
    """The gadget of a Z check from that of an X check, or the other way round: every gate with X
    and Z exchanged, up to signs.
    """
    lines = []
    for op in stim.Circuit(closed(str(circuit))).flattened():
        if op.name != "TICK":
            if op.name not in MIRROR:
                raise ValueError(
                    f"{op.name} has no mirror image here: give the gadgets for X and for Z checks, "
                    "as in Gadgets(x=..., z=...)"
                )
            targets = [
                str(t.value)
                for group in op.target_groups()
                for t in (reversed(group) if op.name == "CX" else group)
            ]
            lines.append(f"{MIRROR[op.name]} {' '.join(targets)}")
    return "\n".join(lines)


@dataclass(frozen=True)
class Gadgets(Drawn):
    """A way to measure the checks of a code, each with a gadget of its own.

    A function takes the weight w of a check, and returns a circuit as text (or a stim.Circuit) that
    measures the product of the data qubits 0 ... w - 1. All other qubits in it are ancillas, which
    it has to reset first. Data qubit 0 is the one whose turn is first in the schedule of the code,
    and so on. Time steps, detectors, Pauli corrections and the numbers of the qubits in the whole
    circuit are found.

    Attributes:
        x: The function for X checks, X0*X1*...
        z: That for Z checks. None: the mirror image of `x`, with X and Z exchanged.
        both: A function for gadgets that measure an X check and a Z check on the same qubits
            together.
        name: For messages.
    """

    x: Callable[[int], Any] | None = None
    z: Callable[[int], Any] | None = None
    both: Callable[[int], Any] | None = None
    name: str = "a scheme"

    def __post_init__(self) -> None:
        for function in self.x, self.z, self.both:
            if function is not None and not callable(function):
                raise TypeError(
                    "Gadgets takes functions that return the circuit for a check of weight w, not "
                    f"{function!r}"
                )

    def gadget(self, kinds: str, weight: int) -> Gadget:
        """The proven gadget for a check of this kind, "X" or "Z", or for two of them ("XZ")."""
        function = {"X": self.x, "Z": self.z or self.x, "XZ": self.both}[kinds]
        if function is None:
            raise ValueError(
                f"{self.name} measures an X and a Z check on the same qubits together, but not "
                "every check of this code has such a partner"
            )
        circuit = function(weight)
        if not isinstance(circuit, (str, stim.Circuit)):
            raise TypeError(
                f"{self.name} must return the circuit for a check of weight {weight}, as a "
                f"stim.Circuit or its text, not {circuit!r}"
            )
        return proven(
            mirrored(circuit) if kinds == "Z" and self.z is None else str(circuit), weight, kinds
        )


def bare(weight: int) -> str:
    """One ancilla, which is the control of a CNOT with every data qubit."""
    return f"RX {weight}\nCX {' '.join(f'{weight} {q}' for q in range(weight))}\nMX {weight}"


BARE = Gadgets(bare, name="standard")


class Round(NamedTuple):
    """One measurement of all checks of some qubits.

    Operation i is ``names[i]`` on the qubits ``targets[i]`` (-1: there is none) in the time step
    ``when[i]``.

    Attributes:
        depth: How many time steps the gates on data qubits take.
        last: The last one of these steps.
        checks: The operator of every check, as in `tracking`.
        reads: For every check the measurements whose outcomes sum to the value that it had before
            the round.
        flags: For every certain sum of outcomes: the check of its gadget, its number there, and the
            measurements.
        frames: Measurements, each with the Pauli operator that has hit the data qubits if its
            outcome is 1.
        ancillas: All ancillas.
    """

    names: Matrix
    when: Matrix
    targets: Matrix
    depth: int
    last: int
    checks: list[int]
    reads: list[list[int]]
    flags: list[tuple[int, int, list[int]]]
    frames: list[tuple[int, int]]
    ancillas: Matrix


def placed(
    steps: Matrix,
    is_x: Matrix,
    scheme: Gadgets,
    data: Matrix,
    ancillas: Matrix,
    more: Callable[[int], Matrix],
) -> Round:
    """A round of checks with this scheme.

    Args:
        steps: The schedule of the code: a row for every check, with the time step 1, 2, ... of its
            gate at every data qubit, and 0 elsewhere.
        is_x: For every check, whether it is an X check.
        data, ancillas: The numbers in the circuit of the data qubits, and of the first ancilla of
            every check.
        more: Gives so many other qubits, for the other ancillas.
    """
    parts: list[tuple[tuple[int, ...], str, Gadget, Matrix, list[int]]] = []
    reads: list[list[int]] = [[]] * len(steps)
    flags: list[tuple[int, int, list[int]]] = []
    frames: list[tuple[int, int, list[tuple[int, int]]]] = []
    groups = _groups(steps, is_x) if scheme.both else [(c,) for c in range(len(steps))]
    for checks in groups:
        row = steps[checks[0]]
        order = np.argsort(np.where(row > 0, row, np.iinfo(row.dtype).max), kind="stable")[
            : np.count_nonzero(row)
        ]
        kinds = "XZ" if len(checks) == 2 else "ZX"[int(is_x[checks[0]])]
        parts.append((checks, kinds, scheme.gadget(kinds, len(order)), order, row[order].tolist()))
    fresh = iter(
        more(sum(max(0, gadget.ancillas - len(checks)) for checks, _, gadget, *_ in parts)).tolist()
    )
    late = int(steps[is_x].max(initial=0))
    operations: list[Operation] = []
    together: list[bool] = []
    # for every check: its first and last turn at a data qubit
    begins, ends = steps.copy(), steps.copy()
    for number, (checks, kinds, gadget, order, turns) in enumerate(parts):
        weight, roots = len(order), [int(ancillas[c]) for c in checks]
        qubits = (
            data[order].tolist()
            + roots[: gadget.ancillas]
            + [next(fresh) for _ in range(gadget.ancillas - len(roots))]
        )
        measured: list[int] = []
        # for every qubit of the gadget: when its last operation has its turn
        due: dict[int, int] = {}
        touching = [
            {q for q in places if q >= weight} for _, places in gadget.steps if min(places) < weight
        ]
        # all data qubits meet the same ancilla, one after the other
        together.append(bool(set.intersection(*touching)))
        for name, places in gadget.steps:
            before, touches = (
                max(due.get(q, 0) for q in places),
                [(j, q) for j, q in enumerate(places) if q < weight],
            )
            turn = before
            for j, q in touches:
                turn = turns[q] + (late if kinds == "XZ" and _letter(name, j) == "Z" else 0)
                if turn < before:
                    raise ValueError(
                        f"the gadget of {scheme.name} for weight {weight} comes to data qubit {q} "
                        "after others whose turn is later in the schedule: number them in the "
                        "order in which an ancilla meets them"
                    )
            due |= dict.fromkeys(places, turn)
            if stim.gate_data(name).produces_measurements:
                measured.append(len(operations))
            operations.append((turn, number, name, [qubits[q] for q in places], bool(touches)))
        for check, outcomes in zip(checks, gadget.reads):
            reads[check] = [measured[i] for i in outcomes]
        flags += [
            (checks[0], j, [measured[i] for i in outcomes])
            for j, outcomes in enumerate(gadget.flags)
        ]
        frames += [
            (
                measured[i],
                checks[0],
                [(order[q], operator >> 2 * q & 3) for q in range(weight) if operator >> 2 * q & 3],
            )
            for i, operator in gadget.frames
        ]
        for check in checks[1:]:
            begins[check], ends[checks[0]] = (
                begins[check] + late * (row > 0),
                ends[check] + late * (row > 0),
            )
    names, targets, on_data = (
        np.array(column)
        for column in zip(
            *((name, [*qubits, -1][:2], touches) for _, _, name, qubits, touches in operations)
        )
    )
    when = np.array(_times(operations, together))
    # step 0 is for what comes before the round
    when += max(0, 1 - when[on_data | np.isin(names, [*PAIRS, *MEASURED])].min())
    first, last = 1 if all(together) else when[on_data].min(), when[on_data].max()
    return Round(
        names,
        when,
        targets,
        int(last - first) + 1,
        int(last),
        checks=[
            operator_on("ZX"[int(x)], data[np.flatnonzero(row)]) for x, row in zip(is_x, steps)
        ],
        reads=_before(reads, frames, is_x, begins, ends),
        flags=flags,
        frames=[
            (outcome, sum(letter << 2 * int(data[q]) for q, letter in hit))
            for outcome, _, hit in frames
        ],
        ancillas=np.concatenate([ancillas, np.setdiff1d(targets, [-1, *data, *ancillas])]),
    )


def _before(
    reads: list[list[int]],
    frames: list[tuple[int, int, list[tuple[int, int]]]],
    is_x: Matrix,
    begins: Matrix,
    ends: Matrix,
) -> list[list[int]]:
    """The outcomes that tell the values of the checks before the round.

    If the Pauli operator of another gadget has hit a check before its gates, then its own outcomes
    tell the value after that.
    """
    found = [{*outcomes} for outcomes in reads]
    for outcome, own, hit in frames:
        for check in np.flatnonzero(begins[:, [q for q, _ in hit]].any(axis=1)).tolist():
            # what it finds on its qubits
            letters = [letter for q, letter in hit if begins[check, q] > ends[own, q]]
            if sum(letter != BITS["ZX"[int(is_x[check])]] for letter in letters) % 2:
                found[check] ^= {outcome}
    return [sorted(outcomes) for outcomes in found]


def _groups(steps: Matrix, is_x: Matrix) -> list[tuple[int, ...]]:
    """Pairs of an X and a Z check on the same qubits, and the checks that have no such partner."""
    waiting: dict[bytes, list[int]] = {}
    for c in np.flatnonzero(~is_x).tolist():
        waiting.setdefault((steps[c] > 0).tobytes(), []).append(c)
    pairs: list[tuple[int, ...]] = [
        (c, waiting[key].pop(0)) if waiting.get(key := (steps[c] > 0).tobytes()) else (c,)
        for c in np.flatnonzero(is_x).tolist()
    ]
    return pairs + [(c,) for c in sorted(sum(waiting.values(), []))]


@cache
def _letter(name: str, place: int) -> str:
    """By which Pauli operator a gate acts on the qubit at this place: X for the target of a CNOT, Z
    for its control.
    """
    if name in PAIRS:
        return name[1]
    tableau = stim.gate_data(name).tableau
    for letter in "XZ" if tableau is not None and len(tableau) == 2 else "":
        alone = stim.PauliString(2)
        alone[place] = letter
        if tableau(alone) == alone:
            return letter
    raise ValueError(
        "in a gadget for an X and a Z check together, a gate must act on a data qubit by X or by "
        f"Z, as CX and CZ do, and not as {name} does"
    )


def _times(operations: list[Operation], together: list[bool]) -> list[int]:
    """A time step for every operation.

    They happen in the order of their turns: at every qubit, and in every gadget.
    """
    order = sorted(range(len(operations)), key=lambda i: (operations[i][:2], i))
    when = [0] * len(operations)
    free: dict[int, int] = {}
    for i in order:
        turn, number, _, qubits, touches = operations[i]
        # The gates of an ancilla that meets all data qubits are not earlier than in the schedule of
        # the code, which may have reasons for its order.
        when[i] = max(
            [free.get(q, 0) for q in qubits] + [turn if touches and together[number] else 0]
        )
        free |= dict.fromkeys(qubits, when[i] + 1)
    # What comes before a gate on a data qubit happens as late as possible, and what comes after all
    # of them as early as possible.
    following: dict[int, int] = {}
    fixed = set()
    for i in reversed(order):
        *_, qubits, touches = operations[i]
        if touches or any(q in following for q in qubits):
            fixed.add(i)
            when[i] = (
                when[i] if touches else min(following[q] for q in qubits if q in following) - 1
            )
            following |= dict.fromkeys(qubits, when[i])
    free = {}
    for i in order:
        qubits = operations[i][3]
        when[i] = when[i] if i in fixed else max(free.get(q, 0) for q in qubits)
        free |= dict.fromkeys(qubits, when[i] + 1)
    return when


class Cycle:
    """Rounds one after the other, as text for Stim.

    A round of a code can begin before the last one has ended.

    The steps `begins` ... `begins` + `length` - 1 are written for every round. They contain all its
    measurements, and what the next round needs before that. So all outcomes of a round are in its
    own steps, and always in the same order.

    Args:
        rounds: What is measured at the same time, on different qubits.
        common_readout: As for :func:`~scalerqec.QEC.ldpc.css_memory`.

    Attributes:
        size: The number of outcomes of a round.
        reads: For every check, where the outcomes are that sum to its value before the round,
            counted from the end of the round.
        leaves: The same for its value after the round.
        flags: For every certain sum of outcomes: the check, its number there, and where the
            outcomes are.
        frames: Where the outcomes are that say that a Pauli operator has hit the data qubits, and
            this operator.
    """

    def __init__(self, rounds: Sequence[Round], common_readout: bool | str) -> None:
        names, self.when = (
            np.concatenate([r.names for r in rounds]),
            np.concatenate([r.when for r in rounds]),
        )
        self.targets = np.concatenate([r.targets for r in rounds])
        self.order = [
            *dict.fromkeys(name for name in names.tolist() if name[0] not in "RM"),
            *PAIRS,
            *MEASURED,
            "RX",
            "RY",
            "R",
        ]
        self.names = np.array([self.order.index(name) for name in names.tolist()])
        measures = np.isin(names, [*PAIRS, *MEASURED])
        depth, last = max(r.depth for r in rounds), max(r.last for r in rounds)
        begin, end = self._borders()
        if common_readout:
            starts, ends = (
                np.isin(names, kind) & (self.when == border[self.targets[:, 0]])
                for kind, border in ((["R", "RX", "RY"], begin), (["M", "MX", "MY"], end))
            )
            self.when[~starts] += 1 - self.when[~starts].min()
            self.when[starts] = 0
            self.when[ends] = max(self.when[~ends].max(), last) + 1
            same = {
                (q, name[1:]) for (q, _), name in zip(self.targets[starts].tolist(), names[starts])
            } == {(q, name[1:]) for (q, _), name in zip(self.targets[ends].tolist(), names[ends])}
            # one instruction measures and resets only in the same basis
            self.length = int(self.when.max()) + (common_readout == "two steps" or not same)
        else:
            self.length = max(depth, int((end - begin).max()) + 1)
        first, latest = int(self.when[measures].min()), int(self.when[measures].max())
        self.length = max(self.length, latest - first + 1, (latest + 2) // 2)
        self.begins = max(min(2, first), latest + 1 - self.length)
        self.ends = max(int(self.when.max()), last + 1)
        numbers = np.flatnonzero(measures)
        place = np.empty(len(names), int)
        place[numbers[np.lexsort((numbers, self.names[numbers], self.when[numbers]))]] = np.arange(
            -len(numbers), 0
        )
        self.size = len(numbers)
        self.reads: list[list[int]] = []
        self.flags: list[tuple[int, int, list[int]]] = []
        self.frames: list[tuple[int, int]] = []
        shift = 0
        for r in rounds:
            self.flags += [
                (len(self.reads) + check, number, place[[shift + i for i in outcomes]].tolist())
                for check, number, outcomes in r.flags
            ]
            self.frames += [(int(place[shift + i]), operator) for i, operator in r.frames]
            self.reads += [place[[shift + i for i in outcomes]].tolist() for outcomes in r.reads]
            shift += len(r.names)
        self.leaves = [
            sorted({*outcomes} ^ {*self.turned(check)}) if self.frames else outcomes
            for check, outcomes in zip((x for r in rounds for x in r.checks), self.reads)
        ]

    def _borders(self) -> tuple[Matrix, Matrix]:
        """The first and the last step of every qubit."""
        begin = np.full(self.targets.max() + 1, self.when.max())
        end = np.zeros(len(begin), int)
        for targets in self.targets.T:
            some = targets >= 0
            np.minimum.at(begin, targets[some], self.when[some])
            np.maximum.at(end, targets[some], self.when[some])
        return np.minimum(begin, end), end

    def turned(self, operator: int) -> list[int]:
        """Where the outcomes of a round are whose sum says whether it has changed the sign of an
        operator that commutes with all checks.
        """
        return [place for place, hit in self.frames if clash(hit, operator)]

    def step(self, t: int, more: bool = False) -> list[str]:
        """Time step t of a round; ``more`` says that another round follows."""
        found: dict[str, list[int]] = {}
        for start in (0, self.length) if more else (0,):
            here = np.flatnonzero(self.when == t - start)
            for kind in np.unique(self.names[here]).tolist():
                found.setdefault(self.order[kind], []).extend(
                    q
                    for q in self.targets[here[self.names[here] == kind]].ravel().tolist()
                    if q >= 0
                )
        for letter in ("X", "Y", ""):  # measured and reset in the same step
            if both := {*found.get("M" + letter, ())} & {*found.get("R" + letter, ())}:
                found["MR" + letter] = [q for q in found["M" + letter] if q in both]
                for name in "M" + letter, "R" + letter:
                    found[name] = [q for q in found[name] if q not in both]
        return [
            f"{name} {' '.join(map(str, found[name]))}" for name in self.order if found.get(name)
        ]

    def begin(self) -> list[str]:
        """What is before the steps of the first round: the ancillas are prepared and have their
        first gates.
        """
        return [line for t in range(self.begins) for line in (*self.step(t), "TICK")]

    def again(self) -> list[str]:
        """A round that is followed by another one."""
        return [
            line
            for t in range(self.begins, self.begins + self.length)
            for line in (*self.step(t, True), "TICK")
        ]

    def end(self) -> list[str]:
        """The last round.

        Other qubits can be measured in its last time step, in which no data qubit has a gate.
        """
        return [
            line for t in range(self.begins, self.ends) for line in (*self.step(t), "TICK")
        ] + self.step(self.ends)
