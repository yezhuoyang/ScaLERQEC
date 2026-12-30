"""Cleaner magic states with hook injection (Gidney 2023).

A magic state enters a small rotated code through one gate on one ancilla in the middle of the first
round of checks. Shots with any detection event in the first rounds are thrown away. Then the code
grows to distance 15 and idles for 15 rounds. The simulation has the states |+> and |i> in place of
magic states, because these need no gates but Clifford gates.

The noise is SI1000 with depolarization after a measurement. The author has decoded with a
correlated matching that is not public. Here it is that of PyMatching.
"""

import stim
from compare import Item, Ours, Study

from scalerqec import SI1000NoiseModel, logical_error_rate

# from a check to its data qubits, in half units
FIRST = {"X": [(1, -1), (-1, -1), (1, 1), (-1, 1)], "Z": [(1, -1), (1, 1), (-1, -1), (-1, 1)]}
LATER = {"X": [(-1, 1), (1, 1), (-1, -1), (1, -1)], "Z": [(-1, 1), (-1, -1), (1, 1), (1, -1)]}


def patch(d):
    """The checks of a code of distance d, as place: kind.

    Data qubits are at even places from 0 to 2 d - 2.
    """
    checks = {}
    for x in range(-1, 2 * d, 2):
        for y in range(-1, 2 * d, 2):
            kind = "XZ"[(x + y) // 2 % 2]
            if (0 < x < 2 * d - 1 or kind == "Z") and (0 < y < 2 * d - 1 or kind == "X"):
                checks[x, y] = kind
    return checks


def data(d):
    return [(x, y) for x in range(0, 2 * d, 2) for y in range(0, 2 * d, 2)]


def start(x, y):
    """In which basis a data qubit is prepared: X on one side of the diagonal, Z on the other side."""
    return "X" if x <= y or (x, y) == (2, 0) else "Z"


def around(place, inside):
    return [q for a in (-1, 1) for b in (-1, 1) if (q := (place[0] + a, place[1] + b)) in inside]


def with_cz(circuit, ancilla=None):
    """CZ and H in place of CNOT gates.

    A round has six steps: reset, four layers of gates, measurement. A gate H that has a choice does
    not go between the second and the third layer, so that a round needs no time step for it.
    `codes.with_cz` works for any circuit, but it has such a step.

    Args:
        ancilla: This one gets the gate S after the second layer of the first round. It is the
            target of CNOT gates there, so S becomes SQRT_X.
    """
    # which qubits have a gate H between them and R, M or CZ
    turned = {"R": [0], "RX": [1], "M": [0], "MX": [1], "CX": [0, 1]}
    steps, gates, last = [[]], {}, {}
    for op in circuit:
        if op.name == "TICK":
            steps.append([])
        else:
            steps[-1].append(op)
    for i, step in enumerate(steps):
        frames = {
            t.value: turned[op.name][k % len(turned[op.name])]
            for op in step
            if op.name in turned
            for k, t in enumerate(op.targets_copy())
        }
        if i % 6 == 5:  # at the end of a round, no gate H is left open
            frames = dict.fromkeys(last, 0) | frames
        for q, frame in frames.items():
            if i % 6 and last[q][1] != frame:
                gates.setdefault(max(k for k in range(last[q][0], i) if k % 6 != 2), []).append(q)
            last[q] = i, frame * (i % 6 < 5)
    result = stim.Circuit()
    for i, step in enumerate(steps):
        for op in step:
            if op.name in turned:
                result.append("CZ" if op.name == "CX" else op.name[0], op.targets_copy())
            else:
                result.append(op)
        if i < len(steps) - 1:
            result.append("TICK")
        if i in gates:
            result.append("H", sorted(gates[i]))
            result.append("TICK")
        if i == 2 and ancilla is not None:
            result.append("SQRT_X", ancilla)
            result.append("TICK")
    return result


def hook(state, end, small, checked, d, p, grown=False):
    """The injection of a state at distance `small`.

    Args:
        state: "+" or "i".
        end: "measured": all data qubits are measured in the X basis. "perfect": all checks and the
            logical operator are measured without noise.
        checked: The number of rounds in which no detection event may happen.
        grown: The code has distance d from the start.

    Returns:
        The circuit, and the numbers of the detectors that throw a shot away.
    """
    number, times, last, old, total = {}, [], {}, set(), 0
    c = stim.Circuit()

    def qubits(places):
        return [number.setdefault(q, len(number)) for q in places]

    def product(letter, places):
        return stim.PauliString("*".join(f"{letter}{i}" for i in qubits(places)))

    def compare(q, outcomes, t):
        c.append("DETECTOR", [stim.target_rec(i - total) for i in outcomes], (*q, t))
        times.append((*q, t))

    for t, size in enumerate([d if grown else small] * checked + [d] * 15):
        checks, inside = patch(size), data(size)
        for basis in "XZ":
            c.append(
                "R" + basis,
                qubits(
                    [q for q in checks if checks[q] == basis]
                    + [q for q in inside if q not in old and start(*q) == basis]
                ),
            )
        for step in range(4):
            c.append("TICK")
            for (x, y), kind in checks.items():
                a, b = (LATER if t else FIRST)[kind][step]
                # the checks on the diagonal have these two gates in the other order
                if t == 0 and kind == "Z" and x == y and step in (1, 2):
                    a, b = -a, -b
                q = x + a, y + b
                # this gate would do nothing
                if q in inside and not (t == 0 and step == 0 and start(*q) == kind):
                    c.append("CX", qubits([(x, y), q] if kind == "X" else [q, (x, y)]))
        c.append("TICK")
        order = sorted(checks, key=checks.get)
        for basis in "XZ":
            c.append("M" + basis, qubits(q for q in order if checks[q] == basis))
        now, total = {q: total + i for i, q in enumerate(order)}, total + len(order)
        for q in order:
            fresh = [x for x in around(q, inside) if x not in old]
            # otherwise this outcome is random
            if all(start(*x) == checks[q] for x in fresh) and (
                q in last or fresh == around(q, inside)
            ):
                compare(q, [now[q], *([last[q]] if q in last else [])], t)
        last, old = now, {*inside}
        if t < checked + 14 or end == "perfect":
            c.append("TICK")
    row, column = [(x, 0) for x in range(0, 2 * d, 2)], [(0, y) for y in range(0, 2 * d, 2)]
    if end == "measured":
        c.append("MX", qubits(inside))
        place, total = {q: total + i for i, q in enumerate(inside)}, total + len(inside)
        for q in (q for q in order if checks[q] == "X"):
            compare(q, [now[q], *(place[x] for x in around(q, inside))], t + 1)
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(place[q] - total) for q in column], 0)
    else:
        products = [product(checks[q], around(q, inside)) for q in order]
        logical = product("X", column)
        if state == "i":
            logical *= 1j * product("Z", row)  # Y = i X Z
        for x in [*products, logical]:
            c.append(stim.CircuitInstruction("MPP", stim.target_combined_paulis(x), tag="ideal"))
        total += len(order) + 1
        for i, q in enumerate(order):
            compare(q, [now[q], total - 1 - len(order) + i], t + 1)
        c.append("OBSERVABLE_INCLUDE", stim.target_rec(-1), 0)
    c = SI1000NoiseModel(p, p_after_meas=p).apply(
        with_cz(c, number[1, 1] if state == "i" else None)
    )
    return c, [i for i, (x, y, t) in enumerate(times) if t < checked and max(x, y) < 2 * small]


def counted(state, end, small, checked, p, grown=False):
    return hook(state, end, small, checked, 15, p, grown)[0]


def error(state, end, small, checked, p, grown=False, rel_err=0.03, seconds=60, workers=1, seed=0):
    circuit, discard = hook(state, end, small, checked, 15, p, grown)
    answer = logical_error_rate(
        circuit,
        decoder="correlated",
        postselect=discard,
        rel_err=rel_err,
        seconds=seconds,
        workers=workers,
        seed=seed,
    )
    return Ours(answer.ler, answer.low, answer.high, answer.method)


def kept(state, end, small, checked, p, grown=False, seed=0, **_):
    circuit, discard = hook(state, end, small, checked, 15, p, grown)
    sampler, shots = circuit.compile_detector_sampler(seed=seed), 20_000
    n = sum(int((~sampler.sample(shots)[:, discard].any(axis=1)).sum()) for _ in range(20))
    share = n / (20 * shots)
    margin = 1.96 * (share * (1 - share) / (20 * shots)) ** 0.5
    return Ours(share, share - margin, share + margin, "monte_carlo")


study = Study(
    paper="2302.12292",
    title="Cleaner magic states with hook injection",
    authors="C. Gidney",
    journal="arXiv (2023)",
    drawn=("The injection at d = 5", lambda: hook("+", "measured", 5, 2, 5, 0.001)[0]),
    items=[
        Item(
            "Error rate of an injected state",
            says="ℙ[fail | kept]",
            measure=error,
            counted=counted,
            tolerance=0.15,
            why="The correlated matching of the author is not public. That of PyMatching is another "
            "version of the same idea, and such decoders differ by about 10 %.",
        ),
        Item("Share of the shots that are kept", says="ℙ[kept]", measure=kept, counted=counted),
    ],
)
