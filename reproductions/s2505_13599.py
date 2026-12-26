"""Decoding across transversal Clifford gates in the surface code (Serra-Peralta, Shaw, Terhal
2026).

One or two blocks of the surface code that is not rotated. The same transversal gate comes d + 1
times, with one round of checks after each. After a gate, an error makes three or more detectors
fire, on both sides of the gate, so matching cannot use all of them. The decoder of the paper
("logical observable matching") decodes every observable alone. It keeps only those detectors near
which a single error can flip this observable without another trace, and matching works on what is
left.
"""

from collections import Counter

import numpy as np
import pymatching
import stim
from compare import Item, Study
from s2604_21472 import on_grid

from scalerqec import Program, SI1000NoiseModel

WAY = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
ORDER = {"X": "NWES", "Z": "NEWS"}


class ObservableMatching:
    """The decoder. A detector has the coordinates (block, kind of the check, round, ...).

    Two errors may flip the same detectors, and only one of them the observable. PyMatching joins
    them to one edge and believes the first one, which is that without the observable in the order
    of Stim. So did the paper. With ``likelier`` it is the more probable one.
    """

    def __init__(self, dem, likelier=False):
        self.dem, self.likelier = dem, likelier
        groups = {d: tuple(at[:3]) for d, at in dem.get_detector_coordinates().items()}
        errors = []
        for e in dem.flattened():
            # if Stim has divided it into parts, a detector may be there twice, and is not flipped
            # then
            if e.type == "error":
                found, flips = (
                    Counter(t.val for t in e.targets_copy() if t.is_relative_detector_id()),
                    Counter(t.val for t in e.targets_copy() if t.is_logical_observable_id()),
                )
                errors.append(
                    (
                        e.args_copy()[0],
                        [d for d in found if found[d] % 2],
                        {k for k in flips if flips[k] % 2},
                    )
                )
        self.num_observables, self.parts = dem.num_observables, []
        for k in range(dem.num_observables):
            near = {
                groups[found[0]] for _, found, flips in errors if len(found) == 1 and k in flips
            }
            mine = [d for d in range(dem.num_detectors) if groups[d] in near]
            number = {d: i for i, d in enumerate(mine)}
            merged = {}
            for p, found, flips in errors:
                key = tuple(number[d] for d in found if d in number), k in flips
                if 0 < len(key[0]) <= 2:  # errors with more detectors are left out
                    before = merged.get(key, 0.0)
                    merged[key] = before + p - 2 * before * p
            matching = pymatching.Matching()
            matching.set_boundary_nodes({len(mine)})
            for (found, flip), p in sorted(
                merged.items(), key=lambda item: -item[1] if self.likelier else item[0][1]
            ):
                a, b = found if len(found) == 2 else (found[0], len(mine))
                matching.add_edge(
                    a,
                    b,
                    fault_ids={0} if flip else set(),
                    weight=np.log((1 - p) / p),
                    error_probability=p,
                    merge_strategy="independent",
                )
            matching.ensure_num_fault_ids(1)
            self.parts.append((mine, matching))

    def __reduce__(self):  # for other processes
        return ObservableMatching, (self.dem, self.likelier)

    def decode_batch(self, shots):
        shots = np.asarray(shots, np.uint8)
        guess = np.zeros((len(shots), self.num_observables), np.uint8)
        for k, (mine, matching) in enumerate(self.parts):
            padded = np.pad(shots[:, mine], ((0, 0), (0, 1)))  # and the boundary
            guess[:, k] = matching.decode_batch(padded)[:, 0]
        return guess


def grid(d):
    """The data qubits, the checks and the code."""
    places = [(x, y) for x in range(2 * d - 1) for y in range(2 * d - 1)]
    data = [q for q in places if sum(q) % 2 == 0]
    checks = [("XZ"[x % 2], x, y) for x, y in places if (x + y) % 2]
    checks.sort(key=lambda check: check[0])
    return (
        data,
        checks,
        on_grid(data, checks, {kind: [WAY[w] for w in order] for kind, order in ORDER.items()}),
    )


def pairs(gate, step):
    """Control and target of the gate number `step`."""
    return (1, 0) if gate == "CNOT-alternating" and step % 2 else (0, 1)


def phenomenological(gate, basis, d, p):
    """Every data qubit is depolarized before every gate and every round, and every outcome is wrong
    with 2 p (1 - p).
    """
    data, checks, code = grid(d)
    mirror = [data.index((y, x)) for x, y in data]
    program = Program(common_readout="two steps")
    blocks = [
        program.block(code, "0" if basis == "Z" else "+") for _ in range(2 if "CNOT" in gate else 1)
    ]
    program.idle(1)
    for step in range(d + 1):
        if gate == "I":
            program.apply("I " + " ".join(map(str, range(code.n))), blocks[0])
        elif gate == "S":
            program.s(blocks[0], mirror)
        elif gate == "H":
            swaps = " ".join(f"{i} {j}" for i, j in enumerate(mirror) if i < j)
            program.apply(f"H {' '.join(map(str, range(code.n)))}\nSWAP {swaps}", blocks[0])
        else:
            control, target = pairs(gate, step)
            program.cx(blocks[control], blocks[target])
        program.idle(1)
    for block in blocks:
        program.measure(block, basis)
    mine = sorted({int(q) for block in blocks for q in block.qubits})
    block_of = {
        q: i
        for i, block in enumerate(blocks)
        for q in range(min(block.qubits), min(block.qubits) + len(data) + len(checks))
    }
    channel = f"DEPOLARIZE1({p}) {' '.join(map(str, mine))}"
    noisy, before, t, layers = [], False, 0, str(program.circuit().flattened()).split("TICK\n")
    for layer in layers:
        start = any(
            line.startswith("R")
            and int(line.split()[1]) not in mine
            or line.startswith("R")
            and int(line.split()[-1]) not in mine
            for line in layer.splitlines()
        )
        acts = [
            line
            for line in layer.splitlines()
            if line.split()[0] in ("I", "S", "H", "CZ", "SWAP")
            or line.startswith("CX")
            and {*map(int, line.split()[1:])} <= {*mine}
        ]
        if acts and not before:
            noisy.append(channel)
        for line in layer.splitlines():
            if line[0] == "M":
                line = line.replace(" ", f"({2 * p * (1 - p)}) ", 1)
            if line.startswith("DETECTOR"):
                a, t, kind = (
                    int(float(x)) for x in line[line.index("(") + 1 : line.index(")")].split(",")
                )
                line = f"DETECTOR({block_of[a]}, {kind}, {t}, {a})" + line[line.index(")") + 1 :]
            noisy.append(line)
        if start:
            noisy.append(channel)
        noisy.append("TICK")
        before = bool(acts)
    return stim.Circuit("\n".join(noisy))


def layers(gate, basis, d, p):
    """The circuit that the paper runs, with CZ gates and layers of one-qubit gates, as in a chip.

    The noise is SI1000.
    """
    data, checks, _ = grid(d)
    blocks = range(2 if "CNOT" in gate else 1)
    number = {
        q: i
        for i, q in enumerate(
            (b, *q) for b in blocks for q in [*data, *(check[1:] for check in checks)]
        )
    }
    lines, records = [], 0

    def layer(*operations):
        for name, places in operations:
            if places:
                lines.append(f"{name} " + " ".join(str(number[q]) for q in places))
        lines.append("TICK")

    def mirrored(q):
        return q[0], q[2], q[1]

    all_data, ancillas = (
        [(b, *q) for b in blocks for q in data],
        [(b, *check[1:]) for b in blocks for check in checks],
    )
    kinds = {(b, x, y): kind for b in blocks for kind, x, y in checks}
    beside = [
        (a, step, (a[0], a[1] + WAY[w][0], a[2] + WAY[w][1]))
        for a in ancillas
        for step, w in enumerate(ORDER[kinds[a]])
    ]
    beside = [(a, step, q) for a, step, q in beside if q in number]
    first = [*ancillas, *sorted({q for a, step, q in beside if kinds[a] == "X" and step in (0, 3)})]

    def entangle(step):
        layer(("CZ", [x for a, when, q in beside if when == step for x in (a, q)]))

    def one_round():
        nonlocal records
        layer(("R", ancillas))
        layer(("H", first))
        entangle(0)
        layer(("H", all_data))
        entangle(1)
        entangle(2)
        layer(("H", all_data))
        entangle(3)
        layer(("H", first))
        layer(("M", ancillas))
        records += len(ancillas)
        return {a: {records - len(ancillas) + i} for i, a in enumerate(ancillas)}

    def detector(a, t, outcomes):
        lines.append(
            f"DETECTOR({a[0]}, {'XZ'.index(kinds[a])}, {t}, {a[1]}, {a[2]}) "
            + " ".join(f"rec[{r - records}]" for r in sorted(outcomes))
        )

    layer(("R", all_data))
    layer()
    if basis == "X":
        layer(("H", all_data))
    now = one_round()
    for a in ancillas:
        if kinds[a] == basis:
            detector(a, 0, now[a])
    for t in range(1, d + 2):
        control, target = pairs(gate, t - 1)
        if gate == "I":
            layer()
        elif gate == "S":
            diagonal = [[q for q in all_data if q[1] == q[2] and q[1] % 2 == odd] for odd in (0, 1)]
            layer(
                ("S", diagonal[0]),
                ("S_DAG", diagonal[1]),
                ("CZ", [x for q in all_data if q[1] < q[2] for x in (q, mirrored(q))]),
            )
        elif gate == "H":
            layer(("H", all_data))
            layer(("SWAP", [x for q in all_data if q[1] < q[2] for x in (q, mirrored(q))]))
        else:
            mine = [q for q in all_data if q[0] == target]
            layer(("H", mine))
            layer(("CZ", [x for q in mine for x in ((control, *q[1:]), q)]))
            layer(("H", mine))
        before, now = now, one_round()
        # the outcome before the gate, and those of the checks that the gate makes of this one
        for a in ancillas:
            after = [a]
            if gate == "H":
                after = [mirrored(a)]
            elif gate == "S" and kinds[a] == "X":
                after = [a, mirrored(a)]
            elif "CNOT" in gate and (kinds[a], a[0]) in (("X", control), ("Z", target)):
                after = [a, (1 - a[0], *a[1:])]
            detector(a, t, before[a].union(*(now[x] for x in after)))
    if basis == "X":
        layer(("H", all_data))
    layer(("M", all_data))
    records += len(all_data)
    last = {q: records - len(all_data) + i for i, q in enumerate(all_data)}
    for a in ancillas:
        if kinds[a] == basis:
            detector(a, d + 2, now[a] | {last[q] for x, _, q in beside if x == a})
    for b in blocks:
        lines.append(
            f"OBSERVABLE_INCLUDE({b}) "
            + " ".join(
                f"rec[{last[(b, 0, i) if basis == 'Z' else (b, i, 0)] - records}]"
                for i in range(0, 2 * d, 2)
            )
        )
    return SI1000NoiseModel(p).apply(stim.Circuit("\n".join(lines)))


study = Study(
    paper="2505.13599",
    title="Decoding across Transversal Clifford Gates in the Surface Code",
    authors="M. Serra-Peralta, M. H. Shaw, B. M. Terhal",
    journal="PRX Quantum 7, 010335 (2026)",
    items=[
        Item(
            "Repeated transversal gates, phenomenological noise",
            build=phenomenological,
            decoder=ObservableMatching,
        ),
        Item("Repeated transversal gates, SI1000", build=layers, decoder=ObservableMatching),
    ],
)
