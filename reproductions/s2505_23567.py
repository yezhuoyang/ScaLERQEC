"""Scalable decoding protocols for fast transversal logic in the surface code (Turner, Campbell,
Crawford, Gillespie, Camps 2025).

A random circuit of 32 layers on four blocks: a gate H, X, Y or Z on every block, and then a
transversal CNOT on two pairs of them. After every layer come one, two or three rounds of checks,
and two before the first one. The decoder of the paper, the ghost protocol, is not public.
Serra-Peralta, Shaw and Terhal (arXiv:2505.13599) have decoded the same circuits by matching for
each observable alone, and published the counts.
"""

import numpy as np
import pymatching
import stim
from compare import Item, Study
from s2604_21472 import on_grid

from scalerqec import CustomNoiseModel, Program

# One gate for each of the blocks 0 to 3, and the CNOT gates with their control and target, from the
# file of the authors
CIRCUIT = """ZZXZ:32,01 HYYX:01,23 HZYZ:20,31 XXXH:13,02 ZZXZ:10,32 ZXHX:10,23 HHHY:12,03 ZHHH:31,20 XYXX:03,21 YXYY:20,31 XYHH:13,02 ZYZH:21,03 ZZZH:01,23 YXXZ:21,30
HXXY:03,21 XZZY:02,31 YYHX:21,03 YZHZ:13,20 XHYY:30,21 ZXXH:20,31 XXXY:32,10 XZXH:12,30 YZYY:02,13 YYHY:23,10 ZXZH:23,10 HZYX:12,03 XXXH:23,01 YYYY:20,31
HHZX:30,12 HYHY:30,21 HXHH:31,20 HZZX:21,30"""
ORDER = {"X": [(1, 1), (-1, 1), (1, -1), (-1, -1)], "Z": [(1, 1), (1, -1), (-1, 1), (-1, -1)]}


def patch(d):
    """The data qubits at odd places, and the code."""
    data = [(x, y) for x in range(1, 2 * d, 2) for y in range(1, 2 * d, 2)]
    checks = []
    for x in range(0, 2 * d + 1, 2):
        for y in range(0, 2 * d + 1, 2):
            kind = "XZ"[(x + y) // 2 % 2]
            if (0 < x < 2 * d or kind == "Z") and (0 < y < 2 * d or kind == "X"):
                checks.append((kind, x, y))
    return data, on_grid(data, checks, ORDER)


def together(circuit, data):
    """The gates of a layer act on different blocks, so they need one time step and not several.
    One-qubit gates fit into the step in which the ancillas are measured, and CNOT gates into the
    one in which they are reset.
    """
    steps, busy, last = [], set(), ""
    for text in str(circuit.flattened()).split("TICK\n"):
        ops = [
            op
            for op in stim.Circuit(text)
            if op.name not in ("DETECTOR", "SHIFT_COORDS", "QUBIT_COORDS", "OBSERVABLE_INCLUDE")
        ]
        mine = {t.value for op in ops for t in op.targets_copy() if t.is_qubit_target}
        kind = (
            "gates"
            if mine <= data and all(stim.gate_data(op.name).is_unitary for op in ops)
            else "reset"
            if ops[0].name[0] == "R"
            else ""
        )
        if (
            steps
            and busy.isdisjoint(mine)
            and (kind == "gates" or (kind == "reset" and last == "gates"))
        ):
            steps[-1] += text
            busy |= mine
            last = kind if ops[0].name == "CX" else last
        else:
            steps.append(text)
            busy, last = mine, kind
    return stim.Circuit("TICK\n".join(steps))


def deep(rounds, d, p):
    data, code = patch(d)
    program = Program(common_readout="two steps")
    blocks = [program.block(code, "+") for _ in range(4)]
    turns = [0] * 4  # a Hadamard gate on all data qubits turns the code by 90 degrees
    program.idle(2)
    gates = stim.Circuit()  # all gates on data qubits, without the checks
    for layer in CIRCUIT.split():
        letters, pairs = layer.split(":")
        for i, letter in enumerate(letters):
            gates.append(letter, blocks[i].qubits)
            if letter == "H":
                program.h(blocks[i])
                turns[i] += 1
            else:
                program.apply(f"{letter} {' '.join(map(str, range(code.n)))}", blocks[i])
        for control, target in (map(int, pair) for pair in pairs.split(",")):
            partner = data
            for _ in range((turns[control] - turns[target]) % 4):
                partner = [(y, 2 * d - x) for x, y in partner]
            pairing = [(i, data.index(q)) for i, q in enumerate(partner)]
            program.apply(
                "CX " + " ".join(f"{i} {code.n + j}" for i, j in pairing),
                blocks[control],
                blocks[target],
            )
            gates.append(
                "CX",
                [
                    q
                    for i, j in pairing
                    for q in (blocks[control].qubits[i], blocks[target].qubits[j])
                ],
            )
        program.idle(rounds)
    weak = f"DEPOLARIZE1({p / 10})"
    noise = CustomNoiseModel(
        after={
            "two-qubit gate": f"DEPOLARIZE2({p})",
            "one-qubit gate": weak,
            "reset": weak,
            "measurement": weak,
        },
        wrong={"measurement": p},
        idle=weak,
    )
    noisy = noise.apply(
        together(program.circuit(), {int(q) for block in blocks for q in block.qubits})
    )
    noisy = noisy.flattened()
    # no noise after the last outcome
    last = max(i for i, op in enumerate(noisy) if op.name in ("M", "MX"))
    first = {a: i for i, name in enumerate(b.name for b in blocks) for a in program.parts[name]}
    result = stim.Circuit()
    for i, op in enumerate(noisy):
        if op.name == "DETECTOR":  # its coordinates become block, kind, round
            a, t, kind = op.gate_args_copy()
            result.append("DETECTOR", op.targets_copy(), (first[int(a)], kind, t, a))
        elif op.name != "OBSERVABLE_INCLUDE" and not (i > last and op.name == "DEPOLARIZE1"):
            result.append(op)
    # The observables: what the gates make of X on all data qubits of a block. Any logical operators
    # would do for the logical error rate, but the decoder looks at the detectors near an
    # observable. A turn of the block does not change this operator, so that it cancels wherever it
    # can.
    for i, block in enumerate(blocks):
        operator = stim.PauliString(gates.num_qubits)
        for q in block.qubits:
            operator[int(q)] = "X"
        image = operator.after(gates)
        result.append(
            "MPP",
            stim.target_combined_paulis(
                [stim.target_pauli(q, image[q]) for q in image.pauli_indices()]
            ),
        )
        result.append("OBSERVABLE_INCLUDE", stim.target_rec(-1), i)
    return result


class ObservableMatching:
    """Matching for each observable alone, as in arXiv:2505.13599, where errors with more than two of
    the detectors are left out. Here Stim divides them into parts, as in the program with which
    these circuits were decoded. This needs the circuit.
    """

    def __init__(self, circuit):
        self.text, circuit = str(circuit), circuit.flattened()
        groups = [tuple(op.gate_args_copy()[:3]) for op in circuit if op.name == "DETECTOR"]
        near = [set() for _ in range(circuit.num_observables)]
        for e in circuit.detector_error_model(approximate_disjoint_errors=True).flattened():
            if e.type == "error":
                found = [t.val for t in e.targets_copy() if t.is_relative_detector_id()]
                if len(found) == 1:
                    for t in e.targets_copy():
                        if t.is_logical_observable_id():
                            near[t.val].add(groups[found[0]])
        self.parts = []
        for mine in near:
            use, less, number = (
                [i for i, group in enumerate(groups) if group in mine],
                stim.Circuit(),
                0,
            )
            for op in circuit:
                if op.name != "DETECTOR" or groups[number] in mine:
                    less.append(op)
                number += op.name == "DETECTOR"
            self.parts.append(
                (
                    use,
                    pymatching.Matching(
                        less.detector_error_model(
                            decompose_errors=True,
                            approximate_disjoint_errors=True,
                            ignore_decomposition_failures=True,
                        )
                    ),
                )
            )

    def __reduce__(self):  # for other processes
        return _again, (self.text,)

    def decode_batch(self, shots):
        shots = np.asarray(shots, np.uint8)
        return np.array(
            [
                matching.decode_batch(shots[:, use])[:, k]
                for k, (use, matching) in enumerate(self.parts)
            ]
        ).T


def _again(text):
    return ObservableMatching(stim.Circuit(text))


def matching(rounds, d, p):
    return ObservableMatching(deep(rounds, d, p))


study = Study(
    paper="2505.23567",
    title="Scalable decoding protocols for fast transversal logic in the surface code",
    authors="M. L. Turner, E. T. Campbell, O. Crawford, N. I. Gillespie, J. Camps",
    journal="arXiv (2025)",
    items=[Item("32 layers of random Clifford gates on four blocks", build=deep, decoder=matching)],
    errors="These are not the numbers of the paper itself, whose decoder is not public. The authors of arXiv:2505.13599 have "
    "decoded its circuits with matching for each observable alone, and published the numbers of failures.",
)
