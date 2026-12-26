"""Bivariate bicycle codes with circuit noise (Bravyi, Cross, Gambetta, Maslov, Rall and Yoder,
Nature 627, 778 (2024)).

Reproduced: the logical error rate per syndrome cycle of the codes [[72,12,6]], [[90,8,10]],
    [[108,8,10]] and [[144,12,12]].

The experiment begins in the code space. After d noisy cycles, all checks are measured once more
without noise. A shot fails if any of the k logical X or k logical Z operators is wrong, so both
kinds of errors are followed at once: every logical qubit is entangled with a perfect reference
qubit. This needs a circuit of its own, because `code.memory` follows the errors of one basis.

The decoder is BP+OSD with the settings in the authors' program: min-sum with the parallel schedule,
at most 10,000 iterations, the factor 1 - 2^-k in iteration k, and a combination sweep of order 7.
It corrects X and Z errors separately.
"""

import numpy as np
import stim
from compare import Item, Study

from scalerqec import BpOsd, SD6NoiseModel, codes


def memory(code, cycles, p):
    return entangled_memory(codes.bicycle_code(code), cycles, 8, p)


def entangled_memory(code, cycles, period, p):
    """The noisy syndrome cycles between two perfect measurements of all checks and logical
    operators.
    """
    n, (x_steps, z_steps), logicals = code.n, code.schedule, code.logicals
    half, k = len(code.hx), len(logicals[0])
    x_ancillas, z_ancillas, references = np.split(np.arange(n, 2 * n + k), [half, 2 * half])

    def numbers(targets):
        return " ".join(map(str, np.ravel(targets)))

    # An ancilla is reset in the step before its first gate and measured in the step after its last
    # one. The first gates are at step 1.
    readout = [[] for _ in range(period)]
    for basis, qubits, steps in ("", z_ancillas, z_steps), ("X", x_ancillas, x_steps):
        readout[(steps.max() + 1) % period].append(f"M{basis} {numbers(qubits)}")
        readout[steps[steps > 0].min() - 1].append(f"R{basis} {numbers(qubits)}")
    cycle = []
    for step in range(1, period + 1):
        x_check, target = np.nonzero(x_steps == step)
        z_check, control = np.nonzero(z_steps == step)
        gates = [*zip(x_ancillas[x_check], target), *zip(control, z_ancillas[z_check])]
        cycle += [f"CX {numbers(gates)}"] if gates else []
        cycle += readout[step % period]
        cycle += ["TICK"]
    noisy = SD6NoiseModel(p).apply(stim.Circuit("\n".join(cycle)))

    def product(pauli, row, reference=()):
        return "*".join(f"{pauli}{q}" for q in [*np.flatnonzero(row), *reference])

    checks = [product("Z", row) for row in code.hz] + [product("X", row) for row in code.hx]
    pairs = [
        product(pauli, row, [q])
        for pauli, rows in zip("XZ", logicals)
        for row, q in zip(rows, references)
    ]
    detectors = [
        f"DETECTOR({i}, 0, {int(i < half)}) rec[{i - n}] rec[{i - 2 * n}]" for i in range(n)
    ]
    circuit = stim.Circuit("MPP " + " ".join(pairs + checks))
    for _ in range(cycles):
        circuit += noisy + stim.Circuit("\n".join(detectors))
    circuit += stim.Circuit(
        "\n".join(["MPP " + " ".join(checks), *detectors, "MPP " + " ".join(pairs)])
    )
    first = 2 * k + n * (cycles + 2) + 2 * k
    circuit += stim.Circuit(
        "\n".join(
            f"OBSERVABLE_INCLUDE({i}) rec[{i - 2 * k}] rec[{i - first}]" for i in range(2 * k)
        )
    )
    return circuit


class SeparateBpOsd:
    """One BP+OSD for the Z checks and one for the X checks.

    An error of the model counts for each with the detectors that it has there.
    """

    def __init__(self, model):
        k = model.num_observables // 2
        is_x = np.array(
            [place[2] == 0 for _, place in sorted(model.get_detector_coordinates().items())]
        )
        self.parts = []
        # Z checks notice the errors that change the logical Z operators, and these come last
        for seen, first in (~is_x, k), (is_x, 0):
            part = stim.DetectorErrorModel()
            for error in model.flattened():
                if error.type == "error":
                    kept = [
                        t
                        for t in error.targets_copy()
                        if (
                            seen[t.val]
                            if t.is_relative_detector_id()
                            else first <= t.val < first + k
                        )
                    ]
                    if kept:
                        part.append("error", error.args_copy(), kept)
            # keep the numbers of both
            part.append("detector", [], [stim.target_relative_detector_id(model.num_detectors - 1)])
            part.append("logical_observable", [], [stim.target_logical_observable_id(2 * k - 1)])
            self.parts.append(
                (seen, BpOsd(part, schedule="parallel", scale=0, iterations=10_000, order=7))
            )

    def decode_batch(self, shots):
        x, z = (
            decoder.decode_batch(np.asarray(shots, bool) & seen) for seen, decoder in self.parts
        )
        return x ^ z


def per_cycle(rate, cycles):
    return 1 - (1 - rate) ** (1 / cycles)


study = Study(
    paper="2308.07915",
    title="High-threshold and low-overhead fault-tolerant quantum memory",
    authors="S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, T. J. Yoder",
    journal="Nature 627, 778 (2024)",
    items=[
        Item(
            name,
            build=memory,
            decoder=SeparateBpOsd,
            convert=per_cycle,
            quick=dict(code=name, cycles=cycles, p=0.006),
        )
        for name, cycles in (
            ("[[72,12,6]]", 6),
            ("[[90,8,10]]", 10),
            ("[[108,8,10]]", 10),
            ("[[144,12,12]]", 12),
        )
    ],
)
