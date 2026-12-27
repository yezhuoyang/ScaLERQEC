"""The circuits of 2308.07915 as they were written before there was a language. The tests compare the new ones with them."""

import numpy as np
import stim

from scalerqec import SD6NoiseModel, codes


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
