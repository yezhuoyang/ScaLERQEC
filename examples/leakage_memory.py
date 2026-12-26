"""A surface code whose qubits leak: what the leaks cost, and what it helps to bring the qubits back
in every round.

    python -m examples.leakage_memory --distances 3 5 --seconds 20

The circuits are Stim's memory experiments with noise of strength p everywhere. After every CX, each
of its two qubits leaks with probability `leak`. The gates of a leaked qubit do nothing, and its
partner becomes completely random. The reset in every round brings the measurement qubits back. The
data qubits have no reset. They stay leaked to the end, or until a pulse brings them back.
docs/leakage.md explains the instructions.
"""

import argparse

import stim

from scalerqec.leakage import experiment, repump
from scalerqec.rare import Experiment, ladder

# it returns a leaked qubit to 0 or to 1 with probability 0.45 each
PULSE = {"pulse": repump(0.45, 0.45)}


def memory(distance, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def with_leakage(circuit, leak, pulse):
    """The text of the circuit with leaks after every CX and, if `pulse`, a pulse on all data qubits
    after every round.
    """
    circuit = circuit.flattened()
    data = [str(q.value) for q in [op for op in circuit if op.name == "M"][-1].targets_copy()]
    lines = []
    for op in circuit:
        lines.append(str(op))
        if op.name == "CX":
            q = [str(target.value) for target in op.targets_copy()]
            pairs = " ".join(f"{a} {b} {b} {a}" for a, b in zip(q[::2], q[1::2]))
            lines += [
                f"LEAKAGE_INTERACTION(0.25, 0.25, 0.25, 0) {pairs}",
                f"LEAKAGE({leak}) {' '.join(q)}",
            ]
        elif op.name == "MR" and pulse:
            lines.append(f"LEVEL_TRANSITION[pulse] {' '.join(data)}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--p", type=float, default=1e-3)
    parser.add_argument("--leak", type=float, default=1e-4)
    parser.add_argument("--seconds", type=float, default=20, help="time for each result")
    options = parser.parse_args()
    for d in options.distances:
        circuit = memory(d, options.p)
        print(f"distance {d}")
        for name, e in [
            ("no leakage", Experiment(circuit)),
            (
                "leakage, pulses",
                experiment(with_leakage(circuit, options.leak, True), transitions=PULSE),
            ),
            ("leakage, no pulses", experiment(with_leakage(circuit, options.leak, False))),
        ]:
            print(f"  {name:20}{ladder(e, seconds=options.seconds)}", flush=True)


if __name__ == "__main__":
    main()
