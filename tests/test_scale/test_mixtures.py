"""Codes of different size and noise in one circuit, as on a chip that is not equally good
everywhere. The small ones fail with few faults, the large ones with many that are more frequent,
and both count. The right answers come from a formula, or from long runs of every code alone.
"""

import stim

from scalerqec import logical_error_rate
from scalerqec.rare import Experiment, min_weight

from ..test_rare.small import loops, surface


def side_by_side(*circuits):
    """The circuits one after the other, each on qubits of its own.

    The observable is the parity of theirs.
    """
    together, first = stim.Circuit(), 0
    for circuit in circuits:
        for op in circuit.flattened():
            targets = [
                t if t.is_measurement_record_target else t.value + first for t in op.targets_copy()
            ]
            together.append(op.name, targets, op.gate_args_copy())
        first += circuit.num_qubits
    return together


def test_two_patches_of_different_distance_and_noise():
    """d = 5 at p = 0.0002 and d = 13 at 0.003.

    The large patch causes 99 % of the failures here, and 29 % of them at 0.3 times the noise. The
    older version of `min_weight` spent its shots on the small one: its error was 13 % at scale 1.
    """
    alone = {1.0: (1.0816e-6, 7.480e-5), 0.3: (2.9328e-8, 1.2268e-8)}
    result = min_weight(
        Experiment(side_by_side(surface(5, 5, 2e-4), surface(13, 13, 3e-3))),
        shots=20_000,
        scales=tuple(alone),
        seed=0,
    )
    for scale, (small, large) in alone.items():
        estimate, exact = result.at(scale), small + large - 2 * small * large
        assert estimate.rel_err < 0.07 and abs(estimate.ler - exact) < 4 * estimate.std_err


def test_the_front_door_on_loops_of_many_sizes():
    """200 small codes with 9 to 25 qubits.

    The older version gave 0.2 to 0.7 of the right value, or a useless interval.
    """
    circuit, exact = loops(
        (40, (9, 0.004)), (40, (13, 0.012)), (40, (17, 0.025)), (40, (21, 0.04)), (40, (25, 0.05))
    )
    # 9 s would do, but the computer may be busy
    answer = logical_error_rate(circuit, rel_err=0.1, seconds=25, scales=(1.0, 0.1), seed=0)
    for scale in (1.0, 0.1):
        estimate = answer.at(scale)
        assert estimate.rel_err < 0.2 and abs(estimate.ler - exact(scale)) < 5 * estimate.std_err
