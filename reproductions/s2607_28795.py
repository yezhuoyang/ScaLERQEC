"""High-rate qLDPC processors: the memories of the mitten codes (Bhardwaj et al. 2026).

Reproduced: the block error rate of the mitten code [[150,30,10]] near the threshold, for d rounds
with the schedule of the authors. "Block" means that a shot fails if any logical qubit is wrong. The
error model is exactly the published one. The paper takes the average of the bases X and Z. Here it
is the basis X; at p = 0.007, Z gives the same within the errors.

The decoder of the authors has four stages. The last one searches for the most likely errors by
integer programming, for up to an hour per shot. Here it is BP+OSD with many starts. Two things make
it nearly as good: more iterations and starts than by default, and the "GARI" form of the error
model (arXiv:2510.14060), which the authors use, too.
"""

from functools import partial

import numpy as np
import stim
from compare import Item, Study

from scalerqec import BpOsd, CustomNoiseModel, codes


def memory(code, rounds, p):
    """Noise after every CNOT, and on the ancillas after the reset and before the measurement; the
    data qubits are prepared without noise, and there is none on idle qubits.
    """
    depolarize = f"DEPOLARIZE1({p})"
    noise = CustomNoiseModel(
        after={"two-qubit gate": f"DEPOLARIZE2({p})", "reset": depolarize},
        before={"measurement": depolarize},
    )
    return noise.apply(codes.mitten_code(code).memory(rounds, "X", ideal="start"))


class Gari:
    """BP+OSD for the GARI form of an error model.

    A Y error flips X checks and Z checks, and makes short loops that confuse belief propagation. In
    this form, the errors do not touch the detectors themselves. A new variable without a preference
    stands for each set of X checks, or of Z checks, that an error can flip, and a new detector,
    which never fires, says that it is the sum of the errors that flip this set.
    """

    def __init__(self, dem, **options):
        # 0 for X checks, 1 for Z checks
        kinds = {detector: x[2] for detector, x in dem.get_detector_coordinates().items()}
        errors = {}
        for error in dem.flattened():
            if error.type == "error":
                targets = error.targets_copy()
                detectors = tuple(sorted(t.val for t in targets if t.is_relative_detector_id()))
                flips = tuple(sorted(t.val for t in targets if t.is_logical_observable_id()))
                p, q = errors.get((detectors, flips), 0.0), error.args_copy()[0]
                errors[detectors, flips] = p + q - 2 * p * q
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        sums, observables, model = {}, {}, stim.DetectorErrorModel()
        for (detectors, flips), p in sorted(errors.items()):
            parts = [tuple(d for d in detectors if kinds[d] == kind) for kind in (0, 1)]
            for part in filter(None, parts):
                sums.setdefault(part, self.num_detectors + len(sums))
            if parts[0]:  # in the basis X, only the X checks see the errors that matter
                observables[parts[0]] = flips
            numbers = [sums[part] for part in filter(None, parts)]
            model.append("error", p, [stim.target_relative_detector_id(d) for d in numbers])
        for part, number in sums.items():
            targets = [stim.target_relative_detector_id(d) for d in (*part, number)]
            targets += [stim.target_logical_observable_id(k) for k in observables.get(part, ())]
            model.append("error", 0.5, targets)
        self.width = model.num_detectors
        self.decoder = BpOsd(model, **options)

    def decode_batch(self, shots, **_):
        wide = np.zeros((len(shots), self.width), np.uint8)
        wide[:, : self.num_detectors] = shots
        return self.decoder.decode_batch(wide)


def many_starts(code):
    return partial(Gari, scale=[0.8] * 24, iterations=100)


def per_round(P, rounds):
    return 1 - (1 - P) ** (1 / rounds)


study = Study(
    paper="2607.28795",
    title="High-rate qLDPC processors",
    authors="A. Bhardwaj, M. Ma, N. Meister, R. King, D. Bluvstein, J. Preskill, M. Cain, Q. Xu, H.-Y. Huang",
    journal="arXiv:2607.28795",
    items=[
        Item(
            "Mitten code [[150,30,10]]",
            build=memory,
            decoder=many_starts,
            convert=per_round,
            why="The settings of our decoder were chosen at p = 0.006, as those with the fewest failures, when the published rate was "
            "already known. So this point is no independent test; the other two are.",
        ),
    ],
)
