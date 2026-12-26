"""SHYPS codes, "Computing Efficiently in QLDPC Codes" (Malcolm et al. 2025).

Reproduced: the memories of the subsystem codes [[49,9,4]] and [[225,16,8]], whose checks are
products of measured operators of weight three, with a decoder that sees two, three or four rounds
at a time; and the surface codes of the same figure. The numbers of shots and failures are in the
repository of the authors, and so are their circuits: the ones built here have the same error
models.

The authors wrote the windowed decoder themselves, and it is not public. The paper gives its
windows, and the settings of what decodes a window: belief propagation and localized statistics
decoding (LSD) from the package ldpc. It says that LSD is as good as ordered statistics decoding
(OSD). In the windows as they are written here it is not, so there are items with both.
"""

from functools import partial

import numpy as np
import stim
from compare import Item, Study
from ldpc import BpLsdDecoder
from scipy.sparse import csr_matrix

from scalerqec import BpOsd

# For each r: the qubit T[layer][i] of a line of 2^r - 1 qubits that has a gate with the ancilla of
# check i in the layer, and the code words whose products of checks are the detectors.
LAYERS = {
    3: [[6, 1, 4, 2, 3, 0, 5], [2, 0, 5, 1, 4, 3, 6], [0, 4, 2, 3, 6, 5, 1]],
    4: [
        [2, 6, 10, 3, 4, 5, 14, 0, 8, 1, 12, 11, 9, 13, 7],
        [8, 0, 4, 1, 12, 2, 6, 7, 10, 9, 11, 3, 14, 5, 13],
        [0, 1, 2, 4, 6, 3, 8, 5, 13, 7, 10, 9, 12, 11, 14],
    ],
}
WORDS = {
    3: [[0, 4, 5, 6], [1, 3, 4, 5], [2, 3, 5, 6]],
    4: [
        [0, 6, 7, 8, 9, 11, 12, 13],
        [1, 4, 6, 9, 10, 11, 13, 14],
        [2, 5, 7, 8, 9, 10, 11, 14],
        [3, 4, 5, 7, 9, 10, 12, 13],
    ],
}


def memory(r, p):
    """The state 0 for d + 1 rounds, with d = 2^(r-1).

    The data qubits form a square of m x m qubits, m = 2^r - 1. In every round, m checks ZZZ are
    measured in each row, and then m checks XXX in each column. Every data qubit has a gate in every
    time step. Only its final measurement has no noise, as in the files of the authors.
    """
    m, layers, words = 2**r - 1, LAYERS[r], WORDS[r]
    square = m * m
    line, check = np.divmod(np.arange(square), m)
    data, z, x = np.arange(square), square + np.arange(square), 2 * square + np.arange(square)
    circuit = stim.Circuit()
    circuit.append("R", data)
    circuit.append("X_ERROR", data, p)

    def gates(pairs):
        circuit.append("CX", pairs)
        circuit.append("DEPOLARIZE2", pairs, p)

    for turn in range(2 ** (r - 1) + 1):
        circuit.append("R", z)
        circuit.append("X_ERROR", z, p)
        for layer in np.array(layers):
            gates(np.stack([m * line + layer[check], z], axis=1).ravel())
        circuit.append("M", z, p)
        circuit.append("RX", x)
        circuit.append("Z_ERROR", x, p)
        for layer in np.array(layers):  # here the ancilla has the number m * check + column
            gates(np.stack([x, m * layer[line] + check], axis=1).ravel())
        circuit.append("MX", x, p)
        for a, word in enumerate(words):
            for i in range(m):
                records = [
                    m * k + i - (2 + 2 * t) * square for t in range(min(turn, 1) + 1) for k in word
                ]
                circuit.append("DETECTOR", [stim.target_rec(j) for j in records], (a * m + i, turn))
    circuit.append("M", data)
    for a, word in enumerate(words):
        for i in range(m):
            readout = [m * k + layer[i] - square for k in word for layer in layers]
            records = readout + [m * k + i - 3 * square for k in word]
            circuit.append(
                "DETECTOR", [stim.target_rec(j) for j in records], (a * m + i, 2 ** (r - 1) + 1)
            )
    for a, word in enumerate(words):
        for b in range(r):
            circuit.append(
                "OBSERVABLE_INCLUDE", [stim.target_rec(m * k + b - square) for k in word], a * r + b
            )
    return circuit


class Lsd:
    """BP+LSD of the package ldpc for an error model."""

    def __init__(self, dem, iterations, scale, order):
        errors = [error for error in dem.flattened() if error.type == "error"]
        flips = np.zeros((dem.num_detectors + dem.num_observables, len(errors)), np.uint8)
        for j, error in enumerate(errors):
            for target in error.targets_copy():
                flips[target.val + dem.num_detectors * target.is_logical_observable_id(), j] = 1
        self.decoder = BpLsdDecoder(
            csr_matrix(flips[: dem.num_detectors]),
            error_channel=[error.args_copy()[0] for error in errors],
            max_iter=iterations,
            bp_method="minimum_sum",
            ms_scaling_factor=scale,
            schedule="parallel",
            lsd_method="LSD_CS",
            lsd_order=order,
        )
        self.effects = csr_matrix(flips[dem.num_detectors :].T.astype(np.int32))

    def decode_batch(self, shots):
        patterns, which = np.unique(shots, axis=0, return_inverse=True)
        errors = np.zeros((len(patterns), self.effects.shape[0]), np.int32)
        for pattern, error in zip(patterns, errors):
            if pattern.any():
                error[:] = self.decoder.decode(pattern)
        return ((csr_matrix(errors) @ self.effects).toarray() % 2)[which.ravel()]


class Windows:
    """Decodes the detectors of `width` rounds, keeps the errors that begin in the first of these
    rounds, and goes on by one round.
    """

    def __init__(self, dem, width, inside):
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        rounds = {d: int(c[1]) for d, c in dem.get_detector_coordinates().items()}
        last = max(rounds.values()) + 1
        self.windows = []
        for start in range(last - width + 1):
            seen = [d for d in range(dem.num_detectors) if start <= rounds[d] < start + width]
            number = {d: i for i, d in enumerate(seen)}
            # The "observables" of a window are all detectors and observables that the errors flip
            # that are kept.
            window = stim.DetectorErrorModel()
            for error in dem.flattened():
                if error.type != "error":
                    continue
                targets = error.targets_copy()
                detectors = [t.val for t in targets if t.is_relative_detector_id()]
                first = min((rounds[d] for d in detectors), default=-1)
                if start <= first < start + width:
                    kept = []
                    if first == start or start + width == last:
                        kept = detectors + [
                            dem.num_detectors + t.val
                            for t in targets
                            if t.is_logical_observable_id()
                        ]
                    parts = [
                        stim.target_relative_detector_id(number[d])
                        for d in detectors
                        if d in number
                    ]
                    window.append(
                        "error",
                        error.args_copy(),
                        parts + [stim.target_logical_observable_id(k) for k in kept],
                    )
            window.append(
                "logical_observable",
                [],
                [stim.target_logical_observable_id(dem.num_detectors + dem.num_observables - 1)],
            )
            self.windows.append((seen, inside(window)))

    def decode_batch(self, shots, **_):
        state = np.zeros((len(shots), self.num_detectors + self.num_observables), np.uint8)
        state[:, : self.num_detectors] = shots
        for seen, decoder in self.windows:
            state ^= decoder.decode_batch(state[:, seen]).astype(np.uint8)
        return state[:, self.num_detectors :]


def settings(r, width):
    """The settings of the paper."""
    iterations = {3: {2: 100, 3: 250, 4: 500}, 4: {2: 2000, 3: 4000, 4: 6000}}[r][width]
    scale, order = {3: (0.1, 1), 4: (0.85, 4)}[r]
    return dict(iterations=iterations, scale=scale, order=order)


def windows_osd(r, width):
    """The schedule "parallel" is the default of ldpc."""
    return partial(
        Windows, width=width, inside=partial(BpOsd, **settings(r, width), schedule="parallel")
    )


def windows_lsd(r, width):
    return partial(Windows, width=width, inside=partial(Lsd, **settings(r, width)))


def per_round(P, r):
    """The authors' rate for one of d rounds, if the r^2 logical qubits fail independently."""
    qubits, d = r * r, 2 ** (r - 1)
    return 1 - ((1 + max(2 * (1 - P) ** (1 / qubits) - 1, 0) ** (1 / d)) / 2) ** qubits


DECODER = (
    "The windowed decoder of the authors is not public. With BP+OSD in the windows, the rates are "
    "near to the published ones at low noise "
    "(one point is 1.7 times higher) and down to 0.66 times these at high noise. With the BP+LSD "
    "of the package ldpc it is the other way "
    "round: equal at high noise, and up to 1.8 times the published rates at low noise."
)


def shyps(name, decoder=windows_osd):
    return Item(name, build=memory, decoder=decoder, convert=per_round, tolerance=0.25, why=DECODER)


def surface_code(d, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def per_round_of_copies(P, d, copies):
    """The rate for one round, if any of several patches may fail."""
    return 1 - ((1 + (1 - 2 * P) ** (1 / d)) / 2) ** copies


study = Study(
    paper="2502.07150",
    title="Computing Efficiently in QLDPC Codes",
    authors="A. J. Malcolm, A. N. Glaudell, P. Fuentes, D. Chandra, A. Schotte, C. DeLisle, R. Haenel, A. Ebrahimi, J. Roffe, and others",
    journal="Nat. Commun. 17, 7286 (2026)",
    items=[
        shyps("[[49,9,4]], windows of two rounds"),
        shyps("[[49,9,4]], windows of two, three and four rounds"),
        shyps("[[225,16,8]], windows of two, three and four rounds"),
        Item(
            "Nine surface codes of distance 3",
            build=surface_code,
            decoder="pymatching",
            convert=per_round_of_copies,
        ),
        shyps("[[49,9,4]], windows of two rounds, BP+LSD", windows_lsd),
    ],
)
