"""Rare failures of quantum error correction, "Fail fast" (Beverland, Carroll, Cross and Yoder,
arXiv:2511.15177).

Reproduced: the logical error rate P(p) per shot, and the failure spectrum f(w), the fraction of
failures among all sets of exactly w faults, for toric codes with bit flips and for surface codes
with circuit noise.

Only Z errors and X checks count here, so P(p) is about half of the rate for both kinds of errors.
The faults of a circuit are counted in units of p/15, the probability of one of the 15 errors of a
CNOT gate: the wrong result of a measurement counts as 15 faults, and a Z or Y error of an idle
qubit as five. All decoders are made for p = 0.001, whatever the noise is, as the main text says.

`logical_error_rate` counts fault events, of which two can be the same fault. So the spectra are
sampled here, with w different faults.
"""

import time
from functools import partial
from itertools import pairwise

import numpy as np
import stim
from compare import Choice, Item, Ours, Study
from pymatching import Matching
from scipy.sparse import csc_matrix, csr_matrix
from scipy.stats import beta

from scalerqec import codes
from scalerqec.decoding import Decoder

PRIOR = 0.001


def rotated_toric_code(d):
    """d^2 qubits on a torus. The faces are X and Z checks in turn, as on a chessboard."""
    faces = [(i, j) for i in range(d) for j in range(d)]
    corners = [[(i + a) % d * d + (j + b) % d for a in (0, 1) for b in (0, 1)] for i, j in faces]
    checks = np.zeros((d * d, d * d), np.uint8)
    np.put_along_axis(checks, np.array(corners), 1, axis=1)
    is_x = np.array([(i + j) % 2 == 0 for i, j in faces])
    return codes.CheckMatrices(checks[is_x], checks[~is_x])


CODES = {"RT": rotated_toric_code, "UT": codes.toric_code}


def bit_flips(code, d, p):
    """One layer of Z errors, and perfect X checks."""
    return CODES[code](d).code_capacity(f"Z_ERROR({p})", basis="X")


def circuit_noise(code, d, p):
    """d noisy cycles of the surface code of Stim."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    ).flattened()
    # The X checks are those that have a detector in the first round.
    places = circuit.get_detector_coordinates().values()
    x_checks = {(x, y) for x, y, t in places if t == 0}
    shown = stim.Circuit()
    for operation in circuit:
        if operation.name != "DETECTOR" or tuple(operation.gate_args_copy()[:2]) in x_checks:
            shown.append(operation)
    return shown


def columns(model):
    """The faults of an error model: the detectors and the observables that they flip, as matrices,
    and their probabilities.
    """
    faults = [
        (error.args_copy()[0], error.targets_copy())
        for error in model.flattened()
        if error.type == "error"
    ]
    parts = []
    detector, observable = (
        stim.DemTarget.is_relative_detector_id,
        stim.DemTarget.is_logical_observable_id,
    )
    for size, wanted in (model.num_detectors, detector), (model.num_observables, observable):
        entries = [
            (target.val, column)
            for column, (_, targets) in enumerate(faults)
            for target in targets
            if wanted(target)
        ]
        parts.append(
            csc_matrix(
                (np.ones(len(entries), np.uint8), np.array(entries).T), shape=(size, len(faults))
            )
        )
    return *parts, np.array([p for p, _ in faults])


def matching(model):
    """Matching without weights: every fault costs the same, however likely it is."""
    checks, logicals, _ = columns(model)
    return Matching.from_check_matrix(checks, faults_matrix=logicals)


def for_prior(build, kind):
    """The decoder for the noise p = 0.001, instead of one for the noise that is simulated."""

    def decoder(code, d):
        return partial(_for_prior, build, kind, code, d)

    decoder.__name__ = kind.__name__
    decoder.__doc__ = f"{kind.__doc__} It is made for p = 0.001, whatever noise is simulated."
    return decoder


def _for_prior(build, kind, code, d, simulated):
    return kind(build(code, d, PRIOR).detector_error_model())


def spectrum(build, kind, unit, code, d, w, harmless=0, failures=10_000, shots=10**8, seconds=40):
    """f(w): draw w different faults out of all, each with the same probability, and count the
    failures of the decoder. Some more faults are `harmless`: nothing notices them, but they are
    drawn, too.
    """
    model = build(code, d, 1e-5).detector_error_model()
    checks, logicals, chances = columns(model)
    copies = np.rint(chances / 1e-5 * unit).astype(int)  # so many faults do the same
    fault = np.append(np.repeat(np.arange(len(copies)), copies), np.full(harmless, -1))
    decoder = Decoder(model, for_prior(build, kind)(code, d))
    rng = np.random.default_rng([d, w])
    batch, failed, total, end = (
        20_000 if kind is matching else 500,
        0,
        0,
        time.perf_counter() + seconds,
    )
    while failed < failures and total < shots and time.perf_counter() < end:
        if w * w < len(fault):  # draw w faults, and forget the shots that have the same one twice
            chosen = rng.integers(len(fault), size=(batch, w))
            chosen = chosen[(np.diff(np.sort(chosen)) > 0).all(1)]
        else:
            chosen = rng.random((batch, len(fault))).argpartition(w - 1)[:, :w]
        row, column = np.repeat(np.arange(len(chosen)), w), fault[chosen.ravel()]
        seen = column >= 0
        shot = csr_matrix(
            (np.ones(seen.sum(), np.uint8), (row[seen], column[seen])),
            shape=(len(chosen), len(copies)),
        )
        fired, flipped = (
            np.packbits((shot @ part.T).toarray() % 2, axis=1, bitorder="little")
            for part in (checks, logicals)
        )
        failed += int(decoder.failures(fired, flipped).sum())
        total += len(chosen)
    low, high = beta.ppf(
        [0.025, 0.975], [failed or 1, failed + 1], [total - failed + 1, max(total - failed, 1)]
    )
    return Ours(
        failed / total, low if failed else 0.0, high, f"{failed} of {total} sets of {w} faults"
    )


def unavoidable(model, size, unit):
    """The number of sets of 2 or 3 faults that even the best decoder gets wrong, out of all faults
    with the probability 1e-5 / unit. It is exact.

    A decoder sees only the syndrome. Of all sets with the same syndrome, it can correct those with
    one effect on the logical qubits, so it chooses the effect that most of these sets have. Each
    syndrome has a random number as its name, the XOR of those of its detectors.
    """
    checks, logicals, chances = columns(model)
    copies, rng = np.rint(chances / 1e-5 * unit).astype(int), np.random.default_rng(1)

    def names(matrix):
        number = rng.integers(1 << 62, size=matrix.shape[0])
        return np.array(
            [
                np.bitwise_xor.reduce(number[matrix.indices[a:b]], initial=0)
                for a, b in pairwise(matrix.indptr)
            ]
        )

    syndrome, effect, wrong = names(checks), names(logicals), 0
    # All sets with one fault less, in 64 parts by the first bits of the syndrome, and within a part
    # by their first fault.
    one = np.arange(len(copies))
    first, last = (one, one) if size == 2 else np.triu_indices(len(copies), 1)
    rest = [syndrome[first], effect[first], copies[first]]
    if size == 3:
        rest = [rest[0] ^ syndrome[last], rest[1] ^ effect[last], rest[2] * copies[last]]
    order = np.lexsort((first, rest[0] >> 56))
    first, rest = first[order], [part[order] for part in rest]
    edges = np.searchsorted(rest[0] >> 56, np.arange(65))
    for part in range(64):
        found = []
        for fault in one:  # it comes before the others of its set
            other = part ^ int(syndrome[fault] >> 56)
            low, high = edges[other], edges[other + 1]
            low += np.searchsorted(first[low:high], fault, side="right")
            found.append(
                (
                    rest[0][low:high] ^ syndrome[fault],
                    rest[1][low:high] ^ effect[fault],
                    rest[2][low:high] * copies[fault],
                )
            )
        seen, done, number = (np.concatenate(parts) for parts in zip(*found))
        order = np.argsort(seen)
        seen, done, number = seen[order], done[order], number[order]
        shared = np.append(False, seen[1:] == seen[:-1])  # only syndromes of several sets matter
        shared[:-1] |= shared[1:]
        seen, done, number = seen[shared], done[shared], number[shared]
        if len(seen):
            order = np.lexsort((done, seen))
            seen, done, number = seen[order], done[order], number[order]
            begin = np.flatnonzero(
                np.append(True, (seen[1:] != seen[:-1]) | (done[1:] != done[:-1]))
            )
            sizes, seen = np.add.reduceat(number, begin), seen[begin]
            begin = np.flatnonzero(np.append(True, seen[1:] != seen[:-1]))
            wrong += int((np.add.reduceat(sizes, begin) - np.maximum.reduceat(sizes, begin)).sum())
    return wrong


def half_distance(code, d, noise):
    """Of all sets of d/2 faults, those that cannot be corrected."""
    build, unit = {"bit flips": (bit_flips, 1), "circuit noise": (circuit_noise, 15)}[noise]
    start = time.perf_counter()
    wrong = unavoidable(build(code, d, 1e-5).detector_error_model(), d // 2, unit)
    return Ours(wrong, wrong, wrong, "exact", time.perf_counter() - start)


MATCHING = (
    "The paper counts slightly more faults in the circuit, 16556 instead of 16464 for d = 6. And "
    "without weights, many corrections are "
    "equally good: another order of the faults alone changes f(3) by up to 9 %."
)
study = Study(
    paper="2511.15177",
    title="Fail fast: techniques to probe rare events in quantum error correction",
    authors="M. E. Beverland, M. Carroll, A. W. Cross, T. J. Yoder",
    journal="arXiv:2511.15177 (2025)",
    others=5,
    choices=[
        Choice(
            "The matching of the surface codes has no weights. The paper does not say it, but the spectra tell the two apart.",
            "With weights, less than half as many sets of few faults fail.",
            looked=True,
            about=["curves of the surface codes"],
        )
    ],
    items=[
        Item(
            "Toric codes, bit flips, P(p)",
            build=bit_flips,
            decoder=for_prior(bit_flips, matching),
            quick=dict(code="UT", d=6, p=0.08),
        ),
        Item(
            "Toric codes, bit flips, f(w)",
            measure=partial(spectrum, bit_flips, matching, 1),
            quick=dict(code="RT", d=6, w=4),
        ),
        Item(
            "Surface codes, circuit noise, P(p)",
            build=circuit_noise,
            decoder=for_prior(circuit_noise, matching),
            tolerance=0.15,
            why=MATCHING,
            quick=dict(code="RS", d=6, p=0.012),
        ),
        Item(
            "Surface codes, circuit noise, f(w)",
            measure=partial(spectrum, circuit_noise, matching, 15),
            tolerance=0.15,
            why=MATCHING,
            quick=dict(code="RS", d=6, w=18),
        ),
        Item(
            "Sets of d/2 faults that cannot be corrected",
            measure=half_distance,
            tolerance=0.06,
            quick=dict(code="UT", d=6, noise="bit flips"),
            why="The paper counts slightly more faults in the circuit of the surface code, 16556 instead of 16464 for d = 6.",
        ),
    ],
)
