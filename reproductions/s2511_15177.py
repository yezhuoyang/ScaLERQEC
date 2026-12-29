"""Rare failures of quantum error correction, "Fail fast" (Beverland, Carroll, Cross and Yoder,
arXiv:2511.15177).

Measured again: the logical error rate P(p) per shot, and the failure spectrum f(w), the fraction of
failures among all sets of exactly w faults, for toric codes with bit flips and for surface codes
with circuit noise.

Only Z errors and X checks count here, so P(p) is about half of the rate for both kinds of errors.
The faults of a circuit are counted in units of p/15, the probability of one of the 15 errors of a
CNOT gate: the wrong result of a measurement counts as 15 faults, and a Z or Y error of an idle
qubit as five. All decoders are made for p = 0.001, whatever the noise is, as the main text says.

The codes and what is done with them are texts in LogicalQ. The memory of the surface code has the errors
of the circuit of Stim, with the same probabilities.

`logical_error_rate` counts fault events, of which two can be the same fault. So the spectra are
sampled here, with w different faults.
"""

import time
from functools import lru_cache, partial
from itertools import pairwise

import numpy as np
import stim
from compare import Choice, Item, Ours, Study, call
from noises import noise_of
from pymatching import Matching
from scipy.sparse import csc_matrix, csr_matrix
from scipy.stats import beta

from scalerqec.decoding import Decoder
from scalerqec.logicalq import Trial, program
from scalerqec.logicalq.rounds import SurfaceRoundH, bicycle_round, memory_program

PAPER, PRIOR = "2511.15177", 0.001
MEMORY = memory_program(SurfaceRoundH, "X", tick=False, even=True, detectors="X")
BICYCLES = {6: "[[72,12,6]]", 12: "[[144,12,12]]"}
LOOK = program("""
    -- d² qubits on a torus, for even d. The faces are X and Z checks in turn, as on a chessboard. Its distance is d. This text claims
    -- only what its logical operators show: it is not larger.

    code RotatedToric (d : ℕ)
      ⊨ ⟦d², 2, ≤ d⟧,
        X̄ = ⟨∏ j ∈ {0..d − 1}, X[j], ∏ i ∈ {0..d − 1}, X[d·i]⟩,
        Z̄ = ⟨∏ i ∈ {0..d − 1}, Z[d·i], ∏ j ∈ {0..d − 1}, Z[j]⟩, weight ≤ 4, CSS ≔
      ⟨X[d·i + j]·X[d·i + (j + 1) % d]·X[d·((i + 1) % d) + j]·X[d·((i + 1) % d) + (j + 1) % d]
         | i ∈ {0..d − 1}, j ∈ {0..d − 1} with (i + j) % 2 = 0,
       Z[d·i + j]·Z[d·i + (j + 1) % d]·Z[d·((i + 1) % d) + j]·Z[d·((i + 1) % d) + (j + 1) % d]
         | i ∈ {0..d − 1}, j ∈ {0..d − 1} with (i + j) % 2 = 1⟩

    -- All checks are measured once.

    def RT (d : ℕ) (q : RotatedToric(d)) : (q : RotatedToric(d), s : 𝔹^(d²))
      ⊨ X̄[k](q) ↦ X̄[k](q) | k ∈ {0..1}, Z̄[k](q) ↦ Z̄[k](q) | k ∈ {0..1}, S[i](q) ↦ (−1)^s[i] | i ∈ {0..d² − 1} ≔
      for i ∈ {0..d² − 1} { s[i] ← M(S[i](q)) } ; return q, s

    def UT (d : ℕ) (q : Toric(d)) : (q : Toric(d), s : 𝔹^(2·d²))
      ⊨ X̄[k](q) ↦ X̄[k](q) | k ∈ {0..1}, Z̄[k](q) ↦ Z̄[k](q) | k ∈ {0..1}, S[i](q) ↦ (−1)^s[i] | i ∈ {0..2·d² − 1} ≔
      for i ∈ {0..2·d² − 1} { s[i] ← M(S[i](q)) } ; return q, s
""")


@lru_cache(maxsize=16)
def program_of(code, d):
    if code == "RS":
        return MEMORY(d, d)
    return bicycle_round(BICYCLES[d], steps=8) if code == "BB" else LOOK.library[code](d)


def bit_flips(code, d) -> Trial:
    """The errors of one layer. Then all checks are measured without errors."""
    return program_of(code, d).trial(observables="X", unproved=True)


def circuit_noise(code, d) -> Trial:
    """d noisy cycles, in which all checks are measured, and the X checks are detectors. RS is the surface code, with the
    preparation and the measurement of all qubits, as in the circuit of Stim. For the bicycle code, checks without errors are
    measured before and after the cycles.
    """
    if code == "BB":
        return program_of(code, d).memory(d, "X", unproved=True, detectors="X")
    return program_of(code, d).trial(unproved=True)


def flips(p):
    return noise_of(PAPER, "one layer")(p=p, q=0)


def rates(code, p):
    return noise_of(PAPER, "bicycle circuit" if code == "BB" else "surface circuit")(p=p)


# the experiment, its noise, and in how many parts its probability is divided
NOISES = {"bit flips": (bit_flips, flips, 1), "circuit noise": (circuit_noise, rates, 15)}


def model(noise, p, **known):
    """The errors of an experiment, for the code and the distance in `known`."""
    build, strength, _ = NOISES[noise]
    return build(**known).circuit(call(strength, **known, p=p)).detector_error_model()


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


def for_prior(noise, kind):
    """The decoder for the noise p = 0.001, instead of one for the noise that is simulated."""

    def decoder(code, d):
        return partial(_for_prior, noise, kind, code, d)

    decoder.__name__ = kind.__name__
    decoder.__doc__ = f"{kind.__doc__} It is made for p = 0.001, whatever noise is simulated."
    return decoder


def _for_prior(noise, kind, code, d, simulated):
    return kind(model(noise, PRIOR, code=code, d=d))


def spectrum(noise, kind, code, d, w, harmless=0, failures=10_000, shots=10**8, seconds=40):
    """f(w): draw w different faults out of all, each with the same probability, and count the
    failures of the decoder. Some more faults are `harmless`: nothing notices them, but they are
    drawn, too.
    """
    errors, unit = faults(code, d, noise), NOISES[noise][2]
    checks, logicals, chances = columns(errors)
    copies = np.rint(chances / 1e-5 * unit).astype(int)  # so many faults do the same
    fault = np.append(np.repeat(np.arange(len(copies)), copies), np.full(harmless, -1))
    decoder = Decoder(errors, for_prior(noise, kind)(code, d))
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


def faults(code, d, noise):
    """The circuit of `spectrum` and `half_distance`."""
    return model(noise, 1e-5, code=code, d=d)


def half_distance(code, d, noise):
    """Of all sets of d/2 faults, those that cannot be corrected."""
    start = time.perf_counter()
    wrong = unavoidable(faults(code, d, noise), d // 2, NOISES[noise][2])
    return Ours(wrong, wrong, wrong, "exact", time.perf_counter() - start)


MATCHING = (
    "The paper counts slightly more faults in the circuit, 16556 instead of 16464 for d = 6. And "
    "without weights, many corrections are "
    "equally good: another order of the faults alone changes f(3) by up to 9 %."
)
study = Study(
    paper=PAPER,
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
            noise=flips,
            decoder=for_prior("bit flips", matching),
            quick=dict(code="UT", d=6, p=0.08),
        ),
        Item(
            "Toric codes, bit flips, f(w)",
            measure=partial(spectrum, "bit flips", matching),
            of=bit_flips,
            counted=partial(faults, noise="bit flips"),
            quick=dict(code="RT", d=6, w=4),
        ),
        Item(
            "Surface codes, circuit noise, P(p)",
            build=circuit_noise,
            noise=rates,
            decoder=for_prior("circuit noise", matching),
            tolerance=0.15,
            why=MATCHING,
            quick=dict(code="RS", d=6, p=0.012),
        ),
        Item(
            "Surface codes, circuit noise, f(w)",
            measure=partial(spectrum, "circuit noise", matching),
            of=circuit_noise,
            counted=partial(faults, noise="circuit noise"),
            tolerance=0.15,
            why=MATCHING,
            quick=dict(code="RS", d=6, w=18),
        ),
        Item(
            "Sets of d/2 faults that cannot be corrected",
            measure=half_distance,
            of=circuit_noise,
            counted=faults,
            tolerance=0.06,
            quick=dict(code="UT", d=6, noise="bit flips"),
            why="The paper counts slightly more faults in the circuit of the surface code, 16556 instead of 16464 for d = 6.",
        ),
    ],
)
