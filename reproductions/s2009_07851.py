"""The XZZX surface code on a torus with biased noise: failure rates from 0.5 down to 1e-26 (Bonilla
Ataides et al. 2021).

There is one kind of check, Z X X Z on the corners of a face. So Z errors form chains along one
diagonal and X errors along the other one, and matching gives them different weights. On L x (L + 1)
faces with odd L, the diagonal passes through all faces: for Z errors alone the code is one long
repetition code.

This code has no separate X and Z checks, so the script writes the error model directly instead of a
circuit: which checks and logical operators every error flips. The definitions follow the published
program of the authors:

* The matching takes the probabilities of Z and of X alone, without those of Y, which is both.
* With noisy syndromes, L x L faces and L layers, time is periodic, too. It is also a failure if the
  number of wrong results in a layer and the number of corrected ones differ by an odd number.
"""

import math

import stim
from compare import Item, Study
from pymatching import Matching


def paulis(p, bias):
    """The probabilities of X, Y and Z, one of which happens with probability p."""
    z = p / (1 + 1 / float(bias))
    return (p - z) / 2, (p - z) / 2, z


def independent(x, y, z):
    """The probabilities of independent errors X, Y and Z that together do the same."""
    a, b, c = 1 - 2 * (y + z), 1 - 2 * (x + z), 1 - 2 * (x + y)
    return [(1 - math.sqrt(s)) / 2 for s in (b * c / a, a * c / b, a * b / c)]


def error_model(errors):
    return stim.DetectorErrorModel(
        "\n".join(f"error({p!r}) {' '.join(sorted(targets))}" for p, targets in errors if p)
    )


def one_layer(L):
    """What an X and what a Z error on every qubit flips: checks (D) and logical operators (L), on L
    x (L + 1) faces.
    """
    for i in range(L):
        for j in range(L + 1):
            face = lambda i, j: f"D{i % L * (L + 1) + j % (L + 1)}"
            column = {"L0"} if j == 0 else set()
            yield (
                {face(i - 1, j - 1), face(i, j)} | column,
                {face(i - 1, j), face(i, j - 1), "L1"} | column,
            )


def faces(L):
    """Two rounds on L x (L + 1) faces. Only for the picture: what is measured here needs no circuit."""
    at = [(i, j) for i in range(L) for j in range(L + 1)]
    qubit = lambda i, j: at.index((i % L, j % (L + 1)))
    check, gates = range(len(at), 2 * len(at)), []
    for gate, (y, x) in zip(("CZ", "CX", "CX", "CZ"), ((0, 0), (0, 1), (1, 0), (1, 1))):
        pairs = (f"{a} {qubit(i + y, j + x)}" for a, (i, j) in zip(check, at))
        gates += [f"{gate} {' '.join(pairs)}", "TICK"]
    data, ancillas = (" ".join(map(str, some)) for some in (range(len(at)), check))
    places = [f"QUBIT_COORDS({j}, {i}) {q}" for q, (i, j) in enumerate(at)]
    places += [f"QUBIT_COORDS({j + 0.5}, {i + 0.5}) {a}" for a, (i, j) in zip(check, at)]
    layer = [f"RX {ancillas}", "TICK", *gates, f"MX {ancillas}", "TICK"]
    changes = [f"DETECTOR rec[{-k}] rec[{-k - len(at)}]" for k in range(1, len(at) + 1)]
    changes += [changes[0].replace("DETECTOR", "OBSERVABLE_INCLUDE(0)")]
    return stim.Circuit("\n".join([*places, f"R {data}", *layer, *layer, *changes]))


def perfect_syndrome(L, p, bias):
    probabilities = independent(*paulis(p, bias))
    return error_model(
        (q, flips) for x, z in one_layer(L) for q, flips in zip(probabilities, (x, x ^ z, z))
    )


def many_layers(L):
    """The same on L x L faces in every one of L layers."""
    for t in range(L):
        for i in range(L):
            for j in range(L):
                face = lambda i, j: f"D{(t * L + i % L) * L + j % L}"
                lines = {name for name, here in (("L0", i == 0), ("L1", j == 0)) if here}
                diagonal = {"L2"} if (i + j) % L == 0 else set()
                yield (
                    {face(i - 1, j - 1), face(i, j)} | lines | diagonal,
                    {face(i - 1, j), face(i, j - 1)} | lines,
                )


def wrong_results(L):
    """A wrong result is seen as a change in this layer and in the one before."""
    for d in range(L**3):
        yield {f"D{d}", f"D{(d - L * L) % L**3}"} | ({"L3"} if d < L * L else set())


def noisy_syndromes(L, p, bias):
    x, _, z = paulis(p, bias)
    probabilities = independent(*paulis(p, bias))
    errors = [
        (q, flips) for a, b in many_layers(L) for q, flips in zip(probabilities, (a, a ^ b, b))
    ]
    return error_model(errors + [(x + z, flips) for flips in wrong_results(L)])


def matching(errors, L, p, bias, noisy=False):
    """The weights are ln((1 - p) / p_X) and ln((1 - p) / p_Z).

    A matching takes ln((1 - q) / q) for an error of probability q.
    """
    x, _, z = paulis(p, bias)
    model = [(q / (1 - p + q), flips) for pair in errors for q, flips in zip((x, z), pair)]
    return Matching.from_detector_error_model(
        error_model(model + [(x + z, flips) for flips in wrong_results(L) if noisy])
    )


study = Study(
    paper="2009.07851",
    title="The XZZX surface code",
    authors="J. P. Bonilla Ataides, D. K. Tuckett, S. D. Bartlett, S. T. Flammia, B. J. Brown",
    journal="Nature Communications 12, 2172 (2021)",
    others=1,
    drawn=(
        "The code on 3 x 4 faces of a torus, with a check ZXXZ on each of them",
        lambda: faces(3),
    ),
    items=[
        Item(
            "L x (L + 1), bias 300",
            build=perfect_syndrome,
            decoder=lambda L, p, bias: matching(one_layer(L), L, p, bias),
        ),
        Item(
            "Noisy syndromes, L x L",
            build=noisy_syndromes,
            decoder=lambda L, p, bias: matching(many_layers(L), L, p, bias, noisy=True),
        ),
    ],
)
