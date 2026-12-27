"""Tesseract (Aghababaie Beni, Higgott and Shutty, arXiv:2503.10988): the decoder that the authors
compare theirs with.

Reproduced: the logical error rates of bivariate bicycle codes with BP+OSD. The noise is SI1000, so
the circuits have CZ gates and Hadamard gates. The paper shows rates per round, with two formulas in
two figures. So the rates are compared per shot.

The authors' decoder itself, a search for the most likely error, is not part of ScaLERQEC.
"""

from functools import partial

import numpy as np
import stim
from compare import Choice, Item, Study
from ldpc import BpOsdDecoder
from s2406_18655 import FromLdpc

from scalerqec import SI1000NoiseModel, codes


def text(name, targets):
    return f"{name} {' '.join(map(str, np.ravel(targets)))}"


def memory(code, rounds, turns, seen, together):
    """A memory experiment for the logical Z operators with CZ gates, without noise.

    The checks have the time steps of `code.schedule`. The data qubits get Hadamard gates in the
    same steps as the ancillas and after the steps `turns`, not wherever a CNOT gate would need one.
    (That is the rule of `codes.with_cz`, and it takes more steps.)

    Args:
        seen: The kinds of checks that have detectors, "Z" or "XZ".
        together: The data qubits are reset and measured together with the ancillas, or in steps of
            their own.
    """
    n, half = code.n, len(code.hx)
    data, ancillas = np.arange(n), np.arange(n, n + half + len(code.hz))
    steps = np.vstack(code.schedule)  # of the X checks and then of the Z checks
    is_x = np.arange(len(steps)) < half
    last = steps.max()

    body, frame = [], np.zeros(n, bool)
    # the gates with X checks need a data qubit in the X frame
    for begin, end in zip([0, *turns], [*turns, last]):
        used = (steps > begin) & (steps <= end)
        new = np.where(used.any(0), used[is_x].any(0), frame)
        assert not (used[is_x].any(0) & used[~is_x].any(0)).any()
        body.append(text("H", [*data[new != frame], *([] if begin else ancillas)]))
        body += [
            text("CZ", np.argwhere(steps == step) + [n, 0]) for step in range(begin + 1, end + 1)
        ]
        frame = new
    body.append(text("H", [*data[frame], *ancillas]))

    circuit = "" if together else text("R", data) + "\nTICK\n"
    size = len(ancillas)
    for t in range(rounds):
        extra = n if together and t == rounds - 1 else 0  # so many results of data qubits follow
        reset = text("R", [*ancillas, *(data if together and t == 0 else [])])
        readout = text("M", [*ancillas, *(data if extra else [])])
        circuit += ("TICK\n" if t else "") + "\nTICK\n".join([reset, *body, readout]) + "\n"
        for i in range(size):
            if (t and "X" in seen) if is_x[i] else True:
                circuit += f"DETECTOR({i}, {t}) rec[{i - size - extra}]" + (
                    f" rec[{i - 2 * size - extra}]\n" if t else "\n"
                )
    if not together:
        circuit += "TICK\n" + text("M", data) + "\n"
    for i, row in enumerate(code.hz):
        records = [f"rec[{q - n}]" for q in np.flatnonzero(row)] + [f"rec[{half + i - size - n}]"]
        circuit += text(f"DETECTOR({half + i}, {rounds})", records) + "\n"
    for i, row in enumerate(code.logicals[1]):
        circuit += (
            text(f"OBSERVABLE_INCLUDE({i})", [f"rec[{q - n}]" for q in np.flatnonzero(row)]) + "\n"
        )
    return stim.Circuit(circuit)


def bicycle_memory(code, rounds, p):
    """The seven steps of CZ gates are those of Bravyi et al. They depend on the order of the terms,
    which is another one for n = 90.
    """
    code = (
        codes.bicycle_code(15, 3, "x^9 + y + y^2", "x^7 + 1 + x^2")
        if code == "[[90,8,10]]"
        else codes.bicycle_code(code)
    )
    return SI1000NoiseModel(p).apply(memory(code, rounds, (2, 5), "Z", together=False))


def bp_osd():
    """BP+OSD of the package ldpc: product-sum, 30 iterations and a combination sweep of order 60.

    The paper does not state the settings. These are the defaults of stimbposd, a package of one of
    its authors, and they reproduce the figure of the appendix, about [[72,12,6]] with uniform
    noise: 0.0262(30) and 0.0035(3) for the published 0.0233 and 0.0035. The defaults of ldpc itself
    (min-sum, OSD-0 and as many iterations as there are errors) do so too, with 0.0232(22) and
    0.0039(5), but take much longer. Other settings give 0.8 to 2.5 times the published rates.
    """
    options = {"bp_method": "product_sum", "max_iter": 30, "osd_method": "osd_cs", "osd_order": 60}
    return partial(FromLdpc, BpOsdDecoder, options)


study = Study(
    paper="2503.10988",
    title="Tesseract: a search-based decoder for quantum error correction",
    authors="L. Aghababaie Beni, O. Higgott, N. Shutty",
    journal="arXiv:2503.10988 (2025)",
    others=1,
    choices=[
        Choice(
            "The settings of BP+OSD, which the paper does not state, are the defaults of the package stimbposd. They reproduce "
            "another figure of the paper.",
            "Other settings give 0.8 to 2.5 times the rates of that figure.",
            looked=True,
        )
    ],
    items=[
        Item("Bicycle codes, BP+OSD", build=bicycle_memory, decoder=bp_osd),
    ],
)
