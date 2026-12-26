"""verified/tools/fault_table.py calculates the fault table of a circuit a second time, without the
compiler. It must agree with the compiler on circuits with any noise, and notice every damage to the
table.
"""

import pathlib
import re
import sys
import types

import numpy as np
import pytest
import stim
from compile_law import as_sets
from compile_oracle import RandomCircuit

from scalerqec import _engine

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "verified" / "tools"))
import fault_table

SPECIAL = [0, 0.5, 0.75, 15 / 16, 1, 1e-15, 1e-9, 1e-3, 0.1, 0.3]
PROBABILITIES = {
    "special": lambda rng: (
        SPECIAL[rng.integers(len(SPECIAL))] if rng.random() < 0.7 else rng.random()
    ),
    "any": lambda rng: rng.random(),
    "small": lambda rng: 10 ** rng.uniform(-20, -0.6),
}


def compare(text, table=None):
    return fault_table.compare(
        stim.Circuit(text), _engine.sensitivities(text), table or _engine.compile_circuit(text)
    )


@pytest.mark.parametrize("kind", PROBABILITIES)
def test_agrees_with_the_compiler(kind):
    refused = 0
    for seed in range(150):
        rng = np.random.default_rng(seed)
        text = RandomCircuit(rng, int(rng.integers(3, 7)), PROBABILITIES[kind]).block(40)
        for merge in (True, False):
            try:
                ok, message = compare(text, _engine.compile_circuit(text, merge=merge))
                assert ok, f"{message}\n{text}"
            except ValueError as e:
                assert "so likely" in str(e)
                refused += 1
    assert refused <= 10


@pytest.mark.parametrize(
    "noise",
    [
        "DEPOLARIZE1(0.75) 0",
        "PAULI_CHANNEL_1(0.4, 0.4, 0.1) 0",
        "PAULI_CHANNEL_1(0.1, 0.4, 0.4) 0",
        "HERALDED_ERASE(1) 0",
        "HERALDED_ERASE(0.49) 0",
        # the probability of "nothing" has only seven digits
        "PAULI_CHANNEL_1(1e-10, 0.999999999, 3e-10) 0",
        # without the coin of the first, the second is another coin
        "Z_ERROR(0.5) 0\nPAULI_CHANNEL_1(0.25, 0.25, 0) 0",
        "E(0.1) X0\nELSE_CORRELATED_ERROR(0.4444444444444444) X0",
        "E(0.3) X0\nELSE_CORRELATED_ERROR(0.1) Z0\nELSE_CORRELATED_ERROR(0.2) Y0",
        "ELSE_CORRELATED_ERROR(0.2) Y0",
        "X_ERROR(0.6) 0\nDEPOLARIZE1(0.1) 0",
        "PAULI_CHANNEL_1(0, 0, 0) 0",
        "I_ERROR(0.1) 0",
    ],
)
def test_strange_noise(noise):
    """On one half of a Bell pair, so that X and Z errors flip different outputs."""
    heralds = noise.startswith("HERALDED")
    text = (
        f"R 0 1\nH 0\nCX 0 1\n{noise}\nMXX 0 1\nMZZ(0.01) 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]"
        + heralds * "\nDETECTOR rec[-3]"
    )
    for merge in (True, False):
        ok, message = compare(text, _engine.compile_circuit(text, merge=merge))
        assert ok, message


def test_one_outcome_that_is_almost_certain():
    """The others then get their probabilities from differences of numbers close to 1, which is no
    reason for a false alarm.
    """
    rng = np.random.default_rng(1)
    for _ in range(30):
        p = 10 ** rng.uniform(-12, -5, 16)
        p[rng.integers(15)] = 0
        p[p == 0] = 1 - p.sum()
        text = (
            f"R 0 1 2 3\nH 0 1\nCX 0 2 1 3\nPAULI_CHANNEL_2({','.join(map(str, p[:15]))}) 0 1\nMXX "
            "0 2 1 3\nMZZ 0 2 1 3\n"
        )
        ok, message = compare(text + "".join(f"DETECTOR rec[-{k}]\n" for k in range(1, 5)))
        assert ok, message


# Halves of Bell pairs, so that X and Z errors on qubits 0 to 4 flip outputs of their own; and a
# table with every kind of part: independent and exclusive faults, a chain, a set that is always
# flipped, and a coin.
EVERYTHING = (
    """
    R 0 1 2 3 4 5 10 11 12 13 14
    H 0 1 2 3 4
    CX 0 10 1 11 2 12 3 13 4 14
    DEPOLARIZE2(0.01) 0 1
    DEPOLARIZE1(0.02) 2
    PAULI_CHANNEL_1(0.01, 0, 0.03) 3
    HERALDED_ERASE(0.02) 4
    E(0.01) X0 X1
    ELSE_CORRELATED_ERROR(0.02) Z2 X3
    ELSE_CORRELATED_ERROR(0.03) Y4
    X_ERROR(1) 1
    X_ERROR(0.5) 5
    MXX(0.005) 0 10 1 11 2 12 3 13 4 14
    MZZ 0 10 1 11 2 12 3 13 4 14
    M 5
    """
    + "".join(f"DETECTOR rec[-{k}]\n" for k in range(1, 13))
    + """
    OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]
    OBSERVABLE_INCLUDE(1) rec[-3] rec[-9]"""
)


def damaged(table, change):
    """A copy of the table after `change`, which gets the sets as Python lists, and can veto."""
    t = types.SimpleNamespace(
        **{k: getattr(table, k) for k in ("detectors", "observables", "groups")},
        rate=table.rate.tolist(),
        group=table.group.tolist(),
        sets=[sorted(s) for s in as_sets(table.start, table.bits)],
        coins=[sorted(s) for s in as_sets(table.coin_start, table.coin_bits)],
        constant=table.constant.tolist(),
    )
    if change(t) is False:
        return None
    for start, bits, sets in ("start", "bits", t.sets), ("coin_start", "coin_bits", t.coins):
        setattr(t, start, np.cumsum([0] + [len(s) for s in sets]))
        setattr(t, bits, np.array([b for s in sets for b in s], dtype=np.uint32))
    t.rate, t.group, t.constant = np.array(t.rate), np.array(t.group), np.array(t.constant)
    return t


@pytest.mark.parametrize("scale", [1, 1e-6])
def test_every_damage_is_noticed(scale):
    circuit = re.sub(
        r"\((0\.\d+)\)", lambda m: f"({float(m[1]) * scale})" if m[1] != "0.5" else m[0], EVERYTHING
    ).replace("0.01, 0, 0.03", f"{0.01 * scale}, 0, {0.03 * scale}")
    table = _engine.compile_circuit(circuit)
    columns, outputs = len(table.rate), table.detectors + table.observables
    assert (
        table.groups == 3
        and len(table.constant)
        and len(table.coin_start) == 2
        and (table.group == 0).sum() > 15
    )
    assert compare(circuit, damaged(table, lambda t: None)) == (
        True,
        f"ok: {columns} columns with the rates of the noise",
    )

    changes = []
    for c in range(columns):

        def lost(t, c=c):
            del t.sets[c], t.rate[c], t.group[c]

        def twice(t, c=c):
            t.sets.append(t.sets[c]), t.rate.append(t.rate[c]), t.group.append(t.group[c])

        def slightly_likelier(t, c=c):
            t.rate[c] *= 1 + 1e-5

        def alone(t, c=c):  # out of its group
            if t.group[c] == 0:
                return False
            t.group[c] = 0

        def in_a_group(t, c=c):  # with the next column
            if t.group[c] or t.group[(c + 1) % columns]:
                return False
            t.group[c] = t.group[(c + 1) % columns] = t.groups + 1

        def exchanged(t, c=c):
            if t.rate[c] == t.rate[c - 1]:
                return False
            t.rate[c], t.rate[c - 1] = t.rate[c - 1], t.rate[c]

        changes += [lost, twice, slightly_likelier, alone, in_a_group, exchanged]
        changes += [
            lambda t, c=c, b=b: t.sets.__setitem__(c, sorted(set(t.sets[c]) ^ {b}))
            for b in range(outputs)
        ]
    changes += [
        lambda t, b=b: setattr(t, "constant", sorted(set(t.constant) ^ {b})) for b in range(outputs)
    ]
    changes += [lambda t, b=b: t.coins.append([b]) for b in range(outputs)]
    changes += [lambda t: t.coins.clear(), lambda t: setattr(t, "detectors", t.detectors - 1)]
    results = [
        (change.__name__, *compare(circuit, t))
        for change in changes
        if (t := damaged(table, change))
    ]
    assert len(results) > 500 and not [r for r in results if r[1] or not r[2].startswith("wrong")]


def test_messages_name_the_fault():
    text = "R 0 1\nY_ERROR(0.1) 0\nX_ERROR(0.2) 1\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]"
    without = _engine.compile_circuit(text.replace("Y_ERROR(0.1)", "Y_ERROR(0)"))
    assert compare(text, without) == (
        False,
        "wrong for 1 sets of outputs, such as a fault of Y_ERROR(0.1): rate 0 instead of "
        "0.111571775657",
    )
    assert compare(text.replace("X_ERROR(0.2)", "X_ERROR(0.3)"), _engine.compile_circuit(text)) == (
        False,
        "wrong for 1 sets of outputs, such as the faults that flip [0]: rate 0.255412811883 "
        "instead of 0.458145365937",
    )


@pytest.mark.parametrize(
    "noise, reason",
    [
        ("DEPOLARIZE1(0.9) 0", "so likely"),
        ("HERALDED_ERASE(0.5) 0", "so likely"),
        (
            "E(0.01) X0\n" + "".join(f"ELSE_CORRELATED_ERROR(0.01) X{q}\n" for q in range(1, 11)),
            "a chain of more than 10",
        ),
    ],
)
def test_what_it_cannot_judge(noise, reason):
    others = " ".join(map(str, range(1, 11)))
    text = f"R 0 11 {others}\nH 0\nCX 0 11\n{noise}\nMXX 0 11\nMZZ 0 11\nM {others}\n" + "".join(
        f"DETECTOR rec[-{k}]\n" for k in range(1, 13 + noise.startswith("HERALDED"))
    )
    with pytest.raises(ValueError, match=reason):
        compare(text)
