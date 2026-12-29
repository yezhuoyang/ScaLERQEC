"""Every single fault must flip the same detectors and observables according to three independent
programs: scalerqec.qepg (this package's first core), scalerqec._engine (its present engine) and
Stim.
"""

import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import _engine, qepg
from scalerqec.sampling import circuit_text

from .fault_oracle import random_circuit, single_faults

ANNOTATIONS = {"DETECTOR", "OBSERVABLE_INCLUDE", "TICK", "QUBIT_COORDS", "SHIFT_COORDS"}
PROGRAMS = Path(__file__).parents[2] / "stimprograms"
# those have noise already
FILES = sorted(
    f.relative_to(PROGRAMS).as_posix()
    for f in PROGRAMS.rglob("*")
    if f.is_file() and f.parent.name not in ("cultivation", "surface_cz")
)


def rows(start, bits):
    return [frozenset(bits[a:b].tolist()) for a, b in itertools.pairwise(start)]


def law(outcomes):
    """The distribution of the flips of one channel with exclusive outcomes [(probability, flips)]."""
    total = Counter()
    for p, flips in outcomes:
        total[flips] += p
    total[frozenset()] += 1 - sum(p for p, _ in outcomes)
    return total


def engine_law(rates, sets, exclusive):
    """The same for one channel of the engine's fault table: Poisson events, of which all or only
    the first count.
    """
    if exclusive:
        some = -np.expm1(-sum(rates))
        return law([(some * r / sum(rates), s) for r, s in zip(rates, sets)])
    total = Counter({frozenset(): 1.0})
    for r, s in zip(rates, sets):
        odd = -np.expm1(-2 * r) / 2
        after = Counter()
        for flips, p in total.items():
            after[flips] += p * (1 - odd)
            after[flips ^ s] += p * odd
        total = after
    return total


def assert_same_law(a, b):
    assert all(abs(a[s] - b[s]) < 1e-12 for s in a | b), (a, b)


def compare(circuit, text):
    truth = single_faults(circuit)

    # qepg: one row for every outcome that can happen, in execution order
    graph = qepg.compile_QEPG(text)
    faults = graph.faults()
    possible = [f for f in truth if f.probability > 0]
    assert rows(faults["start"], faults["bits"]) == [f.flips for f in possible]
    np.testing.assert_allclose(faults["probability"], [f.probability for f in possible], rtol=1e-14)
    assert faults["channel"].tolist() == [f.channel for f in possible]
    assert graph.get_total_detector() == circuit.num_detectors

    # the engine: columns for the outcomes that flip something, and its own form of the law of a
    # channel
    table = _engine.compile_circuit(text, merge=False)
    assert (table.detectors, table.observables) == (circuit.num_detectors, circuit.num_observables)
    assert len(table.coin_bits) == 0 and len(table.constant) == 0
    sites = _engine.sites(text)
    places = [
        ("noise", a) if a >= 0 else ("record", r)
        for a, r in zip(sites["atom"].tolist(), sites["record"].tolist())
    ]
    sets = rows(table.start, table.bits)
    known = {(f.place, f.outcome): f for f in truth}
    channels = {}
    for place, outcome, flips, rate, group in zip(
        places, sites["outcome"].tolist(), sets, table.rate, table.group
    ):
        assert flips == known[place, outcome].flips, (place, outcome)
        channels.setdefault(known[place, outcome].channel, []).append((rate, flips, group))
    exact = {}
    for f in truth:
        exact.setdefault(f.channel, []).append((f.probability, f.flips))
    for channel, outcomes in exact.items():
        rates, flips, groups = zip(*channels.get(channel, [(0.0, frozenset(), 0)]))
        assert len(set(groups)) == 1
        assert_same_law(law(outcomes), engine_law(rates, flips, groups[0] > 0))
    return sum(bool(f.flips) for f in truth)


@pytest.mark.parametrize("block", range(10))
def test_random_circuits(block):
    flipping = 0
    for seed in range(20 * block, 20 * block + 20):
        text = random_circuit(np.random.default_rng(seed))
        flipping += compare(stim.Circuit(text), text)
    assert flipping > 500


@pytest.mark.parametrize(
    "task",
    [
        "repetition_code:memory",
        "surface_code:rotated_memory_x",
        "surface_code:unrotated_memory_z",
        "color_code:memory_xyz",
    ],
)
def test_circuits_of_stim(task):
    noise = dict(
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.02,
        after_reset_flip_probability=0.03,
        before_round_data_depolarization=0.004,
    )
    circuit = stim.Circuit.generated(task, distance=3, rounds=4, **noise)
    assert compare(circuit, circuit_text(circuit)) > 200


def with_sites(circuit, p):
    """The circuit with DEPOLARIZE1(p) at the fault sites that qepg gives to a circuit without
    noise.
    """
    lines = []
    for ins in circuit.flattened():
        kind = stim.gate_data(ins.name)
        for group in ins.target_groups():
            controlled = any(t.is_measurement_record_target or t.is_sweep_bit_target for t in group)
            if (
                ins.name != "MPAD"
                and (kind.is_unitary or kind.produces_measurements)
                and not controlled
            ):
                lines.append(f"DEPOLARIZE1({p}) {' '.join(str(t.value) for t in group)}")
            product = (
                stim.target_combined_paulis(group)
                if ins.name in ("MPP", "SPP", "SPP_DAG")
                else group
            )
            if ins.name not in ANNOTATIONS:
                lines.append(str(stim.CircuitInstruction(ins.name, product)))
        if ins.name in ANNOTATIONS:
            lines.append(str(ins))
    return "\n".join(lines)


def fingerprints(start, bits):
    """One 64-bit number for every set bits[start[i] : start[i + 1]]: 0 for the empty set.

    Two different sets have the same number with probability 2^-64. (Python sets would be too slow
    for the large files.)
    """
    keys = np.random.default_rng(0).integers(1, 2**64, int(bits.max()) + 1, dtype=np.uint64)
    total = np.bitwise_xor.accumulate(np.concatenate([np.zeros(1, np.uint64), keys[bits]]))
    return total[start[1:]] ^ total[start[:-1]]


@pytest.mark.parametrize("name", FILES)
def test_bundled_circuits(name):
    text = (PROGRAMS / name).read_text()
    circuit, p = stim.Circuit(text), 0.001
    noisy = with_sites(circuit, p)
    faults = qepg.compile_QEPG(text).faults(error_rate=p)
    written = qepg.compile_QEPG(noisy).faults()
    for key in ("channel", "probability", "start", "bits", "sites", "paulis"):
        np.testing.assert_array_equal(faults[key], written[key])
    flips = fingerprints(faults["start"], faults["bits"])
    some = flips != 0

    # the engine: the same flips for the same errors
    table, sites = _engine.compile_circuit(noisy, merge=False), _engine.sites(noisy)
    place = 4 * sites["atom"].astype(np.int64) + sites["outcome"]
    order = np.argsort(place)
    np.testing.assert_array_equal(
        place[order], (4 * faults["sites"].astype(np.int64) + faults["paulis"])[some]
    )
    np.testing.assert_array_equal(fingerprints(table.start, table.bits)[order], flips[some])

    # Stim: X, Y, Z are independent errors of probability q, and m faults with the same flips are
    # one error of probability (1 - (1 - 2 q)^m) / 2
    q = (1 - np.sqrt(1 - 4 * p / 3)) / 2
    start, bits, probability = [0], [], []
    for e in stim.Circuit(noisy).detector_error_model().flattened():
        if e.type == "error":
            bits += [
                t.val + (0 if t.is_relative_detector_id() else circuit.num_detectors)
                for t in e.targets_copy()
            ]
            start.append(len(bits))
            probability += e.args_copy()
    theirs = fingerprints(np.array(start), np.array(bits))
    order = np.argsort(theirs)
    ours, number = np.unique(flips[some], return_counts=True)
    np.testing.assert_array_equal(theirs[order], ours)
    np.testing.assert_allclose(
        (np.log1p(-2 * np.array(probability)) / np.log1p(-2 * q))[order], number, rtol=0, atol=1e-6
    )
