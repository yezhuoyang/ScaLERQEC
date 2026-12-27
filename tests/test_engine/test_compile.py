"""The circuit compiler: what every error flips, and the exact law of a shot, against oracles made
of Stim and numpy.

compile_oracle.Truth gets the flips of every error from Stim's forward frame simulator, and the
channels from their definitions; compile_law computes the law of a shot from them, and from a fault
table. Neither shares code with the compiler.
"""

import numpy as np
import pytest
import stim
from compile_law import (
    as_sets,
    characters,
    distribution,
    informative_characters,
    parts_of_channels,
    parts_of_table,
    reduced_basis,
)
from compile_oracle import PAULI2, RandomCircuit, Truth, atoms
from scipy.stats import chi2

from scalerqec import _engine

SPECIAL = [0, 0.5, 0.75, 15 / 16, 1, 1e-15, 1e-9, 1e-3, 0.1, 0.3]


def special(rng):
    return SPECIAL[rng.integers(len(SPECIAL))] if rng.random() < 0.7 else rng.random()


def tiny(rng):
    return 10.0 ** rng.integers(-20, -2) * rng.uniform(1, 3)


class TinyCircuit(RandomCircuit):
    """All probabilities are between 1e-20 and 3e-3, also next to each other in one channel."""

    def __init__(self, rng, qubits):
        super().__init__(rng, qubits, tiny)

    def disjoint(self, count):
        return ",".join(f"{tiny(self.rng) * (self.rng.random() < 0.7):.17g}" for _ in range(count))


def random_circuit(seed, make=lambda rng, n: RandomCircuit(rng, n, special), length=40):
    rng = np.random.default_rng(seed)
    text = make(rng, int(rng.integers(3, 7))).block(length)
    return text, stim.Circuit(text), rng


def check_law(text, circuit, rng, tolerance=None):
    """With a tolerance, also the probability of every shot must be right: up to 2e-6 of itself,
    plus the tolerance.
    """
    truth, bits = Truth(circuit), circuit.num_detectors + circuit.num_observables
    s, want = informative_characters(truth.coins, bits, rng), parts_of_channels(truth)
    for merge in (True, False):
        table = _engine.compile_circuit(text, merge=merge)
        coins, got = as_sets(table.coin_start, table.coin_bits), parts_of_table(table)
        # all other characters are 0
        assert len(reduced_basis(coins)) == len(reduced_basis([*coins, *truth.coins])), text
        np.testing.assert_allclose(
            characters(got, s), characters(want, s), rtol=0, atol=1e-12, err_msg=text
        )
        if tolerance is not None and bits <= 12:
            np.testing.assert_allclose(
                distribution(got, bits),
                distribution(want, bits),
                rtol=2e-6,
                atol=tolerance,
                err_msg=text,
            )


@pytest.mark.parametrize("part", range(4))
def test_flips_of_every_error(part):
    nonempty = 0
    for seed in range(50 * part, 50 * (part + 1)):
        text, circuit, _ = random_circuit(seed)
        truth = Truth(circuit)
        got = _engine.sensitivities(text)
        x, z, rec, coins = (
            as_sets(got[k + "_start"], got[k + "_bits"]) for k in ("x", "z", "rec", "coin")
        )
        assert list(zip(got["atom"].tolist(), got["qubit"].tolist(), x, z)) == truth.pairs, text
        assert rec == truth.rec, text
        assert set(coins) == truth.coins and len(coins) == len(truth.coins), text
        for name in ("x", "z", "rec", "coin"):  # sorted, no duplicates
            starts = got[name + "_start"][1:-1]
            assert (
                np.delete(
                    np.diff(got[name + "_bits"].astype(np.int64)),
                    starts[(starts > 0) & (starts < len(got[name + "_bits"]))] - 1,
                )
                > 0
            ).all()
        nonempty += sum(map(bool, x + z + rec))
    assert nonempty > 1000


@pytest.mark.parametrize("part", range(4))
def test_law_with_special_probabilities(part):
    """Probabilities 0, 1/2, 3/4, 15/16, 1 and tiny ones: coins, constant flips and exclusive
    groups.
    """
    for seed in range(50 * part, 50 * (part + 1)):
        check_law(*random_circuit(seed))


@pytest.mark.parametrize("part", range(4))
def test_law_with_tiny_probabilities(part):
    for seed in range(50 * part, 50 * (part + 1)):
        check_law(*random_circuit(seed, TinyCircuit), tolerance=0)


# One qubit in a Bell pair with another one, so that I, X, Y and Z are told apart.
BELL = "R 0 1\nH 0\nCX 0 1\n{}\nCX 0 1\nH 0\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n"
BELL2 = "R 0 1 2 3\nH 0 2\nCX 0 1 2 3\n{}\nCX 0 1 2 3\nH 0 2\nM 0 1 2 3\n" + "".join(
    f"DETECTOR rec[-{k}]\n" for k in (1, 2, 3, 4)
)
HERALD = (
    "R 0 1\nH 0\nCX 0 1\n{}\nDETECTOR rec[-1]\nCX 0 1\nH 0\nM 0 1\nDETECTOR rec[-1]\nDETECTOR "
    "rec[-2]\n"
)
HALF = "{0},{0},{0}"


@pytest.mark.parametrize(
    "frame, noise",
    [
        *[
            (BELL, f"DEPOLARIZE1({p}) 0")
            for p in (0, 1e-300, 0.3, 0.75, 0.7499999999, 0.7500000001, 0.9, 1)
        ],
        *[
            (BELL, f"PAULI_CHANNEL_1({p}) 0")
            for p in (
                "0.25,0.25,0.25",
                "0.5,0,0.5",
                "0.2,0.3,0.5",
                "0.5,0,0",
                "0,1,0",
                "0.45,0.05,0.05",
                "0.1,0.4,0.4",
                "0.09,0.01,0.09",
                "1e-18,0,1e-3",
                "1e-18,1e-21,1e-3",
                "0.3,0.3,0.3",
                "0.3333333333333333,0.3333333333333333,0.3333333333333334",
            )
        ],
        *[(BELL2, f"DEPOLARIZE2({p}) 0 2") for p in (0.2, 15 / 16, 0.95, 1)],
        (BELL2, "PAULI_CHANNEL_2(" + ",".join(["0.0625"] * 15) + ") 0 2"),
        # Z, X, Y on one qubit and I or X on the other: coins only
        (BELL2, "PAULI_CHANNEL_2(" + ",".join(["0.125"] * 7 + ["0"] * 8) + ") 0 2"),
        (BELL2, "PAULI_CHANNEL_2(" + ",".join(["0"] * 14 + ["1"]) + ") 0 2"),
        *[(HERALD, f"HERALDED_ERASE({p}) 0") for p in (0, 0.2, 0.8, 1)],
        *[
            (HERALD, f"HERALDED_PAULI_CHANNEL_1({p}) 0")
            for p in (
                "0.1,0.2,0.3,0.4",
                "1,0,0,0",
                "0.5,0,0,0.5",
                "0.1,0,0,0",
                "0,0,0,0.7",
                "0.25,0.25,0.25,0.25",
                "0.3,0.1,0,0",
            )
        ],
        (BELL, "E(0.2) X0\nELSE_CORRELATED_ERROR(0.5) Z0\nELSE_CORRELATED_ERROR(0.3) Y0 Y0 Y0"),
        (BELL, "E(1) X0\nELSE_CORRELATED_ERROR(0.5) Z0"),
        (
            BELL,
            "E(0.25) X0\nELSE_CORRELATED_ERROR(0.3333333333333333) Z0\nELSE_CORRELATED_ERROR(0.5) "
            "Y0",
        ),
        (BELL, "E(0.4) X0\nX_ERROR(0.1) 0\nELSE_CORRELATED_ERROR(0.5) Z0"),
        (BELL, "ELSE_CORRELATED_ERROR(0.4) X0\nELSE_CORRELATED_ERROR(0.4) Z0\nE(0.1) Y0"),
        (BELL, "E(0.3)\nELSE_CORRELATED_ERROR(0.5) Z0"),
        (BELL, "REPEAT 3 {\nELSE_CORRELATED_ERROR(0.2) X0\n}\nE(0.6) Z0"),
        (BELL, "X_ERROR(0.5) 0\nX_ERROR(0.5) 0"),
        (BELL, "X_ERROR(1) 0\nX_ERROR(0.9) 0"),
        # The parts that flip nothing add up to 0.5000000000000001 here, which once gave an infinite
        # rate.
        (BELL, "E(0.5) X0\nELSE_CORRELATED_ERROR(0.1)\nELSE_CORRELATED_ERROR(0.39270660561947923)"),
        (
            BELL,
            "E(0.1) X0" + "\nELSE_CORRELATED_ERROR(0.01) Z0\nELSE_CORRELATED_ERROR(0.02) Y0" * 50,
        ),
    ],
)
def test_law_of_one_channel(frame, noise):
    text = frame.format(noise)
    truth = Truth(stim.Circuit(text))
    assert not truth.coins
    check_law(text, stim.Circuit(text), np.random.default_rng(0), tolerance=1e-15)


@pytest.mark.parametrize(
    "p",
    [
        "1e-18,0,1e-3",
        "1e-18,1e-21,1e-3",
        "0.2,3e-12,1e-12",
        "0.093,1.82e-12,9.4e-13",
        "2e-12,0.1,1e-12",
        "8e-14,5e-14,0.06",
        "0.01,1e-16,3e-15",
    ],
)
def test_improbable_errors_next_to_likely_ones_keep_their_digits(p):
    """The rates of independent columns are differences, so that rounding would show here."""
    text = BELL.format(f"PAULI_CHANNEL_1({p}) 0")
    check_law(text, stim.Circuit(text), np.random.default_rng(0), tolerance=0)


@pytest.mark.parametrize("errors, columns, groups", [(6, 6, 0), (7, 127, 1)])
def test_chains_of_all_combinations_of_errors(errors, columns, groups):
    """An E chain that says which of some independent errors happen.

    The compiler finds them if there are at most 64 outcomes.
    """
    p, left, text = np.linspace(0.05, 0.4, errors), 1.0, ""
    for outcome in range(1, 2**errors):
        happen = (outcome >> np.arange(errors) & 1).astype(bool)
        chance = np.where(happen, p, 1 - p).prod()
        text += (
            f"ELSE_CORRELATED_ERROR({chance / left:.17g}) "
            + " ".join(f"X{i}" for i in np.flatnonzero(happen))
            + "\n"
        )
        left -= chance
    text += f"M {' '.join(map(str, range(errors)))}\n" + "".join(
        f"DETECTOR rec[-{k + 1}]\n" for k in range(errors)
    )
    table = _engine.compile_circuit(text)
    assert (len(table.rate), table.groups) == (columns, groups)
    check_law(text, stim.Circuit(text), np.random.default_rng(0), tolerance=1e-15)


def test_probabilities_that_add_up_to_slightly_more_than_one():
    """Stim accepts sums up to 1.0000001, and scales them to 1."""
    p = np.array([0.4, 0.3, 0.30000009])
    for merge in (True, False):
        table = _engine.compile_circuit(
            BELL.format(f"PAULI_CHANNEL_1({','.join(map(str, p))}) 0"), merge=merge
        )
        np.testing.assert_allclose(
            np.sort(distribution(parts_of_table(table), 2)),
            np.append(0, np.sort(p / p.sum())),
            atol=1e-15,
        )


def test_channels_become_as_few_columns_as_possible():
    """Independent columns are merged and fast to sample, groups are not: use a group only if there
    is no other way.
    """

    def shape(noise, frame=BELL):
        t = _engine.compile_circuit(frame.format(noise))
        return len(t.rate), t.groups, len(t.coin_start) - 1, len(t.constant)

    assert shape("DEPOLARIZE1(0.1) 0\nDEPOLARIZE1(0.2) 0") == (3, 0, 0, 0)
    # independent X and Z flips of probability 0.1
    assert shape("PAULI_CHANNEL_1(0.09,0.01,0.09) 0") == (2, 0, 0, 0)
    assert shape("DEPOLARIZE1(0.75) 0") == (0, 0, 2, 0)
    assert shape("DEPOLARIZE1(0.8) 0")[:3] == (3, 1, 0)
    assert shape("X_ERROR(0.5) 0") == (0, 0, 1, 0)
    assert shape("X_ERROR(0.9) 0") == (1, 0, 0, 1)
    assert shape("PAULI_CHANNEL_1(0.1,0,0.1) 0") == (2, 1, 0, 0)
    assert shape("PAULI_CHANNEL_1(0.45,0.05,0.05) 0") == (1, 0, 1, 0)
    assert shape("HERALDED_ERASE(0.1) 0", HERALD) == (4, 1, 0, 0)
    assert shape("HERALDED_ERASE(1) 0", HERALD) == (0, 0, 2, 1)
    # nobody looks at the herald
    assert shape("HERALDED_ERASE(0.1) 0", HERALD.replace("DETECTOR rec[-1]\nCX", "CX")) == (
        3,
        0,
        0,
        0,
    )


def test_equal_faults_far_apart_are_one_column():
    qubits = " ".join(map(str, range(3000)))
    table = _engine.compile_circuit(
        f"X_ERROR(0.1) {qubits}\nX_ERROR(0.2) {qubits}\nM {qubits}\n"
        + "".join(f"DETECTOR rec[-{k}]\n" for k in range(1, 3001))
    )
    assert len(table.rate) == 3000
    np.testing.assert_allclose(table.rate, -(np.log1p(-0.2) + np.log1p(-0.4)) / 2, rtol=1e-14)


def test_different_faults_with_equal_hashes_stay_apart():
    """The hash of a set, repeated here, is the XOR of the hashes of its bits.

    So some set D has the hash 0, and any set S has the hash of S ^ D.
    """
    space, detectors = {}, 66  # highest bit: (a XOR of hashes, which bits it is made of)
    for bit in range(detectors - 1):
        h = (bit + 1) * 0x9E3779B97F4A7C15 % 2**64
        h = (h ^ h >> 32) * 0xD6E8FEB86659FD93 % 2**64
        h, of = h ^ h >> 32, 1 << bit
        while h and h.bit_length() in space:
            h, of = h ^ space[h.bit_length()][0], of ^ space[h.bit_length()][1]
        if h == 0:
            break
        space[h.bit_length()] = h, of
    assert h == 0
    errors = " ".join(f"X{i}" for i in range(detectors) if (of | 1 << detectors - 1) >> i & 1)
    table = _engine.compile_circuit(
        f"E(0.1) {errors}\nX_ERROR(0.2) {detectors - 1}\nM {' '.join(map(str, range(detectors)))}\n"
        + "".join(f"DETECTOR rec[{i - detectors}]\n" for i in range(detectors))
    )
    assert len(table.rate) == 2 and sorted(map(len, as_sets(table.start, table.bits))) == [
        1,
        of.bit_count() + 1,
    ]


def test_sites():
    """Every column of an unmerged table is what sites() says: the given errors on the given qubits."""
    columns = 0
    for seed in range(60):
        text, circuit, _ = random_circuit(
            seed, lambda rng, n: RandomCircuit(rng, n, lambda r: r.uniform(0, 0.4))
        )
        truth, table, sites = (
            Truth(circuit),
            _engine.compile_circuit(text, merge=False),
            _engine.sites(text),
        )
        flips = {}
        for atom, qubit, x, z in truth.pairs:
            flips.setdefault(atom, []).append((qubit, x, z))
        noisy = [
            (name, [t.value for t in targets if t.is_qubit_target or t.pauli_type != "I"], targets)
            for name, targets, _ in atoms(circuit)
            if stim.gate_data(name).is_noisy_gate
            and not stim.gate_data(name).produces_measurements
            and "I_ERROR" not in name
            or name.startswith("HERALDED")
        ]
        # The qubits of every measurement, and none for MPAD.
        measured = [
            [t.value for t in targets if name != "MPAD"]
            for name, targets, _ in atoms(circuit)
            if stim.gate_data(name).produces_measurements
        ]
        lines = text.split("\n")
        always = {}  # what the likeliest outcome of the atom flips, if that is not "nothing"
        got = as_sets(table.start, table.bits)
        qubits = [
            sites["qubit_bits"][a:b].tolist()
            for a, b in zip(sites["qubit_start"][:-1], sites["qubit_start"][1:])
        ]
        assert (
            len(got)
            == len(sites["line"])
            == len(sites["atom"])
            == len(sites["record"])
            == len(sites["outcome"])
            == len(qubits)
        )
        order = []
        for bits, line, atom, record, outcome, where in zip(
            got, *(sites[k].tolist() for k in ("line", "atom", "record", "outcome")), qubits
        ):
            name = stim.gate_data(lines[line - 1].split("(")[0].split()[0]).name
            columns += 1
            if atom < 0:
                assert (
                    stim.gate_data(name).produces_measurements
                    and outcome == 1
                    and bits == truth.rec[record]
                    and where == measured[record]
                )
                continue
            order.append(atom)
            kind, targets, paulis = noisy[atom]
            assert name == kind and where == targets
            if name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
                error = [name[0]]
            elif name in ("E", "ELSE_CORRELATED_ERROR"):
                error = [t.pauli_type for t in paulis]
            elif name.startswith("HERALDED"):
                error = ["IXYZ"[outcome - 4]] if outcome else []
            elif len(targets) == 2:
                error = PAULI2[outcome - 1] if outcome else []
            else:
                error = ["IXYZ"[outcome]]
            want = truth.rec[record] if name.startswith("HERALDED") and outcome else frozenset()
            if outcome:
                for (_, x, z), e in zip(flips[atom], error):
                    want = (
                        want ^ (x if e in "XY" else frozenset()) ^ (z if e in "YZ" else frozenset())
                    )
            shift = want ^ bits
            assert always.setdefault(atom, shift) == shift or name in ("E", "ELSE_CORRELATED_ERROR")
        assert order == sorted(order)
        total = frozenset()
        for shift in always.values():
            total ^= shift
        if "CORRELATED" not in text and "E(" not in text:
            assert total == frozenset(table.constant.tolist())
    assert columns > 1000


@pytest.mark.parametrize("part", range(4))
def test_shares(part):
    """Every column of the merged table is the sum of its shares, and every share flips what its fault flips, up to coins
    and to what the likeliest outcome of its channel flips.
    """
    columns, joined = 0, 0
    for seed in range(50 * part, 50 * (part + 1)):
        text, _, _ = random_circuit(seed, *[TinyCircuit] * (seed % 5 == 0))
        table, (shares, sites) = (
            _engine.compile_circuit(text),
            _engine.compile_sites(text, shares=True),
        )
        for name in ("coin_start", "coin_bits", "constant"):
            assert np.array_equal(getattr(table, name), getattr(shares, name)), text
        want, got = ({}, {})
        for t, sums in ((table, want), (shares, got)):
            for bits, group, rate in zip(as_sets(t.start, t.bits), t.group.tolist(), t.rate):
                sums[bits, group] = sums.get((bits, group), 0) + rate
        assert want.keys() == got.keys() and table.groups == shares.groups, text
        np.testing.assert_allclose(
            [got[k] for k in want], [*want.values()], rtol=1e-12, err_msg=text
        )
        apart, places = _engine.compile_sites(text)
        which = zip(*(places[k].tolist() for k in ("atom", "record", "outcome")))
        effect = dict(zip(which, as_sets(apart.start, apart.bits)))
        coins = as_sets(table.coin_start, table.coin_bits)
        rank, always = len(reduced_basis(coins)), {}
        for atom, record, outcome, bits in zip(
            *(sites[k].tolist() for k in ("atom", "record", "outcome")),
            as_sets(shares.start, shares.bits),
        ):
            columns += 1
            if (atom, record, outcome) not in effect or "ELSE" in text:
                continue
            shift = effect[atom, record, outcome] ^ bits
            before = always.setdefault((atom, record), shift)
            assert len(reduced_basis([*coins, before ^ shift])) == rank, text
        joined += len(shares.rate) < len(apart.rate)
    assert columns > 1000 and joined > 5


GENERATED = [
    (task, distance, rounds)
    for task, distance in [
        ("repetition_code:memory", 5),
        ("surface_code:rotated_memory_x", 3),
        ("surface_code:rotated_memory_z", 5),
        ("surface_code:unrotated_memory_x", 3),
        ("surface_code:unrotated_memory_z", 3),
        ("color_code:memory_xyz", 5),
    ]
    for rounds in (1, 4)
]


@pytest.mark.parametrize(
    "task, distance, rounds", [g for g in GENERATED if g[0] != "color_code:memory_xyz" or g[2] > 1]
)
def test_against_the_error_models_of_stim(task, distance, rounds):
    """Stim's error model is exact for these circuits: the same symptoms, and equal rates up to
    Stim's rounding.
    """
    circuit = stim.Circuit.generated(
        task,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=0.01,
        before_round_data_depolarization=0.02,
        before_measure_flip_probability=0.03,
        after_reset_flip_probability=0.04,
    )
    want = {}
    for error in circuit.detector_error_model(allow_gauge_detectors=True).flattened():
        if error.type == "error":
            symptom = tuple(
                sorted(
                    t.val + circuit.num_detectors * t.is_logical_observable_id()
                    for t in error.targets_copy()
                    if not t.is_separator()
                )
            )
            want[symptom] = want.get(symptom, 0) - np.log1p(-2 * error.args_copy()[0]) / 2
    want.pop((), None)
    table = _engine.compile_circuit(str(circuit))
    assert table.groups == 0 and len(table.coin_bits) == 0 and len(table.constant) == 0
    assert (table.detectors, table.observables) == (circuit.num_detectors, circuit.num_observables)
    got = [tuple(sorted(s)) for s in as_sets(table.start, table.bits)]
    assert len(set(got)) == len(got) and set(got) == set(want)
    np.testing.assert_allclose(table.rate, [want[s] for s in got], rtol=1e-11)


def same_distribution(a, b):
    """The p-value of the chi-square test that two histograms with equal totals have the same law."""
    a, b = a.astype(float), b.astype(float)
    order = np.argsort(a + b)
    a, b = a[order], b[order]
    small = (a + b).cumsum() < 40  # pool rare outcomes
    a, b = (np.append(v[~small], v[small].sum()) for v in (a, b))
    keep = a + b > 0
    a, b = a[keep], b[keep]
    return chi2.sf(((a - b) ** 2 / (a + b)).sum(), len(a) - 1)


@pytest.mark.parametrize("seed", range(12))
def test_samplers_against_stim(seed):
    """Histograms of all output bits together, from Sampler, from EventSampler with Poisson numbers
    of events, and from Stim.
    """
    shots = 1 << 17
    rng = np.random.default_rng(seed)
    # feedback, MPP, noisy MPAD, gauge detectors, heralds and chains in a circuit with few output
    # bits
    while True:
        lines = (
            RandomCircuit(rng, 4, lambda r: r.choice([0.02, 0.1, 0.3, 0.5, 0.7]))
            .block(60)
            .split("\n")
        )
        text = "X_ERROR(0.1) 0\n" * (seed % 2) + "\n".join(lines)
        circuit = stim.Circuit(text)
        bits = circuit.num_detectors + circuit.num_observables
        chain = [
            i
            for i, (name, _, _) in enumerate(atoms(circuit))
            if name in ("E", "ELSE_CORRELATED_ERROR")
        ]
        # Stim carries the state of an E chain from one batch of shots to the next if a circuit
        # begins with ELSE.
        starts_with_else = (
            chain
            and next(name for i, (name, _, _) in enumerate(atoms(circuit)) if i == chain[0]) != "E"
        )
        if (
            5 <= bits <= 12
            and not starts_with_else
            and "MPP(" in text
            and "MPAD(" in text
            and "rec[-" in text
        ):
            break
    det, obs = circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    weights = 1 << np.arange(bits)
    want = np.bincount(np.hstack([det, obs]) @ weights, minlength=1 << bits)
    for merge in (True, False):
        table = _engine.compile_circuit(text, merge=merge)
        events = _engine.EventSampler(table)
        rows = events.sample(
            _engine.poisson_counts(events.total_rate, shots, seed + 100), seed + 200
        )[0]
        layout = events.layout
        flat = np.unpackbits(rows.view(np.uint8), axis=1, bitorder="little")
        by_events = np.hstack(
            [
                flat[:, : circuit.num_detectors],
                flat[:, 8 * layout.det_bytes :][:, : circuit.num_observables],
            ]
        )
        d, o = _engine.Sampler(table).bytes(shots, seed + 300)
        plain = np.hstack(
            [
                np.unpackbits(d, axis=1, bitorder="little")[:, : circuit.num_detectors],
                np.unpackbits(o, axis=1, bitorder="little")[:, : circuit.num_observables],
            ]
        )
        for sampled in (by_events, plain):
            # 12 circuits with 4 comparisons each: a correct program fails once in 20000 runs, if
            # the seeds were random.
            assert (
                same_distribution(np.bincount(sampled @ weights, minlength=1 << bits), want) > 1e-6
            ), text


def test_refusals():
    for text, message in [
        ("H 0\nLEAKAGE(0.1) 0", "line 2: LEAKAGE .*LeakageSampler"),
        ("LEAKAGE_INTERACTION(0,0,0,1) 0 1", "line 1: .*LeakageSampler"),
        ("LEVEL_TRANSITION[a] 0", "line 1: .*LeakageSampler"),
        ("REPEAT 2 {\nHERALD_LEAKAGE_EVENT 0\n}", "line 2: .*LeakageSampler"),
        ("H 0\n\nT 0", "line 3: T is not a Clifford operation; use NearCliffordSampler"),
        ("R_XX(0.5) 0 1", "line 1: .*NearCliffordSampler"),
        ("R_PAULI(0.1) X0", "line 1: .*NearCliffordSampler"),
        ("CCX 0 1 2", "line 1: .*NearCliffordSampler"),
        ("CH 0 1", "line 1: .*NearCliffordSampler"),
        ("TPP X0", "line 1: .*NearCliffordSampler"),
        (
            "M 0\nDETECTOR rec[-1] rec[-2]",
            "line 2: rec\\[-2\\] refers to a measurement before the start",
        ),
        ("CX rec[-1] 0", "line 1: rec\\[-1\\]"),
        ("OBSERVABLE_INCLUDE(0) rec[-1]\nM 0", "line 1: rec\\[-1\\]"),
        ("REPEAT 2 {\nDETECTOR rec[-1]\nM 0\n}", "line 2: rec\\[-1\\]"),
        ("H 0\nREPEAT 1000000000000 {\nX_ERROR(0.1) 0\n}", "line 2: the circuit is too large"),
        ("REPEAT 1000000 {\nREPEAT 1000000 {\n}\n}", "line [12]: the circuit is too large"),
        (
            "REPEAT 9000000000000000000 {\nREPEAT 9000000000000000000 {\nM 0\nDETECTOR "
            "rec[-1]\n}\n}",
            "line [12]: the circuit is too large",
        ),
        ("REPEAT 100000000 {\nMPAD 0 1 0 1\n}", "line 1: the circuit is too large"),
        ("NOPE", "line 1: unknown"),
    ]:
        for function in (_engine.compile_circuit, _engine.sites, _engine.sensitivities):
            with pytest.raises(ValueError, match=message):
                function(text)
    info = _engine.circuit_info(
        "T 0\nLEAKAGE(0.1) 5\nREPEAT 10 {\nM 0 1\nDETECTOR rec[-1]\n}\nOBSERVABLE_INCLUDE(4) "
        "rec[-1]"
    )
    assert info == {
        "qubits": 6,
        "measurements": 20,
        "detectors": 10,
        "observables": 5,
        "operations": 2 + 2 + 10 * (1 + 3 + 2) + 2,
        "clifford": False,
        "leakage": True,
    }


def test_empty_circuits():
    for text in ("", "H 0", "TICK\n# nothing", "M 0", "X_ERROR(0.1) 0", "M(0.1) 0"):
        table = _engine.compile_circuit(text)
        assert (
            table.detectors,
            table.observables,
            len(table.rate),
            len(table.coin_bits),
            len(table.constant),
        ) == (0, 0, 0, 0, 0)
    table = _engine.compile_circuit("DETECTOR\nOBSERVABLE_INCLUDE(2)")
    assert (table.detectors, table.observables, len(table.rate)) == (1, 3, 0)
