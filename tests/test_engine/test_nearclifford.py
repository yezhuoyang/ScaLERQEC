"""Tests of NearCliffordSampler.

Most of them are exact. For given noise events, `law` returns all possible rows of a shot and their
probabilities. Summed over all combinations of events this is the complete law of a circuit. It is
compared with the density matrices of nearclifford_oracle.py, which shares no code with the engine.
Statistical tests show that the samplers draw from this law, and compare them with Clifft. Their
seeds are fixed, and with other seeds a correct program would fail them less than once in 10^4 runs.
Some tests also check that their random circuits are varied enough; these limits fit the given
seeds.
"""

import itertools
import math
import re

import numpy as np
import pytest
import stim
from nearclifford_oracle import Oracle
from scalerqec._engine import NearCliffordSampler, poisson_counts
from scipy import stats

UNITARY = {name: gate for name, gate in stim.gate_data().items() if gate.is_unitary}
ONE = [name for name, gate in UNITARY.items() if gate.is_single_qubit_gate]
TWO = [name for name, gate in UNITARY.items() if gate.is_two_qubit_gate]


# ---- random circuits


def targets(rng, q, size):
    """Of one operation on the first ones of the qubits q, or of two operations on one line, which
    can share qubits.
    """
    return " ".join(
        map(str, q[:size] + (rng.permutation(q)[:size].tolist() if rng.random() < 0.2 else []))
    )


def random_noise(rng, q, leak):
    """One to three lines with noise on some of the qubits q."""
    pick = lambda options: options[rng.integers(len(options))]
    paulis = lambda: " ".join(pick("XYZ") + str(x) for x in q[: rng.integers(1, len(q) + 1)])

    def disjoint(n):
        p = rng.dirichlet(np.ones(n + 1))[:n] * pick([1, 0.3])
        p[rng.random(n) < 0.2] = 0
        return ", ".join(f"{x:.4f}" for x in p)

    kind = pick(
        ["single", "one", "two", "channel 1", "channel 2", "chain", "chain"] + ["leak"] * 6 * leak
    )
    if kind == "single":
        return f"{pick('XYZ')}_ERROR({pick([0.1, 0.5, 0.7, 1])}) {targets(rng, q, 1)}"
    if kind == "one":
        return f"DEPOLARIZE1({pick([0.1, 0.75, 0.9])}) {targets(rng, q, 1)}"
    if kind == "two":
        return f"DEPOLARIZE2({pick([0.1, 0.9375, 1])}) {targets(rng, q, 2)}"
    if kind.startswith("channel"):
        size = int(kind[-1])
        return f"PAULI_CHANNEL_{size}({disjoint(4**size - 1)}) {targets(rng, q, size)}"
    if kind == "chain":
        lines = [f"E({disjoint(1)}) {paulis()}"]
        for _ in range(rng.integers(0, 3)):
            lines += [f"{pick('HST')} {q[0]}"] * (rng.random() < 0.3)
            lines.append(f"ELSE_CORRELATED_ERROR({pick([1, 0.5, 0.3])}) {paulis()}")
        return "\n".join(lines)
    one, two = targets(rng, q, 1), targets(rng, q, 2)
    return pick(
        [
            f"LEAKAGE({pick([0.2, 0.2, 0.5, 1])}) {one}",
            f"LEAKAGE_INTERACTION({disjoint(3)}, {pick([0, 0.4, 1])}) {two}",
            f"LEVEL_TRANSITION[{pick(['any', 'back', 'blind', 'damping'])}] {one}",
        ]
    )


def random_transitions(rng):
    column = lambda: rng.dirichlet(np.full(6, 0.5))[:5]
    anything = np.array([column() for _ in range(5)]).T
    # acts on leaked and lost qubits only
    back = np.array([column() * (level > 1) for level in range(5)]).T
    # the probability to leave the levels 0 and 1 does not depend on the state
    blind = anything.copy()
    blind[:, 1] *= blind[:, 0].sum() / blind[:, 1].sum()
    damping = np.zeros((4, 4))
    damping[0, 1] = rng.uniform(0, 1)
    return {
        name: m.tolist()
        for name, m in [("any", anything), ("back", back), ("blind", blind), ("damping", damping)]
    }


def random_circuit(rng, qubits, length, noise=0, leak=False, for_clifft=False):
    """A random circuit over nearly all instructions, with at most `noise` lines with noise.

    The number of results is limited because the oracle needs a density matrix for each combination
    of them.
    """
    pick = lambda options: options[rng.integers(len(options))]
    lines, results, may_leak = (
        [f"{pick(['H', 'S', 'SQRT_Y'])} {q}" for q in range(qubits)],
        0,
        False,
    )
    repeat = not leak and not for_clifft and rng.random() < 0.2
    limit = 2 if repeat else 5

    def product(q):
        return "*".join(
            "!" * (rng.random() < 0.2) + pick("XYZ") + str(x)
            for x in q[: rng.integers(1, len(q) + 1)]
        )

    kinds = (
        [
            "one",
            "one",
            "two",
            "two",
            "two",
            "T",
            "T",
            "rotation",
            "pair",
            "product",
            "measure",
            "reset",
            "feedback",
            "three",
            "CH",
            "joint",
            "pad",
            "detector",
            "observable",
        ]
        + ["noise"] * 5 * (noise > 0)
        + ["herald"] * 2 * leak
    )
    while len(lines) < qubits + length:
        kind, q = pick(kinds), rng.permutation(qubits).tolist()
        flip = pick(["", "(0.2)", "(0.8)"]) if noise else ""
        if results == limit and kind in ("measure", "joint", "pad", "herald", "noise"):
            continue
        if kind == "one":
            lines.append(f"{pick(ONE)} {targets(rng, q, 1)}")
        elif kind == "two":
            lines.append(f"{pick(TWO)} {targets(rng, q, 2)}")
        elif kind == "T":
            lines.append(f"{pick(['T', 'T_DAG'])} {targets(rng, q, 1)}")
        elif kind == "rotation":
            lines.append(
                f"R_{pick('XYZ')}({pick([rng.uniform(-2, 2), rng.integers(-4, 5) / 2])}) "
                f"{targets(rng, q, 1)}"
            )
        elif kind == "pair":
            lines.append(f"R_{pick(['XX', 'YY', 'ZZ'])}({rng.uniform(-2, 2)}) {targets(rng, q, 2)}")
        elif kind == "product":
            lines.append(
                f"{pick(['TPP', 'TPP_DAG', 'SPP', 'SPP_DAG', 'R_PAULI(0.3)'])} {product(q)}"
            )
        elif kind == "measure":
            on = [pick(["", "!"]) + t for t in targets(rng, q, 1).split()][: limit - results]
            lines.append(f"{pick(['M', 'MX', 'MY', 'MR', 'MRX', 'MRY'])}{flip} {' '.join(on)}")
            results += len(on)
        elif kind == "reset":
            lines.append(f"{pick(['R', 'RX', 'RY'])} {targets(rng, q, 1)}")
        elif kind == "feedback" and results:
            lines.append(
                f"{pick(['CX', 'CZ'] if for_clifft else ['CX', 'CY', 'CZ'])} "
                f"rec[-{rng.integers(1, results + 1)}] {q[0]}"
            )
        elif kind == "three" and qubits > 2:
            lines.append(f"{pick(['CCX', 'CCZ'])} {targets(rng, q, 3)}")
        elif kind == "CH":
            lines.append(f"CH {targets(rng, q, 2)}")
        elif kind == "joint" and not may_leak and not (leak and for_clifft):
            lines.append(
                pick(
                    [
                        f"MPP{flip} {product(q)}",
                        f"{pick(['MXX', 'MYY', 'MZZ'])}{flip} {q[0]} {pick(['', '!'])}{q[1]}",
                    ]
                )
            )
            results += 1
        elif kind == "pad":
            lines.append(f"MPAD{flip} {rng.integers(2)}")
            results += 1
        elif kind == "herald":
            lines.append(f"HERALD_LEAKAGE_EVENT {q[0]}")
            results += 1
        elif kind == "noise" and noise > 0:
            noise -= 1
            if not leak and not for_clifft and rng.random() < 0.2:
                lines.append(
                    f"{pick(['HERALDED_ERASE(0.3)', 'HERALDED_PAULI_CHANNEL_1(0.1,0.2,0.05,0.1)', 'HERALDED_PAULI_CHANNEL_1(0,0.5,0.4,0)'])} {q[0]}"
                )
                results += 1
                continue
            new = random_noise(rng, q, leak)
            if "ELSE" in new and for_clifft:
                new = "\n".join(line for line in new.split("\n") if line[1] in "(L")
            lines += new.split("\n")
            may_leak |= new.startswith("LE")
        elif kind in ("detector", "observable") and results and rng.random() < 0.5:
            name = "DETECTOR" if kind == "detector" else f"OBSERVABLE_INCLUDE({rng.integers(3)})"
            lines.append(
                f"{name} " + " ".join(f"rec[-{k + 1}]" for k in rng.permutation(results)[:2])
            )
    if repeat:
        k = int(rng.integers(1, len(lines)))
        lines = ["REPEAT 2 {", *lines[:k], "}", *lines[k:]]
    lines += ["HERALD_LEAKAGE_EVENT " + " ".join(map(str, range(qubits)))] * leak
    parity = " ".join(f"rec[-{k + 1}]" for k in rng.permutation(results + qubits * (1 + leak))[:2])
    return "\n".join(lines + ["M " + " ".join(map(str, range(qubits))), f"DETECTOR {parity}"])


# ---- laws


def bits(s, rows):
    """The measurement results, detectors and observables of each row."""
    rows = np.unpackbits(np.ascontiguousarray(rows).view(np.uint8), axis=1, bitorder="little")
    parts = (s.record_offset, s.records), (0, s.detectors), (8 * s.layout.det_bytes, s.observables)
    return np.concatenate([rows[:, first : first + n] for first, n in parts], axis=1)


def sampled_bits(s, sample):
    return np.concatenate(
        [
            np.unpackbits(a, axis=1, count=n, bitorder="little")
            for a, n in zip(sample, (s.records, s.detectors, s.observables))
        ],
        axis=1,
    )


def names(outputs):
    return ["".join(map(str, row)) for row in outputs.tolist()]


def independent_sources(s):
    """The primary noise events, as independent sources. Each is a list of (events, probability)."""
    rate, group, place = s.rate, s.group, s.place
    out = []
    for g in range(1, int(group.max(initial=0)) + 1):
        events = np.flatnonzero((group == g) & (rate > 0))
        total = rate[events].sum()
        out.append(
            [((), math.exp(-total))]
            + [((int(e),), -math.expm1(-total) * rate[e] / total) for e in events]
        )
    # events of independent Poisson processes; what counts is their product
    for p in np.unique(place[group == 0]):
        sums = {frozenset(): ((), 1.0)}
        for e in np.flatnonzero((place == p) & (group == 0)):
            effect = set()
            for factor in s.describe(e).split("*"):
                effect ^= (
                    {("X", factor[1:]), ("Z", factor[1:])}
                    if factor[0] == "Y"
                    else {(factor[0], factor[1:])}
                )
            odd, new = -math.expm1(-2 * rate[e]) / 2, {}
            for key, (events, weight) in sums.items():
                for k, some, w in (
                    (key, events, weight * (1 - odd)),
                    (key ^ effect, events + (int(e),), weight * odd),
                ):
                    before = new.get(k, (some, 0))
                    new[k] = (min(some, before[0], key=len), before[1] + w)
            sums = new
        out.append(list(sums.values()))
    return out


def complete_law(s, general=False, sources=None):
    """Probability by results, detectors and observables."""
    law = {}
    for combination in itertools.product(*(sources or independent_sources(s))):
        rows, p = s.law([e for events, _ in combination for e in events], general)
        weight = math.prod(w for _, w in combination)
        for name, x in zip(names(bits(s, rows)), p):
            law[name] = law.get(name, 0) + weight * x
    return law


def distance(p, q):
    return max(abs(p.get(k, 0) - q.get(k, 0)) for k in p.keys() | q.keys())


def assert_law(s, exact, about, sources=None):
    """By both algorithms."""
    for general in (False, True):
        assert distance(complete_law(s, general, sources), exact) < 1e-13, (about, general)


@pytest.mark.parametrize("seed", range(8))
def test_laws_without_noise(seed):
    """Pure states of up to 5 qubits, with measurements, resets and feedback in the middle."""
    rng, active = np.random.default_rng(seed), []
    for _ in range(50):
        text = random_circuit(rng, int(rng.integers(2, 6)), int(rng.integers(5, 30)))
        exact = Oracle(text, levels=2).law()
        for defer in (True, False):
            s = NearCliffordSampler(text, defer=defer)
            assert_law(s, exact, (text, defer))
        active.append(s.active_qubits)
    assert max(active) >= 4 and np.mean(active) > 1.5


@pytest.mark.parametrize("seed", range(12))
def test_laws_with_noise(seed):
    """All channels; in every other test also leakage, with random transition matrices."""
    rng, leak, traced, used = np.random.default_rng(100 + seed), seed % 2 == 1, 0, 0
    while used < (18 if leak else 30):
        text = random_circuit(
            rng,
            int(rng.integers(2, 4 if leak else 5)),
            int(rng.integers(5, 20)),
            noise=int(rng.integers(1, 7)),
            leak=leak,
        )
        options = {
            "transitions": random_transitions(rng),
            "leaked_readout": rng.uniform(size=3),
            "reset_restores_lost": rng.random() < 0.5,
        }
        s = NearCliffordSampler(text, **options)
        sources = independent_sources(s)
        if math.prod(map(len, sources)) > 1500:
            continue
        exact = Oracle(text, levels=5 if leak else 2, **options).law()
        assert_law(s, exact, (text, options), sources)
        if not leak:
            assert_law(NearCliffordSampler(text, defer=True), exact, (text, "deferred"), sources)
        used += 1
        traced += s.active_qubits >= 0
    assert traced == used if not leak else 0 < traced < used


def test_every_instruction_on_leaked_qubits():
    """Qubit 0 may be leaked or lost before the instruction.

    Afterwards all qubits may come back, so that nothing stays hidden.
    """
    one = [
        *ONE,
        "T",
        "T_DAG",
        "R_X(0.3)",
        "R_Y(0.3)",
        "R_Z(0.3)",
        "X_ERROR(0.3)",
        "Y_ERROR(0.8)",
        "Z_ERROR(0.3)",
        "DEPOLARIZE1(0.3)",
        "M",
        "MX(0.2)",
        "MY",
        "PAULI_CHANNEL_1(0.2, 0.3, 0.1)",
        "MR",
        "MRX(0.2)",
        "MRY",
        "R",
        "RX",
        "RY",
        "LEAKAGE(0.3)",
        "LEVEL_TRANSITION[any]",
        "LEVEL_TRANSITION[damping]",
        "HERALD_LEAKAGE_EVENT",
        "CX rec[-1]",
        "CY rec[-1]",
        "CZ rec[-1]",
    ]
    two = [
        *TWO,
        "R_XX(0.3)",
        "R_YY(0.3)",
        "R_ZZ(0.3)",
        "CH",
        "DEPOLARIZE2(0.3)",
        "LEAKAGE_INTERACTION(0.2, 0.3, 0.1, 0.4)",
        "LEAKAGE_INTERACTION(0.5, 0.5, 0, 0)",
        f"PAULI_CHANNEL_2({', '.join(f'{k / 200:.3f}' for k in range(15))})",
    ]
    texts = [f"{name} 0" for name in one] + [
        f"{name} {pair}" for name in two for pair in ("0 1", "1 0")
    ]
    for a, b, c in ("012", "120", "201"):
        texts += [
            f"CCX {a} {b} {c}",
            f"CCZ {a} {b} {c}",
            f"TPP X{a}*Y{b}*Z{c}",
            f"R_PAULI(0.3) Z{a}*!X{c}\nSPP_DAG Y{a}*X{b}",
            f"E(0.3) X{a} Y{b}\nELSE_CORRELATED_ERROR(0.9) Z{a} X{c}",
        ]
    leave = np.zeros((5, 5))
    leave[2:, :2] = [[0.1, 0.3], [0.2, 0.1], [0.3, 0.2]]
    options = {
        "transitions": random_transitions(np.random.default_rng(0)) | {"leave": leave.tolist()},
        "leaked_readout": (0.1, 0.6, 0.8),
    }
    for text in texts:
        others = "1 2" if "2" in re.sub(r"\w+\(.*?\)|_CHANNEL_2", "", text) else "1"
        text = "\n".join(
            [
                "H 0 1",
                "T 0 1",
                "R_X(0.2) 0 1",
                "CX 0 1",
                *["CX 1 2", "SQRT_X 2", "T 2", "CZ 2 0"] * (others == "1 2"),
                "LEVEL_TRANSITION[leave] 0",
                "HERALD_LEAKAGE_EVENT 0",
                text,
                f"LEVEL_TRANSITION[back] 0 {others}",
                f"R_Y(0.3) 0 {others}",
                f"M 0 {others}",
            ]
        )
        s = NearCliffordSampler(text, **options)
        assert distance(complete_law(s), Oracle(text, **options).law()) < 1e-13, text


def test_measurements_one_after_the_other():
    """They may change places if they commute and if nothing happens between them."""
    measurements = [
        "M 0",
        "MX(0.2) 0",
        "MR(0.8) 0",
        "MRX 1",
        "MY 1",
        "M 1 0",
        "MPP X0*X1",
        "MPP(0.1) Z0*Z1",
        "MPP !Y0*Y1",
        "MZZ 0 1",
    ]
    for first, between, second in itertools.product(
        measurements, ["", "X_ERROR(0.9) 1", "Z_ERROR(0.2) 0", "MPAD 1", "R 0"], measurements
    ):
        text = (
            "H 0\nT 0\nCX 0 1\nR_X(0.3) 0\nR_PAULI(0.4) Z0*X1\nR_Y(0.2) "
            f"1\n{first}\n{between}\n{second}\nM 0"
        )
        exact = Oracle(text, levels=2).law()
        for defer in (False, True):
            assert_law(NearCliffordSampler(text, defer=defer), exact, (text, defer))


def test_deferred_measurements():
    """They are tried if the circuit needs more than max_active qubits without.

    The noise events stay the same.
    """
    rng, used = np.random.default_rng(13), 0
    while used < 40:
        dense = random_circuit(
            rng, int(rng.integers(3, 5)), int(rng.integers(10, 40)), noise=int(rng.integers(0, 4))
        )
        text = renamed(dense, rng.permutation(100)[:4].tolist())
        a, b = (NearCliffordSampler(text, defer=defer) for defer in (False, True))
        assert all(
            np.array_equal(getattr(a, x), getattr(b, x)) for x in ("rate", "group", "line")
        ), text
        assert [a.describe(e) for e in range(len(a.rate))] == [
            b.describe(e) for e in range(len(b.rate))
        ], text
        if b.active_qubits < a.active_qubits and math.prod(map(len, independent_sources(a))) < 300:
            s = NearCliffordSampler(text, max_active=a.active_qubits - 1)
            assert_law(s, Oracle(dense, levels=2).law(), text)
            used += 1


def test_deferred_measurement_by_hand():
    """The parity of eight rotated qubits, and then each of them.

    The other way round needs one active qubit instead of eight.
    """
    angles, qubits = np.linspace(0.11, 0.81, 8), range(8)
    start = (
        "\n".join(f"R_X({a}) {q}" for q, a in zip(qubits, angles))
        + "\nMPP "
        + "*".join(f"Z{q}" for q in qubits)
    )
    text, law = start + "\nH 8\nM 0 1 2 3 4 5 6 7", {}
    for outcome in itertools.product((0, 1), repeat=8):
        name = "".join(map(str, (sum(outcome) % 2, *outcome)))
        law[name] = math.prod(
            math.sin(math.pi / 2 * a) ** 2 if one else math.cos(math.pi / 2 * a) ** 2
            for a, one in zip(angles, outcome)
        )
    for options, active in [({}, 1), ({"defer": True}, 1), ({"defer": False}, 8)]:
        s = NearCliffordSampler(text, **options)
        assert s.active_qubits == active and distance(complete_law(s), law) < 1e-14
    # It is not tried if that would take long, and it is not possible with leakage.
    assert (
        NearCliffordSampler(
            start + "\nREPEAT 5000 {\n H 8\n M 8\n}\nM 0 1 2 3 4 5 6 7"
        ).active_qubits
        == 8
    )
    with pytest.raises(ValueError, match="max_active = 7"):
        NearCliffordSampler("LEAKAGE(0.1) 8\n" + text, max_active=7)


@pytest.mark.parametrize("seed", range(4))
def test_laws_with_post_selection(seed):
    """All shots with a 1 in one of the chosen results and detectors become the same row.

    The others keep their probabilities.
    """
    rng, some = np.random.default_rng(200 + seed), 0
    while some < 25:
        text = random_circuit(
            rng, int(rng.integers(2, 5)), int(rng.integers(5, 25)), noise=int(rng.integers(0, 4))
        )
        n = NearCliffordSampler(text)
        records, detectors = (
            rng.permutation(k)[: rng.integers(0, 3)].tolist() for k in (n.records, n.detectors)
        )
        s = NearCliffordSampler(
            text, postselect_records=records, postselect_detectors=detectors, defer=some % 2 == 1
        )
        if math.prod(map(len, independent_sources(s))) > 500:
            continue
        chosen, exact = {*records, *(n.records + d for d in detectors)}, {}
        for name, p in Oracle(text, levels=2).law().items():
            if any(name[k] == "1" for k in chosen):
                name = "".join("01"[k in chosen] for k in range(len(name)))
            exact[name] = exact.get(name, 0) + p
        assert_law(s, exact, (text, records, detectors))
        counts, seeds = rng.poisson(min(s.total_rate, 4), 200), s.shot_seeds(1, 200)
        rows, events, _ = s.sample_events(counts, seed=1, threads=1)
        assert np.array_equal(s.render(counts, events, seeds, threads=1, general=True), rows), (
            text,
            records,
            detectors,
        )
        some += (
            0
            < exact.get(
                "".join("01"[k in chosen] for k in range(n.records + n.detectors + n.observables)),
                0,
            )
            < 1
        )


def test_post_selection_among_commuting_measurements():
    """They are not done in the order of the circuit.

    A parity is final when all of its results are known.
    """
    rng = np.random.default_rng(13)
    for _ in range(100):
        products = [
            "*".join(f"X{q}" for q in rng.permutation(4)[: rng.integers(1, 5)]) for _ in range(5)
        ]
        a, b = rng.permutation(5)[:2] + 1
        text, exact = (
            f"RX 0 1 2 3\nT 0 1 2 3\nMPP {' '.join(products)}\nDETECTOR rec[-{a}] rec[-{b}]",
            {},
        )
        for name, p in complete_law(NearCliffordSampler(text)).items():
            name = "000001" if name[5] == "1" else name
            exact[name] = exact.get(name, 0) + p
        assert_law(NearCliffordSampler(text, postselect_detectors=[0]), exact, text)


def test_values_known_by_hand():
    def one(text, **options):
        s = NearCliffordSampler(text, **options)
        return complete_law(s).get("1", 0)

    assert math.isclose(one("H 0\nT 0\nH 0\nM 0"), math.sin(math.pi / 8) ** 2, rel_tol=1e-14)
    assert math.isclose(one("R_X(0.3) 0\nM 0"), math.sin(0.15 * math.pi) ** 2, rel_tol=1e-14)
    assert math.isclose(one("RX 0\nX_ERROR(1) 0\nR_Z(0.5) 0\nMY 0"), 0, abs_tol=1e-14)  # +i, not -i
    # Amplitude damping: the population of 1 decays with 1 - g, the coherence with sqrt(1 - g).
    damping = {"transitions": {"damping": [[0, 0.36, 0, 0]] + [[0] * 4] * 3}}
    assert math.isclose(
        one("RX 0\nLEVEL_TRANSITION[damping] 0\nM 0", **damping), 0.32, rel_tol=1e-14
    )
    assert math.isclose(
        one("RX 0\nLEVEL_TRANSITION[damping] 0\nMX 0", **damping), 0.1, rel_tol=1e-14
    )
    assert one("X 0\nLEVEL_TRANSITION[damping] 0\nR 0\nM 0", **damping) == 0
    # In a gate that is decomposed, only the parts on a leaked qubit are skipped. This leaves a T
    # gate on qubit 0.
    assert math.isclose(
        one("RX 0\nLEAKAGE(1) 1\nCCZ 0 1 2\nMX 0"), math.sin(math.pi / 8) ** 2, rel_tol=1e-14
    )
    assert (
        math.isclose(one("X 0 1\nCCX 0 1 2\nM 2"), 1, rel_tol=1e-14)
        and one("X 1\nCCX 0 1 2\nM 2") < 1e-30
    )


def test_instructions_with_many_targets():
    """They mean the same as one instruction for each target, pair or product."""
    groups = [
        ("H", "0", "1"),
        ("CX", "0 1", "1 2"),
        ("T", "0", "2"),
        ("R_X(0.3)", "0", "1"),
        ("R_ZZ(0.3)", "0 1", "1 2"),
        ("CH", "0 1", "2 0"),
        ("CCX", "0 1 2", "1 2 0"),
        ("TPP", "!X0*Y1", "Z1*X2"),
        ("SPP", "!X0*Z1", "Z2"),
        ("R_PAULI(0.2)", "!Z0*Z1", "X2"),
        ("MPAD(0.1)", "1", "0"),
        ("DEPOLARIZE1(0.1)", "0", "2"),
        ("DEPOLARIZE2(0.1)", "0 1", "1 2"),
        ("Y_ERROR(0.2)", "0", "1"),
        ("HERALDED_ERASE(0.1)", "0", "1"),
        ("PAULI_CHANNEL_1(0.1, 0.2, 0.3)", "2", "1"),
        ("M(0.1)", "!0", "1"),
        ("MR", "!1", "2"),
        ("SQRT_Y", "0", "1", "2"),
        ("MXX(0.1)", "!0 1", "1 2"),
        ("MPP", "!X0*X1", "Z0*Z1", "!Y2"),
        ("CX", "rec[-1] 0", "rec[-2] 1"),
        ("T", "0", "1", "2"),
        ("LEAKAGE(0.2)", "0", "1"),
        ("LEAKAGE_INTERACTION(0.1, 0.2, 0.3, 0.4)", "0 1", "1 2"),
        ("LEVEL_TRANSITION[back]", "0", "2"),
        ("HERALD_LEAKAGE_EVENT", "0", "1"),
        ("RX", "0", "1"),
        ("M", "!0", "1", "2"),
    ]
    options = {"transitions": random_transitions(np.random.default_rng(12))}
    a = NearCliffordSampler("\n".join(" ".join(group) for group in groups), **options)
    b = NearCliffordSampler(
        "\n".join(f"{name} {target}" for name, *targets in groups for target in targets), **options
    )
    assert np.array_equal(a.rate, b.rate) and [a.describe(e) for e in range(len(a.rate))] == [
        b.describe(e) for e in range(len(b.rate))
    ]
    counts, seeds = np.arange(2000) % 5, a.shot_seeds(1, 2000)
    rows, events, _ = a.sample_events(counts, seed=1, threads=1)
    assert np.array_equal(b.render(counts, events, seeds, threads=1), rows) and rows.any()


def test_mirror_circuits():
    """A circuit and then its inverse bring many qubits back to zero, with large state vectors in
    between.
    """
    rng, active = np.random.default_rng(7), []
    for _ in range(12):
        n, there, back = 11, [], []
        for _ in range(120):
            a, b = rng.permutation(n)[:2].tolist()
            angle, pauli = (
                rng.uniform(-1, 1),
                "*".join(
                    rng.choice(list("XYZ")) + str(q)
                    for q in rng.permutation(n)[: rng.integers(1, 6)]
                ),
            )
            gate = rng.choice(TWO)
            step, undo = [
                (f"{gate} {a} {b}", f"{UNITARY[gate].inverse.name} {a} {b}"),
                (f"T {a}", f"T_DAG {a}"),
                (f"R_PAULI({angle!r}) {pauli}", f"R_PAULI({-angle!r}) {pauli}"),
                (f"R_YY({angle!r}) {a} {b}", f"R_YY({-angle!r}) {a} {b}"),
                (f"H {a}", f"H {a}"),
            ][rng.choice(5, p=[0.55, 0.1, 0.05, 0.05, 0.25])]
            there.append(step)
            back.append(undo)
        s = NearCliffordSampler(
            "\n".join(there + back[::-1] + [f"M {' '.join(map(str, range(n)))}"])
        )
        for general in (False, True):
            rows, p = s.law(general=general)
            assert not rows[p > 1e-20].any() and math.isclose(p.max(), 1, rel_tol=1e-11)
        active.append(s.active_qubits)
    assert max(active) == 11


def renamed(text, name):
    """The circuit with other qubit numbers."""

    def line(text):
        if text.startswith(("REPEAT", "}", "MPAD")):
            return text
        head, targets = re.fullmatch(r"(\w+(?:\[\w+\])?(?:\([^)]*\))?)(.*)", text).groups()
        return head + re.sub(r"(?<![-\d])\d+", lambda m: str(name[int(m[0])]), targets)

    return "\n".join(map(line, text.split("\n")))


def test_many_qubits():
    """The numbers of the qubits do not matter, also if a Pauli product takes several machine words."""
    rng = np.random.default_rng(8)
    for i in range(60):
        text = random_circuit(rng, 4, 20, noise=3, leak=i % 2 == 1)
        other = renamed(text, sorted(rng.choice([64, 65, 200][i % 3], 4, replace=False).tolist()))
        options = {"transitions": random_transitions(rng)}
        a, b = NearCliffordSampler(text, **options), NearCliffordSampler(other, **options)
        counts = rng.poisson(min(a.total_rate, 4), 200)
        rows, events, _ = a.sample_events(counts, seed=i, threads=1)
        seeds = a.shot_seeds(i, 200)
        assert np.array_equal(b.render(counts, events, seeds, threads=1), rows), text
        assert np.array_equal(b.render(counts, events, seeds, threads=1, general=True), rows), text


# ---- against Stim


def columns(s):
    """What each event flips among the detectors and observables, if these are certain without
    noise.
    """
    n = len(s.rate)
    rows, same = (
        s.render(np.r_[0, np.ones(n)], np.arange(n), np.full(n + 1, 5), threads=1, general=general)
        for general in (False, True)
    )
    assert np.array_equal(rows, same)
    return bits(s, rows ^ rows[0])[1:, s.records :]


@pytest.mark.parametrize(
    "task, distance, rounds",
    [
        ("surface_code:rotated_memory_x", 3, 4),
        ("surface_code:unrotated_memory_z", 3, 3),
        ("color_code:memory_xyz", 5, 3),
        ("repetition_code:memory", 40, 3),
        ("repetition_code:memory", 70, 2),
        ("surface_code:rotated_memory_z", 7, 3),
    ],
)
def test_against_the_error_models_of_stim(task, distance, rounds):
    """Every flip and every rate of the noise in Clifford circuits, with up to 139 qubits."""
    circuit = stim.Circuit.generated(
        task,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=0.01,
        before_round_data_depolarization=0.02,
        before_measure_flip_probability=0.03,
        after_reset_flip_probability=0.04,
    )
    s = NearCliffordSampler(str(circuit))
    assert s.active_qubits == 0 and (s.detectors, s.observables) == (
        circuit.num_detectors,
        circuit.num_observables,
    )
    flips, rates = columns(s), {}
    for flip, rate in zip(flips, s.rate):
        key = tuple(np.flatnonzero(flip).tolist())
        rates[key] = rates.get(key, 0) + rate
    rates.pop((), None)
    expected = {}
    for error in circuit.detector_error_model().flattened():
        if error.type == "error":
            key = tuple(
                sorted(
                    t.val + (0 if t.is_relative_detector_id() else s.detectors)
                    for t in error.targets_copy()
                )
            )
            expected[key] = -math.log1p(-2 * error.args_copy()[0]) / 2
    assert rates.keys() == expected.keys()
    assert all(math.isclose(rates[key], expected[key], rel_tol=1e-9) for key in rates)


def test_random_clifford_circuits_against_stim():
    """The results are uniform over an affine space. Stim's shots span the same one."""
    rng, dimensions = np.random.default_rng(9), []
    for i in range(60):
        lines = []
        for k in range(50):
            q, p = rng.permutation(6).tolist(), rng.choice(list("XYZ"), 3)
            lines.append(f"{rng.choice(TWO)} {q[0]} {q[1]}\n{rng.choice(ONE)} {q[2]}")
            if k % 12 == 5:
                lines.append(
                    rng.choice(
                        [
                            f"MPP {p[0]}{q[0]}*{p[1]}{q[1]}*{p[2]}{q[2]}",
                            f"{rng.choice(['MR', 'MRX', 'MRY', 'MX', 'MY'])} {q[0]}",
                            f"{rng.choice(['R', 'RX', 'RY'])} {q[0]}\nMXX {q[1]} {q[2]}",
                            f"M {q[1]}\n{rng.choice(['CX', 'CY', 'CZ'])} rec[-1] {q[0]}",
                        ]
                    )
                )
        text = "\n".join([*lines, "M 0 1 2 3 4 5"])
        shots = stim.Circuit(text).compile_sampler(seed=i).sample(300).astype(np.uint8)
        basis = []  # of the differences between Stim's shots
        for x in (int(name, 2) for name in names(shots ^ shots[0])):
            for b in basis:
                x = min(x, x ^ b)
            basis += [x] if x else []
        dimensions.append(len(basis))
        s = NearCliffordSampler(text)
        for general in (False, True):
            rows, p = s.law(general=general)
            assert len(p) == 1 << len(basis) and np.all(p == p[0])
            assert set(names(shots)) <= set(names(bits(s, rows)))
    assert max(dimensions) > 7


# ---- the random numbers


def compare_with_law(outputs, law):
    """Two p-values of shots, given as rows of bits. Fails if one of the shots is impossible.

    The first one is exact or too large: the smallest p-value of a single outcome, times the number
    of outcomes. The second one, of a chi-squared test, notices small deviations everywhere and
    shots that are not independent. But a tiny value of it would mean little, because the counts of
    rare outcomes are not normally distributed.
    """
    law = {name: p for name, p in law.items() if p > 1e-20}
    weights = 1 << np.arange(outputs.shape[1], dtype=np.int64)
    values, found = np.unique(outputs @ weights, return_counts=True)
    index = {
        sum(w for w, bit in zip(weights.tolist(), name) if bit == "1"): i
        for i, name in enumerate(law)
    }
    assert set(values.tolist()) <= index.keys(), "an impossible row"
    counts, p, shots = np.zeros(len(law)), np.minimum(list(law.values()), 1), len(outputs)
    counts[[index[v] for v in values.tolist()]] = found
    exact = (
        2
        * len(p)
        * np.minimum(stats.binom.cdf(counts, shots, p), stats.binom.sf(counts - 1, shots, p)).min()
    )

    order = np.argsort(p)
    # so many outcomes are taken together
    rare = np.searchsorted(np.cumsum(shots * p[order]), 10) + 1
    expected, counts = (np.r_[x[:rare].sum(), x[rare:]] for x in (shots * p[order], counts[order]))
    return exact, stats.chi2.sf(
        ((counts - expected) ** 2 / expected).sum(), len(counts) - 1
    ) if len(counts) > 1 else 1


def assert_typical(p_values):
    """These are results of compare_with_law."""
    exact, chi_squared = np.transpose(p_values)
    assert min(exact) > 1e-5 / len(exact) and 0.2 < np.median(chi_squared) < 0.8


def noisy_samplers(seed, number, **options):
    rng = np.random.default_rng(seed)
    while number:
        leak = number % 2 == 0
        text = random_circuit(
            rng, int(rng.integers(2, 5)), int(rng.integers(5, 25)), noise=5, leak=leak, **options
        )
        model = {
            "transitions": random_transitions(rng),
            "leaked_readout": rng.uniform(size=3),
            "reset_restores_lost": bool(rng.random() < 0.5),
        }
        s = NearCliffordSampler(text, **model)
        if len(s.rate) and math.prod(map(len, independent_sources(s))) < 500:
            number -= 1
            yield text, model, s, complete_law(s)


def test_samples_have_the_exact_law():
    """Plain shots; shots with Poisson numbers of events; a mixture of shots with fixed numbers of
    events, weighted with their Poisson probabilities; and shots with other rates and weights.
    """
    p_values, z, shots = [], [], 1 << 15
    for i, (text, model, s, law) in enumerate(noisy_samplers(20, 40)):
        p_values.append(compare_with_law(sampled_bits(s, s.sample(shots, seed=i, threads=1)), law))
        rows, _, log_ratio = s.sample_events(
            poisson_counts(s.total_rate, shots, seed=i), seed=i, threads=1
        )
        p_values.append(compare_with_law(bits(s, rows), law))
        assert not log_ratio.any()

        likely = max(law, key=lambda name: (law[name] < 0.7) * law[name])
        if law[likely] < 0.01:
            continue  # nearly all shots are the same
        wanted = lambda rows: (bits(s, rows) == np.array(list(likely), np.uint8)).all(axis=1)
        mean, variance, n = 0, 0, 0
        while n < s.total_rate or stats.poisson.sf(n - 1, s.total_rate) > 1e-9:
            f = wanted(
                s.sample_events(np.full(3000, n), seed=1000 * (i + 1) + n, threads=1)[0]
            ).mean()
            weight = stats.poisson.pmf(n, s.total_rate)
            mean += weight * f
            variance += weight**2 * (f * (1 - f) + 1 / 3000) / 3000
            n += 1
        z.append((mean - law[likely]) / variance**0.5)

        tilted = NearCliffordSampler(
            text,
            **model,
            draw_rate=s.rate * np.random.default_rng(i).uniform(0.8, 1.5, len(s.rate)),
        )
        assert np.isclose(tilted.total_rate, s.total_rate)
        rows, _, log_ratio = tilted.sample_events(
            poisson_counts(tilted.total_draw_rate, shots, seed=i), seed=i, threads=1
        )
        x = np.exp(tilted.total_draw_rate - s.total_rate + log_ratio) * wanted(rows)
        z.append((x.mean() - law[likely]) / (x.std() / shots**0.5))
    assert_typical(p_values)
    # these are only nearly normal
    assert len(z) > 60 and max(np.abs(z)) < 7 and np.median(np.abs(z)) < 1.2


def test_random_choices_are_independent():
    """Each shot has 120 of them: coins, outcomes that depend on the state vector and, in the second
    circuit, readouts of leaked qubits. No two shots agree. All pairs of choices are independent, in
    the same shot and in neighbouring ones.
    """
    a, b, c = (" ".join(map(str, range(first, first + 40))) for first in (0, 40, 80))
    for last, bias, shots in (
        (f"H {c}\nM {c}", 0.5, 1 << 15),
        (f"LEAKAGE(1) {c}\nM {c}", 0.3, 1 << 12),
    ):
        s = NearCliffordSampler(
            f"H {a}\nM {a}\nR_X(0.3) {b}\nM {b}\n{last}", leaked_readout=(0.3, 0.3, 0.3)
        )
        one = np.repeat([0.5, math.sin(0.15 * math.pi) ** 2, bias], 40)
        both = np.outer(one, one)
        for x in (
            sampled_bits(s, s.sample(shots, seed=1, threads=1)),
            bits(s, s.sample_events(np.zeros(shots), seed=1, threads=1)[0]),
        ):
            assert len(np.unique(np.packbits(x, axis=1), axis=0)) == shots
            x = x.astype(np.float32)
            for counts, n, p in (
                (x.T @ x, shots, np.where(np.eye(120), one, both)),
                (x[::2].T @ x[1::2], shots // 2, both),
            ):
                assert (np.abs(counts - n * p) < 8 * np.sqrt(n * p * (1 - p))).all()


# ---- against Clifft


def clifft_bits(
    text,
    shots,
    seed,
    transitions=None,
    leaked_readout=(0.5, 0.5, 0.5),
    reset_restores_lost=False,
    online=True,
):
    clifft = pytest.importorskip("clifft")
    if online:
        r = np.asarray(leaked_readout)
        larger = {name: np.pad(m, (0, 5 - len(m))) for name, m in (transitions or {}).items()}
        model = clifft.noncomp.Model(
            transitions=larger,
            reset_restores_lost=reset_restores_lost,
            classifier=clifft.noncomp.Classifier([[1, 0, *(1 - r)], [0, 1, *r]]),
        )
        result = clifft.noncomp.compile(text, model, execution="online").sample(
            shots, seed=seed, threads=1
        )
    else:
        result = clifft.sample(clifft.compile(text), shots, seed=seed, threads=1)
    return np.concatenate(
        [
            np.asarray(a, np.uint8)
            for a in (result.measurements, result.detectors, result.observables)
        ],
        axis=1,
    )


def test_small_circuits_against_clifft():
    """Clifft's shots follow the exact law, so all instructions mean the same there."""
    p_values = []
    for i, (text, model, _s, law) in enumerate(noisy_samplers(30, 80, for_clifft=True)):
        p_values.append(
            compare_with_law(clifft_bits(text, 5000, i + 1, **model, online="LEAK" in text), law)
        )
    assert_typical(p_values)


def factory(noise, after_cx=lambda pair: ""):
    """The 15-to-1 factory: 15 noisy T gates on the Reed-Muller code, then 14 checks (the detectors)
    and one T state.
    """
    code = {
        0: (5, 6, 9, 10, 11, 12),
        1: (4, 6, 8, 10, 11, 13),
        2: (4, 5, 8, 9, 11, 14),
        3: (4, 5, 6, 11, 12, 13, 14),
        7: range(8, 15),
    }
    cx = [f"CX {a} {b}\n{after_cx(f'{a} {b}')}" for a, targets in code.items() for b in targets]
    lines = [
        "R " + " ".join(map(str, range(15))),
        "H 0 1 2 3 7",
        *cx,
        *(f"T {q}\n{noise} {q}" for q in range(15)),
        *cx,
        "CX 1 0 2 0",
        "H 1 2 3 7",
    ]
    lines += [f"M {q}\nDETECTOR rec[-1]" for q in range(1, 15)] + [
        "T 0",
        "H 0",
        "M 0",
        "OBSERVABLE_INCLUDE(0) rec[-1]",
    ]
    return "\n".join(lines)


def test_factory_with_z_errors():
    """The numbers of undetected error patterns of each size, and of those that spoil the output,
    follow from the weight enumerators of the code. The leading one is the well-known 35 p^3.
    """
    x = np.polynomial.Polynomial([0, 1])
    accepted = ((1 + x) ** 15 + 15 * (1 - x) ** 8 * (1 + x) ** 7) / 16
    wrong = (
        (1 + x) ** 15
        - 15 * (1 - x) ** 7 * (1 + x) ** 8
        + 15 * (1 - x) ** 8 * (1 + x) ** 7
        - (1 - x) ** 15
    ) / 32
    s = NearCliffordSampler(factory("Z_ERROR(0.05)"), postselect_detectors=range(14))
    assert [s.describe(e) for e in range(15)] == [f"Z{q}" for q in range(15)]
    for general in (False, True):
        found = np.zeros((4, 2))
        for size in range(4):
            for errors in itertools.combinations(range(15), size):
                rows, p = s.law(errors, general)
                outputs = bits(s, rows)[:, s.records :]
                kept = ~outputs[:, :14].any(axis=1)
                found[size] += p[kept].sum(), p[kept & (outputs[:, 14] == 1)].sum()
        assert np.allclose(found[:, 0], accepted.coef[:4], atol=1e-12) and np.allclose(
            found[:, 1], wrong.coef[:4], atol=1e-12
        )
        assert np.allclose(found[3], 35)
    # All sizes together, with p / (1 - p) in the place of x.
    shots, p = 1 << 20, 0.05
    _, det, obs = s.sample(shots, seed=1, threads=2)
    kept = ~det.any(axis=1)
    for count, law in ((kept.sum(), accepted), ((kept & (obs[:, 0] == 1)).sum(), wrong)):
        q = law(p / (1 - p)) * (1 - p) ** 15
        assert abs(count - shots * q) < 4.5 * (shots * q * (1 - q)) ** 0.5


def coherent_surface_code(more=lambda name, targets: "", distance=3):
    """Two rounds of a memory experiment with Pauli noise and with small unwanted rotations of the
    data qubits.
    """
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=distance,
        rounds=2,
        after_clifford_depolarization=0.004,
        before_round_data_depolarization=0.01,
        before_measure_flip_probability=0.01,
    )
    lines = []
    for line in str(circuit).split("\n"):
        name, _, targets = line.partition(") ")
        lines += [line, more(name, targets)]
        if name == "DEPOLARIZE1(0.01":
            lines.append(f"R_X(0.1) {targets}\nR_Z(0.13) {targets}")
    return "\n".join(lines)


def magic_state_checks():
    """A magic state of the colour code of distance 5, and two noisy checks of it, as in magic-state
    cultivation.
    """
    faces = {}
    for i in stim.Circuit.generated("color_code:memory_xyz", distance=5, rounds=2).flattened():
        if i.name == "CX":
            qubits = [t.value for t in i.targets_copy()]
            for data, ancilla in zip(qubits[::2], qubits[1::2]):
                faces.setdefault(ancilla, set()).add(data)
    data = sorted(set().union(*faces.values()))
    qubits, noise = " ".join(map(str, data)), f"DEPOLARIZE1(0.003) {' '.join(map(str, data))}"
    stabilizers = [
        f"MPP(0.002) {'*'.join(f'{pauli}{q}' for q in sorted(face))}"
        for face in faces.values()
        for pauli in "XZ"
    ]
    check = [
        f"T_DAG {qubits}",
        f"MPP(0.002) {'*'.join(f'X{q}' for q in data)}",
        f"T {qubits}",
        noise,
        *stabilizers,
    ]
    lines = [f"RX {qubits}", *stabilizers, noise, *check, *check, f"MX {qubits}"]
    n = len(stabilizers)
    lines += [
        f"DETECTOR rec[-{len(data) + k}] rec[-{len(data) + k + n + 1}]" for k in range(1, n + 1)
    ]
    return "\n".join(
        lines + ["OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[-{k + 1}]" for k in range(len(data)))]
    )


DAMPING = np.zeros((5, 5))
DAMPING[0, 1] = 0.05  # 1 decays to 0; and what is leaked comes back
DAMPING[:2, 2:4] = [[0.3, 0.1], [0.2, 0.3]]

LARGE = {
    "factory": factory("PAULI_CHANNEL_1(0.03, 0.02, 0.05)"),
    "leaky factory": factory(
        "DEPOLARIZE1(0.03)",
        lambda pair: f"LEAKAGE(0.01) {pair}\nLEAKAGE_INTERACTION(0.1, 0.1, 0.2, 0.1) {pair}",
    ),
    "surface code": coherent_surface_code(),
    "magic state": magic_state_checks(),
    "leaky surface code": coherent_surface_code(
        lambda name, targets: {
            "DEPOLARIZE2(0.004": f"LEAKAGE(0.004) {targets}",
            "DEPOLARIZE1(0.01": f"LEVEL_TRANSITION[damping] {targets}",
        }.get(name, "")
    ),
}


def sure_and_random_results():
    """Pairs of results.

    The first one is 0 unless there is an X error between the T gates; the amplitude of the result 1
    is then exactly 0 for T and T_DAG, and about 1e-16 for T and T. The second one is random, with a
    probability that depends on ten errors, so that the compiled algorithm needs the state vector
    for most shots.
    """
    turns = lambda k: "\n".join(
        f"R_Z({0.1 + 0.02 * k + 0.03 * i:.2f}) 1\nX_ERROR(0.3) 1" for i in range(10)
    )
    second = lambda k: "T_DAG 0\nMX(0.01) 0" if k % 2 else "T 0\nMY(0.01) 0"
    return "\n".join(
        f"RX 0 1\nT 0\nX_ERROR(0.1) 0\n{second(k)}\n{turns(k)}\nMX 1\nDETECTOR rec[-1] rec[-2]"
        for k in range(12)
    )


def test_few_active_qubits():
    """Rotations wait for the measurements that need them, and commuting measurements come in a good
    order. Without the first there would be about distance^2 active qubits here, and without the
    second 6 and 9.
    """
    for distance, active in (3, 4), (5, 7):
        s = NearCliffordSampler(coherent_surface_code(distance=distance))
        assert s.active_qubits <= active
    # With deferred measurements. Otherwise it would be 10 and 17.
    rotated_ancillas = coherent_surface_code(
        lambda name, targets: f"R_Z(0.1) {targets}" * (name == "DEPOLARIZE1(0.004"), distance=5
    )
    assert (
        NearCliffordSampler(LARGE["magic state"]).active_qubits <= 5
        and NearCliffordSampler(rotated_ancillas).active_qubits <= 10
    )


def assert_same_rates(a, b):
    """Of all outputs and of all pairs of outputs. Shots as rows of bits."""
    pairs, n = np.triu_indices(a.shape[1]), len(a) + len(b)
    k = [(x.T @ x)[pairs].astype(int) for x in (a.astype(np.float32), b.astype(np.float32))]
    p_values = 2 * np.minimum(
        stats.hypergeom.cdf(k[1], n, k[0] + k[1], len(b)),
        stats.hypergeom.sf(k[1] - 1, n, k[0] + k[1], len(b)),
    )
    assert min(p_values) > 1e-5 / len(p_values)


@pytest.mark.parametrize("name", LARGE)
def test_large_circuits_against_clifft(name):
    text, leak = LARGE[name], "leaky" in name
    s = NearCliffordSampler(text, transitions={"damping": DAMPING})
    assert_same_rates(
        sampled_bits(s, s.sample(200_000, seed=1, threads=2)),
        clifft_bits(
            text, 20_000 if leak else 200_000, 1, transitions={"damping": DAMPING}, online=leak
        ),
    )


def test_larger_surface_code_against_clifft():
    text = coherent_surface_code(distance=5)
    s = NearCliffordSampler(text)
    assert_same_rates(
        sampled_bits(s, s.sample(50_000, seed=1, threads=2)),
        clifft_bits(text, 50_000, 1, online=False),
    )


def test_large_circuit_against_stim():
    """Measurement results, with more than 64 fair coins per shot."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=7,
        rounds=3,
        after_clifford_depolarization=0.003,
        before_measure_flip_probability=0.01,
    )
    s = NearCliffordSampler(str(circuit))
    results = circuit.compile_sampler(seed=1).sample(100_000)
    parities = circuit.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=results, append_observables=True
    )
    assert_same_rates(
        sampled_bits(s, s.sample(100_000, seed=1, threads=2)),
        np.concatenate([results, parities], axis=1),
    )


# ---- the interface


def test_both_algorithms_give_the_same_shots():
    """Bit by bit: every random choice belongs to a place in the circuit."""
    rng, used = np.random.default_rng(10), 0
    for i in range(150):
        text = random_circuit(
            rng, int(rng.integers(2, 6)), int(rng.integers(5, 40)), noise=6, leak=i % 2 == 1
        )
        s = NearCliffordSampler(
            text, transitions=random_transitions(rng), defer=[None, False, True, False][i % 4]
        )
        counts, seeds = rng.poisson(min(s.total_rate, 5), 300), s.shot_seeds(i, 300)
        rows, events, _ = s.sample_events(counts, seed=i, threads=1)
        assert np.array_equal(s.render(counts, events, seeds, threads=1), rows)
        assert np.array_equal(s.render(counts, events, seeds, threads=1, general=True), rows), text
        used += s.active_qubits > 0
    assert used > 80


@pytest.mark.parametrize(
    "name",
    [
        "factory",
        "leaky factory",
        "surface code",
        "sure and random",
        "one measurement",
        "many rounds",
    ],
)
def test_both_algorithms_give_the_same_shots_of_large_circuits(name):
    """With so many shots that the compiled algorithm meets states of its memory again, and also
    runs out of memory.
    """
    one_measurement = "REPEAT 45 {\n R_X(0.3) 0\n Z_ERROR(0.02) 0\n}\nM 0"
    many_rounds = """REPEAT 40 {
        H 0
        R_X(0.3) 1 2
        CX 0 1 0 2
        T 0 1 2
        DEPOLARIZE1(0.01) 0 1 2
        MR(0.01) 1
        CX rec[-1] 2
        MX 0
        MR 2
        CZ rec[-2] 0
    }"""
    more = {
        "one measurement": one_measurement,
        "many rounds": many_rounds,
        "sure and random": sure_and_random_results(),
    }
    s = NearCliffordSampler((LARGE | more)[name])
    shots = 20_000 if name == "surface code" else 5000
    counts, seeds = poisson_counts(s.total_rate, shots, seed=1), s.shot_seeds(1, shots)
    rows, events, _ = s.sample_events(counts, seed=1, threads=1)
    assert np.array_equal(s.render(counts, events, seeds, threads=2, general=True), rows)


@pytest.mark.parametrize("name", LARGE)
def test_shots_do_not_depend_on_threads_or_position(name):
    s = NearCliffordSampler(LARGE[name], transitions={"damping": DAMPING})
    shots, chunk = 3 * s.chunk_shots + 5, s.chunk_shots
    first = s.sample(shots, seed=3, threads=1)
    assert all(a.any() for a in first)
    for other in (s.sample(shots, seed=3, threads=3), s.sample(shots, seed=3)):
        assert all(np.array_equal(a, b) for a, b in zip(first, other))
    later = s.sample(chunk + 3, seed=3, first=2 * chunk, threads=1)
    assert all(np.array_equal(a[2 * chunk :][: chunk + 3], b) for a, b in zip(first, later))
    assert not np.array_equal(s.sample(shots, seed=4, threads=1)[0], first[0])
    counts = poisson_counts(s.total_rate, shots, seed=1)
    a, b = (s.sample_events(counts, seed=3, threads=t) for t in (1, 3))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert np.array_equal(s.render(counts, a[1], s.shot_seeds(3, shots), threads=3), a[0])


def test_render():
    rng, shots = np.random.default_rng(11), 1500
    s = NearCliffordSampler(LARGE["leaky surface code"], transitions={"damping": DAMPING})
    counts, seeds = rng.integers(0, 6, shots), s.shot_seeds(5, shots)
    rows, events, _ = s.sample_events(counts, seed=5, threads=1)
    # A row depends on its own events and seed only, not on the order of the events or on the other
    # shots.
    lists = np.split(events, np.cumsum(counts)[:-1])
    order = rng.permutation(shots)
    mixed = np.concatenate([rng.permutation(lists[i]) for i in order])
    assert np.array_equal(s.render(counts[order], mixed, seeds[order], threads=1), rows[order])
    assert not np.array_equal(s.render(counts, events, seeds + 1, threads=1), rows)
    # What happens after a place in the circuit has no influence on the results before it.
    late = int(np.argmax(s.line))
    before = s.records - 9  # the final measurements of the data qubits
    more = np.concatenate([np.r_[x, late] for x in lists])
    assert np.array_equal(
        bits(s, s.render(counts + 1, more, seeds, threads=1))[:, :before], bits(s, rows)[:, :before]
    )


def test_post_selection():
    """It removes shots, and changes nothing else."""
    for name, options in [
        ("factory", {"postselect_detectors": range(14)}),
        ("leaky factory", {"postselect_records": range(14)}),
        ("surface code", {"postselect_detectors": [0, 3, 9], "postselect_records": [2, 11]}),
        ("sure and random", {"postselect_records": [0, 4, 9, 18], "postselect_detectors": [3]}),
        ("leaky surface code", {"postselect_detectors": [4, 13], "postselect_records": [24]}),
    ]:
        text = LARGE.get(name, sure_and_random_results())
        every = NearCliffordSampler(text, transitions={"damping": DAMPING})
        s = NearCliffordSampler(text, transitions={"damping": DAMPING}, **options)
        n = every.records
        bad = [
            *options.get("postselect_records", []),
            *(n + d for d in options.get("postselect_detectors", [])),
        ]
        rows = sampled_bits(every, every.sample(3000, seed=2, threads=1))
        gone, abandoned = rows[:, bad].any(axis=1), np.zeros(rows.shape[1], np.uint8)
        abandoned[bad] = 1
        assert 100 < gone.sum() < 2900
        rows[gone] = abandoned
        assert np.array_equal(sampled_bits(s, s.sample(3000, seed=2, threads=1)), rows)


def test_layout():
    text = """QUBIT_COORDS(1, 2) 3
        REPEAT 2 {
            LEAKAGE(0.1) 3
        }
        DEPOLARIZE2(0.1) 1 2
        E(0.2) X1 Y2
        ELSE_CORRELATED_ERROR(0.3) Z1
        X_ERROR(0.6) 1
        M(0.01) !1
        DETECTOR rec[-1]
        TICK
        OBSERVABLE_INCLUDE(9) rec[-1]"""
    s = NearCliffordSampler(text)
    assert (s.layout.det_bytes, s.layout.obs_bytes, s.layout.words, s.record_offset) == (
        1,
        2,
        1,
        24,
    )
    assert (s.records, s.detectors, s.observables, s.active_qubits) == (1, 1, 10, 0)
    assert s.line.tolist() == [3, 3] + [5] * 15 + [6, 7, 8, 9]
    assert np.allclose(s.rate[:2], -math.log(0.9)) and np.allclose(
        s.rate[2:17], -math.log(1 - 16 / 15 * 0.1) / 16
    )
    assert np.isclose(s.rate[17:19].sum(), -math.log(0.8 * 0.7)) and np.isclose(
        s.rate[17] / s.rate[18], 0.2 / (0.8 * 0.3)
    )
    # X_ERROR(0.6) is a flip in every shot, unless an event with probability 0.4 says that nothing
    # happens.
    assert np.isclose(s.rate[19], -math.log(0.6)) and np.isclose(s.rate[20], -math.log(0.98) / 2)
    assert (
        math.isclose(s.total_rate, s.rate.sum(), rel_tol=1e-12)
        and s.total_draw_rate == s.total_rate
    )
    assert (
        len(set(s.group[:2].tolist())) == 2
        and s.group[17] == s.group[18] > 0
        and s.group[19] > 0
        and not s.group[[*range(2, 17), 20]].any()
    )
    assert [s.describe(e) for e in (0, 17, 18, 19, 20)] == [
        "jump 3",
        "X1*Y2",
        "Z1",
        "nothing",
        "rec[0]",
    ]
    assert (
        sorted(s.describe(e) for e in range(2, 17))
        == sorted(
            "*".join(f for f in (a + "1", b + "2") if f[0] != "I") for a in "IXYZ" for b in "IXYZ"
        )[1:]
    )
    one = 1 | 1 << 17 | 1 << 24
    assert (
        s.law()[0].tolist() == [[0]]
        and s.law([19])[0].tolist() == [[one]]
        and s.law([20])[0].tolist() == [[one]]
    )
    empty = NearCliffordSampler("")
    assert [a.shape for a in empty.sample(5, seed=1)] == [(5, 0)] * 3 and empty.sample_events(
        [0, 0], seed=1
    )[0].tolist() == [[0], [0]]


def test_qubit_numbers_may_have_gaps():
    """Only the qubits that are used need memory. All texts show their numbers in the circuit."""
    text = (
        "H {0}\nCX {0} {1}\nT {0} {1}\nLEAKAGE(0.1) {2}\nE(0.1) X{0} Y{2}\nR_PAULI(0.3) "
        "X{0}*Z{2}\nMR {1}\nCX rec[-1] {2}\nMY {0} {2}"
    )
    a, b = (NearCliffordSampler(text.format(*q)) for q in ((0, 1, 2), (7, 5000, 16777215)))
    assert all(np.array_equal(x, y) for x, y in zip(a.sample(3000, seed=1), b.sample(3000, seed=1)))
    assert [b.describe(e) for e in range(2)] == ["jump 16777215", "X7*Y16777215"]


def test_tiny_and_nearly_equal_probabilities():
    """No digit of a small probability is lost, and rounding errors do not make a jump depend on the
    state.
    """
    for p in (1e-3, 1e-10, 1e-200):
        assert math.isclose(
            NearCliffordSampler(f"LEAKAGE({p}) 0").total_rate, -math.log1p(-p), rel_tol=1e-14
        )
    damping = np.zeros((4, 4))
    damping[0, 1] = 1e-13
    text = "X 0\nLEVEL_TRANSITION[a] 0\nM 0"
    s = NearCliffordSampler(text, transitions={"a": damping})
    assert s.active_qubits == -1 and math.isclose(s.law()[1][0], 1e-13, rel_tol=1e-2)
    equal = np.zeros((5, 5))
    equal[2:, 0], equal[2:, 1] = [0.1, 0.2, 0.3], [0.3, 0.2, 0.1]
    assert equal[:, 0].sum() != equal[:, 1].sum()
    s = NearCliffordSampler(text, transitions={"a": equal})
    assert s.active_qubits == 0 and math.isclose(s.total_rate, -math.log(0.4), rel_tol=1e-14)


@pytest.mark.parametrize(
    "text, message",
    [
        ("H 0\nSPAM 0", "line 2"),
        ("LEVEL_TRANSITION[other] 0", "line 1: there is no transition with the name other"),
        ("LEAKAGE(0.1) 0\nMXX 0 1", "line 2: MXX on qubit 0, which may be leaked"),
        (
            "LEAKAGE(0.1) 0\nLEAKAGE_INTERACTION(0,0,0,0.1) 0 1 1 5\nMPP X5*X9",
            "line 3: MPP on qubit 5",
        ),
        ("LEVEL_TRANSITION[lose] 0\nR 0\nMZZ 0 1", "line 3: MZZ on qubit 0"),
        ("LEAKAGE(0.1) 0\nLEVEL_TRANSITION[partly back] 0\nMYY 0 1", "line 3: MYY on qubit 0"),
        ("LEAKAGE(0.1) 0\nHERALDED_ERASE(0.1) 0", "line 2: HERALDED_ERASE on qubit 0"),
        ("MX 0\nOBSERVABLE_INCLUDE(0) X0", "line 2: a Pauli operator in OBSERVABLE_INCLUDE"),
        ("M 0\nDETECTOR rec[-2]", "line 2"),
        ("M 0\nCX rec[-2] 0", "line 2"),
        (
            "\n".join(f"RX {q}\nT {q}" for q in range(4)) + "\nMPP X0*X1*X2*X3",
            "line 8: more than max_active = 3",
        ),
    ],
)
def test_unsupported_circuits(text, message):
    lose, back = np.zeros((5, 5)), np.zeros((4, 4))
    lose[4, 0], back[0, 2:] = 0.1, [1, 0.9]
    with pytest.raises(ValueError, match=re.escape(message)):
        NearCliffordSampler(text, transitions={"lose": lose, "partly back": back}, max_active=3)


def test_long_circuits():
    """The time and the memory to compile a circuit grow with its length, not with the square of it."""
    s = NearCliffordSampler(
        "REPEAT 200000 {\n H 0\n T 0 1\n M(0.001) 0\n MR(0.001) 1\n CX rec[-1] 0\n DETECTOR "
        "rec[-1]\n}"
    )
    counts, seeds = np.array([0, 3, 200]), s.shot_seeds(1, 3)
    rows, events, _ = s.sample_events(counts, seed=1, threads=1)
    assert np.array_equal(s.render(counts, events, seeds, threads=1, general=True), rows)
    outputs = bits(s, rows)
    assert (
        np.all(np.abs(outputs[:, 0 : s.records : 2].mean(axis=1) - 0.5) < 0.01)
        and outputs[0, 1 : s.records : 2].sum() == 0
    )
    with pytest.raises(ValueError, match="line 1: the circuit is too large"):
        NearCliffordSampler("REPEAT 1000000000000 {\n M 0\n}")


def test_shots_that_need_more_active_qubits():
    """If qubit 1 is leaked, the CX does not happen and M 1 does not fix the state of qubit 0.

    Shots are refused, not skipped.
    """
    s = NearCliffordSampler("R_X(0.3) 0 2\nLEAKAGE(0.5) 1\nCX 0 1\nM 1\nMZZ 0 2", max_active=1)
    for threads in (1, 3):
        with pytest.raises(
            ValueError, match="line 1: more than max_active = 1 active qubits are needed"
        ):
            s.sample(5000, seed=1, threads=threads)


def test_qubits_that_are_certainly_back():
    """Everything is defined for them again."""
    lose = np.zeros((5, 5))
    lose[4, 0] = 0.1
    NearCliffordSampler(
        "LEAKAGE(0.1) 0\nR 0\nMXX 0 1\nHERALDED_ERASE(0.1) 0\nLEVEL_TRANSITION[lose] 0\nR 0\nMXX "
        "0 1",
        transitions={"lose": lose},
        reset_restores_lost=True,
    )
    back = np.zeros((4, 4))
    back[:2, 2:] = [[0.1, 1], [0.9, 0]]
    s = NearCliffordSampler(
        "LEAKAGE(1) 0\nLEVEL_TRANSITION[back] 0\nMZZ 0 1", transitions={"back": back}
    )
    assert np.allclose(s.law()[1], [0.1, 0.9])


@pytest.mark.parametrize("general", [False, True])
def test_limit_of_a_law(general):
    s = NearCliffordSampler("H 0 1 2\nT 2\nM 0 1\nMX 2")
    assert len(s.law(general=general, limit=8)[1]) == 8
    with pytest.raises(ValueError, match="more than 7 courses"):
        s.law(general=general, limit=7)


def test_bad_arguments():
    text = "LEVEL_TRANSITION[a] 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]"
    good = np.zeros((5, 5)).tolist()
    for matrix, message in [
        ([[0.5] * 5] * 5, "more than 1"),
        ([[0] * 3] * 3, "4x4 or 5x5"),
        ([[0] * 5] * 4, "4x4 or 5x5"),
        ([[-0.1] * 4] * 4, "probabilities"),
        ([[math.nan] * 4] * 4, "probabilities"),
    ]:
        with pytest.raises(ValueError, match=message):
            NearCliffordSampler(text, transitions={"a": matrix})
    # Clifft applies most of these after every such gate, also in a CCX or CH
    for name in ("CX", "CNOT", "h", "T", "R_Y", "MR", "X_ERROR"):
        with pytest.raises(
            ValueError, match=f"transition {name}: it has the name of an instruction"
        ):
            NearCliffordSampler(text, transitions={"a": good, name: good})
    s = NearCliffordSampler(text, transitions={"a": good})
    make = lambda **options: NearCliffordSampler(text, transitions={"a": good}, **options)
    for call in [
        lambda: s.render([1], [1], [0]),
        lambda: s.render([1, 0], [0], [0]),
        lambda: s.render([2], [0], [0]),
        lambda: s.law([5]),
        lambda: s.describe(1),
        lambda: s.sample(10, seed=1, first=5),
        lambda: make(leaked_readout=(0.5, 0.5, 1.5)),
        lambda: make(draw_rate=[0.0]),
        lambda: make(draw_rate=[1.0, 1.0]),
        lambda: make(postselect_records=[1]),
        lambda: make(postselect_detectors=[1]),
        lambda: make(max_active=31),
        lambda: make(defer=True),
        lambda: NearCliffordSampler("M 0").sample_events([1], seed=1),
    ]:
        with pytest.raises(ValueError):
            call()
