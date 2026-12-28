"""The sum over sectors for circuits with T gates, against published exact values, against all sets
of faults, and against sampling.
"""

import importlib
import itertools
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from scalerqec import Program, SD6NoiseModel, _engine, auto, codes, logical_error_rate
from scalerqec.leakage import NearCliffordModel, NothingToDecode, experiment
from scalerqec.rare import cross_check, sectors
from scalerqec.rare.sectors import Sectors, _even, _relations, _solve, suits
from scalerqec.rare.strata import TooLittleTime
from tests.fair import covers

from .density import kept_and_wrong, random_circuit

module = importlib.import_module("scalerqec.rare.sectors")
CULTIVATION = Path(__file__).parents[2] / "stimprograms" / "cultivation"
NOISE = re.compile(r"^\s*(X_ERROR|Y_ERROR|Z_ERROR|DEPOLARIZE1|DEPOLARIZE2)\(")
# arXiv:2609.18922 (Wan and Zapirain): noise, logical error rate, share of the shots that is kept.
# They have propagated all Pauli operators through the circuit
PUBLISHED = {
    3: {
        1e-4: (4.71631e-9, None),
        5e-4: (1.640659e-7, 0.8285997),
        1e-3: (8.982791e-7, 0.6867847),
        2e-3: (5.691897e-6, 0.4722572),
    },
    5: {
        1e-4: (1.65684e-12, None),
        5e-4: (2.846166e-10, 0.379184),
        1e-3: (3.328425e-9, 0.143956),
        2e-3: (5.175102e-8, 0.0208264),
    },
}


def cultivation(distance, p=0.001):
    return (
        (CULTIVATION / f"unitary_t_d{distance}_p0.001.stim")
        .read_text()
        .replace("(0.001)", f"({p})")
    )


def every(text):
    return range(text.count("DETECTOR"))


@pytest.fixture(scope="module")
def d3():
    text = cultivation(3)
    with experiment(text, postselect=every(text), workers=2) as e:
        yield e


def with_few_faults(text, rng, number, window):
    """The same circuit, but only with this many errors on one qubit, at random places that are not
    far from each other.
    """
    lines, out = text.splitlines(), []
    places = [k for k, line in enumerate(lines) if NOISE.match(line)]
    first = rng.integers(len(places) - window)
    chosen = Counter(rng.choice(places[first : first + window], number).tolist())
    for k, line in enumerate(lines):
        if NOISE.match(line):
            qubits = line.split(")")[1].split()
            out += [
                f"{rng.choice(['X', 'Y', 'Z'])}_ERROR({rng.uniform(0.02, 0.2):.3f}) "
                f"{rng.choice(qubits)}"
                for _ in range(chosen[k])
            ]
        else:
            out.append(re.sub(r"^(M\w*)\(0.001\)", r"\1", line))
    return "\n".join(out)


def by_all_sets(e):
    """Probabilities to be kept, and to be kept and fail: every set of faults, with the law of the
    outcomes for each.
    """
    sampler = NearCliffordModel(e.text).sampler
    rates = np.asarray(e.rates)
    odds, kept, failed = -np.expm1(-2 * rates) / 2, 0.0, 0.0
    for which in itertools.product((0, 1), repeat=len(rates)):
        which = np.array(which, bool)
        law = sampler.law(np.flatnonzero(which).astype(np.uint32))
        fails, keeps = e._verdicts(np.ascontiguousarray(law[0]))
        p = np.prod(np.where(which, odds, 1 - odds)) * np.asarray(law[1])
        kept, failed = kept + p[keeps].sum(), failed + p[fails].sum()
    return kept, failed


@pytest.mark.parametrize("p", PUBLISHED[3])
def test_published_values(p):
    """To a fraction of a per cent. At a noise of 1e-4, one of 200 million shots fails."""
    (ler, kept), text = PUBLISHED[3][p], cultivation(3, p)
    r = sectors(
        experiment(text, postselect=every(text), workers=2), seconds=60, rel_err=0.01, seed=1
    )
    assert covers(r, ler) and abs(r.ler / ler - 1) < 0.04 and r.rel_err <= 0.01
    if kept:
        assert abs(r.kept / kept - 1) < 1e-4 and r.kept.low <= r.kept <= r.kept.high
    assert (
        r.method == "sectors" and r.details["exact share"] > 0.8 and 0 < r.decodes and r.shots > 0
    )


def test_several_scales_in_one_run(d3):
    """The rates are proportional to the scale, and the probabilities of the noise nearly so."""
    r = sectors(d3, seconds=60, rel_err=0.03, scales=[2.0, 0.5, 0.1])
    for scale in (2.0, 0.5, 0.1):
        ler, kept = PUBLISHED[3][round(1e-3 * scale, 6)]
        assert r.at(scale).ler == pytest.approx(ler, rel=0.15) and r.at(scale).rel_err <= 0.03
        assert kept is None or r.at(scale).kept == pytest.approx(kept, rel=2e-3)


def test_distance_five():
    """2e13 shots would be needed to see as many failures."""
    text = cultivation(5)
    with experiment(text, postselect=every(text), workers=2) as e:
        r = sectors(e, seconds=240, rel_err=0.15)
    ler, kept = PUBLISHED[5][1e-3]
    assert abs(np.log(r.ler / ler)) < 0.4 and covers(r, ler)
    assert abs(r.kept / kept - 1) < 1e-2


@pytest.mark.parametrize(
    "seed, window, aim",
    [
        *((seed, window, 3e-3) for seed, window in [(13, 3), (33, 3), (32, 8), (39, 8), (7, 20)]),
        (15, 3, 0.3),  # it finds the value at once, and needs minutes to be sure of it
        (0, 38, 3e-3),
    ],
)
def test_it_agrees_with_the_sum_over_all_sets_of_faults(seed, window, aim):
    """With few faults, nearly every case is found and added up.

    What is left to chance is less than a millionth. The intervals still may miss the exact value,
    once in 40 times at each end. It stops at a precision, after some seconds, and not after a time:
    in the same time, a slow computer finds fewer cases.
    """
    text = with_few_faults(cultivation(3), np.random.default_rng(seed), 13, window)
    e = experiment(text, postselect=every(text))
    kept, failed = by_all_sets(e)
    r = sectors(e, seconds=60, rel_err=aim)
    assert (failed > 0) == (seed > 0)  # else the test would show little
    assert (
        r.kept == pytest.approx(kept, rel=1e-6)
        and r.kept.low <= kept * (1 + 1e-9)
        and kept <= r.kept.high * (1 + 1e-9)
    )
    assert (
        r.ler == pytest.approx(failed / kept, rel=1e-2)
        and r.low <= failed / kept * (1 + 1e-6)
        and failed / kept <= r.high * (1 + 1e-6)
    )


TWO_FINAL_GATES = """
RX 0
R 1
X_ERROR(1e-7) 1
M 1
DETECTOR rec[-1]
S[T] 0
S[T] 0
{noise} 0
S_DAG[T] 0
S_DAG[T] 0
MX 0
OBSERVABLE_INCLUDE(0) rec[-1]
"""


@pytest.mark.parametrize(
    "noise, ler",
    [("X_ERROR(1e-3)", 1e-3), ("Y_ERROR(1e-3)", 0.0), ("Z_ERROR(1e-3)", 1e-3)],
)
def test_two_final_gates_on_one_observable(noise, ler):
    """T T X T^-1 T^-1 = S X S^-1 = Y, which flips the result, and Y becomes X, which does not. The
    parity of the T gates says that both errors do what they do without T gates.
    """
    text = TWO_FINAL_GATES.format(noise=noise)
    assert kept_and_wrong(text)[1] == pytest.approx(ler, abs=1e-15)
    r = sectors(experiment(text, postselect="detectors"), seconds=5)
    assert (r.ler, r.low, r.high) == pytest.approx((ler,) * 3, rel=1e-9, abs=1e-15)


# (circuit, whether the method can do it)
SUBTLE = {
    "products that do nothing alone, but harm together": (
        "R 2|M 2|DETECTOR rec[-1]|R 0|RX 1|CX 1 0|S_DAG[T] 0|PAULI_CHANNEL_1(6e-4,1e-4,3e-4) 1|"
        "S_DAG[T] 1|E(8e-4) Y1 X0|S[T] 1|S[T] 0|CX 1 0|M 0|MX 1|OBSERVABLE_INCLUDE(0) rec[-1]",
        True,
    ),
    "a random result that no detector reads decides": (
        "R 2|M 2|DETECTOR rec[-1]|RX 0|RX 1|CX 1 0|S_DAG[T] 1|S[T] 0|S 0|S 0|"
        "PAULI_CHANNEL_1(6e-4,1e-4,3e-4) 1|E(6e-4) X0 Y1|S_DAG 0|S_DAG 0|S_DAG[T] 0|S[T] 1|"
        "PAULI_CHANNEL_1(6e-4,1e-4,3e-4) 1|CX 1 0|CX 0 1|MX 0|MX 1|OBSERVABLE_INCLUDE(0) rec[-1]",
        False,
    ),
}


@pytest.mark.parametrize("name", SUBTLE)
def test_what_single_faults_do_not_show(name):
    text, possible = SUBTLE[name]
    text = text.replace("|", "\n") + "\n"
    e, (_, ler) = experiment(text, postselect="detectors"), kept_and_wrong(text)
    if possible:
        r = sectors(e, seconds=5, rel_err=1e-6)
        assert r.ler == pytest.approx(ler, rel=1e-6)
    else:
        with pytest.raises(ValueError, match="test of this method failed"):
            sectors(e, seconds=5)


def test_random_circuits_against_density_matrices(monkeypatch):
    """Each of them is right to 1e-6, or it is refused."""
    monkeypatch.setattr(module, "IGNORED", 1e-10)
    right = refused = 0
    for seed in range(60):
        text = random_circuit(seed, 1e-3)
        if "[T]" not in text:
            continue
        kept, ler = kept_and_wrong(text)
        try:
            r = sectors(experiment(text, postselect="detectors"), seconds=10, rel_err=1e-7)
        except ValueError as error:
            assert "test of this method failed" in str(error)
            refused += 1
            continue
        assert r.ler == pytest.approx(ler, rel=1e-6, abs=1e-15), text
        assert float(r.kept) == pytest.approx(kept, rel=1e-6)
        right += ler > 0
    assert right > 40 and refused < 5


def test_the_front_door_uses_it_and_checks_it():
    text = cultivation(3)
    # it takes 10 s. On a slow computer that is busy, too, 40 s were not always enough
    answer = logical_error_rate(text, postselect=every(text), workers=2, seconds=80, rel_err=0.02)
    assert answer.method == "sectors" and covers(answer, PUBLISHED[3][1e-3][0])
    assert all(c.passed for c in answer.checks) and "sum over sectors" in str(answer)


def test_cross_check_uses_it(d3):
    methods = ["sectors", "ladder", "monte_carlo"]
    for seed in range(2):  # one report in a hundred finds a disagreement by chance
        report = cross_check(d3, methods, seconds=30, seed=seed, scales=(1.0,))
        assert "sectors" in report.estimates
        if not report.disagreements:
            return
    pytest.fail(report.verdict)


def test_no_failure_is_not_the_proof_that_there_is_none(monkeypatch):
    """The observable is the last detector here, so no shot that is kept can fail. But the method
    has not met all sets of faults, so it can only say what the rate is probably below.
    """
    text = cultivation(3).replace("OBSERVABLE_INCLUDE(0) rec[-1]", "OBSERVABLE_INCLUDE(0) rec[-2]")
    monkeypatch.setattr(module, "FIRST", 1 << 8)
    # four times as long as it takes, for busy computers
    r = sectors(experiment(text, postselect="detectors"), seconds=8)
    assert r.ler == r.low == 0 and 0 < r.high < 1e-4 and r.rel_err == np.inf
    assert (
        "no failure was seen: the rate is probably below `high`, and more is not known"
        in r.warnings
    )


# The parts of it


def test_chance_is_the_law_of_the_outcomes():
    """The probability of given flips, against all courses of the shot."""
    sampler, rng = NearCliffordModel(cultivation(3)).sampler, np.random.default_rng(0)
    bits = np.arange(20, dtype=np.uint32)
    seen = 0
    for _ in range(60):
        events = np.sort(rng.choice(len(sampler.rate), rng.integers(0, 5), replace=False)).astype(
            np.uint32
        )
        rows, p = sampler.law(events)
        values = np.unpackbits(
            np.ascontiguousarray(rows).view(np.uint8), axis=1, bitorder="little"
        )[:, bits]
        law = Counter()
        for row, q in zip(values, p):
            law[row.tobytes()] += q
        patterns = [np.frombuffer(row, np.uint8) for row in law][:20] + [
            rng.integers(0, 2, len(bits), np.uint8)
        ]
        n = len(patterns)
        chance = sampler.chance(
            np.full(n, len(events), np.uint32),
            np.tile(events, n),
            np.arange(n, dtype=np.uint64),
            bits,
            np.array(patterns),
            2,
        )
        assert chance == pytest.approx([law.get(row.tobytes(), 0.0) for row in patterns], abs=1e-12)
        seen += len(law) > 1
    assert seen > 10


def test_chance_refuses():
    sampler = NearCliffordModel(cultivation(3)).sampler
    call = lambda counts=(1,), events=(0,), seeds=(0,), bits=(0,), values=((0,),): sampler.chance(
        np.array(counts, np.uint32),
        np.array(events, np.uint32),
        np.array(seeds, np.uint64),
        np.array(bits, np.uint32),
        np.array(values, np.uint8),
        1,
    )
    assert len(call()) == 1
    for wrong in (
        {"events": (10**6,)},
        {"events": (0, 1)},
        {"values": ((0, 1),)},
        {"bits": (10**6,)},
        {"seeds": (0, 1)},
    ):
        with pytest.raises(ValueError):
            call(**wrong)


def test_paths_are_what_errors_flip():
    """For errors that meet no T gate as an operator that anticommutes with it, the outcome is the
    usual one with these flips.
    """
    sampler = NearCliffordModel(cultivation(3)).sampler
    start, bits, place, angle = sampler.paths()
    events, observable = len(sampler.rate), 8 * sampler.layout.det_bytes
    assert (
        len(start) == events + len(angle) + 1
        and len(place) == len(angle) == 22
        and (np.diff(place.astype(int)) >= 0).all()
    )
    quiet, _ = sampler.law(np.zeros(0, np.uint32))
    assert len(quiet) == 1
    clean = split = 0
    for i in range(events):
        column = bits[start[i] : start[i + 1]]
        rows, p = sampler.law(np.array([i], np.uint32))
        if (column >= sampler.record_offset).any():
            split += len(p) > 1
            continue
        flips = np.flatnonzero(
            np.unpackbits((rows ^ quiet).view(np.uint8), axis=1, bitorder="little")[
                0, : sampler.record_offset
            ]
        )
        assert len(p) == 1 and flips.tolist() == sorted(column.tolist())
        clean += len(flips) > 0
    assert clean > 100 and split > 20 and observable < sampler.record_offset


def small_steps(rng, rows, classes):
    """A random order of a sum: (grow, close, counts, masks) and the bits of every fault among all
    rows. The last row stays.
    """
    grow, close, counts, masks, whole, open_rows, new = [], [], [], [], [], [], [*range(rows)]
    for k in range(rows):
        here = min(len(new), int(rng.integers(1, 3))) if new and k < rows - 1 else len(new)
        grow.append(here)
        open_rows += [new.pop(0) for _ in range(here)]
        counts.append(classes // rows + 1)
        for _ in range(counts[-1]):
            mask = int(rng.integers(2 ** len(open_rows)))
            masks.append(mask)
            whole.append(sum(1 << row for i, row in enumerate(open_rows) if mask >> i & 1))
        candidates = [i for i, row in enumerate(open_rows) if row < rows - 1]
        close.append(int(rng.choice(candidates)) if candidates else -1)
        if candidates:
            open_rows.pop(close[-1])
    return grow, close, np.array(counts, np.uint32), np.array(masks, np.uint64), whole, open_rows


@pytest.mark.parametrize("seed", range(5))
def test_the_draws_of_the_first_sector(seed):
    """All sets of classes, against the table and against many draws."""
    rng = np.random.default_rng(seed)
    grow, close, counts, masks, whole, last = small_steps(rng, 4, 8)
    odds, most = rng.uniform(0.05, 0.6, len(masks)), 3
    fired = _engine.FiredSets(
        grow, close, counts, masks, odds, np.arange(len(masks), dtype=np.uint32), most, 1 << 20
    )
    exact, table = {}, np.zeros((most + 1) << fired.bits)
    for which in itertools.product((0, 1), repeat=len(masks)):
        flips = np.bitwise_xor.reduce([w for w, on in zip(whole, which) if on] or [0])
        if any(flips >> row & 1 for row in range(4) if row not in last):
            continue
        pattern = sum(int(flips >> row & 1) << i for i, row in enumerate(last))
        p = np.prod(np.where(which, odds, 1 - odds))
        place = min(sum(which), most) << fired.bits | pattern
        table[place] += p
        exact.setdefault(place, {})[tuple(np.flatnonzero(which).tolist())] = p
    assert fired.probability == pytest.approx(table, abs=1e-14)
    shots = 40_000
    for place, law in exact.items():
        n, pattern = place >> fired.bits, place & (1 << fired.bits) - 1
        sizes, drawn = fired.draw(n, pattern, shots, seed, 2)
        # the threads change nothing
        assert (fired.draw(n, pattern, shots, seed, 1)[1] == drawn).all()
        found = Counter(tuple(sorted(x.tolist())) for x in np.split(drawn, np.cumsum(sizes)[:-1]))
        assert found.keys() <= law.keys()
        for sets, p in law.items():
            p /= table[place]
            assert abs(found[sets] - shots * p) < 5 * (shots * p * (1 - p)) ** 0.5 + 5
    with pytest.raises(ValueError, match="more memory"):
        _engine.FiredSets(
            grow, close, counts, masks, odds, np.arange(len(masks), dtype=np.uint32), most, 100
        )
    with pytest.raises(ValueError, match="no such sets"):
        fired.draw(most + 1, 0, 1, 0)


@pytest.mark.parametrize("seed", range(8))
def test_the_sum_over_the_second_sector(seed):
    """Faults that are always there, faults of classes that fire, and coins with tags: against all
    sets of them.
    """
    rng = np.random.default_rng(seed)
    grow, close, counts, masks, whole, last = small_steps(rng, 4, 8)
    number = len(masks)
    odds = rng.uniform(0.05, 0.6, number)
    owners = np.where(rng.random(number) < 0.4, 2**31 - 1, rng.integers(0, 2, number))
    coins = rng.choice(number, 2, replace=False)
    owners[coins], odds[coins] = [-1, -2], 0.5
    still = [0.1, 0.0]
    names, open_rows, new = [], [], [*range(4)]
    for g, c in zip(grow, close):  # which row every step closes
        open_rows += [new.pop(0) for _ in range(g)]
        names.append(open_rows.pop(c) if c >= 0 else 0)
    total = _engine.SectorSum(
        grow, close, names, counts, masks, odds, owners.astype(np.int32), still, 4
    )
    for classes, tossed, tags, ones in (
        [[], [], [], []],
        [[0], [0], [0], [1]],
        [[0, 1], [0, 1], [1, 2], [0]],
        [[1], [1, 0], [1, 1], []],
        [[0, 1], [], [], [0, 1]],
    ):
        bits, tag_count = total.bits, 2 if tossed else 0
        expected = np.zeros(1 << (bits + tag_count))
        there = [
            i
            for i in range(number)
            if owners[i] == 2**31 - 1 or owners[i] in classes or -1 - owners[i] in tossed
        ]
        for which in itertools.product((0, 1), repeat=len(there)):
            on = [i for i, w in zip(there, which) if w]
            parity = {c: sum(owners[i] == c for i in on) % 2 for c in classes}
            flips = np.bitwise_xor.reduce([whole[i] for i in on] or [0])
            if any(int(flips >> row & 1) != (row in ones) for row in range(4) if row not in last):
                continue
            p = np.prod([odds[i] if w else 1 - odds[i] for i, w in zip(there, which)])
            # an odd number of all faults of the class
            p *= np.prod([1 - still[c] if parity[c] else still[c] for c in classes])
            tag = np.bitwise_xor.reduce(
                [tags[tossed.index(-1 - owners[i])] for i in on if owners[i] < 0] or [0]
            )
            expected[
                int(tag) << bits | sum(int(flips >> row & 1) << i for i, row in enumerate(last))
            ] += p
        found = total.run(
            *flat([classes]),
            *flat([tossed]),
            flat([tags])[1],
            np.array([tag_count], np.uint32),
            *flat([ones]),
            1,
        )
        assert found == pytest.approx(expected, abs=1e-14)
    two = total.run(
        *flat([[0], []]),
        *flat([[], []]),
        flat([[], []])[1],
        np.zeros(2, np.uint32),
        *flat([[1], []]),
        2,
    )
    one = [
        total.run(*flat([c]), *flat([[]]), flat([[]])[1], np.zeros(1, np.uint32), *flat([r]), 1)
        for c, r in (([0], [1]), ([], []))
    ]
    assert (two == np.concatenate(one)).all()


def flat(lists):
    return np.array([len(x) for x in lists], np.uint32), np.array(
        [i for x in lists for i in x], np.uint32
    )


def test_an_even_number_of_faults():
    odds, flips = [0.1, 0.2, 0.3, 0.4], [1, 2, 3, 0]
    law, even = Counter(), 0.0
    for which in itertools.product((0, 1), repeat=4):
        if sum(which) % 2 == 0:
            p = np.prod([o if w else 1 - o for o, w in zip(odds, which)])
            even += p
            if any(which):
                law[int(np.bitwise_xor.reduce([f for f, w in zip(flips, which) if w]))] += p
    assert _even(flips, odds) == pytest.approx({b: p / even for b, p in law.items()})
    assert _even([5], [0.3]) == {}


def test_classes_with_an_even_number_of_faults(d3):
    """Which classes these are, against the probabilities of all pairs."""
    at, rng, shots = Sectors(d3, 0).at(2.0), np.random.default_rng(0), 20_000
    again = at._one / (1 + at._one)
    assert np.sum(at._evens) == pytest.approx(1)
    assert at._again(0, 5, rng) == []
    one = Counter(c for (c,) in at._again(1, shots, rng))
    assert all(
        abs(one[c] - shots * p) < 5 * (shots * p) ** 0.5 + 1
        for c, p in enumerate(at._one / at._one.sum())
    )
    more = at._again(2, shots, rng)
    assert all(len(shot) > 1 and shot == sorted(set(shot)) for shot in more)
    ever = Counter(c for shot in more for c in shot)
    none = np.prod(1 - again)
    for c, p in enumerate(again):  # P(c is among them, and there are more)
        expected = p * (1 - none / (1 - p)) / at._evens[2]
        assert abs(ever[c] - shots * expected) < 5 * (shots * expected) ** 0.5 + 1


def test_the_errors_of_the_draws(d3):
    """The variance that is estimated from the draws, against that of 300 results of a stratum."""
    at, drawn = Sectors(d3, 0).at(1.0), 100
    total, tried = module._Sum(at, 0), 0
    for i, s in enumerate(total.strata):
        if s.even or s.n not in (2, 3):
            continue
        total.drawn[i], total.known[i], found = drawn, {}, []
        for seed in range(300):
            met = Counter()
            for flat in (0, 1):
                cases = at.draw(s, drawn, 1000 * seed + flat, bool(flat))
                met.update({(case, flat): n for case, n in cases.items()})
            found.append(total._estimate(i, met))
        _, values, variances = np.moveaxis(np.array(found), 1, 0)
        ratio = values.var(axis=0, ddof=1) / variances.mean(axis=0)  # to be kept, and to fail
        assert (0.7 < ratio).all() and (ratio < 1.4).all()
        tried += 1
    assert tried == 4


def test_linear_algebra():
    assert _relations([1, 2, 3, 0, 4]) == [0b111, 0b1000]
    assert (
        _solve([(1, 7), (3, 8), (4, 9)], 2, 7) == [7, 8]
        and _solve([(1, 7)], 2, 7) is None
        and _solve([], 0, 7) == []
    )


# What it refuses


def test_what_it_refuses(d3, monkeypatch):
    text, clifford = cultivation(3), (CULTIVATION / "unitary_d3_p0.001.stim").read_text()
    with pytest.raises(ValueError, match="with T gates"):
        sectors(experiment(clifford, postselect=every(clifford)))
    some = experiment(text, decoder=NothingToDecode(1), postselect=range(5))
    assert not suits(some) and suits(d3)
    with pytest.raises(ValueError, match="every detector discards"):
        sectors(some, seconds=1)
    for name, value, match in [
        ("FAULTS", 10, "too many"),
        ("OBSERVABLES", 0, "observables"),
        ("WIDEST", 3, "second sector"),
        ("MEMORY", 1000, "first sector is too large"),
        ("GROUP", 2, "too many ways"),
    ]:
        with monkeypatch.context() as m:
            m.setattr(module, name, value)
            with pytest.raises(ValueError, match=match):
                Sectors(d3).at(1.0)
    for wrong in ({"seconds": -1}, {"rel_err": 0.0}, {"scales": ()}, {"scales": (-1,)}):
        with pytest.raises(ValueError):
            sectors(d3, **wrong)
    with pytest.raises(ValueError, match="needs about"):
        sectors(d3, seconds=1e-6)


def test_exclusive_faults_are_refused():
    text = cultivation(3).replace(
        "DEPOLARIZE1(0.001) 1 9\n", "PAULI_CHANNEL_1(0.4, 0.3, 0.2) 1\n", 1
    )
    with pytest.raises(ValueError, match="independent"):
        Sectors(experiment(text, postselect=every(text)))


def test_other_rotations_are_refused():
    text = cultivation(3).replace(
        "T 0 3 7 9 10 12 13\nDEPOLARIZE1", "R_Z(0.26) 0 3 7 9 10 12 13\nDEPOLARIZE1"
    )
    with pytest.raises(ValueError, match="rotations by other angles"):
        Sectors(experiment(text, postselect=every(text)))


def test_a_wrong_prediction_is_noticed(d3, monkeypatch):
    laws = Sectors.laws
    monkeypatch.setattr(
        Sectors, "laws", lambda self, cases: [law * 1.001 for law in laws(self, cases)]
    )
    with pytest.raises(ValueError, match="test of this method failed"):
        Sectors(d3)


def test_small_portions_give_the_same(d3, monkeypatch):
    """The limits for the memory change no number."""
    whole = Sectors(d3, 0).at(1.0)
    cases = [case for s in whole.strata if s.n <= 5 for case in whole.draw(s, 60, 1)]
    relations = [len(whole.sectors.case(fired).relations) for fired, _ in cases]
    assert max(relations) >= 1
    found = whole.evaluate(cases)
    assert len(whole._cases) == len({fired for fired, _ in cases})
    monkeypatch.setattr(module, "PORTION", 1)
    monkeypatch.setattr(module, "KEPT", 5)
    parts = Sectors(d3, 0).at(1.0)
    np.testing.assert_allclose(parts.evaluate(cases), found, rtol=1e-12, atol=0)
    assert sum(law.size for _, law in parts._cases.values()) <= 5  # what is kept cannot grow
    monkeypatch.setattr(module, "RELATIONS", 0)
    with pytest.raises(
        ValueError, match=r"in too many ways that no detector tells apart for this method: 2\^\d"
    ):
        Sectors(d3, 0).at(1.0).evaluate(cases)


def test_the_memory_of_the_second_sector(d3, monkeypatch):
    """The threads share what is allowed, and a set of faults that needs more is refused before the
    memory is taken.
    """
    whole = Sectors(d3, 0).at(1.0)
    cases = [case for s in whole.strata if s.n <= 4 for case in whole.draw(s, 40, 1)]
    expected = whole.evaluate(cases)
    needed = 8 << whole.sectors.widths[1] + max(
        len(whole.sectors.case(fired).relations) + len(fired) for fired, _ in cases
    )
    for limit in (needed, 1 << 40):  # one thread, all of them
        monkeypatch.setattr(module, "MEMORY", max(limit, 1 << 24))
        again = Sectors(d3, 0).at(1.0)
        monkeypatch.setattr(module, "MEMORY", limit)
        np.testing.assert_array_equal(again.evaluate(cases), expected)
    again = Sectors(d3, 0).at(1.0)
    monkeypatch.setattr(module, "MEMORY", 64)
    with pytest.raises(
        ValueError,
        match="while many detectors are open: a set of faults needs more than 64 bytes for the second sector",
    ):
        again.evaluate(cases)


def test_the_time_that_it_needs_is_that_of_all_parts(monkeypatch):
    text = cultivation(3)

    def slow(experiment, end):
        time.sleep(0.2)
        raise TooLittleTime("the sum over sectors", 0.3)

    monkeypatch.setattr(module, "Sectors", slow)
    with experiment(text, postselect=every(text)) as e, pytest.raises(TooLittleTime) as error:
        sectors(e, seconds=0.1)
    assert 0.49 <= error.value.seconds < 5  # a sleep may end a moment early on Windows


def test_many_t_gates_at_the_same_time_do_not_break_the_limit():
    """With four blocks, single simulations take milliseconds, and thousands are needed."""
    program = Program()
    blocks = [program.block(codes.color_code(3), "T") for _ in range(4)]
    program.idle(1)
    for block in blocks:
        program.check("T", block)
    program.postselect("detectors", "end")
    e, start = auto.experiment(program, noise=SD6NoiseModel(1e-3)), time.perf_counter()
    with pytest.raises(TooLittleTime) as error:
        sectors(e, seconds=1)
    assert time.perf_counter() - start < 5
    # what was given was not enough, so less than twice as much would be no good advice
    assert error.value.seconds >= 2


def test_it_keeps_the_time(d3, monkeypatch):
    with pytest.raises(TooLittleTime, match="the sum over sectors needs about"):
        Sectors(d3, end=0.0)
    at = Sectors(d3, 0).at(1.0)
    case = next(iter(at.draw(at.strata[-1], 1, 1)))
    with pytest.raises(module._Late):
        at.evaluate([case], late=0.0)
    with pytest.raises(TooLittleTime, match="the sum over sectors"):
        module._Sum(at, 0, end=0.0)
    ready = module._Sum(at, 0)
    with pytest.raises(TooLittleTime, match="the sum over sectors"):
        ready.run(0.0, None)

    # A round that is given up changes nothing
    class Slow(module._Sum):
        rounds = 0

        def round(self, plans, end, first=False):
            self.rounds += 1
            if self.rounds > self.good:
                raise module._Late
            self.last = super().round(plans, end, first)
            return self.last

    for good in (1, 2):
        slow = Slow(Sectors(d3, 0).at(1.0), 0)
        slow.good = good
        assert slow.run(np.inf, 1e-9) is slow.last and slow.rounds == good + 1
