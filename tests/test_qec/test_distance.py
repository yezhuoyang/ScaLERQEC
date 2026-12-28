"""Circuit distance: against brute force, and the claims made for the codes."""

import random
from itertools import combinations

import pytest
import stim

from scalerqec.QEC import (
    NoiseModel,
    RepetitionCode,
    SD6NoiseModel,
    ShorCode,
    SurfaceCode,
    bicycle_code,
    circuit_distance,
    distance,
    distance_bounds,
    steaneCode,
)


def from_faults(faults, num_detectors, num_observables):
    """A circuit whose error mechanisms flip exactly the given detectors and observables."""
    total = num_detectors + num_observables
    circuit = stim.Circuit(f"R {' '.join(map(str, range(total)))}")
    for fault in faults:
        circuit.append("E", [stim.target_x(q) for q in fault], 0.01)
    circuit.append("M", range(total))
    for q in range(num_detectors):
        circuit.append("DETECTOR", [stim.target_rec(q - total)])
    for k in range(num_observables):
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(k - num_observables)], k)
    return circuit


def brute_force(faults, num_detectors):
    for size in range(1, len(faults) + 1):
        for chosen in combinations(faults, size):
            flipped = set()
            for fault in chosen:
                flipped ^= set(fault)
            if flipped and min(flipped) >= num_detectors:
                return size
    return None


def random_faults(rng):
    """Faults of 1 to 5 targets, and sums of two of them, some with an observable flipped."""
    d, k = rng.randint(1, 8), rng.randint(1, 2)
    most = min(rng.choice([2, 3, 5]), d + k)
    faults = {
        tuple(sorted(rng.sample(range(d + k), rng.randint(1, most))))
        for _ in range(rng.randint(1, 8))
    }
    for _ in range(rng.randint(0, 5)):
        total = set(rng.choice(sorted(faults))) ^ set(rng.choice(sorted(faults)))
        if rng.random() < 0.4:
            total ^= {d + rng.randrange(k)}
        if total:
            faults.add(tuple(sorted(total)))
    return sorted(faults), d, k


@pytest.mark.parametrize("most_faults", [0, 4000])
def test_bounds_against_all_subsets_of_random_faults(most_faults, monkeypatch):
    """Graphs and hypergraphs, one or two observables, without and with the table of pairs."""
    monkeypatch.setattr(distance, "_MOST_FAULTS_FOR_PAIRS", most_faults)
    rng = random.Random(4)
    seen = []
    for _ in range(600):
        faults, d, k = random_faults(rng)
        circuit = from_faults(faults, d, k)
        truth = brute_force(faults, d)
        if truth is None:
            with pytest.raises(ValueError, match="is a logical error|observable sees"):
                circuit_distance(circuit)
            continue
        assert distance_bounds(circuit) == (truth, truth)
        assert circuit_distance(circuit) == truth
        seen.append(truth)
    assert len(seen) > 400 and set(seen) >= {1, 2, 3, 4}


def hidden_logical_error(rng):
    """2 to 8 faults that are a logical error together, and up to 6 others. Among these are sums
    of two faults, so there are also sets that flip nothing at all."""
    d, k, size = rng.randint(4, 9), rng.randint(1, 2), rng.randint(2, 8)

    def some(items):
        return frozenset(i for i in range(items) if rng.random() < 0.4)

    faults, detectors, flips = [], frozenset(), frozenset({rng.randrange(k)})
    for _ in range(size - 1):
        faults.append((some(d), some(k)))
        detectors, flips = detectors ^ faults[-1][0], flips ^ faults[-1][1]
    faults.append((detectors, flips))
    for _ in range(rng.randint(0, 6)):
        (a, b), (c, e) = rng.choice(faults), rng.choice(faults)
        faults.append((a ^ c, b ^ e) if rng.random() < 0.6 else (some(d), some(k)))
    faults = distance._sorted({fault for fault in faults if fault[0]})
    return faults or hidden_logical_error(rng)


def smallest_logical_error(faults):
    """Its size, from the smallest number of faults for every sum of faults."""
    sums = {0: 0}
    for detectors, flips in faults:
        bits = sum(1 << d for d in detectors) | sum(1 << 32 + k for k in flips)
        for other, size in list(sums.items()):
            sums[other ^ bits] = min(size + 1, sums.get(other ^ bits, 99))
    sizes = [size for bits, size in sums.items() if bits >> 32 and not bits % 2**32]
    return min(sizes, default=None)


@pytest.mark.parametrize("most_faults", [0, 4000])
def test_the_search_through_all_sets_misses_nothing(most_faults, monkeypatch):
    monkeypatch.setattr(distance, "_MOST_FAULTS_FOR_PAIRS", most_faults)
    rng, seen = random.Random(5), []
    while len(seen) < 1500:
        faults, most = hidden_logical_error(rng), rng.randint(1, 9)
        size = smallest_logical_error(faults)
        found = size is not None and size <= most
        expected = (size - 1, True) if found else (most, False)
        assert distance._excluded(faults, most) == expected
        seen.append(size)
    assert all(seen.count(size) > 20 for size in (None, 2, 3, 4, 5, 6))
    assert distance._excluded([(frozenset(), frozenset({0}))], 5) == (0, True)


def test_the_search_ends_early_if_there_are_too_many_sets(monkeypatch):
    """Then it promises less, but nothing wrong."""
    rng, reached = random.Random(6), []
    for _ in range(300):
        faults = hidden_logical_error(rng)
        size = smallest_logical_error(faults) or 99
        monkeypatch.setattr(distance, "_MOST_SETS", rng.choice([1, 10, 30, 100]))
        monkeypatch.setattr(distance, "_MOST_FAULTS_FOR_PAIRS", rng.choice([0, 4000]))
        excluded, found = distance._excluded(faults, 8)
        assert excluded == size - 1 if found else 2 <= excluded < size
        reached.append(excluded)
    assert set(reached) >= {1, 2, 3, 4, 5}


def test_the_decoder_finds_light_logical_errors():
    """What it returns is one, and usually the smallest one."""
    rng, best = random.Random(8), []
    for _ in range(100):
        faults = hidden_logical_error(rng)
        size, found = (
            smallest_logical_error(faults),
            distance._light_logical_error(faults, 1),
        )
        assert (found is None) == (size is None)
        if found:
            detectors, flips = frozenset(), frozenset()
            for fault in found:
                detectors, flips = detectors ^ fault[0], flips ^ fault[1]
            assert flips and not detectors
            assert len(set(found)) == len(found) >= size and set(found) <= set(faults)
            best.append(len(found) == size)
    assert sum(best) > 0.9 * len(best) > 60


def test_a_polynomial_can_be_written_in_several_ways():
    code = bicycle_code(6, 6, "x^3 + y + y^2", "y^3 + x + x^2")
    same = bicycle_code(6, 6, "x³ + y⁰·y + y²", "y3 + x + x·x")
    assert (code.hx == same.hx).all() and (code.hz == same.hz).all()
    with pytest.raises(ValueError, match="cannot read the term 'z'"):
        bicycle_code(6, 6, "x³ + z", "y")


@pytest.mark.parametrize("basis", "ZX")
def test_published_circuits_of_bicycle_codes(basis):
    """Bravyi et al. (arXiv:2308.07915) give 6 and 8 as upper bounds. The 6 is exact, and the
    order of the gates matters: with X checks first and Z checks second, it is 4."""
    code = bicycle_code("[[72,12,6]]")
    for schedule, expected in (code.schedule, 6), (None, 4):
        circuit = code._replace(schedule=schedule).memory(6, basis, detectors=basis)
        noisy = SD6NoiseModel(0.001).apply(circuit)
        assert distance_bounds(noisy) == (expected, expected)
    if basis == "X":
        circuit = bicycle_code("[[90,8,10]]").memory(5, basis, detectors=basis)
        assert distance_bounds(SD6NoiseModel(0.001).apply(circuit)) == (7, 8)


def test_a_logical_error_that_matching_does_not_see():
    """A chain of six faults in which every check is measured twice."""
    faults = [
        (0, 1),
        (0, 1, 2, 3),
        (2, 3, 4, 5),
        (4, 5, 6, 7),
        (6, 7, 8, 9),
        (8, 9, 10),
    ]
    circuit = from_faults(faults, 10, 1)
    with pytest.raises(ValueError, match="graphlike"):
        circuit.shortest_graphlike_error()
    assert distance_bounds(circuit) == (6, 6)


def experiment(code, scheme, basis, rounds):
    code.scheme, code.basis, code.rounds = scheme, basis, rounds
    # All channels are on. Their strength does not matter.
    code.noisemodel = SD6NoiseModel(0.001)
    code.construct_circuit()
    return code.stimcirc


@pytest.mark.parametrize("basis", "ZX")
@pytest.mark.parametrize("d", range(2, 8))
def test_surface_code_has_full_circuit_distance_in_both_bases(d, basis):
    """QB-01: one CX order for all checks gave (d + 1) / 2 in one of the bases."""
    circuit = experiment(SurfaceCode(d), "Standard", basis, 3)
    assert distance_bounds(circuit) == (d, d)
    assert len(circuit.shortest_graphlike_error()) == d


@pytest.mark.parametrize("scheme", ["Flag", "Shor"])
@pytest.mark.parametrize("d", range(2, 8))
def test_flag_and_shor_keep_the_distance_of_the_surface_code(d, scheme):
    for basis in "ZX":
        assert distance_bounds(experiment(SurfaceCode(d), scheme, basis, 2)) == (d, d)


@pytest.mark.parametrize("d", [2, 3, 5])
def test_a_separate_reset_keeps_the_distance(d):
    for basis in "ZX":
        code = SurfaceCode(d)
        code.separate_reset = True
        assert distance_bounds(experiment(code, "Standard", basis, 2)) == (d, d)


@pytest.mark.parametrize("scheme", ["Standard", "Flag", "Shor"])
def test_repetition_code_has_full_circuit_distance(scheme):
    for d in range(2, 8):
        assert distance_bounds(experiment(RepetitionCode(d), scheme, "Z", 3)) == (d, d)


@pytest.mark.parametrize("basis", "ZX")
def test_small_codes(basis):
    """Steane with bare ancillas has distance 2; Shor's code needs its gate order (QB-13)."""
    for scheme, steane in ("Standard", 2), ("Flag", 3), ("Shor", 3):
        assert circuit_distance(experiment(steaneCode(), scheme, basis, 3)) == steane
        assert circuit_distance(experiment(ShorCode(), scheme, basis, 3)) == 3


def test_knill_has_the_distance_of_the_standard_scheme():
    """QB-15: it was 1 for every code, because nothing checked the encoded Bell pairs."""
    for code, bases, expected in [
        (RepetitionCode(5), "Z", 5),
        (SurfaceCode(3), "ZX", 3),
        (SurfaceCode(4), "ZX", 4),
        (SurfaceCode(5), "ZX", 5),
        (steaneCode(), "ZX", 2),
        (ShorCode(), "ZX", 3),
    ]:
        for basis in bases:
            for scheme in "Standard", "Knill":
                found = distance_bounds(experiment(code, scheme, basis, 3))
                assert found == (expected, expected)


def test_hook_errors_of_a_bad_order_are_found():
    """The surface code with the same gate order for X and Z checks."""
    for d, expected in (3, 2), (5, 3), (7, 4):
        code = SurfaceCode(d)
        code._build_cx_schedule()
        layers = code._cx_schedule
        x_checks = [[g for g in layer if g[0] >= code.n] for layer in layers]
        z_checks = [[g for g in layer if g[0] < code.n] for layer in layers]
        x_checks[1], x_checks[2] = x_checks[2], x_checks[1]
        code._cx_schedule = [x + z for x, z in zip(x_checks, z_checks)]
        assert circuit_distance(experiment(code, "Standard", "Z", 2)) == expected


def test_color_code_of_stim():
    """Not decodable by matching. The bare ancillas halve the distance."""
    for d, expected in (3, 2), (5, 3), (7, 4):
        ideal = stim.Circuit.generated("color_code:memory_xyz", distance=d, rounds=2)
        circuit = NoiseModel(0.001).apply(ideal)
        assert distance_bounds(circuit) == (expected, expected)


def test_an_unproven_distance_gives_a_warning(monkeypatch):
    monkeypatch.setattr(distance, "_MOST_SETS", 200_000)
    ideal = stim.Circuit.generated("color_code:memory_xyz", distance=11, rounds=2)
    circuit = NoiseModel(0.001).apply(ideal)
    assert distance_bounds(circuit) == (5, 6)
    with pytest.warns(UserWarning, match="between 5 and 6"):
        assert circuit_distance(circuit) == 6
    monkeypatch.setattr(distance, "_light_logical_error", lambda faults, size: None)
    ideal = bicycle_code("[[72,12,6]]").memory(2, detectors="Z")
    with pytest.raises(ValueError, match="it takes at least 6 faults"):
        circuit_distance(NoiseModel(0.001).apply(ideal))


def test_circuits_without_a_distance_are_refused():
    code = RepetitionCode(3)
    code.construct_circuit()
    with pytest.raises(ValueError, match="no noise"):
        circuit_distance(code.stimcirc)
    with pytest.raises(ValueError, match="no observable"):
        circuit_distance(stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]"))
    # Phase flips alone never flip the bit of a repetition code.
    phase_flips = stim.Circuit(str(code.stimcirc).replace("MR", "Z_ERROR(0.1) 0 1 2\nMR"))
    with pytest.raises(ValueError, match="no noise|No combination"):
        circuit_distance(phase_flips)
    # Bit flips on one ancilla flip detectors only.
    ancilla = stim.Circuit(str(code.stimcirc).replace("MR", "X_ERROR(0.1) 3\nMR"))
    with pytest.raises(ValueError, match="No combination"):
        circuit_distance(ancilla)
