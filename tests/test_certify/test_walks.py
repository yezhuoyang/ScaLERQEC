"""The lower end from walks: the search against exact rates, and what Lean accepts and refuses."""

import itertools
import re
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel, codes
from scalerqec.certify import _lean as lean
from scalerqec.certify import _quantum as quantum
from scalerqec.certify._model import (
    TooStrong,
    Unsupported,
    denominator,
    error_model,
    read_circuit,
)
from scalerqec.certify._rates import one_observable
from scalerqec.certify._strip import Strip, edge_prices
from scalerqec.certify._walks import best_walks, find_walks, proof, prove_walks, write_walks
from scalerqec.certify._walks.flips import independent
from scalerqec.certify._walks.grid import Grid, levels, places_of, spots
from scalerqec.certify._walks.marks import NONE, Marks
from scalerqec.certify._walks.numbers import lane
from scalerqec.certify._walks.parts import drawn, shifted
from scalerqec.certify._walks.reach import MISSING, SIDEWAYS, SPARE, UP
from scalerqec.logical import Program

from .circuits import best_decoder, strip_of


def surface(distance: int, rounds: int, p: float = 1e-3, basis: str = "z") -> stim.Circuit:
    """A memory circuit with noise of the same strength in every operation."""
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


@pytest.mark.parametrize(
    ("rounds", "p", "basis", "least"),
    [(1, 1e-3, "z", 0.8), (2, 1e-3, "z", 0.8), (2, 1e-3, "x", 0.8), (2, 1e-4, "z", 0.8)],
)
def test_below_the_best_decoder(rounds, p, basis, least):
    """No decoder of the strip is better than the bound, and the bound is close to the best one."""
    circuit = surface(3, rounds, p, basis)
    walks = find_walks(circuit)
    best = best_decoder(circuit, walks.keep)
    assert least * best < walks.bound <= walks.exact <= best


def test_every_decoder():
    """The second bound holds for decoders that read all detectors, and the first one does not."""
    circuit = surface(3, 2, basis="x")
    strip, every = find_walks(circuit), find_walks(circuit, every=True)
    best = best_decoder(circuit)
    assert 0.5 * best < every.bound < best < strip.bound
    assert every.readers == "every decoder" != strip.readers
    assert every.keep == list(range(circuit.num_detectors)) != strip.keep


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("every", [False, True])
def test_circuits_and_noise_of_the_package(basis, every):
    """The memory experiments of the package, whose detectors have other coordinates, with noise
    that is not the same in all operations."""
    clean = codes.surface_code(3).memory(2, basis=basis, common_readout=True)
    circuit = SI1000NoiseModel(1e-3).apply(clean)
    walks = find_walks(circuit, every=every)
    best = best_decoder(circuit, walks.keep)
    assert (0.4 if every else 0.6) * best < walks.bound <= best


@pytest.mark.parametrize("noise", ["uniform", "strong", "SI1000"])
def test_flips_that_other_detectors_see(noise):
    """With pairs of flips that look the same outside of the strip the bound is larger, and still one
    for every decoder."""
    circuit = surface(3, 2, 4e-3 if noise == "strong" else 1e-3, basis="x")
    if noise == "SI1000":
        clean = codes.surface_code(3).memory(2, common_readout=True)
        circuit = SI1000NoiseModel(1e-3).apply(clean)
    alone, shared = (find_walks(circuit, every=True, shared=yes) for yes in (False, True))
    best = best_decoder(circuit)
    assert 1.2 * alone.bound < shared.bound < best
    assert shared.bound > (0.55 if noise == "strong" else 0.75) * best
    assert shared.readers == alone.readers == "every decoder"
    with pytest.raises(ValueError, match="every decoder"):
        find_walks(circuit, shared=True)


def test_events():
    """A mark has the detectors of its edge and of its event, and the marks of a symptom are at most
    as likely as the symptom."""
    circuit = surface(3, 2)
    strip = strip_of(circuit)
    text = independent(circuit, strip, every=True, shared=True).text
    marks = Marks(strip, text, 40)
    seen = {
        frozenset(t.val for t in error.targets_copy() if t.is_relative_detector_id())
        for error in error_model(stim.Circuit(text))[0].flattened()
        if error.type == "error"
    }
    sets = [
        {d for d in range(99) if mask >> d & 1} for mask in (s.detectors for s in marks.symptoms)
    ]
    assert seen == set(map(frozenset, sets))
    price = [Fraction(0)] * len(strip.edges)
    for symptom, detectors, rate in zip(marks.symptoms, sets, marks.rates, strict=True):
        event = marks.events[symptom.event]
        assert symptom.detectors & event == event
        if symptom.edge == NONE:
            assert symptom.detectors == event and not detectors & set(strip.detectors)
            assert any(s.event == symptom.event and s.edge != NONE for s in marks.symptoms)
        else:
            assert detectors & set(strip.detectors) == set(strip.edges[symptom.edge].detectors)
            assert symptom.observable == bool(strip.edges[symptom.edge].observables)
            price[symptom.edge] += Fraction(rate, 1 << 40)
    assert price == marks.price


def test_shares():
    """All shares of a mark, of a partner and of a class of gaps are together at most one."""
    route = find_walks(surface(3, 2), every=True, shared=True).table.route
    unit, marks = route.grid.unit, route.marks
    assert sum(route.counts) == len(marks) and len(route.counts) == len(route.symptoms.symptoms)
    at = 0
    for count, rate in zip(route.counts, route.symptoms.rates, strict=True):
        assert sum(mark.rate for mark in marks[at : at + count]) <= rate
        at += count
    assert all(sum(share for _, share in partners) <= unit for _, partners in route.bonds)
    assert [key for key, _ in route.bonds] == sorted({key for key, _ in route.bonds})
    given: dict[tuple[int, int], int] = defaultdict(int)
    pairs = 0
    for i, stop in enumerate(route.stops):
        crew = route.crews[stop.team]
        assert i in crew.members
        for fan in stop.fans:
            to = route.stops[fan.next].door
            codes_ = []
            for lot in fan.lots:
                assert (lot.low, lot.high) == tuple(
                    sum(getattr(pick, side) for pick in lot.picks) for side in ("low", "high")
                )
                mine = lot.arcs[1:] if crew.held else lot.arcs
                for pick in lot.picks:
                    codes_.append((lot.code, pick.code))
                    given[stop.team, pick.kind] += pick.gap
                    assert [marks[m].edge for m in pick.marks] == [arc[0] + 1 for arc in mine]
                    events = [marks[m].event for m in pick.marks if marks[m].event]
                    assert events == ([] if pick.other is None else [marks[pick.other].event])
                    if to.held:
                        assert pick.other is not None and marks[pick.other].edge == to.held[0] + 1
                        pairs += 1
            assert codes_ == sorted(set(codes_))
    assert pairs > 10
    for (team, kind), total in given.items():
        key = route.crews[team].kinds[kind]
        assert total <= (route.parts[key // 2] if key % 2 else unit)


@pytest.mark.parametrize("width", [65, 68, 80])
def test_no_choice_has_the_weight_zero(width):
    """Lean refuses such a choice. With narrow lanes the table is made again with wider ones, and then the small weights are other numbers."""
    table = find_walks(surface(3, 2), every=True, shared=True, width=width, base=16).table
    assert table.needs <= table.width and (table.width == width) == (width > 70)
    fans = [fan for stop in table.route.stops for fan in stop.fans]
    assert all(pick.low + pick.high for fan in fans for lot in fan.lots for pick in lot.picks)


def test_classes_of_gaps():
    """Each gap is in the class that the runs name, and the classes make the bound only a little
    smaller."""
    circuit = surface(3, 3)
    apart, joined = find_walks(circuit, loss=0), find_walks(circuit)
    assert 0.999 * apart.exact < joined.exact < apart.exact
    for walks in (apart, joined):
        stops = walks.table.route.stops
        for stop in stops:
            for gaps in (stop.ins, stop.outs):
                assert all(gaps)
                assert len({gap for same in gaps for gap in same}) == sum(map(len, gaps))
            for fan in stop.fans:
                to = stops[fan.next]
                assert (stop.door.place, stop.door.back) in to.ins[fan.kin]
                assert (to.door.place, to.door.ahead) in stop.outs[fan.kout]
                assert all(
                    to.tails[lot.tail] == lot.arcs[-2:] for lot in fan.lots if len(lot.arcs) > 1
                )
    counts = [
        sum(len(stop.ins) + len(stop.outs) for stop in walks.table.route.stops)
        for walks in (apart, joined)
    ]
    assert counts[1] < 0.8 * counts[0]


@pytest.mark.parametrize("p", [1e-3, 8e-3])
def test_numbers_fit_into_their_lanes(p):
    """Lean refuses a larger number."""
    table = find_walks(surface(3, 3, p)).table
    route, width = table.route, table.width
    for own, gap in zip(table.own, table.gap):
        for row in own + gap:
            lanes = [row >> width * j & (1 << width) - 1 for j in range(route.span)]
            assert max(lanes) < 1 << route.bits
    assert route.stops[0].exponent <= route.bits - 2


def test_lanes_are_as_wide_as_lean_needs():
    """Before it adds up, Lean checks that the largest numbers there can be fit into a lane."""
    circuit = surface(3, 3)
    walks = find_walks(circuit)
    assert 69 < walks.table.needs <= walks.table.width == 80
    for width in (69, walks.table.needs - 1):
        narrow = find_walks(circuit, width=width)
        assert width < walks.table.needs == narrow.table.needs <= narrow.table.width < 80
        assert narrow.exact == walks.exact


def test_lanes():
    """Walks that leave the lanes do not count, so few lanes give a smaller bound. The default has
    enough of them."""
    circuit = surface(3, 3)
    few, walks, more = (find_walks(circuit, mid=mid) for mid in (45, None, 80))
    assert walks.table.route.mid == 60
    assert 0.9 * walks.exact < few.exact < 0.999 * walks.exact
    assert walks.exact == pytest.approx(more.exact, rel=1e-4)


def test_a_part_of_the_noise():
    """With a limit for each operation the new circuit has less noise, and the bound is still one for
    the given circuit. The largest bound is with all noise if that is weak, and with a part of it
    if it is strong."""
    circuit = surface(3, 2, 1.2e-2)
    walks = best_walks(circuit)
    exact = best_decoder(circuit, walks.keep)
    assert 0 < 1.3 * find_walks(circuit).bound < walks.bound
    assert 0.2 * exact < walks.bound < exact
    assert find_walks(circuit, most=4e-3).bound <= walks.bound
    noise = [
        ins.gate_args_copy()[0]
        for ins in stim.Circuit(walks.flips.text)
        if stim.gate_data(ins.name).is_noisy_gate and ins.gate_args_copy()
    ]
    assert 0 < max(noise) < 9e-3
    assert best_walks(surface(3, 2)).bound == find_walks(surface(3, 2)).bound
    with pytest.raises(TooStrong):
        find_walks(surface(3, 2, 0.12))
    with pytest.raises(Unsupported):
        best_walks(circuit.without_noise())


def after_surgery(rounds: int, outcome: bool = False) -> stim.Circuit:
    """The value of the first of two blocks that were joined for so many rounds, or the outcome of
    the surgery."""
    program, code = Program(common_readout=True), codes.surface_code(3)
    a, b = program.block(code, "0", "a"), program.block(code, "0", "b")
    program.surgery("ZZ", a, b, rounds=rounds)
    program.measure(a, "Z")
    program.measure(b, "Z")
    clean = one_observable(program.circuit(), 0)
    if outcome:
        return SD6NoiseModel(1e-3).apply(clean)
    # the first qubit of each row of the first block
    clean.append("OBSERVABLE_INCLUDE", [stim.target_rec(-18 + 3 * i) for i in range(3)], 1)
    return one_observable(SD6NoiseModel(1e-3).apply(clean), 1)


def only(circuit: stim.Circuit, detectors: list[int]) -> stim.Circuit:
    """The circuit without all other detectors."""
    out, number = stim.Circuit(), 0
    for ins in circuit.flattened():
        if ins.name != "DETECTOR" or number in detectors:
            out.append(ins)
        number += ins.name == "DETECTOR"
    return out


@pytest.mark.parametrize("rounds", [2, 3])
def test_a_part_with_the_form_of_a_surface_code(rounds):
    """Only one of the two blocks counts. A decoder that is told all other faults has at least this
    rate."""
    walks = find_walks(after_surgery(rounds))
    part, strip = walks.part, walks.strip
    assert set(part.detectors) < set(strip.detectors) and walks.keep == sorted(strip.detectors)
    # while the blocks are joined for three rounds, a place has no way to the far side
    last = {x for x, level in enumerate(levels(part)) if level == levels(part)[part.far] - 1}
    assert (rounds == 2) == (last == {a for a, b, _ in part.links if b == part.far})
    best = best_decoder(only(stim.Circuit(walks.flips.text), part.detectors))
    assert 0.7 * best < walks.bound <= best


def best_of_parts(circuit: stim.Circuit, part: Strip) -> list[float]:
    """The exact rate of the best decoder for the noise in each component of the part."""
    root = {d: d for d in part.detectors}

    def find(d: int) -> int:
        return d if root[d] == d else find(root[d])

    errors = []
    for error in circuit.detector_error_model().flattened():
        if error.type == "error" and error.args_copy()[0] > 0:
            targets = error.targets_copy()
            seen = [t.val for t in targets if t.is_relative_detector_id()]
            errors.append(
                (error.args_copy()[0], seen, any(t.is_logical_observable_id() for t in targets))
            )
            for d in seen[1:]:
                root[find(d)] = find(seen[0])
    rates = []
    for top in {find(d) for d in root}:
        bit = {d: 2 << i for i, d in enumerate(d for d in root if find(d) == top)}
        chance = np.zeros(2 << len(bit))
        chance[0], at = 1, np.arange(len(chance))
        for p, seen, flips in errors:
            if find(seen[0]) == top:
                chance = (1 - p) * chance + p * chance[at ^ (sum(bit[d] for d in seen) + flips)]
        rates.append(float(chance.reshape(-1, 2).min(axis=1).sum()))
    return rates


def test_several_parts_and_a_shifted_observable():
    """The outcome of a surgery is a product of many results. Both blocks count and the rounds
    between them."""
    circuit = after_surgery(3, outcome=True)
    walks = find_walks(circuit)
    assert walks.shift and set(walks.shift) <= set(walks.keep)
    asked = shifted(circuit, walks.shift)
    program, other = read_circuit(circuit), read_circuit(asked)
    added = [r for d in walks.shift for r in program.detectors[d]]
    assert other.observables == [program.observables[0] + added]
    assert (other.ops, other.detectors) == (program.ops, program.detectors)
    part = strip_of(asked)
    assert not any(e.observables for e in part.edges if len(e.detectors) == 2)
    rates = best_of_parts(stim.Circuit(walks.flips.text), walks.part)
    # one answer is needed for all parts together
    best = (1 - np.prod([1 - 2 * rate for rate in rates])) / 2
    assert sum(rate > 0 for rate in rates) == 3 and 0.7 * best < walks.bound <= best


@pytest.mark.parametrize("d, rounds", [(3, 3), (5, 2)])
def test_places_from_the_graph_alone(d, rounds):
    """Without coordinates the places come from the graph, and the lower end is the same."""
    circuit = surface(d, rounds)
    bare = stim.Circuit(re.sub(r"(QUBIT_COORDS|DETECTOR)\(.*?\)", r"\1", str(circuit)))
    bare = stim.Circuit("\n".join(x for x in str(bare).splitlines() if "QUBIT_COORDS" not in x))
    assert not bare.get_final_qubit_coordinates()
    strip = strip_of(bare)
    drawing = drawn(strip, edge_prices(strip, read_circuit(bare)))
    assert drawing is not None
    part, places = drawing
    assert part is strip
    assert len(set(places)) == strip.n
    if d == 3:
        assert find_walks(bare).bound == pytest.approx(find_walks(circuit).bound, rel=1e-3)


def test_places_for_most_of_a_graph():
    """An edge that has no place in the drawing is left out, and all others stay."""
    circuit = surface(3, 4)
    strip = strip_of(circuit)
    price = edge_prices(strip, read_circuit(circuit))
    level = levels(strip)
    low, high = ([x for x in range(strip.n) if level[x] == up] for up in (1, 2))
    joined = {frozenset(link[:2]) for link in strip.links}
    a, b = next((a, b) for a in low for b in reversed(high) if {a, b} not in joined)
    more = replace(strip, links=[*strip.links, (a, b, 1)], edges=[*strip.edges, strip.edges[0]])
    drawing = drawn(more, [*price, min(price)])
    assert drawing is not None
    assert drawing[0].n == strip.n
    assert drawing[0].links == strip.links


def test_a_memory_counts_as_a_whole():
    walks = find_walks(surface(3, 2))
    assert walks.part is walks.strip and not walks.shift


def test_the_logical_operator_may_be_anywhere():
    """The product with checks is the same operator. It crosses other edges of the graph."""
    circuit = surface(3, 2)
    program, plain = read_circuit(circuit), find_walks(circuit)
    # the last detectors compare a check with the data qubits
    inner = [d for d in strip_of(circuit).detectors if d >= circuit.num_detectors - 4][:2]
    moved = shifted(circuit, inner)
    assert set(read_circuit(moved).observables[0]) > set(program.observables[0])
    assert any(e.observables for e in strip_of(moved).edges if len(e.detectors) == 2)
    walks = find_walks(moved)
    assert walks.shift and walks.exact == plain.exact and not plain.shift
    assert find_walks(moved, every=True).exact == find_walks(circuit, every=True).exact


def test_flips_that_only_the_strip_sees():
    """The circuit for every decoder has no fault that a detector outside the strip sees. Where only
    some results of a measurement are kept noisy, it is written as several measurements."""
    circuit = surface(3, 2)
    noisy = "\n".join(
        line.replace("MR ", "MR(0.001) ") for line in str(circuit.flattened()).splitlines()
    )
    for run in (circuit, stim.Circuit(noisy)):
        strip = strip_of(run)
        found = independent(run, strip, every=True)
        assert found.text.count("DETECTOR rec") == run.num_detectors
        seen = set()
        for error in error_model(stim.Circuit(found.text))[0]:
            if error.type == "error" and error.args_copy()[0] > 0:
                seen |= {t.val for t in error.targets_copy() if t.is_relative_detector_id()}
        assert seen == set(strip.detectors)
        assert min(found.price) > 0


def test_noise_that_the_strip_does_not_see():
    """Such noise is left out, however strong it is: flips of Z before the last measurement, and a
    wrong result of a measurement that no detector uses."""
    circuit = surface(3, 2)
    lines = str(circuit.flattened()).splitlines()
    last = max(i for i, line in enumerate(lines) if line.startswith("M "))
    lines.insert(last, "Z_ERROR(0.6) 1 3")
    more = stim.Circuit("\n".join(["MPP(0.6) Z1*Z3 Z1", *lines]))
    walks = find_walks(more)
    assert walks.exact == find_walks(circuit).exact
    text = walks.flips.text
    assert "Z_ERROR" not in text and "MPP Z1*Z3\nMPP Z1\n" in text


def test_number_of_sideways_edges():
    """The formula for the least number of sideways edges agrees with a search in the graph."""
    circuit = surface(5, 5)
    strip = strip_of(circuit)
    price = [Fraction(1, 1000)] * len(strip.edges)
    grid = Grid(strip, price, places_of(strip, spots(circuit)))
    for x in range(grid.n):
        least = {x: 0}
        for level in range(grid.level[x], grid.top):
            todo = sorted((n, y) for y, n in least.items() if grid.level[y] == level)
            while todo:
                n, y = todo.pop(0)
                for arc in grid.outs[y]:
                    more = n + (not grid.rises(arc))
                    if arc[2] < grid.n and more < least.get(arc[2], 99):
                        least[arc[2]] = more
                        if not grid.rises(arc):
                            todo.append((more, arc[2]))
                todo.sort()
        assert all(grid.need(x, y) == n for y, n in least.items())


@pytest.mark.parametrize("noise", ["uniform", "SI1000"])
def test_what_all_rivals_cost(noise):
    """The sums are what all lists of faults between two places cost, and at most a little more. A
    list goes from level to level, and first along the sideways edge of a level."""
    circuit = surface(3, 2)
    if noise == "SI1000":
        clean = codes.surface_code(3).memory(2, common_readout=True)
        circuit = SI1000NoiseModel(1e-3).apply(clean)
    walks = find_walks(circuit)
    grid, reach = walks.table.route.grid, walks.limits.reach
    level, places = grid.level, range(grid.n + 1)
    arcs = sorted((level[x] + level[y], e, x, y) for out in grid.outs for e, x, y in out)
    lists = 0
    for start in reach.starts:
        sums: dict[tuple[int, int, int], float] = {}
        todo = [(2 * level[start] - 1, start, 0, 1.0, 0)]
        while todo:
            last, at, points, price, count = todo.pop()
            lists += 1
            for y in places:
                if last <= 2 * level[y] and level[at] <= level[y] and count:
                    key = (y, min(count, 2), points - MISSING * grid.need(at, y))
                    sums[key] = sums.get(key, 0) + price
            for rank, e, x, y in arcs:
                if rank > last and level[x] >= level[at]:
                    gain = (UP if grid.rises((e, x, y)) else SIDEWAYS) - MISSING * grid.need(at, x)
                    cost = price * grid.price[e] / grid.unit
                    todo.append((rank, y, points + gain, cost, count + 1))
        for y, k in itertools.product(places, (1, 2)):
            if level[y] < level[start]:
                continue
            block = reach.block(reach.all[y] if k == 1 else reach.two(y), start)
            most = 9 * (level[y] - level[start]) + 1
            for missing in range(most + SPARE):
                true = sum(
                    price
                    for (stop, count, points), price in sums.items()
                    if stop == y and count >= k and points >= most - missing
                )
                found = lane(reach.width, block, missing) / grid.unit
                assert true * (1 - 1e-9) <= found <= true * (1 + 1e-4) + 1e-10
    assert lists > 10_000


@pytest.mark.parametrize("every", [False, True])
def test_flips_and_the_rest_are_the_noise(every):
    """For each kind of operation, the flips and one more product have the law of its faults."""
    circuit = surface(3, 3)
    den = denominator(circuit)
    found = independent(circuit, strip_of(circuit), every=every)
    assert len(found.hints) == sum(
        len(ins.targets_copy()) // (2 if ins.name == "DEPOLARIZE2" else 1)
        for ins in circuit.flattened()
        if ins.name.startswith("DEPOLARIZE")
    )
    for kind in found.kinds:
        assert min(kind.left) >= 0
        law = [Fraction(v) for v in kind.left]
        for code, x in kind.flips:
            q = Fraction(x, 15 * 10**12)
            law = [(1 - q) * law[i] + q * law[i ^ code] for i in range(16)]
        rates = dict(kind.rates)
        want = [rates.get(i, 0) if i else den - sum(rates.values()) for i in range(16)]
        assert [v / sum(law) for v in law] == [Fraction(v, den) for v in want]


def test_prices_are_below_the_marks():
    """The price of an edge is S (1 - S), and S is almost the sum over the faults of the circuit."""
    circuit = surface(3, 3)
    strip = strip_of(circuit)
    sums = edge_prices(strip, read_circuit(circuit))
    for s, q in zip(sums, independent(circuit, strip).price, strict=True):
        assert 0.99 * s < q < s


@pytest.mark.parametrize(
    "circuit",
    [
        stim.Circuit.generated(
            "repetition_code:memory", distance=3, rounds=3, before_round_data_depolarization=1e-3
        ),
        stim.Circuit(str(surface(3, 2)) + "\nPAULI_CHANNEL_1(0.001, 0, 0.001) 1"),
        surface(3, 2, 0.12),
    ],
)
def test_unsupported(circuit):
    """Other graphs, other noise and too strong noise are refused with a reason."""
    with pytest.raises(Unsupported):
        find_walks(circuit)


def test_a_refused_part_ends_the_check(tmp_path, monkeypatch):
    """With several processes, too, one refused file is an error, and the rest is not a proof."""
    seen: list[str] = []

    def refuse(folder, module, **options):
        seen.append(module)
        if module.startswith("WalksTeams"):
            raise lean.LeanError("refused")
        (folder / f"{module}.olean").touch()

    monkeypatch.setattr(lean, "library", lambda: tmp_path)
    monkeypatch.setattr(lean, "compile_file", refuse)
    monkeypatch.setattr("scalerqec.certify._walks.proof._ROWS", 3_000_000)
    with pytest.raises(lean.LeanError, match="refused"):
        prove_walks(tmp_path, surface(3, 2), workers=2)
    # the files with the tables go on from each other, also with two processes
    rows = [f"WalksRows{i}" for i, _ in enumerate(tmp_path.glob("WalksRows*.lean"))]
    first = ["WalksTables", *rows, "WalksData"]
    assert len(rows) > 1 and seen[: len(first)] == first and "WalksProof" not in seen
    for before, module in itertools.pairwise(first):
        assert f"import {before}\n" in (tmp_path / f"{module}.lean").read_text(encoding="utf8")
    assert (tmp_path / "WalksDoors0.done").exists()
    assert not (tmp_path / "WalksTeams0.done").exists()


def stated(folder, walks) -> bool:
    """The end is about the circuit with its noise, and about each function of what the decoder gets: first
    with the errors, and then with the results."""
    mask = sum(1 << d for d in walks.keep)
    only, gets = ("", "D") if walks.every else (f".only {mask}", f"(fun d => D (d &&& {mask}))")
    x, y = walks.bound.as_integer_ratio()
    text = (folder / "WalksProof.lean").read_text(encoding="utf8")
    names = quantum.last_step(walks.circuit).flips
    return (
        f"abbrev noisy : Experiment := (run.circuit.withNoise proper){only}\n" in text
        and f"theorem lower_errors (D : Nat → Option Nat) : Derives D noisy noisy.noneOrOther .ge ({x} / {y}) :="
        in text
        and names != "x"  # each result has its name
        and f"""theorem lower (D : Nat → Option Nat) :
    run.source.Rate run.qubits {gets}
      (fun r c => ∀ a, c = some a → {names} ^^^ a ≠ 0) .ge ({x} / {y}) :="""
        in text
    )


def test_lean_accepts_and_refuses(tmp_path, library):
    """The theorem has the bound of the search. A larger bound or another circuit is refused, and so is
    a table with a wrong number: nobody has to trust the program that computes it."""
    circuit = surface(3, 1)
    walks = find_walks(circuit)
    good = tmp_path / "good"
    assert prove_walks(good, circuit, walks, memory=4000).value == walks.bound
    assert stated(good, walks)
    x = walks.bound.numerator
    lot = walks.table.route.stops[-1].fans[-1].lots[-1]
    weight, rows = f":{lot.turn:x}.{lot.low:x}.", f"door_rows B 0 {len(walks.table.own)}"
    refused = {
        "bound": "WalksProof",
        "noise": "WalksChecks",
        "weight": "WalksDoors",
        "row": "WalksDoors",
    }
    page = "".join(f"noncomputable abbrev B.{n}9 : Nat := B.{n}8\n" for n in ("page", "low"))
    for name, old, new in (
        ("bound", f" {x} * 2 ^ ", f" {x + x // 100} * 2 ^ "),
        ("noise", "DEPOLARIZE2(0.001)", "DEPOLARIZE2(0.0009)"),
        ("weight", weight, f":{lot.turn:x}.{lot.low * 9 // 8:x}."),
        ("row", rows, f"door_rows B 0 9\n{page}{rows.replace(' 0 ', ' 10 ')}"),
    ):
        bad = tmp_path / name
        modules = write_walks(bad, walks)
        count = 0
        for file in ("WalksProof.lean", "circuit.stim", "ways.txt", "WalksRows0.lean"):
            text = (bad / file).read_text(encoding="utf8")
            count += text.count(old)
            (bad / file).write_text(text.replace(old, new), encoding="utf8", newline="\n")
        assert count
        with pytest.raises(lean.LeanError, match=refused[name]):
            for module in itertools.chain(*modules):
                lean.compile_file(bad, module, memory=4000)


def test_lean_accepts_and_refuses_a_shifted_observable(tmp_path, library):
    """The theorem is about the outcome of a surgery, and the shift is only a step of its proof."""
    circuit = after_surgery(3, outcome=True)
    walks = find_walks(circuit)
    assert prove_walks(tmp_path / "good", circuit, walks, memory=4000).value == walks.bound
    assert walks.shift and stated(tmp_path / "good", walks)
    walks.shift.pop()
    with pytest.raises(lean.LeanError, match="WalksChecks"):
        prove_walks(tmp_path / "bad", circuit, walks, memory=4000)


def test_lean_accepts_the_checks_of_a_door_in_parts(tmp_path, library, monkeypatch):
    """A door that needs too much memory for one theorem has more theorems."""
    costs, size = proof._costs, 2 * proof._SPACE + 1
    monkeypatch.setattr(
        proof, "_costs", lambda w: {k: [(t, size) for t, _ in c] for k, c in costs(w).items()}
    )
    circuit = surface(3, 1)
    walks = find_walks(circuit)
    assert prove_walks(tmp_path, circuit, walks, memory=4000).value == walks.bound
    text = (tmp_path / "WalksProof.lean").read_text(encoding="utf8")
    assert "h.join (Part.one (Balance.partOk_of doors_" in text
    assert re.search(r"rivals_of rivals_(\d+)_0 \(\(Account.Slices.one rivals_\1_1\).join", text)


def test_lean_accepts_the_bound_for_every_decoder(tmp_path, library, monkeypatch):
    """The theorem has no hypothesis about what the decoder reads. A second call does not check again
    what has been accepted, but all of it if the certificate is another one."""
    circuit = surface(3, 2)
    walks = find_walks(circuit, every=True)
    assert prove_walks(tmp_path, circuit, walks, memory=4000).value == walks.bound
    assert stated(tmp_path, walks)
    checked: list[str] = []
    compile_file = lean.compile_file

    def record(folder, module, **options):
        checked.append(module)
        return compile_file(folder, module, **options)

    monkeypatch.setattr(lean, "compile_file", record)
    assert prove_walks(tmp_path, circuit, walks, memory=4000).value == walks.bound
    assert checked == ["WalksProof"]
    other = find_walks(circuit, every=True, loss=1e-4)
    assert prove_walks(tmp_path, circuit, other, memory=4000).value == other.bound < walks.bound
    assert checked[1] == "WalksTables" and checked[-1] == "WalksProof" and len(checked) > 6


def test_lean_accepts_and_refuses_shares(tmp_path, library):
    """The larger bound for every decoder. Lean refuses a certificate that gives away more of a mark
    than there is."""
    circuit = surface(3, 2)
    walks = find_walks(circuit, every=True, shared=True, cut=0.01)
    assert prove_walks(tmp_path / "good", circuit, walks, memory=4000).value == walks.bound
    assert stated(tmp_path / "good", walks)
    route = walks.table.route
    unit, x = route.grid.unit, walks.bound.numerator
    likely = max(range(len(route.marks)), key=lambda m: route.marks[m].rate)
    crew = next(c for c in route.crews if any(near.marks for near in c.nears.values()))
    near = next(near for near in crew.nears.values() if near.marks)
    pick = max(
        (
            pick
            for stop in route.stops
            for fan in stop.fans
            for lot in fan.lots
            for pick in lot.picks
        ),
        key=lambda pick: pick.gap,
    )

    def refused(name: str) -> None:
        """Only the files up to the first refused one are compiled. It has one of the new checks."""
        with pytest.raises(lean.LeanError, match=r"Walks(Crews|Gates|Checks)\d*\.lean .*") as error:
            prove_walks(tmp_path / name, circuit, walks, memory=4000)
        assert "is false" in str(error.value)

    mark = route.marks[likely]
    route.marks[likely] = mark._replace(rate=mark.rate + mark.rate // 1000)
    refused("rate")
    route.marks[likely] = mark
    key, partners = route.bonds[0]
    route.bonds[0] = key, [(m, share + unit // 1000) for m, share in partners]
    refused("bond")
    route.bonds[0] = key, partners
    quiet, near.marks = near.marks, near.marks[1:]
    refused("near")
    near.marks = quiet
    pick.gap += unit
    refused("gap")
    pick.gap -= unit
    modules = write_walks(tmp_path / "bound", walks)
    file = tmp_path / "bound" / "WalksProof.lean"
    text = file.read_text(encoding="utf8").replace(f" {x} * 2 ^ ", f" {x + x // 100} * 2 ^ ")
    file.write_text(text, encoding="utf8", newline="\n")
    with pytest.raises(lean.LeanError, match="WalksProof"):
        for module in itertools.chain(*modules):
            lean.compile_file(tmp_path / "bound", module, memory=4000)
