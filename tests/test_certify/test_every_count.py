"""The upper end as a count of ways, for every number of rounds: compared with a count on the graph of a real circuit."""

import json
import re
from functools import cache
from heapq import heappop, heappush
from itertools import permutations
from pathlib import Path

import pytest

from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import LeanError
from scalerqec.certify import _curves as curves
from scalerqec.certify import _lean as lean

TEXT = Path(__file__).with_name("count.lean").read_text(encoding="utf-8")
NEAR, FAR = -1, -2
SMALL = 1e-9  # so small that the probability of an edge is its price times this
FORWARD, SIDEWAYS, IN_TIME, AT_A_SIDE = 5, 6, 4, 4  # the weights of the decoder
HEAVIEST = 6
Edges = dict[int, dict[int, int]]


def compiled(folder: Path, text: str) -> list[str]:
    (folder / "Count.lean").write_text(text, encoding="utf-8", newline="\n")
    return lean.compile_file(folder, "Count").messages


def graph(d: int, rounds: int) -> tuple[Edges, Edges, list[int]]:
    """The graph of the errors that flip Z checks: 15 times the price of each edge, its weight, and the checks of a layer in the middle."""
    memory = codes.surface_code(d).memory(rounds, basis="Z", common_readout=True)
    circuit = SD6NoiseModel(SMALL).apply(memory)
    # a check has the coordinates (number, round, basis), and the basis Z is 1
    checks = {v: at[1] for v, at in circuit.get_detector_coordinates().items() if at[2] == 1}
    number = {v: at[0] for v, at in circuit.get_detector_coordinates().items() if at[2] == 1}
    rates: dict[frozenset[int], float] = {}
    for error in circuit.detector_error_model().flattened():
        if error.type == "error":
            targets = error.targets_copy()
            ends = {t.val for t in targets if t.is_relative_detector_id() and t.val in checks}
            flips = any(t.is_logical_observable_id() for t in targets)
            if ends:
                edge = frozenset(ends if len(ends) == 2 else ends | {NEAR if flips else FAR})
                assert len(edge) == 2 and flips == (NEAR in edge)
                rates[edge] = rates.get(edge, 0) + error.args_copy()[0]
    around: Edges = {}
    for edge, rate in rates.items():
        price = round(15 * rate / SMALL)
        assert abs(15 * rate / SMALL - price) < 1e-3
        for u, v in permutations(edge):
            around.setdefault(u, {})[v] = price
    layer = [v for v in checks if checks[v] == rounds // 2]
    assert len(layer) == (d * d - 1) // 2
    ones = {u: dict.fromkeys(ends, 1) for u, ends in around.items()}
    level = steps(NEAR, ones, d, end=FAR)

    def weight(u: int, v: int) -> int:
        if min(u, v) < 0:
            return AT_A_SIDE
        if level[u] != level[v]:
            return FORWARD
        return IN_TIME if number[u] == number[v] else SIDEWAYS

    return around, {u: {v: weight(u, v) for v in ends} for u, ends in around.items()}, layer


def steps(start: int, weights: Edges, most: int, end: int) -> dict[int, int]:
    """The weight of the lightest way to all that is at most so far away. No way leads through ``end``."""
    out: dict[int, int] = {}
    todo = [(0, start)]
    while todo:
        far, u = heappop(todo)
        if u not in out:
            out[u] = far
            if u != end:
                for v, w in weights[u].items():
                    if v not in out and far + w <= most:
                        heappush(todo, (far + w, v))
    return out


def ways(d: int, n: int, rounds: int | None = None) -> int:
    """All ways from side to side with ``n`` errors that weigh at least as much as the free steps, in a memory with so many rounds, or
    those of a long memory whose first check is in one given layer. An error counts 15 times its price. A piece of free steps is a
    lightest path, and only its ends count.
    """
    around, weights, layer = graph(d, rounds or 2 * (d + 2 * n) + 1)
    if rounds:
        layer = [v for v in around if v >= 0]
    inside = {u: {v: x for v, x in ends.items() if v != NEAR} for u, ends in around.items()}
    light = {u: {v: w for v, w in ends.items() if v != NEAR} for u, ends in weights.items()}
    most = HEAVIEST * n
    first = steps(NEAR, weights, most, end=FAR)

    @cache
    def free(u: int) -> dict[int, int]:
        return steps(u, light, most, end=FAR)

    @cache
    def on(u: int, errors: int, load: int) -> int:
        """The ways on from ``u`` with so many more errors, if the free steps up to here weigh ``load`` more than the errors."""
        if u == FAR:
            return int(errors == 0 and load <= 0)
        if errors == 0:
            return int(load + free(u).get(FAR, most + 1) <= 0)
        return sum(
            x * on(w, errors - 1, load + far - weights[v][w])
            for v, far in free(u).items()
            if v != FAR and load + far <= HEAVIEST * errors
            for w, x in inside[v].items()
        )

    return sum(
        around[v].get(NEAR, 0) * on(v, n - 1, -AT_A_SIDE)
        + sum(
            x * on(w, n - 1, first[v] - weights[v][w]) for w, x in inside[v].items() if v in first
        )
        for v in layer
    )


def test_every_count(library, tmp_path):
    said = compiled(tmp_path, TEXT)
    for name in ("seven", "sum₃", "sum₅"):
        assert lean.axioms_of(said, name) <= lean.AXIOMS
    # each price in Lean is the largest one over all rounds, and some errors at the first and the last round are more likely
    counts = json.loads(re.search(r"^theorem counts .* = (\[.*\]) :=", TEXT, re.MULTILINE)[1])
    assert json.loads(next(m for m in said if m.startswith("["))) == [
        counts[0],
        counts[1],
        counts[3],
    ]
    for (d, n), count in zip([(3, 1), (3, 2), (3, 3), (5, 2), (5, 3)], counts, strict=True):
        assert ways(d, n) <= count <= 1.09 * ways(d, n)


@pytest.mark.parametrize("d, rounds, n", [(3, 3, 3), (5, 3, 3)])
def test_the_ways_that_stay_in_a_memory(library, d, rounds, n):
    """The second bracket of the upper end is what is left of (r + 1) times the ways of one layer."""
    (inside,) = curves.numbers(f"spins uneven {d} {rounds} {n} {2**64 + 13} {6 * n}")
    for i, count in enumerate(inside, start=1):
        assert ways(d, i, rounds) <= count <= 1.25 * ways(d, i, rounds)
        assert count <= (rounds + 1) * 1.09 * ways(d, i)


SUM = "Fits uneven 3 { errors := 12 } (1 / 1000) (717 / 1000000)"


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("(717 / 1000000)", "(716 / 1000000)", id="smaller"),
        pytest.param("(1 / 1000)", "(1 / 999)", id="more noise"),
        pytest.param("errors := 12", "errors := 5", id="too few errors"),
        pytest.param(
            "errors := 12", "errors := 12, num := 3", id="more errors that count too much"
        ),
        pytest.param("errors := 12", "errors := 12, num := 10", id="layers that do not fade"),
        pytest.param("uneven", "{ uneven with side := 3 }", id="another weight at the sides"),
        pytest.param("uneven", "{ uneven with time := 5 }", id="gaps that weigh too much"),
    ],
)
def test_lean_refuses_another_sum(library, tmp_path, old, new):
    text = TEXT[: TEXT.index("theorem sum₅")]
    assert SUM in text
    with pytest.raises(LeanError):
        compiled(tmp_path, text.replace(SUM, SUM.replace(old, new)))


def test_lean_refuses_an_even_distance(library, tmp_path):
    odd = "example (H : Fits uneven 5 { errors := 9 } 1 1 = true) := memory_count H 1 0 1 0 (by decide)"
    start = TEXT[: TEXT.index("/--")]
    compiled(tmp_path, start + odd)
    with pytest.raises(LeanError):
        compiled(tmp_path, start + odd.replace("5", "4"))
