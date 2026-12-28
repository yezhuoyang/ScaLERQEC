"""The upper end as a count of ways, for every number of rounds: compared with a count on the graph of a real circuit."""

import json
from collections import deque
from functools import cache
from itertools import permutations
from pathlib import Path

import pytest

from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import LeanError
from scalerqec.certify import _lean as lean

TEXT = Path(__file__).with_name("count.lean").read_text(encoding="utf-8")
NEAR, FAR = -1, -2
SMALL = 1e-9  # so small that the probability of an edge is its price times this


def compiled(folder: Path, text: str) -> list[str]:
    (folder / "Count.lean").write_text(text, encoding="utf-8", newline="\n")
    return lean.compile_file(folder, "Count").messages


def graph(d: int, rounds: int) -> tuple[dict[int, dict[int, int]], list[int]]:
    """The graph of the errors that flip Z checks, with 15 times the price of each edge, and the checks of a layer in the middle."""
    memory = codes.surface_code(d).memory(rounds, basis="Z", common_readout=True)
    circuit = SD6NoiseModel(SMALL).apply(memory)
    # a check has the coordinates (number, round, basis), and the basis Z is 1
    checks = {v: at[1] for v, at in circuit.get_detector_coordinates().items() if at[2] == 1}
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
    around: dict[int, dict[int, int]] = {}
    for edge, rate in rates.items():
        price = round(15 * rate / SMALL)
        assert abs(15 * rate / SMALL - price) < 1e-3
        for u, v in permutations(edge):
            around.setdefault(u, {})[v] = price
    layer = [v for v in checks if checks[v] == rounds // 2]
    assert len(layer) == (d * d - 1) // 2
    return around, layer


def steps(start: int, around: dict[int, dict[int, int]], most: int, end: int) -> dict[int, int]:
    """The number of steps to all that is at most so far away. No way leads through ``end``."""
    out, todo = {start: 0}, deque([start])
    while todo:
        u = todo.popleft()
        if u != end and out[u] < most:
            for v in around[u]:
                if v not in out:
                    out[v] = out[u] + 1
                    todo.append(v)
    return out


def ways(d: int, n: int) -> int:
    """All ways from side to side with ``n`` errors and at most ``n`` free steps whose first check is in one given layer. An
    error counts 15 times its price. A piece of free steps is a shortest path, and only its ends count.
    """
    around, layer = graph(d, 2 * (d + 2 * n) + 1)
    inside = {u: {v: x for v, x in ends.items() if v != NEAR} for u, ends in around.items()}
    level = steps(NEAR, around, n, end=FAR)

    @cache
    def free(u: int) -> dict[int, int]:
        return steps(u, inside, n, end=FAR)

    @cache
    def on(u: int, errors: int, most: int) -> int:
        """The ways on from ``u`` with so many more errors and at most so many free steps."""
        if u == FAR:
            return int(errors == 0)
        if errors == 0:
            return int(free(u).get(FAR, n + 1) <= most)
        return sum(
            x * on(w, errors - 1, most - far)
            for v, far in free(u).items()
            if v != FAR and far <= most
            for w, x in inside[v].items()
        )

    return sum(
        around[v].get(NEAR, 0) * on(v, n - 1, n)
        + sum(x * on(w, n - 1, n - level[v]) for w, x in inside[v].items() if v in level)
        for v in layer
    )


def test_every_count(library, tmp_path):
    said = compiled(tmp_path, TEXT)
    for name in ("seven", "sum₃", "sum₅"):
        assert lean.axioms_of(said, name) <= lean.AXIOMS
    # the prices in Lean depend on the distance from the near side only, those of the circuit are smaller at the other two sides
    counts = json.loads(next(m for m in said if m.startswith("[")))
    assert counts == [0, 349630, 763752997, 1707270492674, 992610507]
    for (d, n), count in zip([(3, 1), (3, 2), (3, 3), (3, 4), (5, 3)], counts, strict=True):
        assert ways(d, n) <= count <= 1.5 * ways(d, n)


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("(183 / 100000)", "(182 / 100000)", id="smaller"),
        pytest.param("Fits 3 19 288 (1 / 1000)", "Fits 3 19 288 (1 / 999)", id="more noise"),
        pytest.param("Fits 3 19 288", "Fits 3 19 240", id="too little room"),
        pytest.param("Fits 3 19 288", "Fits 3 9 288", id="too few errors"),
    ],
)
def test_lean_refuses_another_sum(library, tmp_path, old, new):
    text = TEXT[: TEXT.index("theorem sum₅")]
    assert text.count(old) == 1
    with pytest.raises(LeanError):
        compiled(tmp_path, text.replace(old, new))


def test_lean_refuses_an_even_distance(library, tmp_path):
    with pytest.raises(LeanError):
        compiled(
            tmp_path,
            TEXT.replace("theorem seven (r", "theorem seven (d r").replace("memory 7", "memory d"),
        )
