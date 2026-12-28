"""The lower end with all straight ways, for every decoder and every number of rounds: compared with the graph of a real circuit."""

import json
from collections import defaultdict
from functools import cache
from pathlib import Path

import pytest

from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import LeanError
from scalerqec.certify import _lean as lean

from .test_every_count import FAR, NEAR, SMALL
from .test_every_lower import best_in_memory

TEXT = Path(__file__).with_name("straight.lean").read_text(encoding="utf-8")


def compiled(folder: Path, text: str) -> list[str]:
    (folder / "Straight.lean").write_text(text, encoding="utf-8", newline="\n")
    return lean.compile_file(folder, "Straight").messages


def sets_on_ways(d: int, rounds: int) -> int:
    """All sets of (d + 1) / 2 errors on a way from side to side with ``d`` errors, in the circuit with so many rounds.
    A set counts the product of its rates, and a rate is 15 times the price.
    """
    memory = codes.surface_code(d).memory(rounds, basis="Z", common_readout=True)
    circuit = SD6NoiseModel(SMALL).apply(memory)
    checks = {v for v, at in circuit.get_detector_coordinates().items() if at[2] == 1}
    around: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for error in circuit.detector_error_model().flattened():
        if error.type == "error":
            targets = error.targets_copy()
            ends = {t.val for t in targets if t.is_relative_detector_id() and t.val in checks}
            if ends:
                flips = any(t.is_logical_observable_id() for t in targets)
                u, v = ends if len(ends) == 2 else ends | {NEAR if flips else FAR}
                around[u][v] += 15 * error.args_copy()[0] / SMALL
                around[v][u] += 15 * error.args_copy()[0] / SMALL

    @cache
    def behind(place: int, steps: int, wanted: int) -> int:
        """The sets of so many errors in the last steps, from this place on."""
        total, here = 0, {place}
        for more in reversed(range(steps)):
            if wanted:
                total += sum(
                    round(rate) * behind(v, more, wanted - 1)
                    for u in here
                    for v, rate in around[u].items()
                )
            here = {v for u in here if u != FAR for v in around[u]}
        return total if wanted else int(FAR in here)

    return behind(NEAR, d, (d + 1) // 2)


def test_every_set_on_a_straight_way(library, tmp_path):
    said = compiled(tmp_path, TEXT)
    for name in ("five", "one₃"):
        assert lean.axioms_of(said, name) <= lean.AXIOMS
    counts = json.loads(next(m for m in said if m.startswith("[")))
    for rounds, count in zip([1, 2, 3], counts, strict=True):
        # the circuit has more in its first and last layer: 15 in the place of 10, and what the last layer of checks adds
        assert count <= sets_on_ways(3, rounds) <= 1.7 * count


def test_the_best_decoder_of_one_round():
    """One window with one round: no decoder loses less than the theorem says."""
    bound = 1462e-7
    assert "(1462 / 10000000)" in TEXT
    assert bound <= best_in_memory(3, 1e-3) <= 2.2 * bound


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("(5582 / 10000000)", "(5583 / 10000000)", id="larger"),
        pytest.param("Straight 3 3 (1 / 1000)", "Straight 3 3 (1 / 1001)", id="less noise"),
        pytest.param("Straight 3 3", "Straight 3 2", id="fewer rounds"),
    ],
)
def test_lean_refuses_another_sum(library, tmp_path, old, new):
    text = TEXT[: TEXT.index("theorem sum₅")]
    assert text.count(old) == 1
    with pytest.raises(LeanError):
        compiled(tmp_path, text.replace(old, new))


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("((r + 1) / 6)", "((r + 2) / 6)", id="one layer more"),
        pytest.param("≤ 1 / 1000)", "≤ 1 / 100)", id="more noise"),
        pytest.param("noneOrOther", "otherAnswer", id="without the answer none"),
    ],
)
def test_lean_refuses_another_theorem(library, tmp_path, old, new):
    assert old in TEXT
    with pytest.raises(LeanError):
        compiled(tmp_path, TEXT.replace(old, new))
