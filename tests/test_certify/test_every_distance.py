"""One bound for every distance: what the theorem is about, compared with a circuit of Stim."""

import json
from pathlib import Path

import pytest
import stim

from scalerqec.certify import LeanError
from scalerqec.certify import _lean as lean

TEXT = Path(__file__).with_name("every.lean").read_text(encoding="utf-8")


def compiled(folder: Path, text: str) -> list[str]:
    (folder / "Every.lean").write_text(text, encoding="utf-8", newline="\n")
    return lean.compile_file(folder, "Every").messages


def memory(d: int, r: int) -> stim.Circuit:
    """The memory of Z̄ from Stim. X on the data qubits before each of the r rounds, and flipped results in them. One round without errors follows."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=r + 1,
        before_round_data_depolarization=0.5,
        before_measure_flip_probability=0.25,
    )
    out, seen = [], {"DEPOLARIZE1(0.5)": 0, "X_ERROR(0.25)": 0}
    for line in str(circuit.flattened()).split("\n"):
        noise = line.split(" ")[0]
        if noise in seen:
            seen[noise] += 1
            line = line.replace(noise, "X_ERROR(0.001)")
        if noise not in seen or seen[noise] <= r:
            out.append(line)
    return stim.Circuit("\n".join(out))


def edges_of(circuit: stim.Circuit, d: int, r: int) -> set[frozenset[int]]:
    """The edges between the checks Z, with the numbers that the places have in Lean."""
    at, h = circuit.get_detector_coordinates(), d // 2
    checks = {(x, y) for x, y, t in at.values() if t == 0}
    far = 2 * h * (h + 1) * (r + 1)
    out = set()
    for e in circuit.detector_error_model(decompose_errors=False).flattened():
        if e.type != "error":
            continue
        ends = [at[t.val] for t in e.targets_copy() if t.is_relative_detector_id()]
        if any((x, y) not in checks for x, y, _ in ends):
            continue  # a result of a check X
        # the level is y / 2, the column x / 2
        places = [
            2 * h * (h + 1) * int(t) + (h + 1) * (int(y) // 2 - 1) + int(x) // 4 for x, y, t in ends
        ]
        if len(places) == 1:
            places.append(far + any(t.is_logical_observable_id() for t in e.targets_copy()))
        out.add(frozenset(places))
    return out


def test_every_distance(library, tmp_path):
    said = compiled(tmp_path, TEXT)
    for name in ("every", "program", "LerProof.repetition_matching"):
        assert lean.axioms_of(said, name) <= lean.AXIOMS
    graphs = [json.loads(m) for m in said if m.startswith("[")]
    for (d, r), (places, *ends) in zip([(3, 2), (5, 3)], graphs, strict=True):
        assert places == (d * d - 1) // 2 * (r + 1)
        assert len(ends) == 2 * r * (d * d + (d * d - 1) // 2)
        assert set(map(frozenset, zip(ends[::2], ends[1::2], strict=True))) == edges_of(
            memory(d, r), d, r
        )


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("* r * d * (169", "* r * (169", id="smaller"),
        pytest.param("(d r : Nat) (odd : d % 2 = 1)", "(d r : Nat) (odd : d % 2 = 0)", id="even"),
        pytest.param("/ 1000) ^ ((d + 1) / 2)", "/ 1000) ^ ((d + 3) / 2)", id="one error more"),
        pytest.param("≤ 1 / 1000) :\n    Pr", "≤ 1 / 100) :\n    Pr", id="more noise"),
        pytest.param("    (promise : (surface (d / 2) r).Fewest D) ", "    ", id="no promise"),
        pytest.param("(hd : 2 ≤ d)", "(hd : 1 ≤ d)", id="one qubit"),
    ],
)
def test_lean_refuses_what_does_not_follow(library, tmp_path, old, new):
    assert TEXT.count(old) == 1
    with pytest.raises(LeanError):
        compiled(tmp_path, TEXT.replace(old, new))
