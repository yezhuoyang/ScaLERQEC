"""One bound for every distance for a memory of the surface code: the family of circuits in Lean is the one of ScaLERQEC, for each noise."""

from pathlib import Path

import pytest

from scalerqec import NoiseModel, SD6NoiseModel, SI1000NoiseModel, codes
from scalerqec.certify import LeanError
from scalerqec.certify import _lean as lean
from scalerqec.certify._noise import rates_of

TEXT = Path(__file__).with_name("memory.lean").read_text(encoding="utf-8")
FAMILY = TEXT.index("/-! ## The family")


def compiled(folder: Path, text: str) -> list[str]:
    (folder / "Memory.lean").write_text(text, encoding="utf-8", newline="\n")
    return lean.compile_file(folder, "Memory").messages


def operations(d: int, r: int, waits: int = 1) -> int:
    """Gates, preparations, measurements and noise; a preparation or measurement of X has a gate H before or after it."""
    data, checks = d * d, (d * d - 1) // 2
    # in each of four steps a qubit has its own noise, or it has one half of a gate and of the noise of the gate
    steps = 4 * (data + 2 * checks)
    start = 2 * data + 3 * checks + 2 * checks
    between = (1 + 4 + 1) * checks + (1 + 2 + 1) * checks + waits * data
    finish = (1 + 3) * checks + 2 * checks + 2 * data
    return start + r * steps + (r - 1) * between + finish


def test_every_memory(library, tmp_path):
    said = compiled(tmp_path, TEXT[:FAMILY])
    for name in ("every", "LerProof.memory_matching_small"):
        assert lean.axioms_of(said, name) <= lean.AXIOMS


def own(p):
    return NoiseModel(p, p_1q=0, p_2q=p / 2, p_meas=3 * p, p_idle=p / 8, p_resonator_idle=p)


def waiting(p):
    """No noise at the gates: only what waits and what is measured."""
    return NoiseModel(p, p_1q=0, p_2q=0, p_reset=0, p_resonator_idle=p)


def test_the_family_is_the_circuit(library, tmp_path):
    asked = [(SD6NoiseModel, d, r) for d, r in ((3, 1), (3, 2), (5, 3), (9, 2))]
    asked += [(SI1000NoiseModel, d, r) for d, r in ((3, 1), (5, 3), (7, 2))]
    asked += [(noise, d, r) for noise in (own, waiting) for d, r in ((3, 2), (5, 3))]
    lines, expected = [], []
    for noise, d, r in asked:
        memory = codes.surface_code(d).memory(r, basis="Z", common_readout=True)
        rates = rates_of(noise)
        file = tmp_path / f"{noise.__name__}_{d}_{r}.stim"
        file.write_text(str(noise(0.001).apply(memory)), encoding="utf-8", newline="\n")
        lines.append(f'#eval compare "{file.as_posix()}" {rates.lean} {d} {r}\n')
        count = operations(d, r, len(rates.waits))
        if noise is waiting:  # the operations of the family that never have an error are left out
            data, checks = d * d, (d * d - 1) // 2
            count = data + 3 * checks + r * 4 * (data - d)  # the preparations and the gates
            count += (r - 1) * (5 * checks + 3 * checks + data) + 4 * checks + 2 * checks + 2 * data
        expected.append(f"true {count} {(d * d - 1) // 2 * (r + 1)}")
    head = TEXT[: TEXT.index("/-- For the program")]
    said = [m.strip('"') for m in compiled(tmp_path, head + TEXT[FAMILY:] + "".join(lines))]
    assert said == expected


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("/ 11 / 2 ^ d", "/ 12 / 2 ^ d", id="smaller"),
        pytest.param("(odd : d % 2 = 1)", "(odd : d % 2 = 0)", id="even"),
        pytest.param("(hd : 3 ≤ d)", "(hd : 1 ≤ d)", id="one qubit"),
        pytest.param("(small : d ≤ 291)", "(small : d ≤ 293)", id="too large"),
        pytest.param("(memory d d 1 1000).Proper", "(memory d d 1 999).Proper", id="more noise"),
    ],
)
def test_lean_refuses_what_does_not_follow(library, tmp_path, old, new):
    assert TEXT.count(old) == 1
    with pytest.raises(LeanError):
        compiled(tmp_path, TEXT[:FAMILY].replace(old, new))
