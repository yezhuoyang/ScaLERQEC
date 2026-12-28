"""Which errors change a check, for every distance: the theorem, compared with the circuits of ScaLERQEC."""

import json
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import codes
from scalerqec.certify import LeanError
from scalerqec.certify import _lean as lean

TEXT = Path(__file__).with_name("check.lean").read_text(encoding="utf-8")


def compiled(folder: Path, text: str) -> list[str]:
    (folder / "Check.lean").write_text(text, encoding="utf-8", newline="\n")
    return lean.compile_file(folder, "Check").messages


def changed(d: int, r: int) -> set[tuple[int, ...]]:
    """An X on each qubit at each TICK, alone: the checks Z that it changes. In doubled coordinates, with the number of the TICK."""
    circuit = codes.surface_code(d).memory(r, basis="Z", common_readout=True).flattened()
    at = {
        q: tuple(int(2 * x) for x in xs) for q, xs in circuit.get_final_qubit_coordinates().items()
    }
    moments = sum(op.name == "TICK" for op in circuit)
    assert moments == 5 * r
    errors = [(n, q) for n in range(moments) for q in sorted(at)]
    sim = stim.FlipSimulator(
        batch_size=len(errors), num_qubits=len(at), disable_stabilizer_randomization=True
    )
    measured, layers, checks, tick = [], {}, {}, 0
    for op in circuit:
        sim.do(op)
        if op.name == "TICK":
            mask = np.zeros((len(at), len(errors)), dtype=bool)
            for i, (n, q) in enumerate(errors):
                mask[q, i] = n == tick
            sim.broadcast_pauli_errors(pauli="X", mask=mask)
            tick += 1
        elif op.name in ("M", "MR", "MX", "MRX"):
            measured += [t.value for t in op.targets_copy()]
        elif op.name == "DETECTOR":
            # its first result is that of an ancilla
            ancilla = measured[min(len(measured) + t.value for t in op.targets_copy())]
            checks[len(checks)] = (*at[ancilla], layers.get(ancilla, 0))
            layers[ancilla] = layers.get(ancilla, 0) + 1
    out = set()
    for i, w in checks.items():
        if (w[0] + w[1]) % 4 == 2:  # a check Z
            for j in np.nonzero(sim.get_detector_flips(detector_index=i))[0]:
                n, q = errors[j]
                out.add((*w, n, *at[q]))
    return out


def test_every_check(library, tmp_path):
    said = compiled(tmp_path, TEXT)
    assert lean.axioms_of(said, "check") <= lean.AXIOMS
    lists = [json.loads(m) for m in said if m.startswith("[")]
    for (d, r), found in zip([(3, 1), (3, 2), (5, 3)], lists, strict=True):
        assert len(found) == len({tuple(e) for e in found}) > 0
        assert {tuple(e) for e in found} == changed(d, r)


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("(w : CheckZ d x₀ y₀) :", ":", id="any place"),
        pytest.param("(w : CheckZ d x₀ y₀) :", "(w : CheckX d x₀ y₀) :", id="a check X"),
        pytest.param(":= changes_follows w", ":= changes_follows (r := r + 1) w", id="another r"),
    ],
)
def test_lean_refuses_another_check(library, tmp_path, old, new):
    assert TEXT.count(old) == 1
    with pytest.raises(LeanError):
        compiled(tmp_path, TEXT.replace(old, new))
