"""An end for a circuit is an end for a table that lists what its errors flip."""

from dataclasses import replace

import pytest

from scalerqec.certify import LeanError
from scalerqec.certify import _lean as lean
from scalerqec.certify._kept import table_of
from scalerqec.certify._model import circuit_text, read_circuit
from scalerqec.certify._strip import edge_prices

from .circuits import lean_table, strip_of, surface

pytest.importorskip("numba", reason='it makes new tables, which needs the extra "proofs"')
from scalerqec.certify import _fewest as fewest

_TABLE = """import LerProof.LoadFewest
import LerProof.SameLaw
import LerProof.SameQuick
open DecoderProof LerProof
set_option maxRecDepth 100000

circuit_certificate run "circuit.stim" "certificate.txt"

{table}
theorem law : sameLaw run.circuit table = true := {law}

theorem upper {{look : Nat → Nat}} (same : ∀ s, look s &&& {mask} = s &&& {mask}) :
    table.expect (fun s l => ind (¬ ∀ x, run.graph.Best (look s) x {near} → run.graph.observables x = l)) ≤ 1 / 10 :=
  Rat.le_trans (Circuit.near_same law run.chains (.refl _) same) (by decide +kernel)

#print axioms upper
"""


@pytest.mark.parametrize(
    "law, check",
    [
        ("by decide +kernel", "sameLaw"),
        ("sameQuick_right (by decide +kernel)", "sameQuick"),  # for many places
    ],
)
def test_lean_carries_an_end_over_to_a_table(library, tmp_path, law, check):
    circuit = surface(1, p=0.002)
    strip, program, near = strip_of(circuit), read_circuit(circuit), 7
    found = fewest.search(strip, edge_prices(strip, program), tolerance=near)
    table = table_of(circuit)
    rows = table.rows
    (tmp_path / "circuit.stim").write_text(circuit_text(circuit), encoding="utf-8", newline="\n")
    (tmp_path / "certificate.txt").write_text(
        fewest.certificate_text(found, listed=False), encoding="utf-8", newline="\n"
    )
    i, (flips, p) = next((i, r[0]) for i, r in enumerate(rows) if r[0][0])
    less = (*rows[:i], ((flips, p - 1), *rows[i][1:]), *rows[i + 1 :])
    # the order of the places does not matter, and each probability does
    for name, places in (("Same", rows), ("Turned", rows[::-1]), ("Less", less)):
        text = _TABLE.format(
            table=lean_table("table", replace(table, rows=tuple(places))),
            mask=sum(1 << d for d in strip.detectors),
            near=near,
            law=law,
        )
        (tmp_path / f"{name}.lean").write_text(text, encoding="utf-8", newline="\n")
        if name == "Less":
            with pytest.raises(LeanError, match=check):
                lean.compile_file(tmp_path, name)
        else:
            said = " ".join(lean.compile_file(tmp_path, name).messages)
            assert "[propext, Classical.choice, Quot.sound]" in said
