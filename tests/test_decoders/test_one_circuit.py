"""What Lean proves about a decoder for one circuit: that it stops in time, that its tables are the graph
of the circuit. That it corrects few errors is only checked by running it. And programs in DecoderIR in general.
"""

import numpy as np
import pytest
import stim

from scalerqec import _engine, decoder_language, decoder_lean, decoders, promised
from scalerqec.certified import CompiledBpOsd, CompiledDecoder, Refused, digest
from scalerqec.decoder_language import Graph, WrittenProgram, decoder
from scalerqec.decoder_lean import CircuitProof
from scalerqec.promised import PromiseBroken
from tests.test_decoders.in_lean import Refused as NotAccepted
from tests.test_decoders.in_lean import compiled
from tests.test_decoders.small import about, surface, tried

NEAREST = """decoder Nearest (g : Graph₂, s : Syndrome) ⊨ total, steps ≤ 100·(g.edges + 9)², corrects(1) ≔ {
  out ← 0 ; best ← 0xffffffff ;                 -- the lightest edge that explains all, or two
  left ← 0 ; for d < g.detectors { left ← left + s[d] } ;
  if left > 0 {
    for e < g.edges {
      covers ← 0 ; ends ← 0 ;
      for d ∈ g.ends[e] { covers ← covers + s[d] ; ends ← ends + 1 } ;
      if (covers = left) ∧ ((ends = covers) ∧ (g.weight[e] < best)) {
        best ← g.weight[e] ; out ← g.flips[e]
      }
    }
  } ;
  return out
}"""
ALWAYS = ["text_named", "source_named", "program_always", "promises", "machine"]
"""What is proved about every decoder from a text."""


def model(p: float = 0.001) -> stim.DetectorErrorModel:
    return surface(3, 1, p).detector_error_model(decompose_errors=True)


@pytest.fixture
def without(monkeypatch, tmp_path):
    """Without Lean, and with an empty folder for proofs."""
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))


def test_what_is_stated(without):
    proof = tried(NEAREST)(model()).proof
    assert [*proof.claims] == [*ALWAYS, "program_in_time", "program_tables", "program_tried"]
    assert proof.lean.count("#print axioms") == proof.theorems == len(proof.claims)
    assert proof.status.startswith("✗ NOT PROVED: the proof is written down, but there is no Lean")
    text = proof.text
    assert (
        f"Nearest ⊨ {about('|T| ≤ 1')}, for all 24 such sets of the 23 edges of this circuit"
        in text
    )
    assert "this is no proof about the program" in text and "Not proved" not in text
    assert proof.most is None
    assert "stops after at most" in text and "every graph and every syndrome" in text
    assert digest(proof.of.code) in text
    assert "theorem program_tried : program.corrects edges 1" in proof.lean


def test_a_large_graph_has_no_list_of_its_tables(without):
    """The theorems for this circuit are about the tables as a function of the graph, and a note says so."""
    for edges in 5000, 5001:
        g = Graph(edges, 1, [((d,), 0, 1) for d in range(edges)])
        proof = WrittenProgram(decoders.blossom().compile(unproved=True), g).proof
        large = edges > 5000
        assert ("program_tables" in proof.claims) != large
        assert ("Named.sized_of" in proof.lean) == ("def words_0" not in proof.lean) == large
        assert ("the tables which run are those of this graph" in proof.text) == large
        assert proof.lean.count("#print axioms") == len(proof.claims)
        assert proof.lean.count("instance : board.Good") == proof.lean.count("def board") == 1


@pytest.mark.parametrize("name", ["blossom", "union_find", "elimination"])
def test_lean_accepts_the_form_for_large_graphs(library, monkeypatch, tmp_path, name):
    monkeypatch.setattr(decoder_lean, "_LARGE", 5)
    monkeypatch.setenv("SCALERQEC_LEAN", str(library.project))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    proof = getattr(decoders, name)()(model()).proof
    assert "Named.sized_of" in proof.lean and "program_tables" not in proof.claims
    assert proof.check().startswith("✓ proved for this circuit, checked by Lean")


def test_lean_accepts_it_and_nothing_wrong(library, monkeypatch, tmp_path):
    """No wrong answer, no wrong list of edges, and no smaller limit for the steps."""
    monkeypatch.setenv("SCALERQEC_LEAN", str(library.project))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    proof = tried(NEAREST)(model()).proof
    assert proof.check().startswith("✓ proved for this circuit, checked by Lean")
    for old, new in [
        ("(0, 0)", "(0, 1)"),
        ("def edges : List (Nat × Nat) := [(", "def edges : List (Nat × Nat) := [(1"),
        (" * tables.getD 0 0 + ", " * tables.getD 0 0 + 0 * "),
    ]:
        assert old in proof.lean
        with pytest.raises(NotAccepted):
            compiled(library, tmp_path, "Wrong", proof.lean.replace(old, new, 1))


def test_bp_osd(library, monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", str(library.project))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    proof = CompiledBpOsd(model(), iterations=[2], scale=[0.625]).proof
    assert [*proof.claims] == ["program_runs"]
    assert proof.check().startswith("✓ proved for this circuit, checked by Lean")


def test_a_broken_promise(without):
    two = tried(NEAREST.replace("corrects(1)", "corrects(2)"))
    with pytest.raises(
        PromiseBroken, match=r"promises ∀ T, \|T\| ≤ 2: .* detectors {D\d.* it returns c = "
    ):
        _ = two(model()).proof.claims
    silent = tried(NEAREST.replace("return out", "require out = 0 ; return out"))
    with pytest.raises(PromiseBroken, match="it returns c = ⊥, and"):
        _ = silent(model()).proof.claims


def test_what_is_only_computed(without):
    """If the kernel would need too long, the text says what is known instead."""
    proof = CircuitProof(tried(NEAREST)(model()), kernel_steps=100)
    assert "program_tried" not in proof.claims
    (note,) = proof.notes
    assert note.startswith(f"{about('|T| ≤ 1')} is tested, not proved") and note in proof.text


def test_the_sums_are_those_of_lean():
    """In this order, `Tabled.sums` lists what the sets of errors flip."""
    errors = [(1, 0), (2, 1), (4, 0)]
    sums = list(promised.sums(errors, 2))
    assert len(sums) == promised.count(3, 2) == 7
    for detectors, flips, chosen in sums:
        some = [e for k, e in enumerate(errors) if chosen >> k & 1]
        assert detectors == np.bitwise_xor.reduce([e[0] for e in some] or [0])
        assert flips == np.bitwise_xor.reduce([e[1] for e in some] or [0])


def test_the_example_in_the_module():
    assert "decoder Greedy" in decoder(decoder_language.__doc__.split("'''")[1]).spec


def test_a_program_without_a_text():
    refuses = [0x00100073]  # x1 is zero at the end
    program = CompiledDecoder(np.array(refuses), 3, name="this one")
    with pytest.raises(Refused, match="this one has no answer for shot 0, .* fired: 0 2$"):
        program.decode_batch(np.array([[1, 0, 1]]))
    with pytest.raises(ValueError, match="shape"):
        program.decode_batch(np.zeros((1, 4)))
    with pytest.raises(ValueError, match="at most 32 observables"):
        CompiledDecoder(np.array(refuses), 3, 33)
    with pytest.raises(ValueError, match="no room for a syndrome"):
        _engine.Processor(refuses).decode([0, 0], 1, np.zeros((1, 5), np.uint8), 1)
    with pytest.raises(TypeError, match="this one is no program that Lean knows"):
        _ = CircuitProof(program).claims
