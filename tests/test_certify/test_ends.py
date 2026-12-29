"""Both ends are derivations: their steps are those of the proof, and nothing else is behind them."""

import re
from fractions import Fraction
from pathlib import Path

import pytest
import stim

from scalerqec.certify import LeanError
from scalerqec.certify import _lean as lean
from scalerqec.certify import _quantum as quantum
from scalerqec.certify._upper import prove_upper
from scalerqec.certify._walks import best_walks, prove_walks

from .circuits import surface

HERE = Path(__file__).parent
THREE = (HERE / "derives.lean").read_text(encoding="utf-8")
LOWER = ["program", "kernel", "H-twins", "kernel", "H-weaken", "H-noise", "H-born"]
"""The rules of a lower end."""
FORBIDDEN = re.compile(
    r"Sampled|Strata|Drawn|Binomial|(Obligations|Der|Derives)\.complete|ler_iff_risk"
)
"""Samples, and the ways to wrap a finished number in a judgement."""


@pytest.fixture(scope="module")
def ends(library, tmp_path_factory):
    """Both ends for a memory of distance 3 with 2 rounds, proved from one circuit."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=2,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    folder = tmp_path_factory.mktemp("ends")
    upper = prove_upper(folder / "upper", circuit, tell=lambda m: None)
    lower = prove_walks(folder / "lower", circuit, best_walks(circuit))
    return folder, upper, lower


def test_the_steps_are_those_of_the_proof(ends):
    _, upper, lower = ends
    rules = {"program", "H-decoder", "kernel", "H-union", "H-weaken", "H-promise", "H-born"}
    results = "m[1] ⊕ m[3] ⊕ m[5] ⊕ c ≠ 0"
    for name, found in upper.items():
        assert {s.rule for s in found.steps} == rules
        assert ("&&&" in found.steps[0].formula) == (name == "matching on one basis")
        assert found.steps[0].formula.endswith("c ← matching(s)")
        assert found.steps[-2].formula.startswith("ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ ")
        assert found.steps[-1].formula.startswith(f"ℙ[c ≠ ⊥ ∧ {results}] ≤ ")
        facts = [s.formula for s in found.steps if s.rule == "kernel"]
        assert facts[0].endswith("→ ∃ F, F ⊆ E") and facts[1].startswith("Σ F, ∏ e ∈ F, p(e) ≤ ")
        assert found.steps[1].formula.startswith("{ any s } matching { c = ⊥ ∨ ∃ C, ∂C = s ∧ ")
        assert "with invariants for its loops" in found.steps[1].because
        for i, s in enumerate(found.steps):  # every line is used by a later one
            assert all(k < i for k in s.uses)
        assert {k for s in found.steps for k in s.uses} == {*range(1, len(found.steps) - 1)}
    assert [s.rule for s in lower.steps] == LOWER
    assert lower.steps[-2].formula.startswith("ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ ")
    assert lower.steps[-1].formula.startswith(f"ℙ[c = ⊥ ∨ {results}] ≥ ")
    assert "for every function D" in lower.steps[0].formula
    assert lower.steps[1].formula == "∂E = ∂E' ∧ L(E) ≠ L(E')"
    assert 0 < lower.value < upper["matching on one basis"].value == upper["matching"].value


def test_an_end_for_a_circuit_with_other_gates(library, tmp_path):
    """The results have no names then: Born's rule compares the observable with a run without noise."""
    circuit = surface(1)
    last = max(i for i, ins in enumerate(circuit) if ins.name == "M")
    circuit.insert(last, stim.Circuit("X 1\nS 1"))
    assert quantum.last_step(circuit).compared == "S"
    assert circuit.reference_sample()[-9:-6].sum() % 2 == 1  # the observable without noise
    found = prove_upper(tmp_path, circuit, tell=lambda m: None)["matching"]
    assert found.value == Fraction(31540, 10**8)
    assert found.steps[-2].formula == "ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ 31540/100000000"
    rule, formula, because = found.steps[-1].rule, found.steps[-1].formula, found.steps[-1].because
    assert (rule, formula) == ("H-born", "ℙ[c ≠ ⊥ ∧ x ⊕ c ≠ 0] ≤ 31540/100000000")
    assert because.endswith("x are compared with a run without noise")


@pytest.mark.parametrize("which", ["upper", "lower"])
def test_nothing_else_is_behind_an_end(ends, which):
    folder = ends[0] / which
    module, theorem = {"upper": ("Claim", "upper_one_basis"), "lower": ("WalksProof", "lower")}[
        which
    ]
    text = (HERE / "behind.lean").read_text(encoding="utf8")
    text = (
        text.replace("import", f"import {module}\nimport", 1)
        + f'\n#behind {theorem} "behind.txt"\n'
    )
    (folder / "Behind.lean").write_text(text, encoding="utf8", newline="\n")
    lean.compile_file(folder, "Behind")
    names = (folder / "behind.txt").read_text(encoding="utf8").splitlines()
    assert len(names) > 1000 and not [n for n in names if FORBIDDEN.search(n)]
    # the axioms: Lean's kernel, and nothing that a compiled program has computed
    assert not [n for n in names if re.search(r"sorryAx|ofReduce|trustCompiler|native", n)]
    used = {n.split()[1] for n in names}
    assert ("LerProof.matching_spec" in used) == (which == "upper")
    # the triple of the decoder rests on invariants for its loops
    assert any(u.endswith(".wp_loop") for u in used) == (which == "upper")
    assert ("LerProof.Product.gives_swaps" in used) == (which == "lower")


def shown(folder: Path, more: str) -> list[str]:
    text = THREE.replace("import LerProof.DerivesCircuit", "import LerProof.ShowDerivation")
    (folder / "Shown.lean").write_text(text + more, encoding="utf8", newline="\n")
    lean.compile_file(folder, "Shown")
    return [
        x.split("\t")[0] for x in (folder / "steps.txt").read_text(encoding="utf8").splitlines()
    ]


def test_the_steps_of_a_derivation_by_hand(library, tmp_path):
    assert shown(tmp_path, 'show_derivation matching_end "steps.txt"\n') == [
        *("program", "H-decoder", "H-sum", "H-weaken", "H-promise", "H-noise")
    ]
    assert shown(tmp_path, 'show_derivation every "steps.txt"\n') == [
        *("program", "H-twins", "H-weaken", "H-noise")
    ]


def test_a_triple_for_each_syndrome_is_not_shown(library, tmp_path):
    """H-promise asks for one triple about the program, and not for a run on each syndrome."""
    raw = """
theorem raw (propose : Nat → List Nat) : Derives (matching graph 2 100 propose) X (fun _ _ => False) .le 1 :=
  .promise (A := fun _ => False) (matching_computes graph 2 100 propose) nofun
    (.upper (s := .eq) nofun (fun _ _ => id) (.sum _) (Experiment.prob_le_one _))
show_derivation raw "steps.txt"
"""
    with pytest.raises(LeanError, match="the triple is not one for all syndromes"):
        shown(tmp_path, raw)


def test_a_bound_is_read_from_the_last_line(tmp_path):
    said = lean.Output(["'upper' depends on axioms: [propext]"], 1.0)
    file = tmp_path / "upper.txt"
    file.write_text("program\tT ← noise\t\t\nH-union\tℙ[A] ≤ 3/2000\tthe table\t", encoding="utf8")
    found = lean.proved(tmp_path, "upper", said, 1.23)
    assert found.value == Fraction(3, 2000) and found.steps[1].because == "the table"
    file.write_text("program\tT ← noise\t\t\nH-union\tℙ[A] = the sum\t\t", encoding="utf8")
    with pytest.raises(LeanError, match="has no bound"):
        lean.proved(tmp_path, "upper", said, 1.0)
    said = lean.Output(["'upper' depends on axioms: [propext, sorryAx]"], 1.0)
    with pytest.raises(LeanError, match="other axioms"):
        lean.proved(tmp_path, "upper", said, 1.0)
