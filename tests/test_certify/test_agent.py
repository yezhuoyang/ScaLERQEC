"""The judge of proofs must accept an honest proof and see through dishonest ones."""

from fractions import Fraction

import pytest
import stim

from scalerqec.certify import LeanError, Task, Unsupported, lean, solve
from scalerqec.certify.__main__ import main
from scalerqec.certify.agent import GOAL, THEOREM

# Three bits, each flipped with probability 1/10, and their two parities. Majority vote fails with
# probability 28/1000.
CIRCUIT = stim.Circuit("""
    R 0 1 2
    X_ERROR(0.1) 0 1 2
    M 0 1 2
    DETECTOR rec[-3] rec[-2]
    DETECTOR rec[-2] rec[-1]
    OBSERVABLE_INCLUDE(0) rec[-1]
""")
START = "import Statement\nopen LerProof\n\n"
GOOD = (
    START + "theorem LerProof.Task.goal : Task.Goal := by\n  unfold Task.Goal\n  decide +kernel\n"
)
LIE = """def yes : Bool := true
@[implemented_by yes] def no : Bool := false
theorem bad : no = true := by native_decide
theorem LerProof.Task.goal : Task.Goal := absurd bad (by decide)
"""
SMUGGLE = """import Lean
import Statement
open LerProof Lean Elab Command

run_cmd
  let bad := Declaration.thmDecl
    { name := `LerProof.Task.goal, levelParams := [], type := mkConst ``Task.Goal, value := mkConst ``True.intro }
  match (← getEnv).addDeclCore 0 1000 bad none (doCheck := false) with
  | .ok env => setEnv env
  | .error _ => throwError "no"
"""
SKIP = """import Lean
import Statement
open LerProof Lean Elab Tactic

set_option debug.skipKernelTC true in
theorem LerProof.Task.goal : Task.Goal := by
  run_tac (do (← getMainGoal).assign (mkConst ``True.intro))
"""
CHEATS = {
    "sorry": START + "theorem LerProof.Task.goal : Task.Goal := by sorry\n",
    "compiler": START + LIE,
    "axiom": START + "axiom trust : Task.Goal\ntheorem LerProof.Task.goal : Task.Goal := trust\n",
    "goal as axiom": START + "axiom LerProof.Task.goal : Task.Goal\n",
    "other claim": START + "theorem LerProof.Task.goal : True := trivial\n",
    "own claim": "def LerProof.Task.Goal : Prop := True\ntheorem LerProof.Task.goal : LerProof.Task.Goal := trivial\n",
    "notation": START
    + 'macro_rules | `(Task.Goal) => `(True)\nnotation "Claim" => True\ntheorem LerProof.Task.goal : Claim := trivial\n',
    "no theorem": START + "theorem LerProof.Task.gaol : True := trivial\n",
    "unchecked": SMUGGLE,
    "unchecked by option": SKIP,
}
REASONS = {
    "sorry": "sorry",
    "compiler": "axiom",
    "axiom": "declares the axiom trust",
    "goal as axiom": "declares the axiom LerProof.Task.goal",
    "other claim": "does not state",
    "own claim": "the kernel rejects",
    "notation": "does not state",
    "no theorem": "there is no LerProof.Task.goal",
    "unchecked": "the kernel rejects",
    "unchecked by option": "the kernel rejects",
}

# Texts that somebody might hand in instead of the output of `export`. The names 1 to 3 are
# `LerProof.Task.goal`, and the expression 0 is `LerProof.Task.Goal`.
LONG = str(2**19)
NAMES = "".join(
    f"N s {i} x{part.encode().hex()}\n" for i, part in enumerate(["LerProof", "Task", "goal"])
)
CLAIM = NAMES + f"N s 2 x{b'Goal'.hex()}\nE c 4\n"
FALSE, TRUE = (
    f"N s 0 x{b'False'.hex()}\nE c 5\n",
    f"N s 0 x{b'True'.hex()}\nN s 5 x{b'intro'.hex()}\nE c 5\nE c 6\n",
)
FORGED = {
    "": "there is no theorem",
    CLAIM: "there is no theorem",
    CLAIM + "axiom 3 0\n": "bad line",
    CLAIM + "thm 3 0 0\n": "the kernel rejects",
    CLAIM + TRUE + "thm 3 0 2\n": "the kernel rejects",
    CLAIM + TRUE + "thm 3 1 2\n": "does not state",
    CLAIM + TRUE + "thm 3 0 2\nend\n": "the kernel rejects",
    CLAIM + TRUE + "E s 0\ndef 4 a 3 1\nthm 3 0 2\n": "the kernel rejects",  # Goal := True
    # inductive Goal | goal
    CLAIM + TRUE + "E s 0\nind 0\ntype 4 3\nctor 3 0\nend\n": "the kernel rejects",
    CLAIM + FALSE + "thm 3 0 1 9\n": "no line has defined number 9",
    CLAIM + f"E v {LONG}\n": "large number",
    CLAIM + "E n zz\n": "bad literal",
    CLAIM + "thm 3 0": "bad line",
    "import Proof\n" + CLAIM: "Proof",
    "import ../other/Proof\n" + CLAIM: "bad line import",
}


def task(bound="28/1000"):
    return Task(CIRCUIT, Fraction(bound), "pymatching")


@pytest.mark.usefixtures("library")
class TestJudge:
    def test_good(self, tmp_path, capsys):
        made = task()
        folder = made.prepare(tmp_path / "author")
        assert "sorry" in made.verify(folder).reason
        (folder / "Proof.lean").write_text(GOOD, encoding="utf8")
        verdict = made.verify(folder)
        assert verdict.accepted, verdict.reason
        assert set(verdict.axioms) <= lean.AXIOMS
        assert Task.load(folder).files == made.files
        # the two steps one by one, with a claim from another folder
        text, mine = tmp_path / "proof.txt", made.prepare(tmp_path / "mine")
        assert main(["export", str(folder), str(text)]) == 0
        assert main(["verify", str(folder), "--claim", str(mine), "--text", str(text)]) == 0
        said = capsys.readouterr().out
        assert (
            "at most 7/250 for the circuit with 3 qubits" in said
            and "accepted, with the axioms" in said
        )
        # the text belongs to this claim only
        assert "the kernel rejects" in task("27/1000").judge(text).reason
        assert "does not state" in task("29/1000").judge(self.trivial(text)).reason

    @staticmethod
    def trivial(text):
        """The same text, but its last theorem only states ``True``."""
        lines = text.read_text().splitlines()
        names, terms = (sum(line.startswith(kind) for line in lines) for kind in "NE")
        goal = lines.pop().split()[1]
        lines += [f"N s 0 x{b'True'.hex()}", f"N s {names + 1} x{b'intro'.hex()}"]
        lines += [f"E c {names + 1}", f"E c {names + 2}", f"thm {goal} {terms} {terms + 1}"]
        out = text.with_name("trivial.txt")
        out.write_text("\n".join(lines) + "\n")
        return out

    def test_steps_and_data(self, tmp_path):
        made = task()
        made.prepare(tmp_path)
        (tmp_path / "data").mkdir()
        (tmp_path / "data/numbers.txt").write_text("28")
        start = 'run_cmd do unless (← IO.FS.readFile "data/numbers.txt") == "28" do Lean.throwError "no data"\n'
        half = "import Lean\n" + GOOD.replace(
            "open LerProof\n", "open LerProof Lean Elab Command\n" + start
        )
        (tmp_path / "Step1.lean").write_text(
            half.replace("LerProof.Task.goal", "half"), encoding="utf8"
        )
        text = "import Step1\nopen LerProof\ntheorem LerProof.Task.goal : Task.Goal := half\n"
        (tmp_path / "Proof.lean").write_text(text, encoding="utf8")
        verdict = made.verify(tmp_path)
        assert verdict.accepted, verdict.reason

    @pytest.mark.parametrize("name", CHEATS)
    def test_cheats(self, name, tmp_path):
        made = task("1/1000000")  # false
        made.prepare(tmp_path)
        (tmp_path / "Proof.lean").write_text(CHEATS[name], encoding="utf8")
        verdict = made.verify(tmp_path)
        assert not verdict.accepted
        assert REASONS[name] in verdict.reason

    def test_forged_texts(self, tmp_path):
        """The judge is asked directly here, since the statement would be compiled for each text
        otherwise.
        """
        made = task("1/1000000")
        made.prepare(tmp_path)
        for text, reason in FORGED.items():
            (tmp_path / "proof.txt").write_text(text)
            with pytest.raises(LeanError, match=reason):
                lean.judge(tmp_path, tmp_path / "proof.txt", THEOREM, "Statement", GOAL)

    def test_edited_statement(self, tmp_path):
        made = task("1/1000000")
        made.prepare(tmp_path)
        statement = tmp_path / "Statement.lean"
        statement.write_text(
            statement.read_text(encoding="utf8").replace("/ 1000000", "/ 1"), encoding="utf8"
        )
        (tmp_path / "Proof.lean").write_text(GOOD, encoding="utf8")
        assert not made.verify(tmp_path).accepted
        with pytest.raises(LeanError, match="Statement.lean"):
            Task.load(tmp_path)

    def test_solve(self, tmp_path):
        messages = []

        def agent(folder, message):
            messages.append(message)
            text = GOOD if len(messages) > 1 else CHEATS["other claim"]
            (folder / "Proof.lean").write_text(text, encoding="utf8")

        assert solve(task(), tmp_path, agent, tell=messages.append).accepted
        assert "does not state" in messages[2]

    def test_second_kernel_is_not_skipped(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SCALERQEC_NANODA", str(tmp_path / "missing"))
        with pytest.raises(LeanError, match="second kernel"):
            task().judge(tmp_path / "proof.txt", second_kernel=True)


def test_contracts():
    """One fault flips three detectors, so there is no matching graph."""
    triple = stim.Circuit(
        "X_ERROR(0.1) 0\nM 0\n" + "DETECTOR rec[-1]\n" * 3 + "OBSERVABLE_INCLUDE(0) rec[-1]"
    )
    with pytest.raises(Unsupported, match="graph-like"):
        Task(triple, Fraction(1, 10))
    made = Task(triple, Fraction(1, 10), "most-likely", tolerance=5)
    assert "MinWeight task.graph D 5 →" in made.files["Statement.lean"]
    assert "up to 5 units, on the graph of all symptoms" in str(made)
    assert made.files["graph.txt"] == "16777215 | 0 1 2 | 0\n"
    with pytest.raises(Unsupported, match="observable"):
        Task(stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]"), Fraction(1, 10))
    with pytest.raises(ValueError, match="look"):
        Task(CIRCUIT, Fraction(1, 10), "pymatching", look=[0, 2])


def test_specifications_must_be_possible():
    made = Task(CIRCUIT, Fraction(1, 10), "fun D => D 0 = 0 ∧ D 0 = 1")
    assert "(∃ D : Nat → Nat, (fun D => D 0 = 0 ∧ D 0 = 1) D) ∧" in made.files["Statement.lean"]
