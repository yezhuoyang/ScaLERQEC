"""What stands between Lean and the word "proved": how it is called, and what is read from its answers. A
program that gives stored answers of the real Lean stands in its place."""

import dataclasses
import io
import json
import os
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from scalerqec.certify import LeanError, error_rate
from scalerqec.certify import _lean as lean
from scalerqec.certify._model import error_model, matching_graph, read_circuit

from .circuits import surface

SMALL = {
    "Plain": "theorem t : 1 + 1 = 2 := rfl\n#print axioms t\n",
    "Classical": "theorem t (p : Prop) : p ∨ ¬p := Classical.em p\n#print axioms t\n",
    "Wrong": "theorem t : 1 + 1 = 3 := by decide\n",
    "Later": "theorem t : 1 + 1 = 3 := by sorry\n#print axioms t\n",
    "Cheat": "axiom cheat : False\ntheorem t : 1 + 1 = 3 := cheat.elim\n#print axioms t\n",
    "Native": "theorem t : 2 ^ 20 % 7 = 4 := by native_decide\n#print axioms t\n",
    "Exit": "#eval (IO.Process.exit 3 : IO Unit)\n",
}
"""Small files for the real Lean. It proves, refuses, or ends without a word."""


def write(folder: Path, module: str, text: str) -> None:
    (folder / f"{module}.lean").write_text(text, encoding="utf8", newline="\n")


def ask(folder: Path, module: str) -> lean.Output:
    write(folder, module, SMALL[module])
    return lean.compile_file(folder, module)


# ------------------------------------------------------------------------------- how it is called


def test_how_lean_is_called(tmp_path, stand_in):
    stand_in.gives("small")
    write(tmp_path, "Plain", SMALL["Plain"])
    said = lean.compile_file(tmp_path, "Plain", memory=1234)
    assert said.messages == ["'t' does not depend on any axioms"] and said.seconds > 0
    assert (tmp_path / "Plain.olean").exists()
    (call,) = stand_in.calls()
    version = (lean.SOURCES / "lean-toolchain").read_text().strip()
    options = ["--json", "-M", "1234", "--root=.", "-o", "Plain.olean"]
    assert call["arguments"] == [*options, "Plain.lean"] and call["ELAN_TOOLCHAIN"] == version
    # the compiled library, and the folder with the parts of the proof
    library = lean.SOURCES / ".lake" / "build" / "lib" / "lean"
    assert call["LEAN_PATH"].split(os.pathsep) == [str(library), str(tmp_path.resolve())]
    assert int(call["LEAN_NAT_MAX_SIZE"]) == 10**12


def test_a_module_that_is_not_compiled(tmp_path, stand_in):
    """The stand-in is strict about imports, as Lean is: else the tests could not see a wrong order."""
    write(tmp_path, "One", "import LerProof.Spec\n")
    write(tmp_path, "Two", "import One\nimport Lean.Elab.Command\n")
    with pytest.raises(LeanError, match="unknown module prefix 'One'"):
        lean.compile_file(tmp_path, "Two")
    for module in ("One", "Two"):
        assert lean.compile_file(tmp_path, module).messages == []
    write(tmp_path, "Three", "import LerProof.NoSuchFile\n")
    with pytest.raises(LeanError, match="unknown module prefix 'LerProof.NoSuchFile'"):
        lean.compile_file(tmp_path, "Three")
    assert not (tmp_path / "Three.olean").exists()


# ------------------------------------------------------------------------------- what it refuses


@pytest.mark.parametrize(
    ("module", "reason"),
    [
        ("Wrong", r"line 1: Tactic `decide` proved that the proposition\n.*1 \+ 1 = 3\nis false"),
        # for Lean this is only a warning
        ("Later", "line 1: declaration uses `sorry`"),
        ("Exit", "Lean stopped with the exit code 3, perhaps for lack of memory"),
    ],
)
def test_a_refused_file(tmp_path, stand_in, module, reason):
    stand_in.gives("small")
    with pytest.raises(LeanError, match=f"{module}.lean was rejected:\n{reason}"):
        ask(tmp_path, module)


def test_a_line_that_is_no_message(tmp_path, stand_in):
    """Something else than Lean has spoken, and nobody knows what it means."""
    stand_in.answers["small"]["Plain"]["said"].append("Segmentation fault")
    stand_in.gives("small")
    with pytest.raises(LeanError, match="rejected:\nSegmentation fault"):
        ask(tmp_path, "Plain")


def test_no_answer_in_time(tmp_path, stand_in):
    stand_in.answers["small"]["Plain"]["wait"] = 3
    stand_in.gives("small")
    write(tmp_path, "Plain", SMALL["Plain"])
    with pytest.raises(LeanError, match="Plain.lean: no result within 0.5 seconds"):
        lean.compile_file(tmp_path, "Plain", timeout=0.5)


def test_who_stops_waiting_stops_lean(tmp_path, stand_in, press_stop):
    stand_in.answers["small"]["Plain"]["wait"] = 20
    stand_in.gives("small")
    write(tmp_path, "Plain", SMALL["Plain"])
    press_stop("Plain", lambda: lean.compile_file(tmp_path, "Plain"))
    assert not (tmp_path / "Plain.olean").exists()


# --------------------------------------------------------------------- the axioms and the last line


def test_the_axioms(tmp_path, stand_in):
    stand_in.gives("small")
    assert lean.axioms_of(ask(tmp_path, "Plain").messages, "t") == set()
    assert lean.axioms_of(ask(tmp_path, "Classical").messages, "t") == lean.AXIOMS
    said = ask(tmp_path, "Cheat")
    assert lean.axioms_of(said.messages, "t") == {"cheat"}
    # the report about one theorem is none about another
    for name in ("", "u", "t'", "tt"):
        with pytest.raises(LeanError, match=f"no report about the axioms of {name}"):
            lean.axioms_of(said.messages, name)


@pytest.fixture
def derivation(tmp_path, stand_in):
    """A folder with the derivation that Lean has written for a theorem named t."""
    lines = stand_in.answers["upper"]["Claim"]["wrote"]["upper.txt"]
    (tmp_path / "t.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    stand_in.gives("small")
    return tmp_path


def test_only_the_axioms_of_the_logic(derivation):
    found = lean.proved(derivation, "t", ask(derivation, "Classical"), 1.23)
    assert (found.value, found.seconds) == (Fraction(31540, 10**8), 1.2)
    chains = ["kernel", "H-union", "kernel", "H-weaken"]
    rules = ["program", "H-decoder", *chains, "H-promise", "H-born"]
    assert [step.rule for step in found.steps] == rules
    assert found.steps[-2].formula == "ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ 31540/100000000"
    results = "m[1] ⊕ m[3] ⊕ m[5] ⊕ c ≠ 0"
    assert found.steps[-1].formula == f"ℙ[c ≠ ⊥ ∧ {results}] ≤ 31540/100000000"
    with pytest.raises(LeanError, match=r"the proof uses other axioms: \['cheat'\]"):
        lean.proved(derivation, "t", ask(derivation, "Cheat"), 1)
    # a program that Lean has compiled is trusted then, and not only its kernel
    with pytest.raises(LeanError, match=r"other axioms: \['.*native.*'\]|other axioms: \['Lean\."):
        lean.proved(derivation, "t", ask(derivation, "Native"), 1)


@pytest.mark.parametrize("last", ["ℙ[c ≠ L(T)] ≤ q", "ℙ[c ≠ L(T)] = 1/2", "c ≤ 1/2 or more"])
def test_a_derivation_without_a_bound(derivation, last):
    with (derivation / "t.txt").open("a", encoding="utf8") as file:
        file.write(f"H-weaken\t{last}\t\t\n")
    with pytest.raises(LeanError, match="the last line of the derivation has no bound"):
        lean.proved(derivation, "t", ask(derivation, "Plain"), 1)


# ------------------------------------------------------------------------- what the theorem is about


@pytest.fixture
def statement(tmp_path, stand_in):
    """What Lean says that the theorems of an upper end are about, and the circuit and the graph."""
    file = tmp_path / "statement.txt"
    lines = stand_in.answers["upper"]["Proof"]["wrote"]["statement.txt"]
    file.write_text("\n".join(lines) + "\n", encoding="utf8")
    circuit = surface(1)
    return file, read_circuit(circuit), matching_graph(error_model(circuit)[0])


def test_the_same_circuit_and_graph(statement):
    file, program, graph = statement
    assert lean.differences(file, program, graph) == []
    lean.compare(file, program, graph)
    lean.compare(file, program)


def test_another_circuit(statement):
    """The strength of the noise, a detector, a result or a gate."""
    file, program, graph = statement
    noise = next(i for i, op in enumerate(program.ops) if op[0] == "noise")
    gate = next(i for i, op in enumerate(program.ops) if op[0] != "noise")

    def program_with(**parts):
        return dataclasses.replace(program, **parts)

    def with_op(i, op):
        return program_with(ops=[*program.ops[:i], op, *program.ops[i + 1 :]])

    def stronger(factor):
        faults = program.ops[noise][1]
        first = faults[0]._replace(p=faults[0].p * factor)
        return with_op(noise, ("noise", [first, *faults[1:]]))

    kind, *qubits = program.ops[gate]
    detectors = program.detectors
    for other, reason in (
        (read_circuit(surface(1, 2e-3)), f"operation {noise}: 'noise "),
        (stronger(2), f"operation {noise}: 'noise "),
        (stronger(Fraction(1, 7)), "the denominator 15000 does not fit the probability 1/7000"),
        (with_op(gate, (kind, *(q + 1 for q in qubits))), f"operation {gate}: "),
        (program_with(detectors=[*detectors, [0]]), "instead of 'detector 0'"),
        (program_with(detectors=detectors[:-1]), "instead of 'observable "),
        (program_with(observables=[*program.observables, [0]]), "'observable 0'"),
        (program_with(observables=[]), "one more line than the circuit has"),
    ):
        with pytest.raises(LeanError, match="the theorem is about another circuit: ") as error:
            lean.compare(file, other, graph)
        assert reason in str(error.value)


def test_another_graph(statement):
    file, program, graph = statement
    heavier = graph[0]._replace(weight=graph[0].weight + 1)
    flips = graph[0]._replace(observables=(*graph[0].observables, 1))
    for other, count in (
        ([heavier, *graph[1:]], 2),
        ([flips, *graph[1:]], 2),
        (graph[1:], 1),
        ([*graph, heavier], 1),
    ):
        with pytest.raises(LeanError, match=f"the matching graph differs in {count} edges"):
            lean.compare(file, program, other)


def test_a_statement_that_is_not_whole(statement):
    file, program, graph = statement
    text = file.read_text(encoding="utf8")
    for changed, reason in (
        ("", "the statement has no circuit"),
        ("\n".join(text.split("\n")[:20]) + "\n", "only 19 of 166 lines"),
        # Lean computes these from the definitions in the proof
        (text.replace("fingerprint circuit ", "fingerprint circuit 0"), "the fingerprints in the"),
        (text[: text.index("fingerprint graph")], "the fingerprints in the theorem are"),
    ):
        file.write_text(changed, encoding="utf8")
        with pytest.raises(LeanError, match=reason):
            lean.compare(file, program, graph)


# --------------------------------------------------------------------------- Lean and its library


@pytest.fixture
def nowhere(tmp_path, stand_in, monkeypatch):
    """A computer without Lean."""
    monkeypatch.setenv("PATH", str(tmp_path))
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))


@pytest.mark.usefixtures("nowhere")
def test_without_lean(tmp_path):
    """The message says what to install, and it comes before a search."""
    message = r"cannot find `lean`.*install elan from https://lean-lang.org/install .*v4\.\d+"
    write(tmp_path, "Plain", SMALL["Plain"])
    for run in (
        lean.require,
        lambda: lean.compile_file(tmp_path, "Plain"),
        lambda: error_rate(surface(1), at_most="1/100", check=True, directory=tmp_path / "rate"),
    ):
        with pytest.raises(LeanError, match=message):
            run()
    assert not (tmp_path / "rate").exists()


def test_where_the_library_is(tmp_path, monkeypatch):
    built = SimpleNamespace(project=tmp_path / "built")
    rules = SimpleNamespace(find=lambda: built, place=tmp_path / "LerProof-0123")
    monkeypatch.setattr(lean, "RULES", rules)
    monkeypatch.setattr(lean, "build", lambda name, tell: tmp_path / name)
    monkeypatch.setenv("SCALERQEC_LERPROOF", "elsewhere")
    assert lean.library() == Path("elsewhere") and lean.fingerprint() == "elsewhere"
    monkeypatch.delenv("SCALERQEC_LERPROOF")
    assert lean.library() == tmp_path / "built" and lean.fingerprint() == "LerProof-0123"
    rules.find = lambda: None
    assert lean.library() == tmp_path / "rates"
    for error in (ValueError("no space on the disk"), ChildProcessError("lake has failed")):

        def fail(name, tell, error=error):
            raise error

        monkeypatch.setattr(lean, "build", fail)
        with pytest.raises(LeanError, match=str(error)):
            lean.library()


def test_a_message_that_the_window_cannot_show(monkeypatch):
    out = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(out, encoding="ascii"))
    lean.say("ℙ ≤ 1/2")
    sys.stdout.flush()
    assert out.getvalue().split() == [b"?", b"?", b"1/2"]


def test_the_answers_are_those_of_lean(stand_in):
    """The texts in ``answers.json`` are the files of this test, and no path of a computer is in it."""
    assert {
        name: "\n".join(a["text"]) + "\n" for name, a in stand_in.answers["small"].items()
    } == SMALL
    assert not [x for x in ("Users", "/home/", ".elan") if x in json.dumps(stand_in.answers)]
