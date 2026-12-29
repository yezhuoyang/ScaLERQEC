"""An agent explains a proof in the notebook, and updates what it said when the noise has changed."""

import re

from scalerqec.cli import guide
from scalerqec.language.python import run

BLOCKS = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
THEOREM = next(x for x in BLOCKS.findall(guide("proofs")) if "def Rep3Memory(" in x)
IMPORT = "from scalerqec.views import example, say, view"
WHY = f"""\
{IMPORT}

@view(Rep3Memory)
def why(p):
    say(4, "T and T·A give the same d. If two or three qubits flip, Majority answers for T·A, and that is the other sign.")
    example(4, T={{X[0], X[1]}})
"""


def test_a_question_about_a_line(person, agent):
    names = {}
    run(THEOREM, "the cell of the person", names)
    run(WHY, "the cell of the agent", names)
    marked = names["why"].python
    person.run(THEOREM).raise_error()
    person.ask(
        ["question", "Why does line 4 hold?"],
        ["guide", {"topic": "views"}],
        ["add_cell", {"code": "Rep3Memory.proof.view()"}],
        ["add_cell", {"code": f"{WHY}\nprint(why.python)"}],
        ["change_cell", {"cell": "c4", "code": f"{IMPORT}\n\n{marked}\n\nwhy"}],
        ["answer", "Two errors look the same to it."],
    )
    rules, first, second, page = agent.got()["results"]
    assert "Words only in `say`" in rules
    assert "4  ∀ T: { s = ∂T } Majority { E ⇔ |T| > 1 }" in first
    assert "○ proof for every x and every p" in first
    # it gets the function with the marks, and writes it into its cell
    assert re.match(r'@view\(Rep3Memory, of="4:[0-9a-f]{6}"\)\n', marked) and marked in second
    # everybody sees what is proved, and that the words are not
    assert "○ proof for every x and every p" in page
    assert "“ ” are not from the proof" in page
    line, words = page.split("  4  ∀ T: { s = ∂T } Majority")[1].split("\n")[:2]
    assert "by H-weaken" in line and words.strip().startswith("“T and T·A give the same d")
    assert "which is no proof" in page
    # and the person can run the cell again without the agent
    assert person.run(f"{marked}\n\nwhy").result.gone == []


def test_the_whole_proof(person, agent):
    """The model of the guide: words for each line, and the idea below the theorem."""
    model = next(x for x in BLOCKS.findall(guide("views")) if "def explained(p)" in x)
    person.run(THEOREM).raise_error()
    person.ask(
        ["question", "Explain this proof."],
        ["add_cell", {"code": "Rep3Memory.proof.view()"}],
        ["add_cell", {"code": f"{IMPORT}\n\n{model}\nexplained"}],
        ["answer", "The words stand below the lines."],
    )
    # IPython without a kernel prints a result, too, so it is there twice
    first, page = (x[x.rindex("theorem ") :] for x in agent.got()["results"])
    head, _, lines, _ = page.split("\n\n", 3)
    # the theorem, its status, whose words these are, and the idea
    assert re.search(
        r"⊨.*○ proof.*“ ” are not from the proof\n  “One flip is found", head, re.DOTALL
    )
    numbers = re.findall(r"^  (\d|∴)  ", first, re.MULTILINE)
    assert numbers == [*"123456∴"] == re.findall(r"^  (\d|∴)  ", lines, re.MULTILINE)
    told = re.split(r"^  [\d∴]  ", lines, flags=re.MULTILINE)[1:]
    for one in told:
        words = re.findall("“(.*?)”", one, re.DOTALL)
        assert len(words) == 1 and len(words[0].split()) <= 16, one
    assert lines.count("example:") == 1


def test_the_noise_has_changed(person, agent, tmp_path, monkeypatch):
    # both theorems stand in the guide, so their proofs are recorded. Lean has not looked at them here
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    person.run(THEOREM).raise_error()
    person.run(WHY).raise_error()
    person.run(THEOREM.replace("{X: p}", "{Y: p}")).raise_error()
    person.ask(
        ["question", "I have changed the noise. What is still true?"],
        ["add_cell", {"code": "now = why.changes(Rep3Memory)\nnow"}],
        ["add_cell", {"code": "print(now.python)"}],
        ["answer", "Line 3 is new."],
    )
    changes, code = agent.got()["results"]
    assert "The words are the same, but about another Flip" in changes
    assert "recorded" in changes and "not checked here" in changes
    assert "what has changed: 1, 2, 4, 5, 6 and ∴" in changes
    assert "# write again: say(4, " in code
