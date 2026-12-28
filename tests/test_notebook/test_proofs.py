"""An agent explains a proof in the notebook, and updates what it said when the noise has changed."""

import re

from scalerqec.cli import guide
from scalerqec.language.python import run

THEOREM = re.search(r"^```python\n(.*?)^```", guide("proofs"), re.MULTILINE | re.DOTALL)[1]
IMPORT = "from scalerqec.views import example, say, view"
WHY = f"""\
{IMPORT}

@view(Rep3Memory)
def why(p):
    say(6, "T and T·A give the same d, so a decoder answers both alike. It can fit only one of them.")
    example(6, T={{X[0]}})
"""


def test_a_question_about_a_line(person, agent):
    names = {}
    run(THEOREM, "the cell of the person", names)
    run(WHY, "the cell of the agent", names)
    marked = names["why"].python
    person.run(THEOREM).raise_error()
    person.ask(
        ["question", "Why does line 6 hold for every decoder?"],
        ["guide", {"topic": "views"}],
        ["add_cell", {"code": "Rep3Memory.proof.view()"}],
        ["add_cell", {"code": f"{WHY}\nprint(why.python)"}],
        ["change_cell", {"cell": "c4", "code": f"{IMPORT}\n\n{marked}\n\nwhy"}],
        ["answer", "Two errors look the same to it."],
    )
    rules, first, second, page = agent.got()["results"]
    assert "Words only in `say`" in rules
    assert "6  for every decoder: ℙ[E] ≥ ℙ[ |T| > 1 ]" in first
    assert "○ proof for every x and every p" in first
    # it gets the function with the marks, and writes it into its cell
    assert re.match(r'@view\(Rep3Memory, of="6:[0-9a-f]{6}"\)\n', marked) and marked in second
    # everybody sees what is proved, and that the words are not
    assert "○ proof for every x and every p" in page
    assert "“ ” are not from the proof" in page
    line, words = page.split("  6  for every decoder")[1].split("\n")[:2]
    assert "by H-twins" in line and words.strip().startswith("“T and T·A give the same d")
    assert "which is no proof" in page
    # and the person can run the cell again without the agent
    assert person.run(f"{marked}\n\nwhy").result.gone == []


def test_the_noise_has_changed(person, agent):
    person.run(THEOREM).raise_error()
    person.run(WHY).raise_error()
    person.run(THEOREM.replace("{X: p}", "{Y: p}")).raise_error()
    person.ask(
        ["question", "I have changed the noise. What is still true?"],
        ["add_cell", {"code": "now = why.changes(Rep3Memory)\nnow"}],
        ["add_cell", {"code": "print(now.python)"}],
        ["answer", "Line 5 is new."],
    )
    changes, code = agent.got()["results"]
    assert "The words are the same, but about another Flip" in changes
    assert "NOT PROVED" in changes and "what has changed: 1, 2, 3, 4, 6, 7 and ∴" in changes
    assert "# write again: say(6, " in code
