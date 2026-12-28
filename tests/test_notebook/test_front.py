"""The kernel's end of the bar, with a page that is played by the test. `test_lab.py` has a real one."""

import json
import sys
import threading
from types import SimpleNamespace

import pytest

from scalerqec import notebook
from scalerqec.notebook import __main__ as command
from scalerqec.notebook import front
from scalerqec.notebook.cells import Cell


class Page:
    """Answers what the kernel wants, as `lab/static/remoteEntry.js` does, for the cells `book`.

    A cell is run in this kernel. `answers` replaces what is answered to some of the questions, by
    name. `heard` has all that the kernel has sent.
    """

    def __init__(self, shell):
        self.shell, self.book, self.heard, self.answers = shell, [], [], {}
        self.closed = threading.Event()

    def on_msg(self, got):
        self.got = got

    def send(self, data):
        self.heard.append(data)
        if data["do"] == "close":
            self.closed.set()
        if "number" in data:
            threading.Thread(target=self.reply, args=(data,), daemon=True).start()

    def close(self):
        self.heard.append({"do": "closed"})

    def end(self):
        """How the last question has ended. A status can still come after it, which the bar does not show."""
        return next(x for x in reversed(self.heard) if x["do"] == "close")

    def tell(self, **data):
        self.got({"content": {"data": {"page": "tab-1", **data}}})

    def reply(self, data):
        try:
            found = self.answers.get(data["do"], getattr(self, data["do"], None))
            found = found(data) if callable(found) else found
        except Exception as error:
            found = {"error": str(error)}
        if found is not None:
            self.tell(number=data["number"], **found)

    def begin(self, data):
        return {"answered": False}

    def read(self, data):
        return {"cells": self.book}

    def add(self, data):
        cell = dict(cell=f"id-{len(self.book)}", kind=data["kind"], source=data["source"])
        self.book.append({**cell, "own": True, "count": 0, "outputs": []})
        return {"cell": cell["cell"]}

    def change(self, data):
        next(x for x in self.book if x["cell"] == data["cell"])["source"] = data["source"]
        return {}

    def run(self, data):
        cell = next(x for x in self.book if x["cell"] == data["cell"])
        value = eval(cell["source"], {}, {})
        cell["count"] = 1
        cell["outputs"] = [dict(output_type="execute_result", data={"text/plain": repr(value)})]
        return {"ok": True, "outputs": cell["outputs"]}

    def confirm(self, data):
        return {"yes": "2" not in self.book[-1]["source"]}

    def pictures(self, data):
        return {"pictures": ["iVBORw0K\nGgo="]}


@pytest.fixture
def page(person, monkeypatch):
    """A page that has the extension, for the session of `person`."""
    import comm

    made = Page(person.shell)
    monkeypatch.setattr(comm, "create_comm", lambda target_name, data: made)
    monkeypatch.setattr(type(person.shell), "kernel", SimpleNamespace(), raising=False)
    person.session.connect()
    made.tell(hello=True)
    return made


def ask(page, *steps, **options):
    page.closed.clear()
    page.tell(ask=json.dumps(steps), options=options)
    assert page.closed.wait(60)
    return page.end()


def test_a_question_from_the_bar(page, person, agent):
    page.book.append(dict(cell="mine", kind="code", source="a = 1", own=False, count=1, outputs=[]))
    end = ask(
        page,
        ["add_cell", {"code": "20 + 1"}],
        ["change_cell", {"cell": "c2", "code": "20 + 2"}],
        ["add_text", {"text": "# A heading"}],
        ["read_cells", {}],
        ["read_cells", {"cells": ["c2"], "pictures": True}],
        ["answer", "It is 22."],
    )
    assert end["answer"] == "**Claude answers:**\n\nIt is 22." and not end["error"]
    got = agent.got()
    assert "21" in got["results"][0] and "22" in got["results"][1]
    assert "a = 1" in got["results"][3] and "a = 1" in got["text"]
    assert got["kinds"][4] == ["text", "image"]
    begin = next(x for x in page.heard if x["do"] == "begin")
    assert begin["text"].startswith("**You ask:**") and begin["page"] == "tab-1"
    welcome = next(x for x in page.heard if x["do"] == "welcome")
    assert len(welcome["examples"]) == 3 and "Claude" in welcome["agents"].values()
    assert [x for x in page.heard if x["do"] == "status" and "Claude is at work" in x["text"]]


def test_the_answers_of_the_page(page, person, agent):
    error = {"output_type": "error", "ename": "NameError", "evalue": "a", "traceback": []}
    step = ["add_cell", {"code": "1"}]
    page.answers["run"] = {"ok": False, "outputs": [error]}
    ask(page, step, ["answer", ""])
    assert "failed" in agent.got()["results"][0]
    page.answers["run"] = {"ok": False, "outputs": []}
    ask(page, step, ["answer", ""])
    assert "not run" in agent.got()["results"][0]
    page.answers["run"] = {"ok": False, "outputs": [{**error, "ename": "KeyboardInterrupt"}]}
    assert ask(page, step, ["answer", "never"])["error"] == "stopped by you"
    page.answers["run"] = {"error": "this cell was deleted"}
    assert ask(page, step, ["answer", "never"])["error"].endswith("this cell was deleted")
    del page.answers["run"]

    ask(page, step, ["add_cell", {"code": "2"}], ["answer", ""], confirm=True)
    assert "done" in agent.got()["results"][0] and "does not allow" in agent.got()["results"][1]
    page.answers["read"] = {"error": "the page is broken"}
    assert ask(page, ["answer", "never"])["error"] == "the page is broken"
    assert ask(page, ["answer", "never"], cells=0)["error"] == "the limits must be positive"


def test_a_page_that_is_gone(page, person, agent, monkeypatch):
    def given_up(self, *words, seconds=30, **what):
        return self.pages.ask(self.page, *words, self.closed, 1, **what)

    monkeypatch.setattr(
        front.Live, "_ask", lambda self, do, seconds=30, **what: given_up(self, do, **what)
    )
    page.answers["add"] = lambda data: None  # no answer
    end = ask(page, ["add_cell", {"code": "1"}], ["answer", "never"])
    assert "does not answer. Was it closed?" in end["error"] and not end["answer"]


def test_stop_from_the_bar(page, person, agent):
    waits = threading.Event()
    page.answers["run"] = lambda data: waits.set()  # it runs, and does not end
    page.closed.clear()
    page.tell(ask=json.dumps([["add_cell", {"code": "1"}], ["answer", "never"]]), options={})
    assert waits.wait(60)
    person.session.running = "a cell of the person"  # which is not interrupted
    page.tell(stop=True)
    assert page.closed.wait(20) and page.end()["error"] == "stopped by you"
    assert [x for x in page.heard if x["do"] == "give_up"]
    page.tell(stop=True)  # twice does no harm


def test_a_question_in_a_cell_on_this_page(page, person, agent, monkeypatch):
    parent = {"header": {"session": "tab-1"}, "metadata": {"cellId": "the-cell"}}
    monkeypatch.setattr(type(person.shell), "get_parent", lambda self: parent, raising=False)
    page.closed.clear()
    shown = person.ask(["add_cell", {"code": "3 * 4"}], ["answer", "It is {0}"])
    assert "with your rights" in shown and "3 * 4" not in shown  # it is a cell of its own
    assert page.closed.wait(60) and "12" in page.end()["answer"]
    assert [x["cell"] for x in page.heard if x["do"] == "begin"] == ["the-cell"]

    page.answers["begin"] = {"answered": True}
    page.closed.clear()
    person.ask(["answer", "never"])
    assert page.closed.wait(60) and "--again" in page.end()["error"]
    page.closed.clear()
    person.ask(["answer", "once more"], line="--again")
    assert page.closed.wait(60) and "once more" in page.end()["answer"]
    # another page of the same notebook does not have the extension
    parent["header"]["session"] = "tab-2"
    assert "3 * 4" in person.ask(["add_cell", {"code": "3 * 4"}], ["answer", "done"])


def test_only_the_cell_of_the_agent_is_interrupted(page, person, monkeypatch):
    interrupts = []
    monkeypatch.setattr(front, "interrupt_kernel", lambda: interrupts.append(1))
    session = person.session
    live = front.Live(session.pages, "tab-1", "Claude", lambda: session.running)
    for running, count in {"its cell": 1, "another": 1, "": 2}.items():
        session._begins(SimpleNamespace(cell_id=running))
        live.interrupt(Cell("its cell", "code", ""))
        assert len(interrupts) == count
    person.run("1")  # IPython calls it, too
    assert session.running == ""


def test_the_bars_go_away_with_the_extension(page, person):
    person.session.close()
    assert page.heard[-1] == {"do": "closed"} and person.session.pages is None


def test_there_is_no_bar_in_vs_code(person, monkeypatch):
    monkeypatch.setattr(type(person.shell), "kernel", SimpleNamespace(), raising=False)
    person.shell.user_ns["__vsc_ipynb_file__"] = "a.ipynb"
    person.session.connect()
    assert person.session.pages is None


def test_the_extension_for_another_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JUPYTER_DATA_DIR", str(tmp_path / "own"))
    command.main(["install"])
    command.main(["install", "--folder", str(tmp_path / "given")])
    for name in ("own", "given"):
        place = tmp_path / name / "labextensions" / "@scalerqec" / "notebook"
        settings = json.loads((place / "package.json").read_text("utf-8"))
        assert (place / settings["jupyterlab"]["_build"]["load"]).is_file()
        assert str(place) in capsys.readouterr().out or name == "given"
    monkeypatch.setattr(sys, "argv", ["scalerqec.notebook"])
    with pytest.raises(SystemExit):
        command.main()


def test_all_parts_have_the_same_protocol():
    """The names of what the kernel asks a page for are those that the extension has."""
    import re
    from pathlib import Path

    here = Path(notebook.__file__).parent
    asked = set(
        re.findall(
            r'(?:_ask|send)\((?:self\.page, |page, )?"(\w+)"',
            (here / "front.py").read_text("utf-8"),
        )
    )
    asked |= set(re.findall(r'page,\s*"(\w+)"', (here / "__init__.py").read_text("utf-8")))
    page = (here / "lab" / "static" / "remoteEntry.js").read_text("utf-8")
    assert asked == set(re.findall(r"^    (?:async )?do_(\w+)\(", page, re.MULTILINE))
