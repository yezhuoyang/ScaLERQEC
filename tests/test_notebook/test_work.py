"""The agent works inside a cell of IPython, in this process: the tools, the errors, the limits."""

import signal
import sys
import threading
import time

import pytest

from scalerqec.notebook import agents, inline, work

STOP = {"code": "started.set()\nwhile True: time.sleep(0.01)"}


@pytest.fixture
def started(person):
    """An event for the cells: a test can wait until one of them runs."""
    event = threading.Event()
    person.shell.user_ns.update(started=event, time=time)
    return event


def at(event, what):
    """Does something in another thread as soon as the event is set."""

    def wait():
        if event.wait(30):
            what()

    thread = threading.Thread(target=wait, daemon=True)
    thread.start()
    return thread


def test_the_agent_writes_cells_and_answers(person, agent):
    person.run("before = 20")
    shown = person.ask(
        ["say", "I look at it."],
        ["add_cell", {"code": "x = before + 1\nx"}],
        ["add_cell", {"code": "print(2 * x)"}],
        ["answer", "The answer is in the cells: {1}"],
    )
    assert person.shell.user_ns["x"] == 21
    assert "x = before + 1" in shown and "print(2 * x)" in shown and "2 cells" in shown
    assert "with your rights" in shown and "about $0.01" in shown
    got = agent.got()
    assert "21" in got["results"][0] and "42" in got["results"][1] and "42" in shown
    assert "before = 20" in got["text"] and "ScaLERQEC" in got["instructions"]
    # it starts in an empty folder, and finds nothing of a session around the kernel
    assert set(got["files"]) == {"mcp.json", "instructions.md"}
    assert "CLAUDECODE" not in got["variables"]


def test_the_next_question_continues_the_conversation(person, agent):
    person.ask(["answer", "one"])
    assert "--resume" not in agent.got()["words"]
    shown = person.ask(["answer", "two"], line="--model small")
    words = agent.got()["words"]
    assert words[words.index("--resume") + 1].startswith("conversation-")
    assert words[words.index("--model") + 1] == "small" and "with your rights" not in shown
    person.ask(["answer", "three"], line="--new")
    assert "--resume" not in agent.got()["words"] and "small" in agent.got()["words"]


def test_it_repairs_its_own_cells_only(person, agent):
    person.run("mine = 1")
    shown = person.ask(
        ["add_cell", {"code": "1 / 0"}],
        ["change_cell", {"cell": "c3", "code": "1 / 2"}],
        ["change_cell", {"cell": "c2", "code": "mine = 2"}],
        ["add_cell", {"code": "1 +"}],
        ["read_cells", {}],
        ["read_cells", {"cells": ["c2", "c3"]}],
        ["read_cells", {"cells": ["c99"]}],
        ["answer", "done"],
    )
    failed, repaired, refused, wrong, everything, two, missing = agent.got()["results"]
    assert "c3: failed" in failed and "ZeroDivisionError" in failed and "0.5" in repaired
    assert "c2 is not one of your code cells (c3)" in refused and "SyntaxError" in wrong
    assert person.shell.user_ns["mine"] == 1
    assert "mine = 1" in everything and "of the person" in everything and "yours" in everything
    assert "mine = 1" in two and "1 / 2" in two and "there is no cell c99" in missing
    assert [x[-1] == "error" for x in agent.got()["kinds"]] == [0, 0, 1, 0, 0, 0, 1]
    assert shown.endswith("done")


def test_what_the_agent_sees_of_the_outputs(person, agent):
    code = """
        import sys, matplotlib.pyplot as plt
        from IPython.display import display, HTML
        class Page:
            def _repr_html_(self): return "<b>" + "long " * 10**6
            def __repr__(self): return "short"
        figure = plt.figure(figsize=(1, 1)); figure.gca().plot([1, 2])
        place = display("first", display_id=True); place.update("second")
        _ = display(figure), display(HTML("<i>x</i>"), exclude=["text/plain"])
        print("words", file=sys.stderr)
        Page()"""
    from IPython.core.pylabtools import select_figure_formats

    select_figure_formats(person.shell, {"png"})
    person.ask(
        ["add_cell", {"code": "\n".join(line[8:] for line in code.splitlines())}],
        ["read_cells", {"cells": ["c2"], "pictures": True}],
        ["add_cell", {"code": "for i in range(60_000): print(i)"}],
        ["add_text", {"text": "# A heading"}],
        ["guide", {}],
        ["guide", {"topic": "nothing"}],
        ["answer", "done"],
    )
    got = agent.got()
    output, picture, long, text, guide, wrong = got["results"]
    assert "second" in output and "first" not in output and "[picture 1" in output
    assert "words" in output and "short" in output and "long" not in output
    assert output.count("interactive page") == 2 and "The person sees the pictures" in output
    assert "[picture 1" in picture and got["kinds"][1] == ["text", "image"]
    assert len(long) < 7000 and "59999" in long and "\n5\n" in long and "left out" in long
    assert text == "c4 is written." and "# A heading" in person.shown
    assert "logical_error_rate" in guide and got["kinds"][5][-1] == "error" and "topic" in wrong


def test_the_person_is_asked_before_a_cell_with_consequences(person, agent, monkeypatch):
    asked, answers = [], iter(["y", "no", EOFError()])

    def answer(text=""):
        asked.append(text)
        found = next(answers)
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr("builtins.input", answer)
    steps = [["add_cell", {"code": f"import subprocess; n = {n}"}] for n in (1, 2, 3)]
    shown = person.ask(*steps, ["add_cell", {"code": "n"}], ["answer", "done"])
    assert person.shell.user_ns["n"] == 1 and "n = 2" in shown
    assert asked == ["This cell starts other programs. Run it? [y/n] "] * 3
    results = agent.got()["results"]
    assert (
        "done" in results[0] and "does not allow" in results[1] and "does not allow" in results[2]
    )

    answers = iter(["yes", "n"])
    person.ask(
        ["add_cell", {"code": "n = 4"}],
        ["add_cell", {"code": "n = 5"}],
        ["answer", "done"],
        line="--confirm",
    )
    assert person.shell.user_ns["n"] == 4 and asked[3:] == ["Run it? [y/n] "] * 2
    person.ask(["add_cell", {"code": "n = 6"}], ["answer", "done"], line="--no-confirm")
    assert person.shell.user_ns["n"] == 6 and len(asked) == 5

    def stop(text):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", stop)
    shown = person.ask(["add_cell", {"code": "n = 7"}], ["answer", "never"], line="--confirm")
    assert "stopped by you" in shown and person.shell.user_ns["n"] == 6


def test_the_limits(person, agent, started):
    steps = [["add_cell", {"code": f"n = {n}"}] for n in range(3)]
    person.ask(*steps, ["answer", "done"], line="--cells 2")
    first, _, third = agent.got()["results"]
    assert "(1 more cells" in first and "limit of 2 cells" in third
    assert person.shell.user_ns["n"] == 1

    def later(seconds):
        now = person.session.work
        now.begin -= 60 * now.limits.minutes + seconds

    at(started, lambda: later(1))
    shown = person.ask(
        ["add_cell", STOP], ["add_cell", {"code": "n = 7"}], ["answer", "too late: {0}"]
    )
    stopped, refused = agent.got()["results"]
    assert ": stopped after" in stopped and "time for this question is over" in refused
    assert person.shell.user_ns["n"] == 1 and "too late" in shown

    started.clear()
    at(started, lambda: later(work.GRACE + 1))
    shown = person.ask(["add_cell", {"code": "started.set()"}], ["sleep", 60], ["answer", "never"])
    assert "limit of 20 minutes" in shown and "never" not in shown


def test_long_cells(person, agent, monkeypatch, started):
    monkeypatch.setattr(work, "WAIT", 0.5)
    person.ask(
        ["wait_for_cell", {}],
        ["interrupt", {}],
        ["add_cell", {"code": "time.sleep(2)\n'slow'"}],
        ["add_cell", {"code": "n = 1"}],
        ["wait_for_cell", {"seconds": 20}],
        ["add_cell", STOP],
        ["interrupt", {}],
        ["add_cell", {"code": "'the kernel is free'"}],
        ["answer", "done"],
    )
    nothing, neither, slow, refused, ended, runs, stopped, free = agent.got()["results"]
    assert "no cell is running" in nothing and "no cell is running" in neither
    assert "c2: running. Call wait_for_cell" in slow and "c2 running: call wait" in refused
    assert "slow" in ended and "running" in runs and "stopped" in stopped and "free" in free
    assert "n" not in person.shell.user_ns


def test_the_person_stops_it(person, agent, started):
    pressed = []

    def press():
        pressed.append(time.monotonic())
        work.interrupt_kernel()

    at(started, press)
    shown = person.ask(["add_cell", STOP], ["answer", "never"])
    assert time.monotonic() - pressed[0] < 10
    assert "stopped by you" in shown and "never" not in shown
    process = person.session.work.process
    assert process.wait(10) != 0
    # and while the agent thinks
    asks = threading.Timer(4, work.interrupt_kernel)
    asks.start()
    shown = person.ask(["sleep", 60], ["answer", "never"])
    assert "stopped by you" in shown and "never" not in shown
    # the next question works
    assert person.ask(["answer", "again"]).endswith("again")


@pytest.mark.skipif(sys.platform == "win32", reason="no signal ends a wait there")
def test_a_signal_when_the_wait_for_a_job_runs_out(person):
    """The time that is left is negative then, and SimpleQueue takes this for no limit."""
    book = inline.Inline(person.shell)
    before = signal.signal(signal.SIGUSR1, lambda *_: time.sleep(0.2))
    main = threading.main_thread().ident
    kick = threading.Timer(0.05, lambda: signal.pthread_kill(main, signal.SIGUSR1))
    kick.start()
    rescue = threading.Timer(10, lambda: book.jobs.put(inline._Job(lambda: None)))
    rescue.start()
    begin = time.monotonic()
    try:
        book._work()
        took = time.monotonic() - begin
    finally:
        rescue.cancel()
        kick.join()  # on a slow machine it comes late, and without our handler it would end Python
        signal.signal(signal.SIGUSR1, before)
    assert took < 5


def test_an_error_of_our_own_ends_the_agent(person, agent, monkeypatch):
    def loop(self, work):
        raise RuntimeError("a mistake")

    monkeypatch.setattr("scalerqec.notebook.inline.Inline.loop", loop)
    with pytest.raises(RuntimeError, match="a mistake"):
        person.ask(["sleep", 60])
    assert person.session.work.process.wait(20) is not None and person.session.work.stopped


def test_only_one_question_at_a_time(person, agent, started):
    seen = []

    def meanwhile():
        with pytest.raises(ValueError, match="still at work") as error:
            person.session.ask("something else")
        seen.append(error)
        person.session.stop()

    at(started, meanwhile)
    assert "stopped by you" in person.ask(["add_cell", STOP], ["answer", "never"]) and seen
    started.clear()
    closes = at(started, person.session.close)
    assert "the kernel ends" in person.ask(["add_cell", STOP], ["answer", "never"])
    closes.join(20)
    assert person.session.link is None and person.ask(["answer", "again"]).endswith("again")


def test_an_agent_that_dies(person, agent):
    shown = person.ask(["add_cell", {"code": "x = 1"}], ["die", 3, "no more strength"])
    assert "ended without an answer: no more strength" in shown
    assert person.shell.user_ns["x"] == 1
    assert "ended without an answer: exit code 0" in person.ask(["say", ""])
    assert "ended without an answer: nonsense" in person.ask(["print", "nonsense"])
    assert "Claude Code is not logged in" in person.ask(["die", 1, "Not logged in. Run /login"])


def test_codex_and_others(person, agent):
    from .conftest import program

    if sys.version_info < (3, 11):
        pytest.skip("needs tomllib")
    codex = program(agent.folder, "codex")
    steps = [["add_cell", {"code": "20 + 1"}], ["answer", "I saw {0}"]]
    shown = person.ask(*steps, line=f'--model small --agent "{codex}"')
    assert "21" in shown and "Codex is at work" in shown and "$" not in shown
    assert "ScaLERQEC" in agent.got()["text"] and "small" in agent.got()["words"]
    assert "21" in person.ask(*steps)
    assert agent.got()["words"][-3] == "resume" and "ScaLERQEC" not in agent.got()["text"]

    fake = agent.path.replace("claude", "other")
    program(agent.folder, "other")
    for places in ("{config}", "{config} {prompt}"):
        shown = person.ask(*steps, line=f"--agent '{fake} {places}'")
        assert shown.endswith("--- end ---") and "21" in shown and "The agent is at work" in shown
    assert "ended without an answer: too weak" in person.ask(["die", 1, "too weak"])


def test_messages_before_the_agent_starts(person, agent, monkeypatch, capsys):
    person.run("%ask")
    assert "Ask your own AI agent" in person.shown[-1] and "%ask --stop" in person.shown[-1]
    person.run("%ask --stop")
    assert person.shown[-1] == "No agent is at work."
    person.run("%ask --cells 5 --minutes 3")
    assert person.shown[-1] == "Set: cells, minutes." and person.session.limits.cells == 5
    for line, message in {
        "--cells x": "--cells needs a number",
        "--cells 0": "limits must be positive",
        "--color red": "unknown option --color",
        "--model": "--model needs a value",
        "--agent nobody": "unknown agent 'nobody'",
    }.items():
        person.run(f"%ask {line}")
        assert message in capsys.readouterr().err, line
    person.session.agent = agents.Claude(str(agent.folder / "nothing"))
    person.run("%ask hello")
    assert "does not start" in capsys.readouterr().err and person.session.work.ended.is_set()
    monkeypatch.setattr("scalerqec.notebook.find_spec", lambda name: None)
    monkeypatch.setattr("sys.version_info", (3, 13, 5, "final", 0))
    person.run("%ask hello")
    assert 'pip install "scalerqec[notebook]"' in capsys.readouterr().err
    monkeypatch.setattr("sys.version_info", (3, 10, 11, "final", 0))
    person.run("%ask hello")
    said = capsys.readouterr().err
    assert (
        "this is Python 3.10, and an agent in a notebook needs 3.11 or newer" in said
        and "pip" not in said
    )
