"""The parts alone: what a cell may do, the programs of the agents and their messages, the way from
one process to the other, and its tools.
"""

import http.client
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from mcp import Client

import scalerqec
from scalerqec import notebook
from scalerqec.notebook import agents, bridge, link, work
from scalerqec.notebook.cells import RUNNING, Cell, overview, plain, risks, shorten, text_of
from scalerqec.notebook.inline import Inline, _Copy, _Job

WINDOWS = os.name == "nt"


# What one can ask


@pytest.mark.examples
def test_the_examples_take_less_than_a_minute():
    from scalerqec import Program, SD6NoiseModel, SI1000NoiseModel, codes, compare, diagnose

    def pair(surgery):
        program = Program()
        a, b = program.block(codes.surface_code(3)), program.block(codes.surface_code(3))
        if surgery:
            program.surgery("ZZ", a, b, rounds=3)
        else:
            program.idle(3)
        program.idle(1)
        return program

    def rate():
        circuit = codes.surface_code(3).memory(3, common_readout=True)
        return diagnose(circuit, noise=SI1000NoiseModel(0.002), seconds=15)

    def sizes():
        both = {f"d = {d}": codes.surface_code(d).memory(d) for d in (3, 5)}
        return compare(both, noise=SD6NoiseModel(0.002), per={"d = 3": 3, "d = 5": 5}, seconds=20)

    def surgery():
        both = {"surgery": pair(True), "waiting": pair(False)}
        return compare(both, noise=SD6NoiseModel(0.001), seconds=20)

    assert len(notebook.EXAMPLES) == 3
    for answer in (rate, sizes, surgery):
        begin = time.monotonic()
        assert str(answer())
        assert time.monotonic() - begin < 50, answer


def test_the_extension_has_the_version_of_the_package():
    package = json.loads((Path(notebook.__file__).parent / "lab/package.json").read_text("utf-8"))
    project = Path(__file__).parents[2] / "pyproject.toml"
    assert f'version = "{package["version"]}"' in project.read_text("utf-8")


# What a cell does


@pytest.mark.parametrize(
    ("code", "reason"),
    {
        "import subprocess as s": "starts other programs",
        "from subprocess import run": "starts other programs",
        "import os; os.system('ls')": "starts other programs",
        "import os; os.execv('a', [])": "starts other programs",
        "from os import remove": "deletes or renames files",
        "import urllib.request": "uses the network",
        "import shutil": "copies, moves or deletes files",
        "import os; os.remove('a')": "deletes or renames files",
        "path.unlink()": "deletes or renames files",
        "path.write_text('a')": "writes a file",
        "open('a', 'w')": "writes a file",
        "open('a', mode=how)": "writes a file",
        "eval('1')": "runs code from a text",
        "import os; os.environ['A']": "reads environment variables",
        "import importlib": "loads other code",
        "get_ipython().run_line_magic('pip', 'install a')": "installs something",
        "get_ipython().run_line_magic('cd', 'a')": "uses the magic cd",
        "get_ipython().run_cell_magic('bash', '', 'ls')": "uses the magic bash",
        "get_ipython().system('ls')": "starts other programs",
    }.items(),
)
def test_what_the_person_is_asked_about(code, reason):
    assert risks(code) == [reason]


@pytest.mark.parametrize(
    "code",
    [
        "from scalerqec import diagnose\nwhy = diagnose(circuit, p=0.001)\nwhy",
        "import matplotlib.pyplot as plt\nplt.plot([1])\nplt.show()",
        "names = [1, 2]; names.remove(1); table.rename(columns={})",
        "import re; re.compile('a'); model.eval(); open('a'); open('a', 'rb')",
        "get_ipython().run_line_magic('matplotlib', 'inline')",
        "get_ipython().run_cell_magic('time', '', 'x = 1')",
        "numbers[0](1); from . import a",
        "this is no Python",
        "remove(x)",
    ],
)
def test_what_it_is_not_asked_about(code):
    assert risks(code) == []


def test_magics_are_read_as_python(person):
    transform = person.shell.input_transformer_manager.transform_cell
    assert risks("!ls", transform) == ["starts other programs"]
    assert risks("%pip install a", transform) == ["installs something"]
    assert risks("%matplotlib inline\nx = 1", transform) == []


def test_texts_for_the_agent():
    assert plain("\x1b[31mred\x1b[0m\r\nprogress 1\rprogress 2\r\n") == "red\nprogress 2\n"
    assert shorten("a\n" * 1000, 100).startswith("a\na\n") and "left out" in shorten("a" * 99, 50)
    error = {"output_type": "error", "ename": "KeyError", "evalue": "'a'", "traceback": ["line"]}
    assert text_of([error]) == "line\nKeyError: 'a'"
    assert text_of([{"output_type": "display_data", "data": {}}]) == ""
    cells = [Cell(str(n), "code", "x" * 300, name=f"c{n}") for n in range(20)]
    assert "[c19, code" in overview(cells, 1000) and "[17 cells before these]" in overview(
        cells, 1000
    )


def test_a_stream_keeps_its_beginning_and_its_end():
    class Stream:
        encoding, written = "utf-8", 0

        def write(self, text):
            self.written += len(text)

    outputs = []
    copy = _Copy(Stream(), "stdout", outputs)
    copy.writelines(f"{n}\n" for n in range(100_000))
    kept = "".join(outputs[0]["text"])
    assert copy.encoding == "utf-8" and copy.written == 588_890 and len(kept) <= 200_100
    assert kept.startswith("0\n1\n") and kept.endswith("99999\n") and kept.count("left out") == 1


# The programs


def test_which_agent(tmp_path, monkeypatch):
    end = ".exe" if WINDOWS else ""
    home, path = tmp_path / "home", tmp_path / "path"
    path.mkdir()
    monkeypatch.setattr(agents.Path, "home", lambda: home)
    monkeypatch.setenv("PATH", str(path))
    monkeypatch.delenv("SCALERQEC_AGENT", raising=False)

    def install(place):
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_text("")
        place.chmod(0o755)
        return str(place)

    for which, missing in (("", "neither Claude Code nor Codex"), ("codex", "no command `codex`")):
        with pytest.raises(agents.NoAgent, match=f"{missing}.*Install one and log in"):
            agents.find(which)
    # the extension for VS Code, the newest of them; then the installer; then the path
    for version in ("2.1.99", "2.1.100"):
        folder = home / f".vscode/extensions/anthropic.claude-code-{version}-x64"
        newest = install(folder / "resources" / "native-binary" / f"claude{end}")
    assert agents.find().program == newest
    installed = install(home / ".local" / "bin" / f"claude{end}")
    assert agents.find("claude").program == installed
    codex = install(path / f"codex{end}")
    assert agents.find("Codex").program.lower() == codex.lower()
    assert agents.installed() == {"claude": "Claude", "codex": "Codex"}
    monkeypatch.setenv("SCALERQEC_AGENT", "codex")
    assert list(agents.installed()) == ["codex", "claude"]
    assert isinstance(agents.find(), agents.Codex) and isinstance(
        agents.find(installed), agents.Claude
    )
    assert type(agents.find("mine {config}")) is agents.Agent
    with pytest.raises(agents.NoAgent, match="there is no file"):
        agents.find(str(tmp_path / f"claude{end}"))
    with pytest.raises(agents.NoAgent, match="unknown agent 'gemini'"):
        agents.find("gemini")


def news(agent, *messages):
    return [tuple(x) for message in messages for x in agent.read(message)]


def test_the_messages_of_claude():
    """Shortened from real ones of version 2.1.358."""
    claude = agents.Claude("claude")
    init = {"type": "system", "subtype": "init", "session_id": "1f", "mcp_servers": []}
    failed = {"name": "notebook", "status": "failed", "source": "dynamic"}
    words = "Not logged in · Please run /login"
    part = {"type": "text", "text": words}
    assert news(
        claude,
        init,
        {"type": "assistant", "message": {"content": [part]}, "error": "authentication_failed"},
        {
            "type": "result",
            "subtype": "success",
            "is_error": True,
            "result": words,
            "total_cost_usd": 0,
        },
    ) == [("conversation", "1f"), ("error", words)]
    assert news(claude, {**init, "mcp_servers": [failed]})[1][0] == "broken"
    assert news(claude, {"type": "result", "subtype": "error_max_turns"}) == [
        ("error", "error_max_turns")
    ]
    assert "Open a terminal, start `claude`, log in" in claude.explain(words)
    assert "too old" in claude.explain("error: unknown option '--restricted'")
    assert claude.explain("something else") == "something else"


def test_the_messages_of_codex():
    """After its source, codex-rs/exec/src/exec_events.rs."""
    codex = agents.Codex("codex")
    call = {"id": "item_0", "type": "mcp_tool_call", "server": "notebook", "tool": "add_cell"}
    text = {"id": "item_1", "type": "agent_message", "text": "Done."}
    assert news(
        codex,
        {"type": "thread.started", "thread_id": "0199"},
        {"type": "turn.started"},
        {"type": "item.started", "item": call},
        {"type": "error", "message": "Reconnecting... 1/5"},
        {"type": "item.completed", "item": text},
        {"type": "turn.completed", "usage": {"input_tokens": 1}},
        {"type": "turn.failed", "error": {"message": "unexpected status 401 Unauthorized"}},
    ) == [
        ("conversation", "0199"),
        ("does", "add_cell"),
        ("error", "Reconnecting... 1/5"),
        ("says", "Done."),
        ("answer", "Done."),
        ("error", "unexpected status 401 Unauthorized"),
    ]
    assert "codex login" in codex.explain("unexpected status 401 Unauthorized")
    assert "too old" in codex.explain("error: unexpected argument '--ignore-rules' found")
    assert codex.explain("something else") == "something else"


def test_the_values_for_codex_are_toml():
    tomllib = pytest.importorskip("tomllib")
    for value in (True, 60, r"C:\Program Files\python.exe", "it's", ["-P", "a b"]):
        assert tomllib.loads(f"x = {agents._toml(value)}") == {"x": value}


def test_what_the_work_makes_of_messages():
    shown = []
    book = SimpleNamespace(show=shown.append, close=lambda *end: shown.append(end))
    here = work.Work(agents.Claude("claude"), book, work.Limits(), notebook.cells.Names())
    here._hear(agents.News("does", "add_cell"))
    assert "Claude is at work: using add_cell · 0 cells" in shown[-1]
    here._hear(agents.News("error", "Reconnecting"))
    here._hear(agents.News("answer", "Done."))
    assert (here.answer, here.error) == ("Done.", "")
    here.current = Cell("a", "code", "1", state=RUNNING)
    book.interrupt = lambda cell: shown.append("interrupt")
    here._interrupt()
    assert shown.pop() == "interrupt" and here.current.excused
    here.ended.set()
    here._interrupt()  # too late: it would hit something else
    assert shown[-1] != "interrupt"
    here.ended.clear()
    here.current = None
    here.begin -= 125
    assert (
        "2 min 5 s" in here.status() and here.tool("fly", {})["error"] == "there is no tool 'fly'"
    )
    assert "unexpected keyword" in here.tool("add_text", {"color": "red"})["error"]
    here._hear(agents.News("broken", "the tools did not start"))
    here._hear(agents.News("answer", "I have no tools"))
    assert shown[-1][:2] == ("", "the tools did not start")
    assert here.tool("add_text", {"text": "a"}) == {"error": "this question has ended"}


def test_a_book_that_fails():
    """For example because the front end is gone."""
    closed = []

    def run(cell):
        raise ConnectionError("the page is closed")

    book = SimpleNamespace(
        add=lambda kind, source: Cell("1", kind, source),
        run=run,
        show=lambda status: None,
        close=lambda *end: closed.append(end),
    )
    here = work.Work(agents.Claude("claude"), book, work.Limits(), notebook.cells.Names())
    assert "c1: stopped" in here.add_cell("1 + 1")
    assert closed[0][1] == "the page is closed"


def test_the_loop_of_the_main_thread(person):
    """An interrupt stops what it is for, and nothing else."""
    person.shell.user_ns["__vsc_ipynb_file__"] = "a.ipynb"
    book = Inline(person.shell)
    ended, before = [], signal.getsignal(signal.SIGINT)
    one, two, three = (Cell(name, "code", "") for name in "123")

    def stop():
        ended.append(True)
        book.close("", "stopped", "")

    three.excused = True
    jobs = [
        _Job(lambda: book.interrupt(one), one),  # ours, for this cell
        _Job(lambda: book.interrupt(one) or "goes on", two),  # and too late
        _Job(lambda: "never", three),  # and before it begins
        _Job(lambda: 1 / 0),
        _Job(lambda: signal.raise_signal(signal.SIGINT)),  # by the person
    ]
    for job in jobs:
        book.jobs.put(job)
    book.loop(SimpleNamespace(stop=stop, agent=agents.Claude("")))
    assert ended == [True] and all(job.done.is_set() for job in jobs)
    kinds = [type(job.error) for job in jobs]
    nothing = type(None)
    assert kinds == [KeyboardInterrupt, nothing, KeyboardInterrupt, ZeroDivisionError, kinds[0]]
    assert jobs[1].result == "goes on" and jobs[2].result is None and "stopped" in person.shown[-1]
    assert signal.getsignal(signal.SIGINT) == before
    with pytest.raises(ConnectionError, match="has ended"):  # nobody is there to do it
        book.run(Cell("1", "code", "1"))


def test_the_code_for_new_cells(person):
    written = []
    shell = SimpleNamespace(
        kernel=True,
        user_ns={},
        payload_manager=SimpleNamespace(write_payload=lambda x, single: written.append(x["text"])),
    )
    book = Inline(shell)
    for n, state in enumerate(("done", "failed", "done")):
        book.own.append(Cell(str(n), "code", f"x = {n}", state=state))
    book._leave_cells()
    assert written == ["x = 0\n\nx = 2"]
    shell.user_ns["__vsc_ipynb_file__"] = "a.ipynb"
    book._leave_cells()
    assert written[1:] == ["x = 2", "x = 0"]


# From one process to the other


@pytest.fixture
def opened():
    calls = []

    def answer(tool, arguments):
        calls.append((tool, arguments))
        if tool == "break":
            raise RuntimeError("it is broken")
        return arguments

    made = link.Link(answer)
    yield SimpleNamespace(link=made, calls=calls, port=made.server.server_port)
    made.close()


def test_only_who_has_the_token_is_heard(opened):
    address = opened.link.address
    assert link.ask(address, "echo", {"text": "ä"}) == {"text": "ä"}
    assert link.ask(address, "break", {}) == {"error": "RuntimeError: it is broken"}
    before = len(opened.calls)
    for wrong in (f"{opened.port} wrong", f"{opened.port} ", f"{address}x"):
        with pytest.raises(ConnectionError, match="does not listen any more"):
            link.ask(wrong, "echo", {})
    opened.link.renew()  # the next question
    with pytest.raises(ConnectionError):
        link.ask(address, "echo", {})
    assert len(opened.calls) == before
    assert opened.link.server.server_address[0] == "127.0.0.1"


def test_only_requests_are_answered(opened):
    good = {"Authorization": f"Bearer {opened.link.token}"}

    def status(method="POST", body="", headers=good):
        connection = http.client.HTTPConnection("127.0.0.1", opened.port, timeout=10)
        connection.request(method, "/", body, headers)
        found = connection.getresponse().status
        connection.close()
        return found

    assert status(body='{"tool": "echo", "arguments": {}}') == 200
    assert status("GET") == 501 and status(headers={}) == 403  # a page in a browser has no token
    for body in ("", "no json", "[]", '{"tool": "echo"}', '{"tool": "echo", "arguments": 3}'):
        assert status(body=body) == 400, body
    assert status(headers={**good, "Content-Length": str(link.LARGEST + 1)}) == 400
    assert len(opened.calls) == 1


def test_a_kernel_that_is_gone(opened):
    opened.link.close()
    with pytest.raises(ConnectionError, match="the notebook does not answer"):
        link.ask(f"{opened.port} x", "echo", {}, timeout=5)
    if WINDOWS:  # nobody else can take the port while the kernel has it
        other = link.Link(lambda tool, arguments: {})
        with socket.socket() as second, pytest.raises(OSError):
            second.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            second.bind(("127.0.0.1", other.server.server_port))
        other.close()


def test_the_tools_of_the_server(monkeypatch):
    asked = []

    def answer(tool, arguments):
        asked.append((tool, arguments))
        if tool == "interrupt":
            return {"error": "no cell is running"}
        return {"text": tool, "pictures": ["iVBORw0KGgo="] if tool == "read_cells" else []}

    made = link.Link(answer)
    monkeypatch.setenv(link.VARIABLE, made.address)
    calls = {
        "read_cells": {"cells": ["c1"], "pictures": True},
        "add_cell": {"code": "1"},
        "change_cell": {"cell": "c1", "code": "2"},
        "add_text": {"text": "a"},
        "wait_for_cell": {"seconds": 3},
        "interrupt": {},
        "guide": {"topic": "design"},
    }

    async def talk():
        async with Client(bridge.server()) as client:
            tools = (await client.list_tools()).tools
            found = {name: await client.call_tool(name, words) for name, words in calls.items()}
            made.close()
            return tools, found, await client.call_tool("add_cell", {"code": "1"})

    tools, found, late = anyio.run(talk)
    assert asked == list(calls.items()) and {tool.name for tool in tools} == {*calls}
    assert all(tool.description and tool.title for tool in tools)
    assert [part.type for part in found["read_cells"].content] == ["text", "image"]
    assert (
        found["interrupt"].is_error and "no cell is running" in found["interrupt"].content[0].text
    )
    assert late.is_error and "does not answer" in late.content[0].text


def test_the_server_needs_a_notebook(tmp_path):
    import subprocess

    words = [sys.executable, *agents.SERVER["args"]]
    run = {name: value for name, value in os.environ.items() if name != link.VARIABLE}
    run["PYTHONPATH"] = work._path()
    # a file with the name of a module in the folder of the agent is not loaded
    (tmp_path / "json.py").write_text("raise SystemExit('the wrong module')")
    ended = subprocess.run(words, capture_output=True, text=True, env=run, cwd=tmp_path)
    assert ended.returncode == 1 and "see %ask" in ended.stderr


# The rest of the package


def test_the_path_for_the_other_process(monkeypatch):
    home = work._path().split(os.pathsep)[0]
    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert work._path() == home
    monkeypatch.setenv("PYTHONPATH", "a")
    assert work._path() == f"{home}{os.pathsep}a"
    monkeypatch.setenv("PYTHONPATH", f"a{os.pathsep}{home}")
    assert work._path() == f"a{os.pathsep}{home}"


def test_the_options():
    assert notebook.parsed("--cells 3 --minutes=2.5 --no-confirm --new Why? --not an option") == (
        {"cells": 3, "minutes": 2.5, "confirm": False, "new": True},
        "Why? --not an option",
    )
    assert notebook.parsed("""--agent "C:/a b/claude" --model 'x'""")[0] == {
        "agent": "C:/a b/claude",
        "model": "x",
    }


def test_the_functions_of_the_package(person, agent, monkeypatch):
    notebook.ask(json.dumps([["answer", "as a function"]]), new=True, cells=3)
    assert person.shown[-1] == "as a function" and person.session.limits.cells == 3
    folder = person.session.folder.name
    scalerqec.unload_ipython_extension(person.shell)
    assert not os.path.exists(folder) and "ask" not in person.shell.magics_manager.magics["line"]
    scalerqec.load_ipython_extension(person.shell)
    assert "ask" in person.shell.magics_manager.magics["cell"]
    monkeypatch.setattr("IPython.get_ipython", lambda: None)
    with pytest.raises(ValueError, match="in a notebook or in IPython"):
        notebook.ask("hello")
