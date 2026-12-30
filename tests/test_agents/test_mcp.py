"""The MCP server, through a real client: over the standard input and output, and inside one
process.
"""

import json
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp.server", reason="needs the extra mcp", exc_type=ImportError)
anyio = pytest.importorskip("anyio")

from mcp import Client, StdioServerParameters  # noqa: E402

from scalerqec import mcp as own  # noqa: E402
from scalerqec import tasks  # noqa: E402

SMALL = dict(source="surface_code(3)", rounds=3, noise="SD6", p=0.002)
HOME = str(Path(tasks.__file__).parent.parent)
TOOLS = {
    "logical_error_rate",
    "diagnose",
    "report",
    "compare",
    "sweep",
    "threshold",
    "check_circuit",
    "make_circuit",
    "draw_diagram",
    "list_codes",
    "find_proved",
    "wait_for",
    "guide",
}


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """The state of a new server, with short waits."""
    monkeypatch.setenv("PYTHONPATH", HOME)
    new = own._Runs(tmp_path / "files", 60)
    monkeypatch.setattr(own, "RUNS", new)
    yield new
    new.stop()


def ask(*questions, server=None):
    """The answers of the server to calls such as ("guide", {"topic": "start"}).

    A call can be a function of the answers before it.
    """

    async def talk():
        found = []
        async with Client(server or own.server()) as client:
            for question in questions:
                name, arguments = question(found) if callable(question) else question
                found.append(await client.call_tool(name, arguments))
        return found

    return anyio.run(talk)


def text(answer):
    return "".join(part.text for part in answer.content)


def test_a_round_trip_over_standard_input_and_output(tmp_path):
    """What a client such as Claude Code does: it starts the command, reads the instructions and the
    tools, and calls some.
    """
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "scalerqec", "serve", "--folder", str(tmp_path / "files"), "--wait", "60"],
        env={**os.environ, "PYTHONPATH": HOME},
        cwd=str(tmp_path),
    )

    async def talk():
        async with Client(server) as client:
            told, tools = client.instructions, (await client.list_tools()).tools
            return (
                told,
                tools,
                [
                    await client.call_tool("logical_error_rate", SMALL),
                    await client.call_tool(
                        "logical_error_rate", {**SMALL, "source": "nowhere.stim"}
                    ),
                    await client.call_tool(
                        "make_circuit", {"source": "surface_code(3)", "rounds": 1}
                    ),
                ],
            )

    told, tools, (good, wrong, circuit) = anyio.run(talk)
    assert "check_circuit" in told and {tool.name for tool in tools} == TOOLS
    assert (
        good.structured_content["ler"] == 0.005713
        and not good.is_error
        and json.loads(text(good)) == good.structured_content
        and "text" not in good.structured_content
    )
    assert wrong.is_error and "there is no file" in text(wrong) and "Traceback" not in text(wrong)
    file = Path(circuit.structured_content["file"])
    assert (
        file.is_absolute()
        and file.parent == tmp_path / "files"
        and file.read_text().startswith("QUBIT_COORDS")
    )


def test_the_tools_explain_themselves(runs):
    async def talk():
        async with Client(own.server()) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool for tool in anyio.run(talk)}
    for name, tool in tools.items():
        assert (
            60 < len(tool.description) < 900 and tool.input_schema["additionalProperties"] is False
        ), name
        assert not [
            key
            for key, x in tool.input_schema["properties"].items()
            if not x.get("description") and "$ref" not in str(x)
        ], name
    assert len(json.dumps([tool.input_schema for tool in tools.values()])) < 40_000
    sections = tools["report"].input_schema["properties"]["section"]["anyOf"][0]["enum"]
    assert {*sections} == {*tasks.SECTIONS} and {
        *tools["logical_error_rate"].input_schema["properties"]["decoder"]["anyOf"][0]["enum"]
    } == {*tasks.DECODERS}
    assert (
        tools["report"].annotations.read_only_hint
        and not tools["diagnose"].annotations.read_only_hint
    )


def test_a_diagnosis_and_its_report(runs):
    summary, part, change, wrong = ask(
        ("diagnose", {**SMALL, "seconds": 4, "page": True}),
        lambda got: (
            "report",
            {"report": got[0].structured_content["report"], "section": "checks", "limit": 2},
        ),
        lambda got: (
            "report",
            {"report": got[0].structured_content["report"], "what_if": {"CX": 0.5}},
        ),
        lambda got: (
            "report",
            {"report": got[0].structured_content["report"], "what_if": {"XY": 1}},
        ),
    )
    found = summary.structured_content
    assert (
        len(text(summary)) < 8000
        and found["findings"]
        and Path(found["report"]).is_absolute()
        and Path(found["page"]).stat().st_size > 50_000
    )
    assert (
        len(part.structured_content["rows"]) == 2
        and change.structured_content["factor"] < 1
        and wrong.is_error
        and "the kinds are CX" in text(wrong)
    )


# A bit in three qubits, prepared again after an error on another one. A decoder reads it from the first
# qubit, and it is written into the last one.
DECIDES = """
LET bad = 1
WHILE bad MAX 9 THEN DISCARD {
    R 0 1 2 3 4 5
    X_ERROR(0.05) 0 1 2 5
    bad = M 5
}
CX 0 3 1 3 1 4 2 4
a, b = M(0.02) 3 4
DETECTOR a
DETECTOR b
seen = M 0
value = DECODE seen
IF value {
    X 5
}
X_ERROR(0.01) 5
M 5
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def test_circuits_that_decide(runs):
    """They are a source like others, and every section of their report can be asked for."""
    rate, summary, both, *parts = ask(
        ("logical_error_rate", {"source": DECIDES, "seconds": 5}),
        ("diagnose", {"source": DECIDES, "seconds": 5}),
        (
            "compare",
            {"variants": [{"source": DECIDES}, {"source": DECIDES.replace("0.01", "0.1")}]}
            | {"seconds": 5},
        ),
        *(
            lambda got, section=section: (
                "report",
                {"report": got[1].structured_content["report"], "section": section},
            )
            for section in tasks.SECTIONS
        ),
    )
    ler, found = rate.structured_content["ler"], summary.structured_content
    assert found["ler"] == pytest.approx(ler, rel=0.3) and both.structured_content["best"]
    totals = {
        x.structured_content["section"]: x.structured_content["total"] for x in parts if x.content
    }
    assert {*totals} == {*tasks.SECTIONS} and not any(x.is_error for x in parts)
    assert {name: n for name, n in totals.items() if n} == found["sections"]
    assert {"lines", "decisions", "ways", "ends", "mistakes"} <= {*found["sections"]}


def test_a_comparison_and_families(runs):
    small, why, sweep, threshold, codes, circuit, check = ask(
        ("compare", {**SMALL, "variants": [{}, {"p": 0.001, "name": "less"}], "seconds": 4}),
        ("compare", {**SMALL, "variants": [{}, {"p": 0.001}], "seconds": 4, "why": True}),
        (
            "sweep",
            {
                "family": "surface_code(d)",
                "sizes": [3, 5],
                "ps": [0.004],
                "noise": "SD6",
                "seconds": 4,
                "target": 1e-6,
            },
        ),
        (
            "threshold",
            {
                "family": "surface_code(d)",
                "sizes": [3, 5],
                "ps": [0.003, 0.004, 0.006],
                "noise": "SD6",
                "shots": 1000,
            },
        ),
        ("list_codes", {"code": "surface_code(3)", "matrices": True}),
        ("make_circuit", {"source": "surface_code(3)", "rounds": 1}),
        ("check_circuit", {**SMALL, "code": "surface_code(3)"}),
    )
    assert small.structured_content["best"] == "less" and "report" not in small.structured_content
    # the same noise at half the strength: there may be nothing to say about the reason
    assert isinstance(why.structured_content["reasons"], list)
    assert len(why.structured_content["budgets"]) == 2
    assert Path(why.structured_content["report"]).exists()
    assert (
        sweep.structured_content["needed"][0]["size"] > 5
        and Path(sweep.structured_content["file"]).exists()
        and threshold.structured_content["finished"]
    )
    assert (
        codes.structured_content["n"] == 9
        and codes.structured_content["schedule"]
        and check.structured_content["ok"]
        and Path(circuit.structured_content["file"]).exists()
    )


@pytest.mark.parametrize(
    ("name", "arguments", "said"),
    [
        ("logical_error_rate", {**SMALL, "round": 3}, "round"),
        ("logical_error_rate", {**SMALL, "p": 3}, "less than 1"),
        ("logical_error_rate", {**SMALL, "decoder": "magic"}, "pymatching"),
        (
            "logical_error_rate",
            {**SMALL, "source": "__import__('os').getcwd()"},
            "unknown function '__import__'",
        ),
        ("compare", {**SMALL, "variants": [{}, {"color": 1}]}, "color"),
        ("wait_for", {"run": "99"}, "there is no run '99'"),
        ("guide", {"topic": "nothing"}, "unknown topic"),
        ("report", {"report": "nowhere.json"}, "No such file"),
    ],
)
def test_wrong_input_is_an_error_that_the_model_can_read(runs, name, arguments, said):
    answer = ask((name, arguments))[0]
    assert answer.is_error and said in text(answer) and "Traceback" not in text(answer)


def test_the_guide(runs):
    start, mistakes = ask(("guide", {}), ("guide", {"topic": "mistakes"}))
    assert "# ScaLERQEC" in text(start) and text(mistakes).startswith("# Mistakes")


def test_a_long_run_goes_on_and_can_be_stopped(runs):
    runs.wait = 0.2
    hard = {
        "source": "surface_code(7)",
        "rounds": 7,
        "noise": "SD6",
        "p": 0.001,
        "seconds": 100,
        "rel_err": 0.0001,
    }
    first, again, stopped, gone = ask(
        ("logical_error_rate", hard),
        ("wait_for", {"run": "1"}),
        ("wait_for", {"run": "1", "stop": True}),
        ("wait_for", {"run": "1"}),
    )
    assert (
        first.structured_content["status"] == "running"
        and first.structured_content["run"] == "1"
        and "wait_for" in first.structured_content["next"]
    )
    assert (
        again.structured_content["status"] == "running"
        and stopped.structured_content == {"status": "stopped", "run": "1"}
        and gone.is_error
    )
    runs.wait = 60
    assert ask(("list_codes", {"code": "surface_code(3)"}))[0].structured_content["k"] == 1


def test_not_too_many_runs_at_once(runs, monkeypatch):
    runs.wait = 0.1
    monkeypatch.setattr(own, "MOST", 1)
    hard = {
        "source": "surface_code(7)",
        "rounds": 7,
        "noise": "SD6",
        "p": 0.001,
        "seconds": 100,
        "rel_err": 0.0001,
    }
    _, refused = ask(("logical_error_rate", hard), ("logical_error_rate", hard))
    assert refused.is_error and "1 runs are going on already (1)" in text(refused)
    runs.wait = 60  # what takes a second is still possible
    codes, circuit = ask(("list_codes", {}), ("make_circuit", {**SMALL}))
    assert codes.structured_content["codes"] and circuit.structured_content["file"]


def test_a_run_ends_with_its_server(runs):
    """If the server is killed, the system closes its end of the pipe."""
    hard = {**SMALL, "source": "surface_code(7)", "rounds": 7, "seconds": 600, "rel_err": 1e-4}
    job = own._Job(1, "ler", {**hard, "workers": 2})
    time.sleep(5)
    assert not job.done
    os.close(job.pipe.fileno())
    assert job.process.wait(20) == 1
    job.thread.join(20)
    assert job.done and "ended without a result" in job.result["error"]


def test_progress_is_reported(runs, monkeypatch):
    heard = []
    # the run is another process, whose clock goes as usual: see tests/conftest.py
    seconds = 9 / float(os.environ.get("SCALERQEC_TEST_CLOCK", "1"))

    async def talk():
        async def progress(now, total, message):
            heard.append((now, total, message))

        async with Client(own.server()) as client:
            await client.call_tool(
                "logical_error_rate",
                {
                    "source": "surface_code(7)",
                    "rounds": 7,
                    "noise": "SD6",
                    "p": 0.001,
                    "seconds": seconds,
                    "rel_err": 0.0001,
                },
                progress_callback=progress,
            )

    anyio.run(talk)
    assert heard and 5 <= heard[0][0] < 9 and heard[0][1] == max(seconds, heard[0][0])
    assert heard[0][2].startswith("ler: ")


def test_a_call_that_is_cancelled_stops_its_run(runs):
    async def talk():
        async with Client(own.server()) as client:
            with anyio.move_on_after(3):
                await client.call_tool(
                    "logical_error_rate",
                    {
                        "source": "surface_code(7)",
                        "rounds": 7,
                        "noise": "SD6",
                        "p": 0.001,
                        "seconds": 60,
                        "rel_err": 0.0001,
                    },
                )
            for _ in range(100):
                if runs.jobs and all(job.done for job in runs.jobs.values()):
                    return True
                await anyio.sleep(0.1)
        return False

    assert anyio.run(talk)


def test_a_run_that_dies_or_hangs_is_only_an_error(runs, monkeypatch, tmp_path):
    job = own._Job(
        1,
        "ler",
        {
            **SMALL,
            "source": "surface_code(7)",
            "rounds": 7,
            "p": 0.001,
            "seconds": 60,
            "rel_err": 0.0001,
        },
    )
    job.stop()
    job.thread.join(20)
    assert job.done and "ended without a result" in job.result["error"]
    monkeypatch.setattr(own, "PATIENCE", -119.0)  # two times 60 s, and this: one second
    job = own._Job(
        2,
        "ler",
        {
            **SMALL,
            "source": "surface_code(7)",
            "rounds": 7,
            "p": 0.001,
            "seconds": 60,
            "rel_err": 0.0001,
        },
    )
    job.thread.join(20)
    assert job.done and "far beyond its time limit" in job.result["error"]


def test_the_files_have_new_names(runs, monkeypatch):
    """Also before the first one is written, and with two servers for one folder."""
    monkeypatch.setattr(time, "strftime", lambda _: "now")
    first, second = (Path(runs.file("diagnosis", ".json")) for _ in range(2))
    assert first.name == f"diagnosis-now-{os.getpid()}-1.json" and second != first
    monkeypatch.setattr(os, "getpid", lambda: 1)
    assert Path(own._Runs(runs.folder).file("diagnosis", ".json")) != first


def test_diagnoses_at_the_same_time_have_files_of_their_own(runs):
    async def talk():
        found = {}

        async def one(p):
            answer = await client.call_tool("diagnose", {**SMALL, "p": p, "seconds": 3})
            found[p] = answer.structured_content

        async with Client(own.server()) as client, anyio.create_task_group() as group:
            for p in (0.002, 0.004):
                group.start_soon(one, p)
        return found

    found = anyio.run(talk)
    for p, summary in found.items():
        full = json.loads(Path(summary["report"]).read_text(encoding="utf-8"))
        assert full["ler"]["value"] == pytest.approx(summary["ler"], rel=1e-3), p
    assert found[0.002]["report"] != found[0.004]["report"]


def test_serve_checks_its_options(runs, tmp_path, monkeypatch):
    (tmp_path / "file").touch()
    for options, said in (
        ({"wait": 0}, "wait must be"),
        ({"folder": tmp_path / "file"}, "is no folder"),
    ):
        with pytest.raises(ValueError, match=said):
            own.serve(**options)
    started = []
    monkeypatch.setattr(own.MCPServer, "run", lambda self: started.append(self.name))
    own.serve(tmp_path / "new", 5)
    assert started == ["scalerqec"] and runs.folder == tmp_path / "new" and runs.wait == 5


def test_a_copy_that_is_not_installed_has_no_version(monkeypatch):
    import importlib.metadata

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert own.server().name == "scalerqec"
