"""The same in real kernels, as Jupyter starts them: with nbclient, and by the messages of Jupyter."""

import json
import re
import time

import pytest

nbclient = pytest.importorskip("nbclient", reason="needs the extra notebook")
nbformat = pytest.importorskip("nbformat")

from jupyter_client.manager import start_new_kernel  # noqa: E402

LOAD = '%load_ext scalerqec\n%ask --agent "{}"'


@pytest.fixture(autouse=True)
def own_folders(tmp_path, monkeypatch):
    for name in ("JUPYTER_RUNTIME_DIR", "JUPYTER_DATA_DIR", "JUPYTER_CONFIG_DIR", "IPYTHONDIR"):
        monkeypatch.setenv(name, str(tmp_path / name))


class Kernel:
    """A kernel, and what a front end hears from it."""

    def __init__(self):
        self.manager, self.client = start_new_kernel()

    def send(self, source, stdin=False):
        return self.client.execute(source, allow_stdin=stdin)

    def ask(self, *steps, **options):
        return self.send("%%ask\n" + json.dumps(steps), **options)

    def end(self, asked, seconds=60):
        """The reply to a cell, and its outputs: (reply, outputs)."""
        until = time.monotonic() + seconds
        outputs = []
        while True:
            message = self.client.get_iopub_msg(timeout=until - time.monotonic())
            if message["parent_header"].get("msg_id") != asked:
                continue
            kind, content = message["msg_type"], message["content"]
            if kind in ("stream", "display_data", "execute_result", "error"):
                outputs.append(content)
            elif kind == "status" and content["execution_state"] == "idle":
                break
        while True:
            reply = self.client.get_shell_msg(timeout=30)
            if reply["parent_header"].get("msg_id") == asked:
                return reply["content"], outputs

    def run(self, source):
        reply, outputs = self.end(self.send(source))
        assert reply["status"] == "ok", outputs
        return words(outputs)


def words(outputs):
    """All that is shown, as text."""
    return "\n".join(
        x.get("text") or data.get("text/markdown") or data.get("text/plain") or x.get("ename", "")
        for x in outputs
        for data in [x.get("data", {})]
    )


@pytest.fixture
def kernels(agent):
    """Starts kernels, with the fake agent."""
    all_of_them = []

    def start():
        all_of_them.append(Kernel())
        all_of_them[-1].run(LOAD.format(agent.path))
        return all_of_them[-1]

    yield start
    for kernel in all_of_them:
        kernel.client.stop_channels()
        kernel.manager.shutdown_kernel(now=True)


def test_a_notebook_from_the_question_to_the_answer(agent):
    """A diagnosis with its interactive page, and the variables for the next cell of the person."""
    code = (
        "from scalerqec import SD6NoiseModel, codes, diagnose\n"
        "why = diagnose(codes.surface_code(3).memory(3), noise=SD6NoiseModel(0.002), seconds=3)\n"
        "why"
    )
    plot = "%matplotlib inline\nimport matplotlib.pyplot as plt\n_ = plt.plot([1, 2])"
    steps = [
        ["add_cell", {"code": code}],
        ["add_cell", {"code": plot}],
        ["answer", "Most of the errors come from the **CX** gates."],
    ]
    new = nbformat.v4.new_code_cell
    question = new("%%ask\n" + json.dumps(steps))
    cells = [new(LOAD.format(agent.path)), question, new("print(type(why).__name__)")]
    notebook = nbformat.v4.new_notebook(cells=cells)
    nbclient.NotebookClient(notebook, timeout=100, kernel_name="python3").execute()
    shown = [output.get("data", {}) for output in question.outputs]
    assert "<iframe" in "".join(data.get("text/html", "") for data in shown)
    assert [data for data in shown if "image/png" in data]
    assert shown[-1]["text/markdown"].startswith("Most of the errors")
    assert cells[2].outputs[0]["text"] == "Diagnosis\n"
    result, picture = agent.got()["results"]
    assert "logical error rate" in result and "interactive page" in result and "<" not in result
    assert "[picture 1" in picture


def test_the_code_stays_in_a_new_cell(kernels):
    kernel = kernels()
    reply, _ = kernel.end(
        kernel.ask(
            ["add_cell", {"code": "x = 1"}],
            ["add_cell", {"code": "oops"}],
            ["add_cell", {"code": "y = 2"}],
            ["answer", "done"],
        )
    )
    cells = [x["text"] for x in reply["payload"] if x["source"] == "set_next_input"]
    assert cells == ["x = 1\n\ny = 2"]
    kernel.run("__vsc_ipynb_file__ = 'a.ipynb'")  # VS Code makes a cell of each, the last one first
    reply, _ = kernel.end(kernel.ask(*[["add_cell", {"code": x}] for x in "12"], ["answer", ""]))
    assert [x["text"] for x in reply["payload"]] == ["2", "1"]


def test_a_stop_from_the_front_end(kernels):
    kernel = kernels()
    # Short waits: on Windows ipykernel cannot interrupt a long time.sleep
    code = "import time\nprint('now', flush=True)\nwhile True: time.sleep(0.01)"
    asked = kernel.ask(["add_cell", {"code": code}], ["answer", "never"])
    begin = time.monotonic()
    while "now" not in str(kernel.client.get_iopub_msg(timeout=30)["content"].get("text")):
        pass
    kernel.manager.interrupt_kernel()
    reply, outputs = kernel.end(asked)
    assert reply["status"] == "ok" and time.monotonic() - begin < 40
    assert "you have stopped it" in words(outputs) and "never" not in words(outputs)
    process = "get_ipython().find_line_magic('ask').__self__.work.process"
    assert kernel.run(f"print({process}.wait(10) is not None)") == "True\n"


def test_two_notebooks_at_once(kernels):
    both = [kernels(), kernels()]
    for n, kernel in enumerate(both):
        kernel.run(f"mine = {n}")
    steps = [["add_cell", {"code": "import time; time.sleep(2); found = 10 + mine\nfound"}]]
    asked = [kernel.ask(*steps, ["answer", "I found {0}"]) for kernel in both]
    for n, kernel in enumerate(both):
        reply, outputs = kernel.end(asked[n])
        assert reply["status"] == "ok" and re.search(
            rf"I found c\d: done[^$]*\b1{n}\b", words(outputs)
        )
        assert kernel.run("print(found)") == f"1{n}\n"
    assert both[0].run("print(found)") == "10\n"


def test_the_question_before_a_cell(kernels):
    kernel = kernels()
    kernel.run("%ask --confirm")
    steps = [["add_cell", {"code": f"n = {n}"}] for n in (1, 2)]
    asked = kernel.ask(*steps, ["answer", "{0} {1}"], stdin=True)
    for answer in ("y", "n"):
        question = kernel.client.get_stdin_msg(timeout=60)
        assert question["content"]["prompt"] == "Run it? [y/n] "
        kernel.client.input(answer)
    _, outputs = kernel.end(asked)
    assert "does not allow" in words(outputs) and kernel.run("print(n)") == "1\n"
    # nobody can answer, for example in a run without a front end: then it is a no
    _, outputs = kernel.end(kernel.ask(["add_cell", {"code": "n = 3"}], ["answer", "{0}"]))
    assert "does not allow" in words(outputs) and kernel.run("print(n)") == "1\n"
