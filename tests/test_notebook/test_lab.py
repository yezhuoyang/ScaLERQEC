"""The bar in a real JupyterLab, in a real browser. It is skipped where they are not installed:

pip install jupyterlab playwright; playwright install chromium
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import warnings

import pytest

pytest.importorskip("jupyterlab", reason="needs JupyterLab")
playwright = pytest.importorskip("playwright.sync_api", reason="needs Playwright")

from scalerqec.notebook import work  # noqa: E402
from scalerqec.notebook.front import install  # noqa: E402

from .conftest import program  # noqa: E402

pytestmark = pytest.mark.browser
TOKEN = "for-this-test"


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as play:
        for options in ({}, {"channel": "chrome"}):
            try:
                found = play.chromium.launch(**options)
            except playwright.Error:
                continue
            yield found
            found.close()
            return
        pytest.skip("no browser: playwright install chromium")


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    """A server with the extension and the fake agent. Returns its address, and its folder."""
    folder = tmp_path_factory.mktemp("lab")
    install(folder / "data")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    names = {"DATA": "data", "CONFIG": "config", "RUNTIME": "runtime"}
    own = {f"JUPYTER_{name}_DIR": str(folder / place) for name, place in names.items()}
    given = {
        "JUPYTER_PREFER_ENV_PATH": "0",  # this extension, and not an installed one
        "SCALERQEC_AGENT": program(folder / "bin", "claude"),
        "FAKE_AGENT_LOG": str(folder / "log.json"),
        "IPYTHONDIR": str(folder / "ipython"),
        "PYTHONPATH": work._path(),
        "PYTHONFAULTHANDLER": "1",
    }
    settings = folder / "config" / "labconfig" / "default_setting_overrides.json"
    settings.parent.mkdir(parents=True)
    quiet = {"fetchNews": "false", "checkForUpdates": False}
    settings.write_text(json.dumps({"@jupyterlab/apputils-extension:notification": quiet}))
    books = folder / "books"
    books.mkdir()
    words = [
        *(sys.executable, "-m", "jupyterlab", "--no-browser", "--ip=127.0.0.1", f"--port={port}"),
        *("--ServerApp.port_retries=0", f"--IdentityProvider.token={TOKEN}"),
        *(f"--ServerApp.root_dir={books}", "--allow-root"),
    ]
    with (folder / "server.log").open("w") as log:
        server = subprocess.Popen(
            words, env={**os.environ, **own, **given}, stdout=log, stderr=log, cwd=folder
        )
    address = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(f"{address}/api?token={TOKEN}", timeout=5)
            break
        except OSError:
            assert server.poll() is None, (folder / "server.log").read_text()
            time.sleep(0.5)
    yield address, folder
    urllib.request.urlopen(
        urllib.request.Request(f"{address}/api/shutdown?token={TOKEN}", method="POST"), timeout=20
    )
    try:
        server.wait(60)
    except subprocess.TimeoutExpired:
        # Seen once, on macOS, when all tests had passed. That is no fault of what is tested here, but
        # it should be known where the server waits: the signal makes it write that down, and end.
        server.send_signal(signal.SIGABRT if os.name == "posix" else signal.SIGTERM)
        server.wait(20)
        end = (folder / "server.log").read_text(errors="replace")[-6000:]
        warnings.warn(
            f"JupyterLab had not ended a minute after it was told to:\n{end}", stacklevel=1
        )


class Page:
    """What a person does with a new notebook."""

    def __init__(self, browser, lab, name, *sources):
        address, self.folder = lab
        cells = [
            dict(cell_type="code", id=f"cell-{n}", metadata={}, source=source, outputs=[])
            | {"execution_count": None}
            for n, source in enumerate(sources or [""])
        ]
        kernel = {"name": "python3", "display_name": "Python 3", "language": "python"}
        book = dict(cells=cells, metadata={"kernelspec": kernel}, nbformat=4, nbformat_minor=5)
        (self.folder / "books" / f"{name}.ipynb").write_text(json.dumps(book))
        self.page = browser.new_page(viewport={"width": 1100, "height": 900})
        self.page.set_default_timeout(30_000)
        self.wrong = []
        self.page.on("pageerror", self.goes_wrong)
        self.address = f"{address}/doc/tree/{name}.ipynb?token={TOKEN}"
        self.open()

    def goes_wrong(self, error):
        # JupyterLab 4.1 itself looks at a cell one frame after it was deleted
        if "_cellToolbarOverlapsContents" not in (error.stack or ""):
            self.wrong.append(str(error))

    def open(self):
        self.page.goto(self.address)
        self.page.locator(".jp-CodeCell .cm-content").first.wait_for()
        self.button("Ask", ".jp-Toolbar").wait_for()
        self.page.get_by_text("| Idle").wait_for()  # in the status line: the kernel is there

    def button(self, name, where=".sq-bar"):
        return self.page.locator(where).get_by_role("button", name=name, exact=True)

    def ask(self, *steps):
        self.page.locator(".sq-bar textarea").fill(json.dumps(steps))
        self.page.keyboard.press("Enter")

    def run(self, place):
        self.page.locator(".jp-Notebook .jp-Cell").nth(place).locator(".cm-content").click()
        self.page.keyboard.press("Control+Enter")

    def says(self, text):
        """Waits until the bar says it."""
        self.page.locator(".sq-says", has_text=text).wait_for()

    def ended(self):
        self.button("Ask").wait_for()

    def cells(self, new=-1):
        """What the cells show. The new one has no text until JupyterLab has drawn it."""
        texts = "[...document.querySelectorAll('.jp-Notebook .jp-Cell')].map(x => x.innerText)"
        self.page.wait_for_function(f"() => {texts}.at({new}).trim()")
        return self.page.evaluate(f"() => {texts}")

    def got(self):
        return json.loads((self.folder / "log.json").read_text("utf-8"))


def test_from_the_question_to_the_answer(browser, lab):
    here = Page(browser, lab, "first", "mine = 20", "")
    here.run(0)
    here.page.locator(".jp-Notebook .jp-Cell").nth(1).click()
    here.button("Ask", ".jp-Toolbar").click()
    here.says("with your rights: this is no sandbox")  # before the first question
    assert here.page.locator(".sq-wish").count() == 3
    page = "class Page:\n    def _repr_html_(self): return '<b>a page</b>'\nPage()"
    here.ask(
        ["add_cell", {"code": "found = mine + 1\nfound"}],
        ["add_cell", {"code": "1 / 0"}],
        ["change_cell", {"cell": "c4", "code": "1 / 2"}],
        ["add_cell", {"code": page}],
        ["read_cells", {}],
        ["answer", "It is **21**."],
    )
    here.ended()
    cells = here.cells()
    assert len(cells) == 6 and "You ask:" in cells[1], cells  # the empty cell is not left behind
    assert "found = mine + 1" in cells[2] and "21" in cells[2]
    assert "1 / 2" in cells[3] and "0.5" in cells[3] and "a page" in cells[4]
    assert "Claude answers:" in cells[5] and "It is 21." in cells[5]
    here.says("4 cells")
    results = here.got()["results"]
    assert "21" in results[0] and "ZeroDivisionError" in results[1] and "0.5" in results[2]
    assert "interactive page" in results[3] and "<b>" not in results[3]
    assert "mine = 20" in results[4] and "of the person" in results[4]

    # the next question continues the conversation, also after the page was loaded again
    here.ask(["answer", "Once more."])
    here.ended()
    assert "--resume" in here.got()["words"] and "Once more." in here.cells()[-1]
    here.page.locator(".jp-Toolbar [data-command='docmanager:save']").click()
    here.page.wait_for_timeout(1000)
    here.open()
    here.says("with your rights")
    assert here.page.locator(".sq-wish:visible").count() == 0
    # not the last cell: that can be another one while the page is still loading
    here.page.locator(".jp-Notebook .jp-Cell", has_text="Claude answers: Once more.").click()
    here.ask(["add_cell", {"code": "found"}], ["answer", "The same."])
    here.ended()
    assert "21" in here.cells()[-2] and "--resume" in here.got()["words"]
    here.button("New").click()
    here.ask(["answer", "Something else."])
    here.ended()
    assert "--resume" not in here.got()["words"] and not here.wrong


def test_the_person_decides(browser, lab):
    here = Page(browser, lab, "second")
    here.button("Ask", ".jp-Toolbar").click()
    here.says("with your rights")
    here.page.get_by_label("ask before each cell").check()
    here.ask(
        ["add_cell", {"code": "n = 1"}],
        ["add_cell", {"code": "import subprocess; n = 2"}],
        ["add_cell", {"code": "n"}],
        ["answer", "done"],
    )
    here.says("The next cell is ready. Run it?")
    here.button("Run it").click()
    here.says("This cell starts other programs. Run it?")
    here.button("Do not run it").click()
    here.says("The next cell is ready. Run it?")
    here.button("Run it").click()
    here.ended()
    results = here.got()["results"]
    assert "does not allow" in results[1] and "\n1\n" in results[2]
    here.page.get_by_label("ask before each cell").uncheck()

    # stop: during a cell, while the agent thinks, and by the button of the notebook
    loop = {"code": "import time\nprint('now')\nwhile True: time.sleep(0.01)"}
    printed = here.page.locator("[data-mime-type='application/vnd.jupyter.stdout']", has_text="now")
    interrupt = here.page.locator(".jp-Toolbar [data-command='notebook:interrupt-kernel']")
    here.ask(["add_cell", loop], ["answer", "never"])
    printed.wait_for()
    here.button("Stop").click()
    here.says("stopped by you")
    here.ask(["add_cell", {"code": "n = 3"}], ["sleep", 60], ["answer", "never"])
    here.says("thinking · 1 cell")
    here.button("Stop").click()
    here.says("stopped by you")
    here.ask(["add_cell", loop], ["answer", "never"])
    printed.nth(1).wait_for()
    interrupt.click()
    here.says("stopped by you")
    here.ask(["sleep", 60], ["answer", "never"])
    here.says("thinking · 0 cells")
    interrupt.click()
    here.says("stopped by you")
    # an interrupt can make the kernel lose the message, as if this one had never come
    deaf = """from scalerqec.notebook import session
pages, lost = session().pages, []
heard = pages.heard
pages.heard = lambda data: heard(data) if "stop" not in data or lost else lost.append(data)"""
    here.ask(["add_cell", {"code": deaf}], ["sleep", 60], ["answer", "never"])
    here.says("thinking · 1 cell")
    here.button("Stop").click()
    here.says("stopped by you")
    assert "never" not in "".join(here.cells()).replace('"never"', "")
    here.ask(["add_cell", {"code": "n + 100"}], ["answer", "The kernel is free."])
    here.ended()
    assert "103" in here.cells()[-2] and not here.wrong


def test_what_one_sees(browser, lab):
    """The beginning of a long page, and all of the answer. Whoever reads elsewhere stays there."""
    here = Page(browser, lab, "fourth", *["mine = 1\n\n\n\n\n\n\n"] * 9)
    cells = here.page.locator(".jp-Notebook .jp-Cell")
    where = """(cell, name) => {
        const box = cell.querySelector(name).getBoundingClientRect();
        const view = document.querySelector('.jp-WindowedPanel-outer').getBoundingClientRect();
        return [box.top - view.top, view.bottom - box.bottom];
    }"""
    long = "class Long:\n    def _repr_html_(self): return '<p style=\"height: 1500px\">long</p>'\nLong()"
    here.page.locator(".jp-Notebook .jp-Cell").last.click()
    here.button("Ask", ".jp-Toolbar").click()
    here.says("with your rights")
    here.ask(
        ["add_cell", {"code": long}],
        ["sleep", 4],
        ["add_cell", {"code": long}],
        ["change_cell", {"cell": "c11", "code": long}],  # moves up again
        ["answer", "One.\n\nTwo.\n\nThree."],
    )
    here.says("thinking · 1 cell")
    here.page.wait_for_timeout(1000)
    top, bottom = cells.last.evaluate(where, ".jp-OutputArea")
    assert abs(top) < 30 and bottom < 0
    here.ended()
    here.page.wait_for_timeout(1000)
    top, bottom = cells.last.evaluate(where, ".jp-RenderedMarkdown")
    assert top >= 0 and bottom >= -1

    here.ask(
        ["add_cell", {"code": "1"}], ["sleep", 3], ["add_cell", {"code": long}], ["answer", "."]
    )
    here.says("thinking · 1 cell")
    move = "(e, to) => { if (to !== null) e.scrollTop = to; return e.scrollTop }"
    view = here.page.locator(".jp-WindowedPanel-outer").first
    view.evaluate(move, 0)
    here.ended()
    here.page.wait_for_timeout(1000)
    assert view.evaluate(move, None) == 0 and not here.wrong


def test_a_question_in_a_cell(browser, lab):
    steps = [["add_cell", {"code": "x = 5\nx"}], ["answer", "It is five."]]
    question = "%%ask\n" + json.dumps(steps)
    here = Page(browser, lab, "third", "%load_ext scalerqec", question, "the_last = 1")
    here.run(0)
    here.says("with your rights")  # the bar comes with the extension
    here.run(1)
    here.says("1 cell")
    here.ended()
    cells = here.cells(3)
    assert "x = 5" in cells[2] and "It is five." in cells[3] and "the_last" in cells[4]
    here.run(1)
    here.says("this question has its answer below")
    assert len(here.cells()) == 5 and not here.wrong
