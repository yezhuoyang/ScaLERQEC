"""The interactive page: it is complete in itself, and everything on it can be clicked in a real browser without an error."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from scalerqec import Program, SD6NoiseModel, codes, diagnose
from tests.test_rare.small import repetition

BROWSERS = ["google-chrome", "chrome", "chromium", "chromium-browser", "msedge", "C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]  # fmt: skip
# Moves every slider, presses every button twice, shows every tooltip, and writes down what went wrong and what the page says.
VISIT = """<script>
addEventListener("load", () => {
  const wrong = [];
  try {
    const before = document.querySelector(".live").textContent;
    for (const x of document.querySelectorAll("input[type=range]")) { x.value = 0.5; x.dispatchEvent(new Event("input")); }
    const after = document.querySelector(".live").textContent;
    if (before === after) wrong.push("the sliders change nothing");
    const skip = new Set(["Save the numbers"]);
    for (let i = 0; i < 400; i++) { const all = [...document.querySelectorAll("button, [role=button]")]; if (i >= all.length) break; if (!skip.has(all[i].textContent)) for (const _ of [1, 2]) (document.contains(all[i]) ? all[i] : [...document.querySelectorAll("button, [role=button]")][i])?.dispatchEvent(new MouseEvent("click", { bubbles: true })); }
    let shown = 0;
    for (const x of document.querySelectorAll(".mark, .track")) { x.dispatchEvent(new PointerEvent("pointermove", { clientX: 50, clientY: 50 })); if (!document.getElementById("tip").textContent) wrong.push("an empty tooltip"); shown++; }
    if (shown < 20) wrong.push("only " + shown + " marks");
    for (const word of ["undefined", "null", "NaN", "Infinity", "[object"]) if (document.getElementById("app").textContent.includes(word)) wrong.push("the page says " + word);
    for (const x of document.querySelectorAll("path, rect, circle, line, svg")) for (const a of x.attributes) if (/NaN|undefined|Infinity/.test(a.value)) { wrong.push(x.tagName + " " + a.name + " " + a.value.slice(0, 50)); break; }
    if (document.documentElement.scrollWidth > innerWidth + 1) wrong.push("wider than the window: " + document.documentElement.scrollWidth + " > " + innerWidth);
  } catch (error) { wrong.push(String(error.stack || error)); }
  document.body.setAttribute("data-result", wrong.length ? wrong.join(" | ") : "fine");
});
addEventListener("error", (e) => document.body.setAttribute("data-crash", e.message));
</script></body>"""


@pytest.fixture(scope="module")
def reports():
    p, code = Program(), codes.surface_code(2)
    a, b = p.block(code, "0"), p.block(code, "+")
    p.surgery("ZZ", a, b, rounds=2)
    p.measure(a, "Z")
    p.measure(b, "X")
    p.postselect("detectors")
    return {
        "a memory": diagnose(codes.surface_code(3).memory(3), noise=SD6NoiseModel(0.004), seconds=2),
        "a program with post-selection": diagnose(p, noise=SD6NoiseModel(0.01), postselect=[], seconds=3),
        "an error model": diagnose(repetition(3, 2, 0.02).detector_error_model(), seconds=1),
        "a qLDPC code": diagnose(codes.bicycle_code(3, 3, "1 + x", "1 + y").memory(2), noise=SD6NoiseModel(0.004), seconds=2),
    }


NAMES = ["a memory", "a program with post-selection", "an error model", "a qLDPC code"]


@pytest.mark.parametrize("name", NAMES)
def test_the_page_needs_nothing_else(reports, name, tmp_path):
    path = reports[name].save(tmp_path / "report.html")
    text = path.read_text(encoding="utf-8")
    assert re.findall(r"https?://[^\s\"']+", text) == ["http://www.w3.org/2000/svg"]
    assert "{{" not in text.split("const DATA")[0] and text.count("</script>") == 1
    assert not re.search(r"<(link|img|script)[^>]*(src|href)=", text)


def test_names_cannot_break_out_of_the_page():
    import stim

    evil = "</script><b>"
    circuit = stim.Circuit(f"R 0 1\nX_ERROR[{evil}](0.1) 0\nX_ERROR(0.1) 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]")
    report = diagnose(circuit, seconds=1)
    assert report.budget[0].name == evil
    assert report.to_html().count("</script>") == 1
    assert report._repr_html_().startswith("<iframe srcdoc=") and "</script>" not in report._repr_html_()


@pytest.mark.skipif(not any(map(shutil.which, BROWSERS)), reason="needs Chrome or Edge")
@pytest.mark.parametrize("width", [1280, 600])
@pytest.mark.parametrize("name", NAMES)
def test_everything_on_the_page_works(reports, name, width, tmp_path):
    path = reports[name].save(tmp_path / "report.html")
    path.write_text(path.read_text(encoding="utf-8").replace("</body>", VISIT), encoding="utf-8")
    browser = next(filter(None, map(shutil.which, BROWSERS)))
    command = [browser, "--headless=new", "--disable-gpu", "--no-first-run", "--no-sandbox", f"--user-data-dir={tmp_path / 'profile'}", f"--window-size={width},1200", "--virtual-time-budget=20000", "--dump-dom", path.as_uri()]
    page = subprocess.run(command, capture_output=True, timeout=100, stdin=subprocess.DEVNULL).stdout.decode("utf-8", "replace")
    assert "data-crash" not in page.split("<main")[0], re.findall(r'data-crash="[^"]*"', page)
    assert re.findall(r'data-result="([^"]*)"', page) == ["fine"]


def test_the_pages_are_part_of_the_package():
    import scalerqec

    assert {"page.html", "page.css", "tools.js", "diagnosis.js"} <= {x.name for x in (Path(scalerqec.__file__).parent / "pages").iterdir()}
