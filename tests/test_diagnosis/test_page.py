"""The interactive pages of a diagnosis, a comparison, a sweep and a threshold: each is complete in
itself, and everything on it can be clicked in a real browser without an error.
"""

import base64
import html
import json
import math
import re
import shutil
import subprocess
import warnings
import zlib
from pathlib import Path

import pytest
import stim

from scalerqec import Program, SD6NoiseModel, Summary, Threshold, codes, compare, diagnose, pages
from scalerqec.curves import Curves, Point
from scalerqec.feedback.diagnosis import ProgramDiagnosis
from tests.test_feedback.five import memory
from tests.test_rare.small import repetition

BROWSERS = [
    "google-chrome",
    "chrome",
    "chromium",
    "chromium-browser",
    "msedge",
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]
# Moves every slider, presses every button twice, shows every tooltip, and writes down what went
# wrong and what the page says. Then it looks for text that nobody can read, and at the keyboard.
VISIT = """<script>
addEventListener("load", () => {
  const wrong = [], files = new Set();
  URL.createObjectURL = (blob) => { if (blob.size < 300) wrong.push("an empty file"); return "about:blank"; };
  const serialize = XMLSerializer.prototype.serializeToString;
  XMLSerializer.prototype.serializeToString = function (x) { if (!(Number(x.getAttribute("width")) > 200)) wrong.push("a chart of " + x.getAttribute("width") + " pixels"); return serialize.call(this, x); };
  HTMLAnchorElement.prototype.click = function () { files.add(this.download); }; // a download would stop a browser without a window
  try {
    for (const x of document.querySelectorAll("details")) x.open = true;
    settle();
    const live = () => document.querySelector(".live") ? document.querySelector(".live").parentElement.textContent : [...document.querySelectorAll("input[type=range]")].map((x) => x.value).join();
    const before = live();
    for (const x of document.querySelectorAll("input[type=range]")) { x.value = 0.5; x.dispatchEvent(new Event("input")); }
    const after = live();
    if (before === after && document.querySelector("input[type=range]")) wrong.push("the sliders change nothing");
    for (const x of document.querySelectorAll("select")) for (const y of [...x.options].map((o) => o.value)) { const now = document.querySelector("select"); now.value = y; now.dispatchEvent(new Event("change")); }
    for (const x of document.querySelectorAll(".file")) x.click(); // the loop can miss them, if a button makes a list shorter
    for (let i = 0; i < 400; i++) { const all = [...document.querySelectorAll("button, [role=button]")]; if (i >= all.length) break; for (const _ of [1, 2]) (document.contains(all[i]) ? all[i] : [...document.querySelectorAll("button, [role=button]")][i])?.dispatchEvent(new MouseEvent("click", { bubbles: true })); }
    const first = document.querySelector("[aria-label='What to show'] button");
    if (first) { [...document.querySelectorAll("[aria-label='What to show'] button")].find((x) => x.textContent === "Comparison").click(); }
    let shown = 0;
    for (const x of document.querySelectorAll(".mark, .track")) { x.dispatchEvent(new PointerEvent("pointermove", { clientX: 50, clientY: 50 })); if (!document.getElementById("tip").textContent) wrong.push("an empty tooltip"); shown++; }
    if (![...files].some((x) => x.endsWith(".json")) || (document.querySelector("svg[role=img]") && !files.has("chart.svg"))) wrong.push("nothing was saved but " + [...files]);
    if (!shown) wrong.push("no marks");
    for (const word of ["undefined", "null", "NaN", "Infinity", "[object"]) if (document.getElementById("app").textContent.includes(word)) wrong.push("the page says " + word);
    for (const x of document.querySelectorAll("path, rect, circle, line, svg")) for (const a of x.attributes) if (/NaN|undefined|Infinity/.test(a.value)) { wrong.push(x.tagName + " " + a.name + " " + a.value.slice(0, 50)); break; }
    for (const x of document.querySelectorAll("svg[role=img] text")) { const box = x.getBoundingClientRect(), card = x.closest(".card").getBoundingClientRect(); if (x.textContent && (box.height < 8 || box.left < card.left || box.right > card.right)) { wrong.push("nobody can read " + x.textContent + " of " + x.closest("svg").getAttribute("aria-label")); break; } }
    for (const part of document.querySelectorAll("section")) { const x = part.querySelector(".switch button, rect[tabindex]"); if (!x) continue; x.focus(); if (x.localName === "button") x.click(); else x.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" })); if (document.activeElement === document.body) wrong.push("the focus is lost in " + part.id); }
    if (document.documentElement.scrollWidth > innerWidth + 1) wrong.push("wider than the window: " + document.documentElement.scrollWidth + " > " + innerWidth);
  } catch (error) { wrong.push(String(error.stack || error)); }
  document.body.setAttribute("data-result", wrong.length ? wrong.join(" | ") : "fine at " + innerWidth);
  parent.postMessage(document.documentElement.outerHTML, "*");
});
addEventListener("error", (e) => document.body.setAttribute("data-crash", e.message));
</script></body>"""
# A page shows the answer and the pictures. All the rest is in one part, which is closed at first.
FOCUS = VISIT.replace(
    "  try {\n",
    """  try {
    const closed = [...document.querySelectorAll("details.more")];
    if (document.querySelector("section") && closed.length !== 1) wrong.push(closed.length + " parts with the details");
    const said = document.getElementById("app").innerText.split(/\\s+/).length; // the qubits of the map have their numbers in it
    if (said > 420) wrong.push(said + " words before anybody asks for the details");
""",
    1,
)
SEND = """<script>addEventListener("load", () => {%s
  parent.postMessage(document.documentElement.outerHTML, "*");
});</script></body>"""
# No browser has a window of 390 pixels, but a frame can have any width.
FRAME = """<!doctype html><iframe src="report.html" style="width:%dpx;height:1200px"></iframe><pre></pre>
<script>addEventListener("message", (e) => { document.querySelector("pre").textContent = e.data; });
</script>"""


PROGRAM = """R 0 1
X_ERROR(0.02) 0 1
b = M(0.01) 0
c = DECODE b
x = MX 2
WHILE x MAX 9 {
  X_ERROR(0.01) 0
  R 2
  x = MX 2
}
y = M(0.01) 1
DISCARD IF y
z = M(0.01) 0
OBSERVABLE_INCLUDE(0) c z
"""


@pytest.fixture(scope="module")
def reports():
    p, code = Program(), codes.surface_code(2)
    a, b = p.block(code, "0"), p.block(code, "+")
    p.surgery("ZZ", a, b, rounds=2)
    p.measure(a, "Z")
    p.measure(b, "X")
    p.postselect("detectors")
    return {
        "a comparison": compare(
            {
                "three <b>": codes.surface_code(3).memory(3),
                "two": codes.surface_code(2).memory(2),
                "a model": diagnose(repetition(3, 2, 0.02).detector_error_model(), seconds=1),
            },
            noise=SD6NoiseModel(0.004),
            per={"two": 2},
            seconds=2,
        ),
        "a sweep": Curves(
            tuple(
                Point(
                    d,
                    p,
                    1000,
                    None if d == 3 else 10,
                    *(
                        x * (p / 0.01) ** (d / 2) * 0.1
                        for x in ((1, 0.8, 1.3) if d < 20 or p > 0.001 else (0, 0, 1))
                    ),
                    method="ladder",
                    doubts=["no answer for 9 of the 1,000 shots"] * (d == 20),
                )
                for d in (3, 10, 20)
                for p in (0.001, 0.003, 0.009)
            ),
            unit="round",
        ),
        "a threshold": Threshold.fit(
            Point(
                d, p, 1000, 10, 0.1 + (p - 0.01) * d, 0.09 + (p - 0.01) * d, 0.11 + (p - 0.01) * d
            )
            for d in (3, 5)
            for p in (0.008, 0.009, 0.01, 0.011, 0.012)
        ),
        "no threshold": Threshold(
            (Point(3, 0.01, 1000, 0, 0.0, 0.0, 0.003),), reason="there is <b>none</b>"
        ),
        "a summary": Summary("Two <b>codes</b>")
        .published("d = 3", {0.001: (1e-3, 9e-4, 1.1e-3), 0.002: (4e-3, 3e-3, 5e-3)})
        .measured("d = 3", {0.001: (1.1e-3, 1e-3, 1.2e-3)})
        .measured("d = 3", {0.001: 1.05e-3, 1e-5: 1.05e-7}, by="ladder")
        .measured("d = 5", {0.001: (1e-3, 9e-4, 1.1e-3)}, by="splitting")
        .proved("d = 3", lambda p: (500 * p**2, 3000 * p**2), upto=0.002, says="{ a <b> }")
        .proved("d = 5", {0.001: (1e-5, 1e-4), 0.0005: (None, 1e-5), 0.0002: (1e-7, 1e-7)}),
        "a summary with one place": Summary("One").proved("f", {0.001: (1e-5, 1e-4)}),
        "a memory": diagnose(
            codes.surface_code(3).memory(3), noise=SD6NoiseModel(0.004), seconds=2
        ),
        "a program with post-selection": diagnose(
            p, noise=SD6NoiseModel(0.01), postselect=[], seconds=3
        ),
        "an error model": diagnose(repetition(3, 2, 0.02).detector_error_model(), seconds=1),
        "a program that decides": diagnose(memory(1), noise=SD6NoiseModel(0.002), seconds=3),
        "a program as text": diagnose(PROGRAM, seconds=1),
        "a program without questions": diagnose(
            "X_ERROR(0.1) 0\na = M 0\nb = DECODE a\nOBSERVABLE_INCLUDE(0) b", seconds=1
        ),
        "a qLDPC code": diagnose(
            codes.bicycle_code(3, 3, "1 + x", "1 + y").memory(2),
            noise=SD6NoiseModel(0.004),
            seconds=2,
        ),
    }


NAMES = [
    "a comparison",
    "a summary",
    "a summary with one place",
    "a sweep",
    "a threshold",
    "no threshold",
    "a memory",
    "a program with post-selection",
    "an error model",
    "a program that decides",
    "a program as text",
    "a program without questions",
    "a qLDPC code",
]


@pytest.mark.parametrize("name", NAMES)
def test_the_page_needs_nothing_else(reports, name, tmp_path):
    path = reports[name].save(tmp_path / "report.html")
    text = path.read_text(encoding="utf-8")
    assert re.findall(r"https?://[^\s\"']+", text) == ["http://www.w3.org/2000/svg"]
    assert "{{" not in text.split("let DATA")[0] and text.count("</script>") == 1
    assert not re.search(r"<(link|img|script)[^>]*(src|href)=", text)


def test_names_cannot_break_out_of_the_page():
    evil = "</script><b>"
    circuit = stim.Circuit(
        f"R 0 1\nX_ERROR[{evil}](0.1) 0\nX_ERROR(0.1) 1\nM 0 1\nDETECTOR "
        "rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    report = diagnose(circuit, seconds=1)
    assert report.budget[0].name == evil
    assert report.to_html().count("</script>") == 1
    assert (
        report._repr_html_().startswith("<iframe srcdoc=")
        and "</script>" not in report._repr_html_()
    )


needs_a_browser = pytest.mark.skipif(
    not any(map(shutil.which, BROWSERS)), reason="needs Chrome or Edge"
)


@needs_a_browser
@pytest.mark.parametrize("width", [1280, 600, 390])
@pytest.mark.parametrize("name", NAMES)
def test_everything_on_the_page_works(reports, name, width, tmp_path):
    page = seen(reports[name], width, tmp_path, FOCUS)
    assert "data-crash" not in page.split("<main")[0], re.findall(r'data-crash="[^"]*"', page)
    assert re.findall(r'data-result="([^"]*)"', page) == [f"fine at {width}"]


@needs_a_browser
def test_numbers_that_were_chosen_are_there_as_they_are(reports, tmp_path):
    """The zeros of 10 and 20 are no zeros behind a decimal point."""
    page = seen(reports["a sweep"], 1280, tmp_path)
    assert {">size 3<", ">size 10<", ">size 20<", ">0.003<"} <= set(re.findall(r">[^<>]+<", page))
    # what nobody may overlook is on the page itself, and for every point in the table
    assert page.count(">no answer for 9 of the 1,000 shots<") == 3
    short = (
        "Decoder: no answer for 9 of the 1,000 shots at size 20, p = 0.001, the worst of 3 points."
    )
    assert page.count(f">{short}<") == 1


def seen(report, width, tmp_path, script=VISIT):
    """What a browser with this width makes of the page. The script sends it at its end."""
    path = report.save(tmp_path / "report.html")
    text = path.read_text(encoding="utf-8").replace("</body>", script)
    path.write_text(text, encoding="utf-8")
    frame = tmp_path / "frame.html"
    frame.write_text(FRAME % width, encoding="utf-8")
    try:
        return _dumped(frame, tmp_path / "profile")
    except subprocess.TimeoutExpired:
        # a page that never ends does this twice, and a busy machine does not
        warnings.warn("the browser had to be started twice", stacklevel=2)
        return _dumped(frame, tmp_path / "another profile")


def _dumped(frame, profile):
    command = [
        next(filter(None, map(shutil.which, BROWSERS))),
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-sandbox",
        f"--user-data-dir={profile}",
        "--window-size=1400,1300",
        "--virtual-time-budget=20000",
        "--dump-dom",
        frame.as_uri(),
    ]
    out = subprocess.run(command, capture_output=True, timeout=100, stdin=subprocess.DEVNULL)
    return html.unescape(out.stdout.decode("utf-8", "replace"))


@needs_a_browser
def test_shares_that_ordinary_shots_do_not_know(reports, tmp_path):
    """Too few of them have a yes at the first line, and the second one is known from failing shots."""
    data = reports["a program as text"].to_dict()
    shots, (first, second) = data["experiment"]["shots"], data["decisions"][:2]
    first |= {"some": [1 / shots, 0.31], "ler": None}
    second |= {"some": [4.7e-08, 1], "ler": 1}
    page = seen(ProgramDiagnosis.from_dict(data), 1280, tmp_path, SEND % "")
    page = html.unescape(page).replace("\u00a0", " ")
    assert f"true in < {5e2 / shots:.1g} % → 31 %" in page and "true in 0.000005 % → 100 %" in page


@needs_a_browser
def test_the_page_names_the_size_that_python_names(tmp_path):
    """For lines that are bent, so that the error contains the change without the smallest size."""
    points = [
        Point(d, p, 1000, None, y, y / 1.01, y * 1.01, "ladder")
        for p, slope in ((0.001, 0.8), (0.002, 0.5))
        for d in (3, 5, 7)
        for y in [0.05 * d**0.5 * math.exp(-slope * d)]
    ]
    found = Curves(tuple(points), target=1e-9)
    page = seen(found, 1280, tmp_path, SEND % "")
    assert re.search("Sizes for [^<]*10⁻⁹ per shot<", page)
    rows = re.findall(r"<td>(\d+)</td><td>([\d.]+) ± ([\d.]+)</td><td>extrapolated</td>", page)
    assert len(rows) == 2
    for p, row in zip(found.ps, rows):
        need = found.needed(1e-9, p)
        statistical = math.sqrt(found.trend(p)._meets(1e-9)[1])
        assert f"{statistical:.1g}" != f"{need.error:.1g}"
        assert int(row[0]) == need.size and float(row[1]) == pytest.approx(need.exact, abs=0.06)
        assert float(row[2]) == float(f"{need.error:.1g}")


@needs_a_browser
def test_the_page_divides_a_shot_as_python_does(tmp_path):
    """Into rounds, for several observables, one of which discards the shot."""
    qubits = "0 1 2 3 4 5"
    many = stim.Circuit(
        f"R {qubits}\nX_ERROR(0.06) {qubits}\nM {qubits}\n"
        + "\n".join(f"OBSERVABLE_INCLUDE({k}) rec[{k - 6}]" for k in range(6))
    )
    found = compare(
        {
            "many": {"source": many, "postselect": ["L2"]},
            "one": stim.Circuit("X_ERROR(0.3) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"),
        },
        per={"many": 4},
        seconds=1,
    )
    stronger = """
  const all = document.querySelector("input[aria-label='Strength of All noise']");
  all.value = 1.5;
  all.dispatchEvent(new Event("input"));"""
    page = seen(found, 1280, tmp_path, SEND % stronger)
    number = r"([\d.]+) \(([\d.]+) to ([\d.]+)\)"
    seen_now = re.search(rf"is the best, with {number}; one: {number}<", page).groups()
    many, one = (found.what_if(1.5)[name] for name in ("many", "one"))
    for text, wanted in zip(
        seen_now, (many.ler, many.low, many.high, one.ler, one.low, one.high), strict=True
    ):
        # the page has two or three digits, and 2000 shots of the sample
        digit = 10.0 ** -len(text.partition(".")[2])
        assert abs(float(text) - wanted) < 0.5 * digit + 0.05 * wanted


@needs_a_browser
def test_a_page_names_no_winner_without_a_proof(tmp_path):
    def coin(p):
        return stim.Circuit(f"X_ERROR({p}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")

    words = "\n  document.querySelectorAll('script').forEach((x) => x.remove());"
    for other, clear in ((0.02, False), (0.03, True)):
        found = compare({"one": coin(0.02), "two": coin(other)}, seconds=0.5, seed=3)
        assert found.clear is clear
        page = seen(found, 1280, tmp_path, SEND % words)
        assert ("Not told apart" in page) is not clear
        assert ("The lowest logical error rate" in page) is clear
        assert ("is the best, with" in page) is clear
        assert ("has the lowest estimate, but the difference can be chance" in page) is not clear
    assert "one and two have the same logical error rate." in str(
        compare({"one": coin(0.02), "two": coin(0.02)}, seconds=0.5)
    )


def test_the_pages_are_part_of_the_package():
    import scalerqec

    assert {
        "page.html",
        "page.css",
        "tools.js",
        "diagnosis.js",
        "comparison.js",
        "curves.js",
        "summary.js",
        "rates.js",
        "program.js",
    } <= {x.name for x in (Path(scalerqec.__file__).parent / "pages").iterdir()}


def test_large_data_are_compressed_in_the_page():
    """A page with much data is small, and has the same data."""
    data = json.dumps({"many": ["</script>", "ℙ[ Z̄ ]"] * 40_000}, ensure_ascii=False)
    small, large = pages.page("diagnosis", "{}", "a"), pages.page("diagnosis", data, "a")
    assert len(data) > pages.LARGE and len(large) - len(small) < len(data) / 50
    packed = re.search(r'let DATA = "([^"]*)";', large)[1]
    assert zlib.decompress(base64.b64decode(packed)).decode("utf-8") == data
