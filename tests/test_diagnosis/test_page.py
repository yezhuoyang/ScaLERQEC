"""The interactive pages of a diagnosis, a comparison, a sweep and a threshold: each is complete in
itself, and everything on it can be clicked in a real browser without an error.
"""

import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from scalerqec import Program, SD6NoiseModel, Threshold, codes, compare, diagnose
from scalerqec.curves import Curves, Point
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
# wrong and what the page says.
VISIT = """<script>
addEventListener("load", () => {
  const wrong = [], files = new Set();
  URL.createObjectURL = (blob) => { if (blob.size < 300) wrong.push("an empty file"); return "about:blank"; };
  HTMLAnchorElement.prototype.click = function () { files.add(this.download); }; // a download would stop a browser without a window
  try {
    const live = () => document.querySelector(".live") ? document.querySelector(".live").parentElement.textContent : [...document.querySelectorAll("input[type=range]")].map((x) => x.value).join();
    const before = live();
    for (const x of document.querySelectorAll("input[type=range]")) { x.value = 0.5; x.dispatchEvent(new Event("input")); }
    const after = live();
    if (before === after && document.querySelector("input[type=range]")) wrong.push("the sliders change nothing");
    for (const x of document.querySelectorAll("select")) for (const y of [...x.options].map((o) => o.value)) { const now = document.querySelector("select"); now.value = y; now.dispatchEvent(new Event("change")); }
    for (let i = 0; i < 400; i++) { const all = [...document.querySelectorAll("button, [role=button]")]; if (i >= all.length) break; for (const _ of [1, 2]) (document.contains(all[i]) ? all[i] : [...document.querySelectorAll("button, [role=button]")][i])?.dispatchEvent(new MouseEvent("click", { bubbles: true })); }
    const first = document.querySelector("[aria-label='What to show'] button");
    if (first) { [...document.querySelectorAll("[aria-label='What to show'] button")].find((x) => x.textContent === "Comparison").click(); }
    let shown = 0;
    for (const x of document.querySelectorAll(".mark, .track")) { x.dispatchEvent(new PointerEvent("pointermove", { clientX: 50, clientY: 50 })); if (!document.getElementById("tip").textContent) wrong.push("an empty tooltip"); shown++; }
    if (![...files].some((x) => x.endsWith(".json")) || (document.querySelector("svg[role=img]") && !files.has("chart.svg"))) wrong.push("nothing was saved but " + [...files]);
    if (!shown) wrong.push("no marks");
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
                        for x in ((1, 0.8, 1.3) if d < 7 or p > 0.001 else (0, 0, 1))
                    ),
                    method="ladder",
                )
                for d in (3, 5, 7)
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
        "a memory": diagnose(
            codes.surface_code(3).memory(3), noise=SD6NoiseModel(0.004), seconds=2
        ),
        "a program with post-selection": diagnose(
            p, noise=SD6NoiseModel(0.01), postselect=[], seconds=3
        ),
        "an error model": diagnose(repetition(3, 2, 0.02).detector_error_model(), seconds=1),
        "a qLDPC code": diagnose(
            codes.bicycle_code(3, 3, "1 + x", "1 + y").memory(2),
            noise=SD6NoiseModel(0.004),
            seconds=2,
        ),
    }


NAMES = [
    "a comparison",
    "a sweep",
    "a threshold",
    "no threshold",
    "a memory",
    "a program with post-selection",
    "an error model",
    "a qLDPC code",
]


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


def visited(report, script, folder, width=1280):
    """What a browser has made of the page when this script is done."""
    path = report.save(folder / "report.html")
    path.write_text(path.read_text(encoding="utf-8").replace("</body>", script), encoding="utf-8")
    browser = next(filter(None, map(shutil.which, BROWSERS)))
    command = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-sandbox",
        f"--user-data-dir={folder / 'profile'}",
        f"--window-size={width},1200",
        "--virtual-time-budget=20000",
        "--dump-dom",
        path.as_uri(),
    ]
    return subprocess.run(
        command, capture_output=True, timeout=100, stdin=subprocess.DEVNULL
    ).stdout.decode("utf-8", "replace")


@needs_a_browser
@pytest.mark.parametrize("width", [1280, 600])
@pytest.mark.parametrize("name", NAMES)
def test_everything_on_the_page_works(reports, name, width, tmp_path):
    page = visited(reports[name], VISIT, tmp_path, width)
    assert "data-crash" not in page.split("<main")[0], re.findall(r'data-crash="[^"]*"', page)
    assert re.findall(r'data-result="([^"]*)"', page) == ["fine"]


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
    page = visited(found, "</body>", tmp_path)
    assert re.search("Sizes for (1 × )?10⁻⁹ per shot", page)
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
    import stim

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
    script = """<script>
addEventListener("load", () => {
  const all = document.querySelector("input[aria-label='Strength of All noise']");
  all.value = 1.5;
  all.dispatchEvent(new Event("input"));
});
</script></body>"""
    page = visited(found, script, tmp_path)
    best, other = re.search(r"is the best, with ([\d.]+); one: ([\d.]+)<", page).groups()
    now = found.what_if(1.5)
    assert float(best) == pytest.approx(now["many"].ler, rel=0.01)
    assert float(other) == pytest.approx(now["one"].ler, rel=0.01)


def test_the_pages_are_part_of_the_package():
    import scalerqec

    assert {"page.html", "page.css", "tools.js", "diagnosis.js", "comparison.js", "curves.js"} <= {
        x.name for x in (Path(scalerqec.__file__).parent / "pages").iterdir()
    }
