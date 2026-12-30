"""The page of a diagram in a real browser: the mouse is on every part of it, and everything that can be clicked is clicked.

What it says after a click is compared with a calculation in Python.
"""

import itertools
import json
import re

import pytest
import stim

from scalerqec import codes, decoders, diagram, dynamic
from scalerqec.inputs import experiment
from scalerqec.logicalq import library, noises
from tests.test_diagnosis.test_page import needs_a_browser, seen
from tests.test_diagrams.example import Rep3Memory
from tests.test_diagrams.test_channels import CIRCUIT, REPUMP
from tests.test_diagrams.test_kinds import LEAK

pytestmark = needs_a_browser
FEEDBACK = """
R 0 1 2
X_ERROR(0.01) 0 1
s = M 2
IF s {
  X 0
}
WHILE s MAX 3 {
  R 2
  CX 0 2
  s = MR 2
}
z = M 0
OBSERVABLE_INCLUDE(0) z
"""
ACT = """<script>
const wrong = [], told = {}, send = () => {
  document.body.setAttribute("data-told", encodeURIComponent(JSON.stringify(told)));
  document.body.setAttribute("data-result", wrong.length ? wrong.join(" | ") : "fine");
  parent.postMessage(document.documentElement.outerHTML, "*");
};
addEventListener("error", (e) => wrong.push(e.message));
const all = (x, y = document) => [...y.querySelectorAll(x)], says = () => document.querySelector(".happens").textContent;
const go = (n, kind, x = 0.5, y = 0.5) => { const b = n.getBoundingClientRect(); n.dispatchEvent(new PointerEvent(kind, { bubbles: true, clientX: b.x + x * b.width, clientY: b.y + y * b.height })); };
const clear = () => all(".happens button").forEach((x) => x.click());
addEventListener("load", () => ready.then(() => { try { %s } catch (error) { wrong.push(String(error.stack || error)); } send(); }));
</script></body>"""
VISIT = """
  const visit = () => {
    all("details").forEach((x) => { x.open = true; });
    for (const node of all("[data-is], [data-of]")) {
      go(node, "pointerover"); go(node, "pointermove");
      if (!node.classList.contains("lit")) wrong.push("not lit: " + node.outerHTML.slice(0, 90));
      const tip = document.getElementById("tip");
      if (tip && /undefined|NaN|null|\\[object/.test(tip.textContent)) wrong.push("a tip says " + tip.textContent);
    }
    for (const node of all(".hit")) for (const x of [0.1, 0.3, 0.5, 0.7, 0.9]) for (const y of [0.1, 0.5, 0.9]) { go(node, "pointermove", x, y); go(node, "click", x, y); }
    clear();
    for (const node of all(".star, .e, .turn, [data-opens]").slice(0, 300)) {
      go(node, "click");
      if (/undefined|NaN|\\[object/.test(says())) wrong.push("the bar says " + says());
    }
    clear();
    if (all(".there, .minus").length) wrong.push("something stays after Clear");
    for (const x of all("path, rect, circle, line, svg, polygon, text")) for (const a of x.attributes) if (/NaN|undefined|Infinity/.test(a.value)) { wrong.push(x.tagName + " " + a.name); break; }
    if (document.documentElement.scrollWidth > innerWidth + 1) wrong.push("wider than the window: " + document.documentElement.scrollWidth);
    if (!all("svg").length) wrong.push("no picture");
  };
  const members = all(".family button").length;
  for (let i = 0; i < Math.max(1, members); i++) { if (members) all(".family button")[i].click(); visit(); }
  told.members = members;
"""


def tried(of, tmp_path, script, width=1100):
    """What the script has found out on the page of a diagram."""
    page = seen(of, width, tmp_path, ACT % script)
    assert re.findall(r'data-result="([^"]*)"', page) == ["fine"]
    from urllib.parse import unquote

    return json.loads(unquote(re.search(r'data-told="([^"]*)"', page)[1]))


PAGES = {
    "theorem": Rep3Memory.diagram,
    "family of codes": lambda: next(
        x for x in library.LIBRARY.values() if x.missing == ["d"]
    ).diagram(),
    "noise model": noises.SD6.diagram,
    "decoder": decoders.ours()[0].diagram,
    "decoder at work": decoders.union_find().diagram,
    "decisions": lambda: diagram(FEEDBACK),
    "decisions with noise": lambda: diagram(dynamic(FEEDBACK), noise=noises.SD6(p=0.01)),
    "leakage": lambda: diagram(LEAK),
    "leakage with a decoder": lambda: diagram(experiment(CIRCUIT, transitions=REPUMP)),
    "circuit with a noise model": lambda: diagram(
        stim.Circuit.generated("repetition_code:memory", distance=3, rounds=3),
        noise=noises.SI1000(p=0.001),
    ),
    "surface code": lambda: diagram(codes.surface_code(3)),
    "toric code": lambda: diagram(codes.toric_code(4)),
    "bicycle code": lambda: diagram(codes.bicycle_code("[[72,12,6]]")),
    "honeycomb code": lambda: diagram(codes.honeycomb_code(4, 6)),
    "experiment": lambda: diagram(
        library.LIBRARY["SurfaceRound"](d=3).memory(3), noise=noises.SI1000(p=0.001)
    ),
    "small experiment": lambda: diagram(
        library.LIBRARY["ColorRound"](d=3).memory(1), noise=noises.SD6(p=0.001)
    ),
    "circuit with a decoder at work": lambda: diagram(
        stim.Circuit.generated(
            "repetition_code:memory", distance=3, rounds=2, before_round_data_depolarization=0.01
        ),
        decoder=decoders.blossom(),
    ),
    "circuit": lambda: diagram(
        stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=3,
            rounds=3,
            after_clifford_depolarization=0.001,
            before_measure_flip_probability=0.001,
        )
    ),
}


@pytest.mark.parametrize("name", PAGES)
def test_everything_can_be_touched(name, tmp_path):
    of = PAGES[name]()
    assert tried(of, tmp_path, VISIT)["members"] == len(of.family)


@pytest.mark.parametrize("name", ["theorem", "circuit", "decisions", "decoder at work"])
def test_a_narrow_window(name, tmp_path):
    tried(PAGES[name](), tmp_path, VISIT, 420)


def test_the_textbook_theorem_can_be_tried_out(tmp_path):
    """The majority repairs one error of three, and two or three make the event happen."""
    script = """
      const stars = ["q[0]", "q[1]", "q[2]"].map((q) => all(".star").find((x) => x.dataset.is.split(";").includes(`E(${q})`)));
      for (let n = 0; n < 8; n++) { clear(); stars.forEach((x, i) => { if ((n >> i) & 1) go(x, "click"); }); told[n] = says(); }
    """
    told = tried(Rep3Memory.diagram(), tmp_path, script)
    for n in range(1, 8):
        bits = [n >> i & 1 for i in range(3)]
        syndrome = f"{bits[0] ^ bits[1]}{bits[1] ^ bits[2]}"
        assert f"= {syndrome}→" in told[str(n)] and "Majority says c = " in told[str(n)]
        assert ("repaired" in told[str(n)]) == (sum(bits) == 1), told[str(n)]
        assert told[str(n)].count("happens") == (sum(bits) > 1), told[str(n)]


def anticommutes(a, b):
    """For two products of Pauli operators, as a letter for each qubit."""
    return sum(q in b and b[q] != a[q] for q in a) % 2 == 1


@pytest.mark.parametrize("name", ["words", "toric", "seven qubits"])
def test_an_error_on_a_code_flips_what_it_flips(name, tmp_path):
    """Every Pauli operator on one qubit, and each check and each logical operator as an error."""
    of = {
        "words": lambda: diagram(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]),
        "toric": lambda: diagram(codes.toric_code(3)),
        "seven qubits": lambda: diagram(codes.color_code(3)),
    }[name]()
    ((block, data),) = of.codes.items()

    def letters(word):
        qubits, says = word
        return dict(zip(qubits, says if len(says) > 1 else says * len(qubits), strict=True))

    checks, x, z = ([*map(letters, data[k])] for k in ("checks", "X", "Z"))
    one = [{q: letter} for q in range(data["n"]) for letter in "XYZ"]
    tries = [*one, *checks, *x, *z, *({0: a, 1: b} for a, b in itertools.product("XZ", "YZ"))]
    given = f"const BLOCK = {json.dumps(block)}, TRIES = {json.dumps([[*map(list, t.items())] for t in tries])};"
    script = """
      const hit = document.querySelector(".hit"), at = DATA.codes[BLOCK].at, wide = Number(hit.getAttribute("width")), high = Number(hit.getAttribute("height"));
      TRIES.forEach((some, i) => {
        clear();
        for (const [q, letter] of some) for (let k = 0; k <= "XYZ".indexOf(letter); k++) go(hit, "click", at[q][0] / wide, at[q][1] / high);
        told[i] = says();
      });
    """
    told = tried(of, tmp_path, given + script)
    for i, error in enumerate(tries):
        says = told[str(i)]
        odd = [j for j, c in enumerate(checks) if anticommutes(error, c)]
        if odd and len(odd) <= 6:
            assert f"→{', '.join(f'S[{j}]' for j in odd)} = −1" in says, (error, says)
        elif not odd:
            assert "every check is 1" in says, (error, says)
            logical = any(anticommutes(error, w) for w in (*x, *z))
            assert ("a logical error" in says) == logical, (error, says)
            assert logical or "nothing changes" in says


def test_an_error_of_a_circuit_flips_its_detectors(tmp_path):
    of = diagram(
        stim.Circuit.generated(
            "repetition_code:memory", distance=3, rounds=2, before_round_data_depolarization=0.01
        )
    )
    script = """
      DATA.play.errors.forEach((e, i) => {
        clear(); const star = all(".star").find((x) => x.dataset.is.split(";").includes(`E(${e.on})`)); if (!star) return;
        for (let k = 0; k < 20 && !says().includes(`✹ ${e.name}→`); k++) go(star, "click");
        told[i] = says();
      });
    """
    told = tried(of, tmp_path, script)
    errors = of.play["errors"]
    assert len(told) == len(errors) > 10
    for i, e in enumerate(errors):
        names = ", ".join(f"D{d}" for d in sorted(e["d"]))
        wanted = f"{names} flipped" if names else "no detector is flipped"
        assert told[str(i)].startswith(f"✹ {e['name']}→{wanted}→"), told[str(i)]


def test_the_code_shows_what_is_left_of_an_error(tmp_path):
    """A click on a star of the circuit, or on a qubit of the code: the code has the checks that are −1 at the end."""
    of = PAGES["experiment"]()
    script = """
      const now = () => [/^✹ (.*?)→/.exec(says()), [...DATA.codes.q.odd].sort((a, b) => a - b), all(".panel .play").length];
      all(".star").filter((_, i) => i % 5 === 0).forEach((star, i) => { clear(); go(star, "click"); const [name, odd, shown] = now(); if (name) told[i] = [name[1], odd, shown]; });
      const hit = document.querySelector(".hit"), at = DATA.codes.q.at;
      at.forEach(([x, y], q) => { clear(); go(hit, "click", x / Number(hit.getAttribute("width")), y / Number(hit.getAttribute("height"))); const [name, odd, shown] = now(); told[`q[${q}]`] = [name[1], odd, shown]; });
    """
    told = tried(of, tmp_path, script)
    assert len(told) > 25
    n = len(of.codes["q"]["checks"])
    for where, (name, odd, shown) in told.items():
        # errors with this name at several places flip other detectors
        some = [e for e in of.play["errors"] if e["name"] == name]
        checks = [[i for i in range(n) if sum(d % n == i for d in e["d"]) % 2] for e in some]
        assert odd in checks, (where, name, odd)
        assert shown == 3 or not odd, (where, name)
        if where.startswith("q"):
            assert re.fullmatch(rf"[XYZ]\({where[2:-1]}\)( in turn 1)?", name), (where, name)


def test_the_members_of_a_family_are_different_pictures(tmp_path):
    of = PAGES["family of codes"]()
    script = """
      all(".family button").forEach((x, i) => { all(".family button")[i].click(); told[i] = [all(".family button[aria-pressed=true]").map((b) => b.textContent).join(), document.querySelector(".picture").innerHTML.length]; });
    """
    told = tried(of, tmp_path, script)
    assert [x[0] for x in told.values()] == [label for label, _ in of.family]
    assert len({x[1] for x in told.values()}) == len(of.family) > 2
