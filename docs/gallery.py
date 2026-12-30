"""The gallery of diagrams on the site: theorems, codes, noise, decoders, circuits, and the published papers.

python docs/gallery.py folder                 # all of them
python docs/gallery.py folder --no-papers     # without the papers, which need some minutes
python docs/gallery.py docs/images --pictures # only the drawings that the README shows
"""

from __future__ import annotations

import argparse
import html
import os
import re
import runpy
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproductions"))

CAT = """
LET bad = 1
WHILE bad MAX 100 {
    R 0 1 2 3 4
    X_ERROR(0.01) 0 1 2 3
    TICK
    H 0
    CX 0 1 1 2 2 3
    TICK
    CX 0 4 3 4
    TICK
    bad = M(0.01) 4
}
M 0 1 2 3
"""
REPAIR = """
R 0 1 2 3 4
X_ERROR(0.01) 0 1 2
TICK
CX 0 3 1 4
TICK
CX 1 3 2 4
TICK
a = M 3
b = M 4
IF a & !b {
    X 0
}
ELIF a & b {
    X 1
}
ELIF b {
    X 2
}
z = M 0
OBSERVABLE_INCLUDE(0) z
"""
LEAK = """
R 0 1 2
LEAKAGE(0.01) 0 1
TICK
CX 0 2
LEAKAGE_INTERACTION(0.01, 0.01, 0.01, 0.02) 0 2
E(0.01) X0 Z1 Y2
ELSE_CORRELATED_ERROR(0.02) Z0 Z1
TICK
HERALDED_ERASE(0.01) 1
HERALD_LEAKAGE_EVENT 2
M(0.01) 0 1 2
DETECTOR rec[-1] rec[-4]
"""
PULSE = """
R 0 1 2 3 4
M 3 4
REPEAT 3 {
    LEAKAGE(0.002) 0 1 2
    DEPOLARIZE1(0.01) 0 1 2
    TICK
    CX 0 3 1 4
    LEAKAGE_INTERACTION(0.1, 0.1, 0.1, 0.05) 0 3 1 4
    TICK
    CX 1 3 2 4
    LEAKAGE_INTERACTION(0.1, 0.1, 0.1, 0.05) 1 3 2 4
    TICK
    LEVEL_TRANSITION[pulse] 0 1 2
    MR(0.01) 3 4
    DETECTOR rec[-2] rec[-4]
    DETECTOR rec[-1] rec[-3]
}
M 0 1 2
DETECTOR rec[-3] rec[-2] rec[-5]
DETECTOR rec[-2] rec[-1] rec[-4]
OBSERVABLE_INCLUDE(0) rec[-1]
"""
NOISES = {
    "SD6": "SD6: every step fails with the same probability",
    "SI1000": "SI1000: superconducting qubits",
}
SCHEMES = {
    "flag": "Flag qubits",
    "shor": "Shor: a cat state",
    "superdense": "Superdense: X and Z together",
    "steane": "Steane: encoded ancillas",
    "knill": "Knill: teleportation",
}
DECODERS = {
    "UnionFind": "Union-find",
    "Blossom": "Blossom: minimum-weight matching",
    "Matching": "Matching with a check of every answer",
    "TwoPass": "Matching in two passes, with a check of both",
    "BpOsd": "BP+OSD",
    "OneTurn": "BP+OSD with one turn of belief propagation",
    "Elimination": "Ordered statistics decoding alone",
    "Search": "Search for the fewest errors, with a check",
    "Fewest": "Search for the fewest errors",
    "Lightest": "A table for all syndromes",
    "Likeliest": "The likeliest value of L",
}
HAMMING = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
STYLE = """
:root{color-scheme:light dark;--paper:#fff;--ink:#191919;--soft:#666;--line:#d5dae1;--over:#eef2f8;--on:#dfeafb}
@media(prefers-color-scheme:dark){:root{--paper:#14181d;--ink:#e8eaed;--soft:#9aa3ad;--line:#2c333b;--over:#1f262e;--on:#24405f}}
body{margin:0;font:14px/1.45 system-ui,"Segoe UI",sans-serif;display:flex;height:100vh;color:var(--ink);background:var(--paper)}
nav{flex:0 0 300px;overflow:auto;border-right:1px solid var(--line);padding:14px 10px;box-sizing:border-box}
nav h1{font-size:16px;margin:0 8px 2px}nav p{margin:0 8px 8px;color:var(--soft);font-size:12.5px}nav h2{font-size:12px;color:var(--soft);margin:14px 8px 3px;font-weight:600}
nav a{display:block;padding:5px 8px;border-radius:6px;color:inherit;text-decoration:none}nav a:hover{background:var(--over)}nav a[aria-current]{background:var(--on);font-weight:600}
nav small{display:block;color:var(--soft);font-weight:400}iframe{flex:1;border:0;height:100vh;min-width:0}
@media(max-width:760px){body{flex-direction:column}nav{flex:0 0 34vh;border-right:0;border-bottom:1px solid var(--line)}iframe{height:66vh}}
"""
SCRIPT = """
const all = [...document.querySelectorAll("nav a")], frame = document.querySelector("iframe");
const show = (a) => { frame.src = a.getAttribute("href"); all.forEach((x) => (x === a ? x.setAttribute("aria-current", "true") : x.removeAttribute("aria-current"))); };
all.forEach((a) => a.addEventListener("click", (e) => { if (e.ctrlKey || e.metaKey) return; e.preventDefault(); history.replaceState(null, "", `#${a.dataset.name}`); show(a); }));
show(all.find((a) => `#${a.dataset.name}` === location.hash) || all[0]);
"""


def theorem() -> Any:
    """The example of the README, as it stands there."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    source = re.search(r"```python\n(from scalerqec\.logicalq import \*\n.*?)```", text, re.DOTALL)
    assert source
    # The language reads the source of the functions, so they have to be in a file.
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "readme.py"
        file.write_text(source[1], encoding="utf-8")
        return runpy.run_path(str(file))["Rep3Memory"]


def _same(x: Any) -> Any:
    return x


def surgery() -> Any:
    """The product Z̄·Z̄ of two logical qubits is measured by a strip of new qubits between them: they become a Bell pair."""
    from scalerqec import Program
    from scalerqec.codes import surface_code

    p = Program()
    a, b = p.block(surface_code(3), "+", "a"), p.block(surface_code(3), "+", "b")
    p.idle(1)
    p.surgery("ZZ", a, b, rounds=3)
    p.idle(1)
    return p


def transversal() -> Any:
    """A CNOT gate between all pairs of qubits, with rounds of checks before and after it."""
    from scalerqec import Program
    from scalerqec.codes import color_code

    p = Program(scheme="flag")
    a, b = p.block(color_code(3), None, "a"), p.block(color_code(3), None, "b")
    p.idle(1)
    p.cx(a, b)
    p.idle(1)
    p.h(a)
    return p


def bicycle_surgery() -> Any:
    """Two of 24 logical qubits in two bicycle codes."""
    from scalerqec import Program
    from scalerqec.codes import bicycle_code

    p = Program()
    a, b = (p.block(bicycle_code("[[72,12,6]]"), None, name) for name in "ab")
    p.idle(1)
    p.surgery("ZZ", a[0], b[3], rounds=2)
    p.idle(1)
    return p


def factory(protocol: str, magic: bool = False) -> Any:
    """A magic state factory: 15-to-1 distillation, or cultivation with post-selection."""
    from scalerqec import Program, cultivate, distill
    from scalerqec.codes import surface_code

    p = Program()
    if magic:
        cultivate(p, (3, 5))
    else:
        distill(p, protocol, surface_code(3), rounds=1)
    return p


def examples() -> dict[tuple[str, str], tuple[str, Callable[[], Any]]]:
    """The name of each page, by its group and its title, and what it shows: the object, or (object, noise model)."""
    from scalerqec import codes, decoders, dynamic, schemes
    from scalerqec.claims import memory_curve
    from scalerqec.inputs import experiment
    from scalerqec.leakage import repump
    from scalerqec.logicalq import library, noises

    at = library.LIBRARY
    return {
        ("Theorems", "Three qubits: the code, the noise, the decoder, and the proved rate"): (
            "theorem",
            theorem,
        ),
        ("Theorems", "Surface code of distance 3, for every p and every number of rounds"): (
            "every_round",
            lambda: memory_curve(3),
        ),
        ("Theorems", "The same for distance 7"): ("every_round_7", lambda: memory_curve(7)),
        ("Codes", "Surface code"): ("surface", lambda: at["Surface"]),
        ("Codes", "Color code"): ("color", lambda: at["Color"]),
        ("Codes", "Toric code"): ("toric", lambda: at["Toric"]),
        ("Codes", "Bicycle code ⟦72, 12, 6⟧"): (
            "bicycle",
            lambda: codes.bicycle_code("[[72,12,6]]"),
        ),
        ("Codes", "Lifted-product code ⟦544, 80, 12⟧"): (
            "lifted",
            lambda: codes.quasi_cyclic_code("[[544,80,12]]"),
        ),
        ("Codes", "Mitten code ⟦150, 30, 10⟧"): (
            "mitten",
            lambda: codes.mitten_code("[[150,30,10]]"),
        ),
        ("Codes", "Hypergraph product of two Hamming codes"): (
            "hypergraph",
            lambda: codes.hypergraph_product(HAMMING, HAMMING),
        ),
        ("Codes", "Honeycomb code: only pairs are measured"): (
            "honeycomb",
            lambda: codes.honeycomb_code(4, 6),
        ),
        ("Codes", "Five qubits, from checks as words"): (
            "words",
            lambda: ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"],
        ),
        ("Programs", "One round of the surface code"): ("round", lambda: at["SurfaceRound"]),
        ("Programs", "One round of the color code"): ("color_round", lambda: at["ColorRound"]),
        ("Logical operations", "Lattice surgery"): ("surgery", surgery),
        ("Logical operations", "A transversal CNOT, with flags"): ("transversal", transversal),
        ("Logical operations", "Surgery between two bicycle codes"): (
            "bicycle_surgery",
            bicycle_surgery,
        ),
        ("Logical operations", "Distillation of magic states: 15 to 1"): (
            "distillation",
            partial(factory, "15-to-1"),
        ),
        ("Logical operations", "Cultivation of a magic state"): (
            "cultivation",
            partial(factory, "", True),
        ),
        **{
            ("How checks are measured", title): (f"scheme_{name}", getattr(schemes, name))
            for name, title in SCHEMES.items()
        },
        ("Experiments with noise", "Surface code, three rounds, SI1000"): (
            "experiment",
            lambda: (at["SurfaceRound"](3).memory(3), noises.SI1000(p=0.001)),
        ),
        **{
            ("Noise", NOISES.get(name, name)): (name.lower(), partial(getattr, noises, name))
            for name in sorted(noises.__all__, key=lambda x: (x not in NOISES, x))
        },
        ("Noise", "Correlated errors, erasure and leakage"): ("leakage", lambda: LEAK),
        ("Noise", "Leaks that a pulse brings back"): (
            "repump",
            lambda: experiment(PULSE, transitions={"pulse": repump(0.78, 0.1)}),
        ),
        **{
            ("Decoders", DECODERS.get(d.name, d.name)): (d.name.lower(), partial(_same, d))
            for d in sorted(decoders.ours(), key=lambda d: [*DECODERS, d.name].index(d.name))
        },
        ("Circuits that decide", "A cat state, prepared until its check passes"): (
            "cat",
            lambda: dynamic(CAT),
        ),
        ("Circuits that decide", "Repair by the results"): ("repair", lambda: dynamic(REPAIR)),
        ("Circuits that decide", "The same repair, with SI1000 noise"): (
            "repair_noise",
            lambda: (dynamic(REPAIR.replace("X_ERROR(0.01) 0 1 2\n", "")), noises.SI1000(p=0.001)),
        ),
    }


def made(name: str) -> Any:
    """The diagram of an example."""
    from scalerqec import diagram

    what = dict(examples().values())[name]()
    return diagram(what[0], noise=what[1]) if type(what) is tuple else diagram(what)


def pictures(folder: Path) -> None:
    """The drawings in the README, for a light and a dark page."""
    shown = {
        "surgery": ("blocks", "joined ZZ a, b"),
        "experiment": ("graph",),
        "theorem": ("main",),
        "decoder": ("Majority",),
    }
    names = "surface", "repair", "leakage", "bicycle", "surgery", "experiment", "theorem", "decoder"
    for name in names:
        for theme in "light", "dark":
            path = folder / f"diagram_{name}-{theme}.svg"
            of = made("theorem" if name == "decoder" else name)
            some = [x for x in of.parts if x.name in shown.get(name, (of.parts[0].name,))]
            of = replace(of, parts=tuple(replace(x, folded=False) for x in some))
            path.write_text(of.to_svg(theme), encoding="utf-8", newline="\n")


def one(name: str, folder: str) -> str:
    """Writes one page and returns its name, or "" if there is nothing to draw. It runs in a process of its own."""
    if name.startswith("paper "):
        from compare import name_of
        from diagrams import of_paper

        found = of_paper(name[6:])
        file = f"{name_of(name[6:])}.html"
    else:
        found, file = made(name), f"{name}.html"
    if found is None:
        return ""
    found.save(Path(folder) / file)
    return file


def gallery(folder: Path, papers: bool = True) -> Path:
    """Writes all pages, and index.html with a list of them."""
    folder.mkdir(parents=True, exist_ok=True)
    titles = {(group, title, ""): name for (group, title), (name, _) in examples().items()}
    if papers:
        from run import load, studies

        titles |= {("Published papers", load(x).title, x): f"paper {x}" for x in studies()}
    with ProcessPoolExecutor(min(os.cpu_count() or 1, 8)) as pool:
        files = [*pool.map(one, titles.values(), [str(folder)] * len(titles))]
    out, last = [], ""
    for (group, title, more), file in zip(titles, files, strict=True):
        if not file:
            continue
        out += [f"<h2>{html.escape(group)}</h2>"] * (group != last)
        last = group
        small = f"<small>{html.escape(more)}</small>" * bool(more)
        out.append(f'<a href="{file}" data-name="{file[:-5]}">{html.escape(title)}{small}</a>')
    path = folder / "index.html"
    path.write_text(
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f"<title>ScaLERQEC: diagrams</title><style>{STYLE}</style></head><body><nav><h1>Diagrams</h1>"
        f"<p>Move the mouse over a part, or click on a qubit.</p>{''.join(out)}</nav>"
        f'<iframe title="A diagram"></iframe><script>{SCRIPT}</script></body></html>\n',
        encoding="utf-8",
        newline="\n",
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--no-papers", action="store_true")
    parser.add_argument("--pictures", action="store_true")
    options = parser.parse_args()
    if options.pictures:
        pictures(options.folder)
    else:
        sys.stdout.write(f"{gallery(options.folder, not options.no_papers)}\n")
