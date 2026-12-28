"""Makes the pictures of the README that show a program of every layer together with its proof.

The pages are what a notebook shows for these programs, so a picture cannot say more than ScaLERQEC does.
Run it again if a program, a proof or its record changes: ``python tutorials/figures/layers.py``. It needs
``pip install playwright pillow`` and Edge.
"""

import re
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

from scalerqec.claims import theorem
from scalerqec.decoder_language import decoder
from scalerqec.language.shown import page, pieces, spans
from scalerqec.logicalq import code, noise, program

IMAGES = Path(__file__).resolve().parents[2] / "docs" / "images"

REP3 = "code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩"

WAIT = """
def Wait (q : Rep3) : (q : Rep3, d : 𝔹^2)
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..1} ≔
  for i ∈ {0..1} { d[i] ← M(S[i](q)) } ;
  return q, d
"""

FLIP = """
noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {X : p} ;
  joint    ↦ nothing
"""

MAJORITY = """
decoder Majority (g : Graph, s : Syndrome)
    ⊨ total,
      ∀ T, 2·|T| < g.edges ∧ G(g): { s = ∂T } ↦ { c = L(T) }
    where G(g) ≔ g.edges = g.detectors + 1
               ∧ (∀ d < g.detectors, g.near[d] = {d, d + 1})
               ∧ ∀ e < g.edges, g.flips[e] = (e = 0) ≔ {
  x ← 0 ; w ← 0 ;
  for d < g.detectors
      invariant x = T[0] ⊕ T[d]
      invariant w = Σ 1 ≤ i < d + 1, (T[0] ⊕ T[i]) {
    x ← x ⊕ s[d] ; w ← w + x
  } ;
  return w > g.detectors − w
}
"""

MEMORY = """
theorem Rep3Memory (p : ℝ) (x : 𝔹)
  ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)
"""

LIGHT = {"PAPER": "#ffffff", "INK": "#1f2328", "HEAD": "#eefbf2", "LINE": "#d5dbe1"}
DARK = {"PAPER": "#0d1117", "INK": "#f0f6fc", "HEAD": "#0f2417", "LINE": "#30363d"}
STYLE = """
body { margin: 0; background: PAPER; font-family: system-ui, 'Segoe UI', sans-serif }
section { width: 877px; border: 1.5px solid #16a34a; border-radius: 12px; overflow: hidden; background: PAPER; color: INK }
header { display: flex; gap: 12px; align-items: baseline; padding: 8px 18px; background: HEAD; border-bottom: 1px solid #16a34a }
header b { font-size: 18px }
header span { font-size: 14.5px; opacity: .8 }
section > div { padding: 12px 18px }
section > div + div { border-top: 1px solid LINE }
section pre { margin: 0; padding: 0 !important; font-size: 13.5px !important }
section.wide pre { font-size: 11.8px !important }
i.cell { display: inline-flex; width: 1ch; justify-content: center; font-style: normal; line-height: 1 }
i.cell b { font-weight: normal; font-size: 85% }
"""


def written(x):
    """The program as it prints, without its colors and without the line about its proof."""
    return re.sub(r"\n--.*", "", re.sub(r"\x1b\[[0-9;]*m", "", str(x)), flags=re.DOTALL)


def inside(shown):
    """What a notebook shows, without its style."""
    begin = "<div class='lq'>"
    return shown[shown.index(begin) + len(begin) : shown.rindex("</div>")]


def proved(x):
    """The proof as a notebook shows it."""
    return inside(x.proof._repr_html_())


def derived(x):
    """The status of a decoder, and its derivation."""
    status = re.search('<span class="good">.*?</span>', x._repr_html_())[0]
    return f"<pre>{x.name}   {status}\n\n</pre>{inside(x.derived._repr_html_())}"


def card(kind, says, x, results=(), proved=proved):
    text = spans(pieces(written(x), results))
    text = re.sub(r"\b(invariant|where)\b", r'<span class="keyword">\1</span>', text)
    return (
        f"<section><header><b>{kind}</b><span>{says}</span></header>"
        f"<div><pre>{text}</pre></div><div>{proved(x)}</div></section>"
    )


def result():
    """The theorem with its derivation. It is wider than the others."""
    x = theorem("\n".join((REP3, WAIT, FLIP, MAJORITY, MEMORY)))
    return (
        "<section class='wide'><header><b>The logical error rate</b><span>of the code, the circuit, the noise and "
        f"the decoder together</span></header><div>{proved(x)}</div></section>"
    )


rep3 = code(REP3)
CARDS = {
    "code": lambda: card("The code", "three qubits, two checks", rep3),
    "program": lambda: card("The circuit", "measures both checks", program(WAIT, Rep3=rep3), "d"),
    "noise": lambda: card("The noise", "each qubit flips with probability p", noise(FLIP)),
    "theorem": result,
    "decoder": lambda: card("The decoder", "a majority vote", decoder(MAJORITY), proved=derived),
}


def main(*names):
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        for mode, colors in (("light", LIGHT), ("dark", DARK)):
            view = browser.new_page(viewport={"width": 900, "height": 900}, device_scale_factor=2)
            style = re.sub("|".join(colors), lambda m, c=colors: c[m[0]], STYLE)
            root = ' data-theme="dark"' if mode == "dark" else ""
            for name in names or CARDS:
                make = CARDS[name]
                body = make().replace(
                    "⊕", "<i class='cell'><b>⊕</b></i>"
                )  # its font is wider than the others
                view.set_content(
                    f"<!doctype html><html{root}><body><style>{style}</style>{page(body)}</body></html>"
                )
                picture = Image.open(BytesIO(view.locator("section").screenshot())).convert("RGB")
                picture.quantize(96, dither=Image.Dither.NONE).save(
                    IMAGES / f"layer_{name}-{mode}.png", optimize=True
                )
        browser.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
