"""Makes the pictures of the README that show a program of every layer together with its proof.

The pages are what a notebook shows for these programs, so a picture cannot say more than ScaLERQEC does.
Run it again if a program, a proof or its record changes: ``python tutorials/figures/layers.py``. It needs
``pip install playwright pillow`` and Edge.
"""

import re
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

from scalerqec.language.shown import page, pieces, spans
from scalerqec.logicalq import code, program

IMAGES = Path(__file__).resolve().parents[2] / "docs" / "images"

REP3 = "code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩"

CHECK = """
def Check (q : Rep3) : (q : Rep3, s : 𝔹) ⊨ 1 ↦ (−1)^s ≔
  a ← |0⟩ ;
  CX(q[0], a) ;
  CX(q[1], a) ;
  s ← M(Z(a)) ;
  return q, s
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
"""


def written(x):
    """The program as it prints, without its colors and without the line about its proof."""
    return re.sub(r"\n--.*", "", re.sub(r"\x1b\[[0-9;]*m", "", str(x)), flags=re.DOTALL)


def proved(x):
    """The proof as a notebook shows it."""
    shown = x.proof._repr_html_()
    begin = "<div class='lq'>"
    return shown[shown.index(begin) + len(begin) : shown.rindex("</div>")]


def card(kind, says, x, results=()):
    text = spans(pieces(written(x), results))
    return (
        f"<section><header><b>{kind}</b><span>{says}</span></header>"
        f"<div><pre>{text}</pre></div><div>{proved(x)}</div></section>"
    )


rep3 = code(REP3)
CARDS = {
    "code": lambda: card("The code", "three qubits, two checks", rep3),
    "program": lambda: card(
        "The circuit", "measures the first check", program(CHECK, Rep3=rep3), "s"
    ),
}


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        for mode, colors in (("light", LIGHT), ("dark", DARK)):
            view = browser.new_page(viewport={"width": 900, "height": 900}, device_scale_factor=2)
            style = re.sub("|".join(colors), lambda m, c=colors: c[m[0]], STYLE)
            root = ' data-theme="dark"' if mode == "dark" else ""
            for name, make in CARDS.items():
                view.set_content(
                    f"<!doctype html><html{root}><body><style>{style}</style>{page(make())}</body></html>"
                )
                picture = Image.open(BytesIO(view.locator("section").screenshot())).convert("RGB")
                picture.quantize(96, dither=Image.Dither.NONE).save(
                    IMAGES / f"layer_{name}-{mode}.png", optimize=True
                )
        browser.close()


if __name__ == "__main__":
    main()
