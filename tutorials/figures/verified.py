"""Draws what is proved and what is tested, for the README: ``python tutorials/figures/verified.py``."""

from pathlib import Path

IMAGES = Path(__file__).resolve().parents[2] / "docs" / "images"
FONT = "system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
MODES = {
    "light": {
        "ink": "#1f2328",
        "soft": "#59636e",
        "box": "#ffffff",
        "good": "#eefbf2",
        "goal": "#d3f5de",
        "other": "#f3f4f6",
        "line": "#16a34a",
        "gray": "#9aa4af",
    },
    "dark": {
        "ink": "#f0f6fc",
        "soft": "#9ba6b2",
        "box": "#0d1117",
        "good": "#0f2417",
        "goal": "#17492a",
        "other": "#161b22",
        "line": "#2fbf5b",
        "gray": "#6e7681",
    },
}
PARTS = (
    ("Code", "⟦n, k, d⟧"),
    ("Circuit", "what it does"),
    ("Noise", "how much, where"),
    ("Decoder", "its answer"),
)
SAMPLER = (
    ("Born’s rule", "matrices"),
    ("Faults", "what each flips"),
    ("Rates", "of every channel"),
    ("Shots", "their law"),
    ("C code", "the inner loops"),
)
TESTED = (
    "Decoders from outside",
    "Error rates of large circuits",
    "C++ and Python around the loops",
    "Random numbers",
)
SAYS = (
    "Proved in Lean 4: what a code, a circuit, a noise model and a decoder promise, and from these promises "
    "the logical error rate, for small codes and for the surface codes in the table. Also proved: the way "
    "from Born's rule to the C code of the sampler. Tested, not proved: decoders from outside, the error rates "
    "of large circuits, the C++ and Python around the inner loops, and the random numbers."
)


def drawn(c):
    out = []

    def text(x, y, says, size, color="ink", weight=400, anchor="middle"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c[color]}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{says}</text>'
        )

    def box(x, y, w, h, fill="box", line="line", more='stroke-width="1.5"', round_=9):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{round_}" fill="{c[fill]}" '
            f'stroke="{c[line]}" {more}/>'
        )

    def named(x, y, w, name, says, fill="box"):
        box(x, y, w, 58, fill)
        text(x + w / 2, y + 25, name, 16, weight=700)
        text(x + w / 2, y + 45, says, 13, "soft")

    def arrow(x, y):
        out.append(
            f'<path d="M{x} {y}h15m-6 -5l6 5l-6 5" fill="none" stroke="{c["line"]}" stroke-width="2.2" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    box(1, 1, 878, 262, "good", round_=14)
    out.append(
        f'<g fill="none" stroke="{c["line"]}" stroke-width="3.6"><circle cx="38" cy="36" r="17.2"/>'
        '<path stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" '
        'd="M30.0 36.8L36.1 42.8L46.7 29.9"/></g>'
    )
    text(68, 43, "Proved in Lean 4", 19, weight=700, anchor="start")
    text(
        24,
        82,
        "What your programs promise, and from it the logical error rate",
        15,
        weight=600,
        anchor="start",
    )
    for i, (name, says) in enumerate(PARTS):
        named(24 + 154 * i, 94, 138, name, says)
        if i:
            text(24 + 154 * i - 8, 129, "+", 17, weight=700)
    arrow(630, 123)
    named(656, 94, 200, "Logical error rate", "a value, or two ends", "goal")
    text(24, 180, "The sampler, for everything else", 15, weight=600, anchor="start")
    for i, (name, says) in enumerate(SAMPLER):
        named(24 + 173 * i, 192, 140, name, says)
        if i:
            arrow(24 + 173 * i - 24, 221)
    box(1, 278, 878, 96, "other", "gray", 'stroke-width="1.5" stroke-dasharray="6 5"', 14)
    text(24, 305, "Tested, not proved", 16, weight=700, anchor="start")
    x = 24
    for says, w in zip(TESTED, (178, 214, 258, 142), strict=True):
        box(x, 319, w, 40, "box", "gray", "")
        text(x + w / 2, 344, says, 14, weight=500)
        x += w + 13.3
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 376" font-family="{FONT}" role="img" '
        f'aria-label="{SAYS}">{"".join(out)}</svg>\n'
    )


if __name__ == "__main__":
    for mode, colors in MODES.items():
        (IMAGES / f"verified-{mode}.svg").write_text(drawn(colors), encoding="utf-8", newline="\n")
