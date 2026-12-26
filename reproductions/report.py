"""docs/reproductions.md: the table of all papers, from the results.

Called by `python reproductions/run.py --report`.
"""

from __future__ import annotations

import math

from compare import BEYOND, HERE, SHARP, SURE, Study, script_of

DOCUMENT = HERE.parent / "docs" / "reproductions.md"
# What is not in the table. These results are not in the repository, so they are counted by hand: how
# many comparisons, from how many papers, how many of these papers are in the table, and in how many
# comparisons the average ratio is less than 10 % off, 10 to 35 % off, and more.
OPEN, OPEN_PAPERS, PARTLY, SPREAD = 54, 32, 21, (23, 20, 11)

HEAD = f"""# Published results, measured again

ScaLERQEC measures {{points}} published numbers from {{papers}} papers again. (For one of the papers, 2505.23567, another group has
published the numbers.) Every paper has one script in [reproductions/](../reproductions). It builds the circuits, noise models
and decoders with the public interface, so it also is an example of how to write them. The published numbers and where they are
from are in [reproductions/published/](../reproductions/published), and what ScaLERQEC finds is in
[reproductions/results/](../reproductions/results).

    python reproductions/run.py                 # all papers and their verdicts
    python reproductions/run.py 2204.13834      # measure what has no result yet, and compare

**The verdicts follow from the numbers** ([compare.py](../reproductions/compare.py)):

* **reproduced**: the differences are no larger than chance explains. Neither their sum of squares, nor the largest one, nor the
  average ratio has a probability below {SURE}.
* **reproduced within x %**: the script says why a small difference is expected, such as another version of the decoder. The
  average ratio differs by no more than x %. So does every point, up to what chance explains (what is beyond x %, for all points
  together, has a probability of {BEYOND} or more).
* **too weak**: the average ratio is not known to {100 * (SHARP - 1):.0f} % or better, so the numbers cannot tell.
* **not reproduced**: everything else.

The table has only results of the first two kinds. {{outside}}

**Not everything agrees.** In {OPEN} other comparisons (single curves or tables), from {OPEN_PAPERS} papers, ScaLERQEC and the paper do not
agree so far. The average ratio is less than 10 % off in {SPREAD[0]} of them, where single points are further away, 10 to 35 % in {SPREAD[1]}, and
more in {SPREAD[2]}, up to a factor of 6 or more. Such a difference has many possible reasons: a decoder that is not public, a setting
that the paper does not mention, our reading of the text, or a mistake on either side. These comparisons are not in the table
until the reason is known.

**A verdict is about the curve or table that its row names, not about the paper as a whole.** For {PARTLY} of the papers in the table,
other curves do not agree so far.

**Choices.** Some papers leave something open, such as a setting of the decoder. If we made such a choice after a look at the
published numbers, the note about the paper below the table says so, and what the alternative gives. Then "reproduced" means that
there is a reasonable reading of the paper that leads to its numbers. It is no independent test of this reading.

This table is written by `python reproductions/run.py --report`.

"""


def page(studies: dict[str, Study]) -> str:
    """The text of docs/reproductions.md."""
    from run import verdict

    rows, notes = [], []
    points = papers = plain = outside = 0
    for paper, study in studies.items():
        measured = [(item, *verdict(study, item)) for item in study.items]
        measured = [(item, result, pairs) for item, result, pairs in measured if pairs]
        if not measured:
            continue
        papers += 1
        script = f"[{paper}](../reproductions/{script_of(paper).name})"
        rows.append(
            f"| **{script}** | **{study.title}**, {study.authors}, {study.journal} | | | | |"
        )
        reasons: dict[str, list[str]] = {}
        for item, result, pairs in measured:
            points += len(pairs)
            values = [point["value"] for point, _ in pairs if point["value"] > 0]
            span = f"{min(values):.2g} to {max(values):.2g}" if values else ""
            ratio = (
                f"{result.ratio:.3f} ({result.low:.3f} to {result.high:.3f})"
                if math.isfinite(result.ratio)
                else ""
            )
            rows.append(f"| | {item.name} | {len(pairs)} | {span} | {ratio} | {result.text} |")
            if result.text == "reproduced" and result.high > 1.0001 * result.low:
                plain += 1
                outside += not result.low <= 1 <= result.high
            if item.why:
                reasons.setdefault(item.why.strip(), []).append(item.name)
        text = [f"*{'*, *'.join(names)}*: {why}" for why, names in reasons.items()]
        if study.notes or text:
            notes.append(f"**{paper}.** {' '.join([study.notes.strip(), *text]).strip()}\n")
    table = [
        "| paper | curve or table | points | published values | ours / published, with 95 % "
        "interval | verdict |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]
    text = (
        f'In {outside} of {plain} rows with the verdict "reproduced", 1\n'
        "is outside the 95 % interval of the ratio. Chance alone would lead to about "
        f"{plain / 20:.0f}. So some of our circuits or settings\n"
        "probably differ a little from those of the papers, although no single row proves it."
    )
    head = HEAD.format(points=points, papers=papers, outside=text)
    return head + "\n".join([*table, "## Notes", "", *notes])


def write(studies: dict[str, Study]) -> None:
    """Write the page."""
    text = page(studies)
    DOCUMENT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{DOCUMENT}: {text.count('| **[')} papers")
