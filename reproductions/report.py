"""docs/reproductions.md: the table of all papers, from the results.

Called by `python reproductions/run.py --report`.
"""

from __future__ import annotations

import math

from compare import HERE, SURE, Study, script_of

DOCUMENT = HERE.parent / "docs" / "reproductions.md"
OPEN = """About 50 more curves, from 30 papers, do not agree so far: nearly half of them by less than 10 %, a quarter by 10 to 35 %,
and the others by more, up to a factor of 4."""

HEAD = f"""# Published results, measured again

ScaLERQEC measures {{points}} published numbers from {{papers}} papers again. Every paper has one script in
[reproductions/](../reproductions). It builds the circuits, noise models and decoders with the public interface, so it also is an
example of how to write them. The published numbers and where they are from are in
[reproductions/published/](../reproductions/published), and what ScaLERQEC finds is in
[reproductions/results/](../reproductions/results).

    python reproductions/run.py                 # all papers and their verdicts
    python reproductions/run.py 2204.13834      # measure what has no result yet, and compare

**The verdicts follow from the numbers** ([compare.py](../reproductions/compare.py)):

* **reproduced**: the differences are no larger than chance explains (neither their sum of squares, nor the largest one, nor the
  average ratio has a probability below {SURE}), and the comparison is sharp enough: this ratio is known to 20 % or better.
* **reproduced within x %**: the script says why a small difference is expected, such as another version of the decoder. No
  point differs by more than x % and what chance explains.
* **not reproduced**: every other difference.
* **too weak**: the numbers cannot tell.

**Not everything agrees.** {OPEN}
Such a difference has many possible reasons: a decoder that is not public, a setting that the paper does not mention, our reading of the
text, or a mistake on either side. These comparisons are not in the table until the reason is known.

This table is written by `python reproductions/run.py --report`.

"""


def write(studies: dict[str, Study]) -> None:
    from run import verdict

    rows, notes, points, papers = [], [], 0, 0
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
        text = " ".join(
            [
                study.notes.strip(),
                *(f"{item.name}: {item.why.strip()}" for item, _, _ in measured if item.why),
            ]
        ).strip()
        if text:
            notes.append(f"**{paper}.** {text}\n")
    table = [
        "| paper | curve or table | points | published values | ours / published, with 95 % "
        "interval | verdict |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]
    DOCUMENT.write_text(
        HEAD.format(points=points, papers=papers) + "\n".join([*table, "## Notes", "", *notes]),
        encoding="utf-8",
        newline="\n",
    )
    print(f"{DOCUMENT}: {papers} papers, {points} points")
