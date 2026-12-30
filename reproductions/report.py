"""docs/reproductions.md: the table of all papers, from the results.

Called by `python reproductions/run.py --report`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from compare import AGREES, BEYOND, DIFFERS, HERE, SHARP, SURE, WEAK, Study, script_of

DOCUMENT = HERE.parent / "docs" / "reproductions.md"
# What does not agree, and is not in the repository, is counted by hand: how many comparisons, from how
# many papers, and in how many of them the average ratio is less than 10 % off, 10 to 35 % off, and more.
OPEN, OPEN_PAPERS, SPREAD = 61, 35, (25, 23, 13)

HEAD = f"""# Published results

{{every}} published numbers from {{papers}} papers. (For one of the papers, 2505.23567, another group has published the numbers.) Every paper
has one script in [reproductions/](../reproductions), which builds its circuits, noise models and decoders with the public interface,
and **[a page with plots](https://yezhuoyang.github.io/ScaLERQEC/papers/)**.

{{proofs}}
## Cross-check by measurement

ScaLERQEC also measures the numbers again, with samples. The published numbers and where they are from are in
[reproductions/published/](../reproductions/published), and what ScaLERQEC finds is in [reproductions/results/](../reproductions/results).

    python reproductions/run.py                 # all papers and their verdicts
    python reproductions/run.py 2204.13834      # measure what has no result yet, and compare

**The verdicts follow from the measured numbers** ([compare.py](../reproductions/compare.py)). None of them is a proof:

* **{AGREES}**: the differences are no larger than chance explains. Neither their sum of squares, nor the largest one, nor the
  average ratio has a probability below {SURE}.
* **{AGREES} within x %**: the script says why a small difference is expected, such as another version of the decoder. The
  average ratio differs by no more than x %. So does every point, up to what chance explains (what is beyond x %, for all points
  together, has a probability of {BEYOND} or more).
* **{WEAK}**: the average ratio is not known to {100 * (SHARP - 1):.0f} % or better, so the numbers cannot tell.
* **{DIFFERS}**: everything else.

The table has only results of the first two kinds, with {{points}} of the numbers. {{outside}}

**Not everything agrees.** In {{open}} other comparisons (single curves or tables), from {{open_papers}} papers, ScaLERQEC and the paper do not
agree so far. The average ratio is less than 10 % off in {{near}} of them (there the errors are small enough to see it, or single
points are further away), 10 to 35 % in {{far}}, and more in {{most}}, up to a factor of 6 or more. Such a difference has many
possible reasons: a decoder that is not public, a setting that the paper does not mention, our reading of the text, or a
detail of our circuits. These comparisons are not in the table until the reason is known. {{refuted}} of them are on the page of their
paper, with all their numbers.

**Errors.** For every curve and table, [published/](../reproductions/published) says what the errors in the paper are, such as 95 %
intervals or one standard deviation. Where a paper does not say what its error bars mean, we say what we assumed, and what would
change.

**A verdict is about the curve or table that its row names, not about the paper as a whole.** {{others}} of the comparisons that do not
agree so far belong to {{partly}} papers in the table. The line with the title of such a paper says how many.

**Choices.** Some papers leave something open, such as a setting of the decoder. If we made such a choice after a look at the
published numbers, the note about the paper below the table says so, and what the alternative gives. Then "{AGREES}" means that
there is a reasonable reading of the paper that leads to its numbers. It is no independent test of this reading.

"""
PROOFS = """## Reproduced by a proof: {reproduced} of {every:,}{codes}

A number is **reproduced** if Lean has checked a derivation for both ends of it, or for its exact value, and also everything that
this rests on: the code, the program, the noise, the decoder, and that the circuit in the theorem is this program with this noise.
Samples do not count.{why}

We keep the statement and its derivation, line by line, and not the long proof behind them: Lean can make it again on your computer.

    python reproductions/theorems.py --again ColorFlips3    # about two minutes, with Lean 4

{bare}

| paper | numbers | reproduced | proved; the published value is outside the proved ends | open | of these: both ends for the circuit | one end for the circuit |
|---|---|---|---|---|---|---|
{rows}

    python reproductions/bounds.py 2307.10147   # each number between its ends, and what is still open
"""


def ends_of_papers(found: dict[str, Any], studies: dict[str, Study]) -> str:
    """A row for each paper, and closed: each number between its ends, and for each paper what its theorems say with a derivation."""
    from bounds import ABOUT_CODE, OUTSIDE, REPRODUCED, _key, beside, numbers, read, shots, where
    from theorems import closed, decoders, names, says, shown

    first, each, texts = list[str](), list[str](), list[str]()
    for paper, (kinds, count, _) in found.items():
        link = f"[{paper}](../reproductions/{script_of(paper).name})"
        done, codes, apart = sum(kinds[k] for k in REPRODUCED), kinds[ABOUT_CODE], [1.0]
        points = {_key(x): x for x in read(paper)["points"]}
        for number in numbers(paper, study=studies[paper]):
            point = points.get(_key({"item": number.item.name, "labels": number.known}))
            if point is None or point["kind"] not in (*REPRODUCED, OUTSIDE):
                continue
            low, high = (point[word]["value"] for word in ("lower", "upper"))
            apart.append(float(high) / float(low))
            ends = f"{low} to {high}"
            if low == high:  # with the digits that are shown
                ends = low if low.isdigit() else f"{low}, rounded"
            value = number.point["value"]
            theirs = f"{value:.3e}" if number.point.get("shots") else f"{value:.8g}"
            each.append(
                f"| {link} | {number} | {theirs} | {ends} | {where(number, shots(point))} |"
            )
        what = names(paper).format(n=done or codes)
        if done == 1:
            what = re.sub(r"^1 (rate|number|share|average)s\b", r"1 \1", what)
        far = f"{max(apart):.3g}" if max(apart) > 1.005 else "less than 1.0001"
        if done == kinds["exact"]:
            far = "exact" if done else ""
        share = f"{codes} statements about codes" if codes else f"{done} of {count}"
        if kinds[OUTSIDE]:
            share += f"; {kinds[OUTSIDE]} {OUTSIDE}"
        first.append(f"| {link} | {share} | {what} | {far} | {decoders(paper)} |")
        name, rows = closed(paper)
        off = ""
        if kinds[OUTSIDE]:
            off = f"{OUTSIDE[0].upper()}{OUTSIDE[1:]}: {'; '.join(beside(paper, studies[paper]))}."
        about = " ".join(filter(None, [off, says(paper), shown(paper)]))
        lines = (
            f"\n\nThe derivation of {name}, line by line:\n\n```text\n{rows}\n```" if rows else ""
        )
        title = f"{paper}: what the theorems say{' and a derivation' if rows else ''}"
        texts.append(f"<details><summary>{title}</summary>\n\n{about}{lines}\n\n</details>")
    return "\n".join(
        [
            "| paper | reproduced | what | upper end / lower end, at most | decoders in the theorem |",
            "|---|---|---|---|---|",
            *first,
            "",
            f"<details><summary>The {len(each)} numbers, each with its ends</summary>",
            "",
            "| paper | number | published | proved | the published value is |",
            "|---|---|---|---|---|",
            *each,
            "",
            "</details>",
            "",
            "\n\n".join(texts),
        ]
    )


def proofs(studies: dict[str, Study]) -> str:
    """The first part of the page: how many numbers have proved ends."""
    from bounds import (
        ABOUT_CODE,
        KINDS,
        OUTSIDE,
        REPRODUCED,
        all_closed,
        bare,
        programless,
        scoreboard,
        shut,
        waits,
    )

    found = {paper: scoreboard(paper, study) for paper, study in studies.items()}
    done = sum(kinds[k] for kinds, _, _ in found.values() for k in REPRODUCED)
    rows, rest = [], []
    for paper, (kinds, count, _) in found.items():
        good, off, both, one = (
            sum(kinds[k] for k in some)
            for some in (REPRODUCED, (OUTSIDE,), KINDS[3:4], KINDS[2:5:2])
        )
        if good or off or both or one:
            name = f"[{paper}](../reproductions/{script_of(paper).name})"
            rows.append(
                f"| {name} | {count} | {good} | {off or ''} | {count - good - off} | {both or ''} | {one or ''} |"
            )
        else:
            rest.append(count)
    if rest:
        rows.append(f"| the other {len(rest)} papers | {sum(rest):,} | 0 | | {sum(rest):,} | | |")
    why = "" if done else f" So far there is none: {waits([*studies])}."
    some = [
        x
        for x, (kinds, _, _) in found.items()
        if any(kinds[k] for k in (*REPRODUCED, OUTSIDE, ABOUT_CODE))
    ]
    if some:
        why += "\n\n" + ends_of_papers({paper: found[paper] for paper in some}, studies)
    every = sum(n for _, n, _ in found.values())
    less = programless(sum(map(bare, studies.values())), every)
    less = " ".join([less, *shut(all_closed(studies.values()), every)])
    codes = sum(kinds[ABOUT_CODE] for kinds, _, _ in found.values())
    return PROOFS.format(
        reproduced=done,
        codes=f", and {codes} statements about codes" if codes else "",
        every=every,
        why=why,
        bare=less,
        rows="\n".join(rows),
    )


def counts(refuted: Sequence[tuple[Study, Sequence[float]]]) -> dict[str, int]:
    """How many comparisons do not agree, with those that are here.

    Args:
        refuted: Studies with the average ratios of their curves and tables that are REFUTED.
    """
    off = [max(x, 1 / x) - 1 for _, some in refuted for x in some]
    more = sum(x < 0.1 for x in off), sum(0.1 <= x < 0.35 for x in off), sum(x >= 0.35 for x in off)
    return dict(
        open=OPEN + len(off),
        open_papers=OPEN_PAPERS + sum(not study.others for study, _ in refuted),
        refuted=len(off),
        **dict(zip(("near", "far", "most"), map(sum, zip(SPREAD, more)))),
    )


def page(studies: dict[str, Study]) -> str:
    """The text of docs/reproductions.md."""
    from run import verdict

    rows, notes, refuted = [], [], []
    points = every = papers = plain = outside = others = partly = 0
    for paper, study in studies.items():
        measured = [(item, *verdict(study, item)) for item in study.items]
        measured = [(item, result, pairs) for item, result, pairs in measured if pairs]
        if not measured:
            continue
        papers += 1
        every += sum(len(pairs) for _, _, pairs in measured)
        if bad := [result.ratio for item, result, _ in measured if not item.agrees]:
            refuted.append((study, bad))
        missing = study.others + len(bad)
        others += missing
        partly += missing > 0
        script = f"[{paper}](../reproductions/{script_of(paper).name})"
        rest = (
            ". *Not here: 1 other curve or table of this paper, which so far does not agree.*"
            if missing == 1
            else f". *Not here: {missing} other curves or tables of this paper, which so far do "
            "not agree.*"
        )
        rows.append(
            f"| **{script}** | **{study.title}**, {study.authors}, {study.journal}"
            f"{rest if missing else ''} | | | | |"
        )
        reasons: dict[str, list[str]] = {}
        for item, result, pairs in measured:
            if not item.agrees:
                continue
            points += len(pairs)
            values = [point["value"] for point, _ in pairs if point["value"] > 0]
            span = f"{min(values):.2g} to {max(values):.2g}" if values else ""
            ratio = (
                f"{result.ratio:.3f} ({result.low:.3f} to {result.high:.3f})"
                if math.isfinite(result.ratio)
                else ""
            )
            rows.append(f"| | {item.name} | {len(pairs)} | {span} | {ratio} | {result.text} |")
            if result.text == AGREES and result.high > 1.0001 * result.low:
                plain += 1
                outside += not result.low <= 1 <= result.high
            if item.why:
                reasons.setdefault(item.why.strip(), []).append(item.name)
        text = [f"*{'*, *'.join(names)}*: {why}" for why, names in reasons.items()]
        if study.said or text:
            notes.append(f"**{paper}.** {' '.join([study.said, *text]).strip()}\n")
    table = [
        "| paper | curve or table | points | published values | ours / published, with 95 % "
        "interval | verdict |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]
    said = (
        f'In {outside} of {plain} rows with the verdict "{AGREES}", 1\n'
        "is outside the 95 % interval of the ratio. Chance alone would lead to about "
        f"{plain / 20:.0f}. So some of our circuits or settings\n"
        "probably differ a little from those of the papers, although no single row proves it."
    )
    head = HEAD.format(
        proofs=proofs(studies),
        points=points,
        every=f"{every:,}",
        papers=papers,
        outside=said,
        others=others,
        partly=partly,
        **counts(refuted),
    )
    return head + "\n".join([*table, "## Notes", "", *notes])


def write(studies: dict[str, Study]) -> None:
    """Write the page."""
    text = page(studies)
    DOCUMENT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{DOCUMENT}: {text.count('| **[')} papers")
