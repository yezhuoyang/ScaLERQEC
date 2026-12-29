"""The curves of a paper with everything that is known about them: published, measured with each method, and proved.

`pictures(study, rows, proved)` gives a `scalerqec.Summary` for each chart. The page of a paper draws them, and
`papers.opened(["2204.13834"]).papers[0].pictures` gives them to a program.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import methods
from compare import Study
from compare import labels as labels_of
from rows import Row, _value

from scalerqec import Summary
from scalerqec.claims.syntax import Values

MANY = 8
"""A chart has not more curves than this. With more, there is one chart for each value of another label."""
FEWEST = 3
"""A curve needs so many places."""
ROUNDED = 6e-5
"""The results of `methods.py` have five digits, and their intervals allow for it."""


def _labels(row: Row) -> dict[str, Any]:
    if row.point:
        return labels_of(row.point)
    return {x.name: _value(x) for x in row.claim.over if isinstance(x, Values)}


def _text(x: Any) -> str:
    """``9`` and not ``9.0``."""
    return str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)


def _method(how: str) -> str:
    """The name of the method at the beginning of ``monte_carlo, 1000 shots``."""
    word = how.replace(",", " ").split()[0] if how.strip() else ""
    return (
        word
        if word
        in {
            "monte_carlo",
            "exact",
            "min_weight",
            "ladder",
            "stratified",
            "splitting",
            "importance",
            "sectors",
        }
        else "ScaLERQEC"
    )


class _Known:
    """What was found for a published number, by its value and its labels."""

    def __init__(self) -> None:
        self.by_value: dict[float, list[tuple[dict[str, Any], Any]]] = defaultdict(list)

    def add(self, value: float, labels: dict[str, Any], found: Any) -> None:
        self.by_value[float(value)].append((labels, found))

    def get(self, value: float, labels: dict[str, Any]) -> Any:
        for known, found in self.by_value.get(float(value), []):
            if all(known[k] == x for k, x in labels.items() if k in known):
                return found
        return None


def _places(rows: Sequence[Row], labels: Sequence[dict[str, Any]]) -> tuple[str, list[str]] | None:
    """Which label is the horizontal axis, and which others tell the curves apart."""
    if not rows:
        return None
    different = {k: {_text(x.get(k)) for x in labels} for k in labels[0]}
    keys = [k for k, x in different.items() if len(x) > 1]
    numbers = [
        k
        for k in keys
        if all(
            isinstance(x.get(k), (int, float)) and not isinstance(x.get(k), bool) and x[k] > 0
            for x in labels
        )
    ]
    if "p" in numbers and len(different["p"]) >= FEWEST:
        along = "p"
    else:
        along = max(numbers, key=lambda k: len(different[k]), default="")
    if not along or len(different[along]) < FEWEST:
        return None
    return along, [k for k in keys if k != along]


def _charts(
    rows: Sequence[Row], title: str, known: _Known, ends: _Known, says: str
) -> list[Summary]:
    labels = [_labels(row) for row in rows]
    places = _places(rows, labels)
    if places is None:
        return []
    along, others = places
    names = [", ".join(f"{k} = {_text(x.get(k))}" for k in others) for x in labels]
    if len(set(names)) > MANY:
        by = max(others, key=lambda k: len({str(x.get(k)) for x in labels}))
        parts: dict[str, list[Row]] = defaultdict(list)
        for row, x in zip(rows, labels, strict=True):
            parts[_text(x.get(by))].append(row)
        some = [
            _charts(part, ", ".join(filter(None, (title, f"{by} = {value}"))), known, ends, says)
            for value, part in parts.items()
        ]
        return [chart for charts in some for chart in charts]
    published: dict[str, dict[float, Any]] = defaultdict(dict)
    found: dict[str, dict[str, dict[float, Any]]] = defaultdict(lambda: defaultdict(dict))
    proved: dict[str, dict[float, Any]] = defaultdict(dict)
    for row, x, name in zip(rows, labels, names, strict=True):
        theirs, at = row.claim.theirs, float(x[along])
        value = float(row.point["value"]) if row.point else float(theirs)
        published[name][at] = (value, min(theirs.low, value), max(theirs.high, value))
        for case in row.cases:
            if case.found is not None and float(case.found) > 0:
                one = float(case.found)
                found[name][_method(case.how)][at] = (
                    one,
                    min(case.found.low, one),
                    max(case.found.high, one),
                )
        for method, (one, low, high) in (known.get(value, x) or {}).items():
            wide = (min(low, one) * (1 - ROUNDED), max(high, one) * (1 + ROUNDED))
            found[name][method].setdefault(at, (one, *wide))
        if pair := ends.get(value, x):
            proved[name][at] = pair
    if all(len(x) < FEWEST for x in published.values()):
        return []
    chart = Summary(title, x=along, rate=says)
    for name in dict.fromkeys(names):
        chart = chart.published(name, published[name])
        for method, values in found[name].items():
            chart = chart.measured(name, values, by=method)
        if proved[name]:
            chart = chart.proved(name, proved[name])
    return [chart]


def pictures(study: Study, rows: Sequence[Row], proved: dict[str, Any]) -> dict[str, list[Summary]]:
    """For each curve or table of the paper its charts. A table with few places has none."""
    measured = methods.results(study.paper)
    published = study.published() if measured else {}  # a study can have no file
    known, ends = _Known(), _Known()
    values = {
        (name, methods.text_of(point)): point["value"]
        for name, item in published.items()
        for point in item["points"]
    }
    for x in measured:
        if value := values.get((x["item"], methods.text_of(x["labels"]))):
            known.add(value, x["labels"], x["methods"])
    for x in proved["rows"]:
        pair = tuple(None if end is None else float(end) for end in x["ends"])
        ends.add(x["published"], x["labels"], pair)
    kinds: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if (
            row.claim.value
            and row.claim.theirs
            and float(row.claim.theirs) > 0
            and len(row.cases) == 1
        ):
            kinds[row.what][row.group.name].append(row)
    made = {}
    for what, groups in kinds.items():
        charts = []
        for name, some in groups.items():
            says = some[0].claim.at or str(some[0].claim.of)
            charts += _charts(some, name if len(groups) > 1 else "", known, ends, says)
        if charts:
            made[what] = charts
    return made
