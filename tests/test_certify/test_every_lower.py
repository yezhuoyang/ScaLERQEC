"""The lower end for every decoder and every distance, compared with the best decoder for small graphs."""

import json
from math import comb
from pathlib import Path

import numpy as np
import pytest

from scalerqec.certify import LeanError
from scalerqec.certify import _lean as lean

TEXT = Path(__file__).with_name("lower.lean").read_text(encoding="utf-8")


def compiled(folder: Path, text: str) -> list[str]:
    (folder / "Lower.lean").write_text(text, encoding="utf-8", newline="\n")
    return lean.compile_file(folder, "Lower").messages


def best(places: int, edges: list[tuple[int, int]], p: float) -> float:
    """What the best decoder fails with: all sets of edges, and for each syndrome the less likely one of the two classes."""
    m = len(edges)
    sets = np.arange(2**m, dtype=np.int64)
    seen, errors = np.zeros_like(sets), np.zeros_like(sets)
    for i, (u, v) in enumerate(edges):
        bit = (sets >> i) & 1
        errors += bit
        # the near side has the number places + 1 and the far side the number places
        change = sum(1 << (0 if x == places + 1 else x + 1) for x in (u, v) if x != places)
        seen ^= bit * change
    weight = np.bincount(
        seen, weights=p**errors * (1 - p) ** (m - errors), minlength=2 ** (places + 1)
    )
    return float(np.minimum(weight[::2], weight[1::2]).sum())


def test_every_lower(library, tmp_path):
    said = compiled(tmp_path, TEXT)
    assert lean.axioms_of(said, "least") <= lean.AXIOMS
    *graphs, chosen = [json.loads(m) for m in said if m.startswith("[")]
    assert chosen == [comb(3, 2), comb(5, 3), comb(11, 6)]
    for (d, r), (places, *ends) in zip([(3, 1), (3, 3), (5, 1)], graphs, strict=True):
        edges = list(zip(ends[::2], ends[1::2], strict=True))
        assert (places, len(edges)) == ((d - 1) * (r + 1), (2 * d - 1) * r)
        k, p = (d + 1) // 2, 1e-3
        bound = (1 + d * (r - 1)) * comb(d, k) * p**k * (1 - p) ** (len(edges) - k)
        assert bound <= best(places, edges, p) <= 1.02 * bound


def test_all_files_fit_together(library, tmp_path):
    # no name is declared in two files: `lake build` compiles this file last
    text = (lean.SOURCES / "LerProof.lean").read_text(encoding="utf-8")
    assert compiled(tmp_path, text) == []


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("(1 + d * (r - 1))", "(1 + d * r)", id="one round more"),
        pytest.param("(odd : d % 2 = 1)", "(odd : d % 2 = 0)", id="even"),
        pytest.param("(2 * d - 1) * r - (d + 1) / 2", "d * r", id="fewer places"),
        pytest.param("noneOrOther", "otherAnswer", id="without the answer none"),
    ],
)
def test_refused(library, tmp_path, old, new):
    assert old in TEXT
    with pytest.raises(LeanError):
        compiled(tmp_path, TEXT.replace(old, new))
