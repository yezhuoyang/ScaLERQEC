"""Which shots are discarded: post-selection on detectors, on conditions of your own, and on the confidence of the decoder."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["detectors_with"]


def detectors_with(circuit: Any, tag: str) -> list[int]:
    """The numbers of the detectors that have this word in their tag, such as "flag" in ``DETECTOR[flag](3, 0, 1, 0) rec[-1]``. The circuit is one of Stim, or its text."""

    def walk(lines: Iterator[str]) -> tuple[int, NDArray[np.int64]]:
        """The number of detectors up to the end of the block, and those with the tag."""
        count, found = 0, [np.empty(0, np.int64)]
        for line in lines:
            if match := re.match(r"\s*DETECTOR(?:\[([^\]]*)\])?", line):
                if tag in (match[1] or "").split():
                    found.append(np.array([count]))
                count += 1
            elif match := re.match(r"\s*REPEAT(?:\[[^\]]*\])?\s+(\d+)", line):
                size, inside = walk(lines)
                found.append((count + size * np.arange(int(match[1]))[:, None] + inside).ravel())
                count += size * int(match[1])
            elif line.strip() == "}":
                break
        return count, np.concatenate(found)

    return walk(iter(str(circuit).splitlines()))[1].tolist()
