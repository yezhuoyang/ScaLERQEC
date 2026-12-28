"""A fair question about one interval."""

from typing import Any


def covers(answer: Any, truth: float, times: float = 2.5) -> bool:
    """Whether the 95 % interval of `answer`, made wider by this factor, contains the truth.

    A right 95 % interval misses the truth in one of twenty runs, so a test must not ask one interval
    for it: with other times on every computer, a run of all tests would often fail. Two and a half
    times as wide, it misses in about one of a million. Twice as wide was not enough: one of ten
    thousand, in about a hundred places. Whether the intervals are right as they are is a question
    for tests that count over many seeds.
    """
    low, high = (
        float(answer[end] if isinstance(answer, dict) else getattr(answer, end))
        for end in ("low", "high")
    )
    if low <= 0:
        # no failure was seen: 1 of 40 at `high`, and as rare as the above at 4 * `high`
        return low <= truth <= times**1.5 * high
    wider = (high / low) ** ((times - 1) / 2) * (1 + 1e-9)  # exact answers have rounding errors
    return low / wider <= truth <= high * wider
