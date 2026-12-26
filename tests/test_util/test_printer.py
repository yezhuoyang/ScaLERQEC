"""Tests for scalerqec.util.printer."""

import pytest

from scalerqec.util import format_with_uncertainty


@pytest.mark.parametrize(
    "value, std, text",
    [
        (0.00123, 0.00045, "1.23(+0.45)*10^-3"),
        (1.0, 0.25, "1.00(+0.25)*10^0"),
        (250, 1, "2.50(+0.01)*10^2"),
        (-0.02, 0.001, "-2.00(+0.10)*10^-2"),
        (1e-3, 1e-4, "1.00(+0.10)*10^-3"),
        (0.9999, 0.1, "1.00(+0.10)*10^0"),  # once 10.00(+1.00)*10^-1
        (9.996e-12, 0, "1.00(+0.00)*10^-11"),
        (0, 0.0123, "0(+1.23e-02)"),
    ],
)
def test_format(value, std, text):
    assert format_with_uncertainty(value, std) == text
