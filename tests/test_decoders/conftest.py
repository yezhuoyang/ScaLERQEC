"""The tests that run Lean need Lean itself and the compiled rules: ``scalerqec lean --build decoders``."""

import pytest

from scalerqec.language.lean import Installation
from scalerqec.specified import RULES


@pytest.fixture(scope="session")
def library() -> Installation:
    """Lean with the compiled rules."""
    found = RULES.look()
    if isinstance(found, str):
        pytest.skip(found)
    return found
