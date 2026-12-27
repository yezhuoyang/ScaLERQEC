from dataclasses import replace

import pytest

from scalerqec.logicalq._lean import RULES, Proved
from scalerqec.QEC import noisemodel


@pytest.fixture
def without_lean(monkeypatch, tmp_path):
    """No Lean, and no records."""
    (tmp_path / "none.json").write_text('{"proved": {}}')
    monkeypatch.setattr(Proved, "library", replace(RULES, records=tmp_path / "none.json"))
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    noisemodel._model.cache_clear()  # the published models may know their record from an earlier test
    return tmp_path
