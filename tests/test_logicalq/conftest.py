import pytest

from scalerqec.logicalq import _lean


@pytest.fixture
def without_lean(monkeypatch, tmp_path):
    """No Lean, and no records."""
    (tmp_path / "none.json").write_text('{"proved": []}')
    monkeypatch.setattr(_lean, "RECORDS", tmp_path / "none.json")
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    return tmp_path
