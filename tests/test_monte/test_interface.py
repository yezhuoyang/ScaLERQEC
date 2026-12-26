"""scalerqec.interface: text files of shots as JSON."""

import json

import numpy as np
import pytest
import stim

from scalerqec import interface


def test_a_file_of_stim_is_converted(tmp_path, monkeypatch, capsys):
    path, rng = tmp_path / "shots.txt", np.random.default_rng(1)
    det, obs = rng.random((50, 9)) < 0.5, rng.random((50, 1)) < 0.5
    stim.write_shot_data_file(
        data=np.concatenate([det, obs], axis=1), path=path, format="01", num_measurements=10
    )
    path.write_text(path.read_text() + "\n")  # blank lines are skipped
    assert interface.read_file(path) == (det.tolist(), obs.tolist())
    monkeypatch.setattr("sys.argv", ["interface.py", str(path)])
    interface.main()
    assert json.loads(capsys.readouterr().out) == [det.tolist(), obs.tolist()]


@pytest.mark.parametrize(
    "text, message",
    [("010\n01x\n", "'01x'"), ("0 1\n", "'0 1'"), ("010\n01\n", "different lengths")],
)
def test_other_files_are_refused(tmp_path, text, message):
    path = tmp_path / "shots.txt"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        interface.read_file(path)
