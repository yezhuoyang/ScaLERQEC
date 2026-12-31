"""A Lean that stays. Most tests have a small program in its place, which answers in the same way."""

import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

import pytest

from scalerqec.language import build, lean, stay

FAKE = """
import json, sys, time
from pathlib import Path
print("started", file=open(sys.argv[1], "a"))
for line in sys.stdin:
    text = Path(line.strip()).read_text(encoding="utf-8")
    if "sleep" in text: time.sleep(60)
    if "end" in text: break
    print(json.dumps({"file": line.strip(), "said": text, "wrong": "wrong" in text}), flush=True)
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A pool of such programs, and a function that asks it."""
    monkeypatch.delenv("SCALERQEC_LEAN_STAY", raising=False)
    monkeypatch.delitem(sys.modules, "ipykernel", raising=False)  # another test can have loaded it
    monkeypatch.setattr(lean, "builds", lambda: tmp_path / "home")
    (tmp_path / "fake.py").write_text(FAKE, encoding="utf-8")
    command = [sys.executable, str(tmp_path / "fake.py"), str(tmp_path / "starts")]

    class Fake:
        pool = stay.Pool(1)

        def ask(self, text, imports=("A",), built="1", idle=30.0, wait=True, to=None):
            file = tmp_path / f"{abs(hash(text))}.lean"
            file.write_text(text, encoding="utf-8")
            words = command, {**os.environ}, imports, built, file
            return to(*words) if to else self.pool.ask(*words, idle, wait)

        @property
        def starts(self):
            file = tmp_path / "starts"
            return len(file.read_text().splitlines()) if file.exists() else 0

    yield (made := Fake())
    made.pool.close()
    stay.OWN.close()


def until(true, seconds=20):
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.02)
    assert true()


def test_one_run_answers_several_texts(fake):
    assert [fake.ask(x)["said"] for x in ("one", "two", "three")] == ["one", "two", "three"]
    assert fake.ask("wrong")["wrong"] and not fake.ask("one")["wrong"]
    assert fake.starts == 1 and len(fake.pool) == 1


def test_other_rules_have_a_run_of_their_own(fake):
    fake.ask("one")
    fake.ask("one", imports=("A", "B"))
    assert fake.starts == 2 and len(fake.pool) == 1  # there is room for one only
    fake.ask("one", imports=("A", "B"), built="2")  # the same rules, compiled again
    assert fake.starts == 3


def test_it_ends_if_nobody_asks(fake):
    fake.ask("one", idle=0.3)
    until(lambda: not len(fake.pool))
    assert fake.ask("two")["said"] == "two" and fake.starts == 2


def test_who_does_not_wait_gets_no_answer_at_first(fake):
    assert fake.ask("one", wait=False) is None
    until(lambda: fake.ask("one", wait=False) is not None)
    assert fake.starts == 1


def test_an_end_is_no_answer(fake):
    fake.ask("one")
    assert fake.ask("end") is None
    assert fake.ask("two")["said"] == "two" and fake.starts == 2


def test_nobody_waits_for_one_that_is_busy(fake):
    fake.ask("one")
    asks = Thread(target=fake.ask, args=("sleep",))
    asks.start()
    until(lambda: fake.pool._reading)
    assert fake.ask("two") is None
    (file,) = fake.pool._reading
    fake.pool.stop(file)
    asks.join(10)
    assert not asks.is_alive() and fake.ask("two")["said"] == "two"


def test_when_it_stays(monkeypatch):
    monkeypatch.delenv("SCALERQEC_LEAN_STAY", raising=False)
    monkeypatch.delitem(sys.modules, "ipykernel", raising=False)
    assert stay.seconds() == 0
    monkeypatch.setitem(sys.modules, "ipykernel", stay)
    assert stay.seconds() == stay.IDLE
    monkeypatch.setenv("SCALERQEC_LEAN_STAY", "20")
    assert stay.seconds() == 20
    monkeypatch.setenv("SCALERQEC_LEAN_STAY", "0")
    assert stay.seconds() == 0
    with stay.staying(7):
        assert stay.seconds() == 7
    assert stay.seconds() == 0


def test_a_common_one_for_several_programs(fake):
    assert not stay.on() and fake.ask("one", to=stay.ask) is None and not stay.leave()
    server = Thread(target=stay.serve, args=(30.0,))
    server.start()
    until(lambda: stay._place().exists())
    assert stay.on() and [fake.ask(x, to=stay.ask)["said"] for x in ("one", "two")] == [
        "one",
        "two",
    ]
    assert fake.starts == 1
    with pytest.raises(ValueError, match="there is one already"):
        stay.serve()
    assert stay.leave()
    server.join(10)
    assert not server.is_alive() and not stay._place().exists() and not stay.on()


def test_the_common_one_is_announced_with_all_that_it_needs(fake, monkeypatch):
    """A program that asks at once must not find half a file."""
    seen, write = [], Path.write_text

    def slowly(file, *args, **kwargs):
        seen.append(stay._place().exists())
        return write(file, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", slowly)
    server = Thread(target=stay.serve, args=(0.5,))
    server.start()
    server.join(10)
    assert seen == [False] and [*stay._place().parent.iterdir()] == []


def test_the_common_one_ends_by_itself(fake):
    server = Thread(target=stay.serve, args=(0.5,))
    server.start()
    server.join(10)
    assert not server.is_alive() and not stay._place().exists()


def test_what_is_left_of_a_common_one_does_no_harm(fake, monkeypatch):
    monkeypatch.setattr(build, "builds", lean.builds)
    place = stay._place()
    place.parent.mkdir(parents=True, exist_ok=True)
    for left in ("", "{}", '{"address": "nowhere", "key": "00"}'):
        place.write_text(left)
        assert fake.ask("one", to=stay.ask) is None
    assert build.report()["old"] == []


def _rules():
    from scalerqec.certify._lean import RULES

    return RULES.find()


@pytest.mark.skipif(_rules() is None, reason="needs Lean and the compiled rules")
def test_lean_itself(tmp_path, monkeypatch):
    rules = _rules()
    monkeypatch.setattr(stay, "_place", lambda: tmp_path / "stay.json")
    files = {}
    for name, says in (("good", "2 + 2 = 4"), ("bad", "2 + 2 = 5"), ("other", "1 + 1 = 2")):
        file = tmp_path / name / "Proof.lean"
        file.parent.mkdir()
        file.write_text(f"import LerProof.Show\ntheorem a : {says} := by decide\n#print axioms a\n")
        files[file] = 1
    with stay.staying():
        for _ in range(2):  # one after the other, in the same run
            said = {f.parent.name: a for file in files for f, a in rules.judge_all({file: 1})}
            assert {name: a.good for name, a in said.items()} == {
                "good": True,
                "bad": False,
                "other": True,
            }
            assert "is false" in said["bad"].text and all(a.ran for a in said.values())
        assert len(stay.OWN) == 1
        together = {f.parent.name: a.good for f, a in rules.judge_all(files)}
        assert together == {"good": True, "bad": False, "other": True}
    assert len(stay.OWN) == 0
    found = build.check([*files])
    assert [x["good"] for x in found["files"]] == [True, False, True] and not found["ok"]


def test_a_file_without_our_rules_is_refused(tmp_path):
    file = tmp_path / "Mine.lean"
    file.write_text("theorem a : 1 = 1 := rfl")
    with pytest.raises(ValueError, match="imports no rules of ScaLERQEC"):
        build.check([file])


def test_the_command(tmp_path):
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    env["PYTHONPATH"] = str(Path(stay.__file__).parents[2])
    run = [sys.executable, "-m", "scalerqec", "lean"]
    assert (
        "there was none"
        in subprocess.run([*run, "--leave"], env=env, capture_output=True, text=True).stdout
    )
    found = subprocess.run(
        [*run, "--stay", "0.01"], env=env, capture_output=True, text=True, timeout=60
    )
    assert found.returncode == 0 and "Lean stays" in found.stderr, found
