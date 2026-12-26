"""The command line: what it prints, its exit codes, and that wrong input gives one sentence and no
traceback.
"""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scalerqec import cli, tasks

MEMORY = ["--rounds", "3", "--noise", "SD6", "--p", "0.002"]


@pytest.fixture
def run(capsys, tmp_path, monkeypatch):
    """Runs a command in an empty folder, and returns the exit code, the output and the errors."""
    monkeypatch.chdir(tmp_path)

    def one(*arguments):
        code = cli.main([*map(str, arguments)])
        out, err = capsys.readouterr()
        assert "Traceback" not in out + err
        return code, out, err

    return one


def test_text_and_json_are_the_same_result(run):
    code, text, err = run("ler", "surface_code(3)", *MEMORY)
    assert code == 0 and text.startswith("LER = 5.713e-03") and not err
    code, text, err = run("ler", "surface_code(3)", *MEMORY, "--json")
    found = json.loads(text)
    assert (
        code == 0
        and not err
        and found["ler"] == 0.005713
        and "text" not in found
        and text.splitlines()[1] == ' "ler": 0.005713,'
    )


def test_a_whole_design_task(run, tmp_path):
    assert run("circuit", "surface_code(3)", *MEMORY, "--save", "old.stim")[0] == 0
    code, text, _ = run("check", "old.stim", "--code", "surface_code(3)")
    assert code == 0 and text.startswith("ok\n") and "distance of the circuit: 3" in text
    code, text, _ = run(
        "diagnose", "old.stim", "--seconds", 3, "--save", "old.json", "--html", "old.html"
    )
    assert (
        code == 0
        and "error budget" in text
        and str(tmp_path / "old.json") in text
        and (tmp_path / "old.html").exists()
    )
    assert "5: CX" in run("report", "old.json", "--section", "steps", "--limit", 6)[1]
    code, text, _ = run("report", "old.json", "--what-if", "CX=0.5,idle during readout=0", "--json")
    assert code == 0 and 0.3 < json.loads(text)["factor"] < 0.8
    code, text, _ = run(
        "compare",
        "old.stim",
        "noise=SD6; p=0.001; name=less noise",
        "--seconds",
        4,
        "--save",
        "both.json",
    )
    assert code == 0 and "less noise is better" in text and "power" in text
    assert (
        "less noise: " in run("report", "both.json", "--what-if", "noise=0.5")[1]
        and run("report", "both.json", "--design", "less noise", "--section", "sizes")[0] == 0
    )
    code, text, _ = run(
        "sweep",
        "surface_code(d)",
        "--sizes",
        "1,3",
        "--p",
        "0.002",
        "--noise",
        "SD6",
        "--target",
        "1e-3",
        "--rounds",
        "3",
        "--seconds",
        4,
    )
    assert "for 0.001 per round at p = 0.002" in text or code == 2  # d = 1 may be refused
    assert (
        run("codes")[1].startswith("codes and circuits")
        and "distance 3" in run("codes", "surface_code(3)")[1]
    )


def test_threshold(run):
    ask = [
        "threshold",
        "toric_code(d).code_capacity(f'X_ERROR({p})', basis='Z')",
        "--sizes",
        "3,5",
        "--p",
        "0.08,0.1,0.12",
        "--shots",
        "1000",
    ]
    assert run(*ask)[0] == 0
    code, text, _ = run(*ask, "--seconds", 0)
    assert code == cli.TIME and "The time was over" in text


def test_exit_codes_for_pipelines(run, monkeypatch):
    assert run("ler", "surface_code(3)", *MEMORY, "--below", "0.01")[0] == cli.OK
    assert run("ler", "surface_code(3)", *MEMORY, "--below", "0.001")[0] == cli.NO
    code, text, _ = run(
        "check",
        "surface_code(3)",
        *MEMORY,
        "--same-as",
        "surface_code(3).memory(4)",
        "--no-distance",
    )
    assert code == cli.NO and text.startswith("NOT ok")
    monkeypatch.setitem(
        tasks.TASKS,
        "ler",
        lambda **_: (_ for _ in ()).throw(ValueError("nothing was found: give more seconds")),
    )
    assert run("ler", "surface_code(3)") == (
        cli.TIME,
        "",
        "scalerqec: nothing was found: give more seconds\n",
    )


@pytest.mark.parametrize(
    ("arguments", "said"),
    [
        ([], "COMMAND. See: scalerqec --help"),
        (["fly"], "invalid choice: 'fly'"),
        (["ler"], "SOURCE. See: scalerqec ler --help"),
        (["ler", "nowhere.stim"], "there is no file"),
        (["ler", "surface_code(3)", "--p", "much"], "'much' is no number"),
        (["ler", "surface_code(3)", "--rounds", "2.5"], "'2.5' is no whole number"),
        (["ler", "surface_code(3)", "--p", "0.1"], "p needs a noise model"),
        (["ler", "surface_code(3)", "--rounds", "3"], "the circuit has no noise"),
        (["ler", "open('x')", *MEMORY], "unknown function 'open'"),
        (["ler", "surface_code(3)", "--postselect", "3-"], "'3-' is neither a detector"),
        (
            ["ler", "surface_code(3)", *MEMORY, "--postselect", "a"],
            "no detector of the circuit has this tag",
        ),
        (["compare", "surface_code(3)", *MEMORY], "2 to 20 variants"),
        (["compare", "surface_code(3)", "surface_code(3); p=x", *MEMORY], "p in the variant"),
        (["report", "nowhere.json"], "No such file"),
        (["report", "x.json", "--what-if", "CX"], "'CX' is not like CX=0.5"),
        (["skill", "nothing"], "unknown topic 'nothing'"),
        (["diagnose", "surface_code(3)", *MEMORY, "--html", "a.pdf"], "must end in .html"),
        (["ler", "surface_code(3)", *MEMORY, "--basis", "Y"], "invalid choice: 'Y'"),
    ],
)
def test_wrong_input_gives_one_sentence(run, arguments, said):
    code, out, err = run(*arguments)
    assert (
        code == cli.WRONG
        and not out
        and err.startswith("scalerqec: ")
        and said in err
        and err.count("\n") == 1
    )
    if arguments and arguments[0] not in ("skill", "fly"):
        code, out, err = run(*arguments, "--json")
        assert code == cli.WRONG and not out and said in json.loads(err)["error"]


def test_a_circuit_from_the_standard_input(run, monkeypatch):
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("R 0\nX_ERROR(0.25) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    )
    assert run("ler", "-")[1].startswith("LER = 2.500e-01")


def test_variants():
    assert cli._variant("my.stim") == {"source": "my.stim"}
    assert cli._variant("a = 3; surface_code(a); decoder=bposd; name=x = y; p=0.1") == {
        "source": "a = 3; surface_code(a)",
        "decoder": "bposd",
        "name": "x = y",
        "p": 0.1,
    }
    program = "p = Program(); a = p.block(surface_code(3)); p.idle(3)"
    assert cli._variant(f"{program}; noise=SD6; p=0.1") == {
        "source": program,
        "noise": "SD6",
        "p": 0.1,
    }
    assert cli._selection("flag, 7") == ["flag", 7]
    assert cli._variant("rounds=5;postselect=0-2,L1; noise=NoiseModel(p, p_idle=0)") == {
        "rounds": 5,
        "postselect": [0, 1, 2, "L1"],
        "noise": "NoiseModel(p, p_idle=0)",
    }


def test_help_and_the_skill(run, capsys, tmp_path):
    for command in [], *([name] for name in (*tasks.TASKS, "serve", "skill")):
        with pytest.raises(SystemExit) as done:
            cli.main([*command, "--help"])
        assert done.value.code == 0 and "usage: scalerqec" in capsys.readouterr().out
    assert run("skill")[1].startswith("---\nname: scalerqec") and run("skill", "mistakes")[
        1
    ].startswith("# Mistakes")
    code, text, _ = run("skill", "--install", "skills")
    assert (
        code == 0
        and "wrote " in text
        and {path.name for path in (tmp_path / "skills" / "scalerqec").rglob("*.md")}
        == {"SKILL.md", *(f"{name}.md" for name in cli.topics() if name != "start")}
    )
    assert run("skill", "--install", "skills")[0] == 0  # again, for a new version


def test_the_server_says_what_it_needs(run, monkeypatch):
    for name in [
        name for name in sys.modules if name == "scalerqec.mcp" or name.startswith("mcp.")
    ]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mcp", None)
    code, _, err = run("serve")
    assert code == cli.WRONG and 'pip install "scalerqec[mcp]"' in err


def test_the_command_as_a_program(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "scalerqec", "ler", "nowhere.stim"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        encoding="utf-8",
        env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).parent.parent)},
    )
    assert (
        done.returncode == 2
        and done.stderr.startswith("scalerqec: there is no file")
        and not done.stdout
    )
