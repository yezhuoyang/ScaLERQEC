"""The guide for AI agents and its documentation: all examples run, all fields of the answers are
described, and the files are where agents look for them.
"""

import json
import re
import shlex
from pathlib import Path

import pytest

from scalerqec import cli, tasks
from scalerqec.language.python import run

DOCUMENT = Path(__file__).parent.parent.parent / "docs" / "agents.md"
FILES = [*cli.topics().values(), DOCUMENT]
SLOW = re.compile(r"--seconds \d+")
BLOCKS = re.compile(r"^```(python|bash)\n(.*?)^```", re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize("file", FILES, ids=lambda file: file.stem)
def test_all_examples_run(file, tmp_path, monkeypatch, capsys):
    if not file.exists():
        pytest.skip("this copy has no docs folder")
    monkeypatch.chdir(tmp_path)
    names, commands = {}, 0
    if file.stem == "views":  # its examples go on from the first theorem in the text about proofs
        blocks = (block for _, block in BLOCKS.findall(cli.guide("proofs")))
        run(next(block for block in blocks if "@theorem" in block), "proofs.md", names)
    for language, block in BLOCKS.findall(file.read_text(encoding="utf-8")):
        if language == "python":
            run(block, file.name, names)
            continue
        for line in block.splitlines():
            words = shlex.split(SLOW.sub("--seconds 6", line), comments=True)
            if words and words[0] == "scalerqec":
                commands += 1
                code = cli.main(words[1:])
                assert code == 0, (line, capsys.readouterr())
            else:
                assert not words or words[0] in ("pip", "claude", "codex"), line
    assert commands or file.stem in ("fields", "notebook", "views")


def test_the_front_matter_is_what_agents_need():
    text = cli.guide()
    head = re.match(r"---\nname: (\S+)\ndescription: (.+)\n---\n", text)
    assert (
        head
        and head[1] == cli.SKILL.name == "scalerqec"
        and 200 < len(head[2]) < 1024
        and ": " not in head[2]
    )
    assert len(text.splitlines()) < 200
    links = re.findall(r"\]\((references/\w+\.md)\)", text)
    assert {(cli.SKILL / link).stem for link in links} == {*cli.topics()} - {"start"} and all(
        (cli.SKILL / link).is_file() for link in links
    )


def test_the_five_steps_are_those_of_the_documentation():
    page = DOCUMENT.parent / "one_example.md"
    if not page.exists():
        pytest.skip("this copy has no docs folder")

    def steps(text):
        return re.findall(r"^\d\. \*\*.*(?:\n   .*)*", text, re.MULTILINE)

    assert len(steps(cli.guide("proofs"))) == 5
    assert steps(cli.guide("proofs")) == steps(page.read_text(encoding="utf-8"))


def test_the_files_are_part_of_the_package():
    file = Path(__file__).parent.parent.parent / "pyproject.toml"
    text = file.read_text(encoding="utf-8")
    assert (
        '"skills/scalerqec/*.md"' in text
        and '"skills/scalerqec/references/*.md"' in text
        and 'scalerqec = "scalerqec.cli:main"' in text
    )


def test_all_commands_and_sections_are_in_the_guide():
    everything = "\n".join(cli.guide(topic) for topic in cli.topics())
    assert not [name for name in tasks.TASKS if f"scalerqec {name}" not in everything]
    assert not [name for name in tasks.SECTIONS if f"`{name}`" not in everything] and not [
        name for name in tasks.DECODERS if f"`{name}`" not in everything
    ]


def keys(x):
    """All names of fields, but not those that are data, such as the names of kinds of noise."""
    if isinstance(x, dict):
        for key, value in x.items():
            yield key
            if key not in (
                "kinds",
                "sizes",
                "shares",
                "what_if",
                "selection",
                "operations",
                "sections",
                "decoders",
                "counts",
                "ends",
                "mistakes",
            ):
                yield from keys(value)
    elif isinstance(x, list):
        for value in x[:3]:
            yield from keys(value)


def test_every_field_is_described(tmp_path):
    known = {
        name
        for text in re.findall(r"`([^`]+)`", cli.guide("fields"))
        for name in re.findall(r"\w+", text)
    } | {"format", "id"}
    report, both, third = (str(tmp_path / name) for name in ("a.json", "b.json", "c.json"))
    program = (Path(__file__).parent / "zero.txt").read_text(encoding="utf-8")
    ask = dict(rounds=3, noise="SD6", p=0.002, seconds=3)
    results = [
        tasks.ler("surface_code(3)", scales=[1, 0.5], below=0.1, postselect=[0], **ask),
        tasks.ler("surface_code(3)", method="monte_carlo", **ask),
        tasks.diagnose(
            "surface_code(3)", save=report, page=str(tmp_path / "a.html"), postselect=[0], **ask
        ),
        tasks.report(report, what_if={"CX": 0.5}),
        tasks.ler(program, noise="SD6", p=0.01, seconds=3),
        tasks.diagnose(program, noise="SD6", p=0.01, seconds=6, save=third),
        *(tasks.report(file, section=x) for file in (report, third) for x in tasks.SECTIONS),
        tasks.compare([{"source": "surface_code(3)"}, {"noise": "SI1000"}], save=both, **ask),
        tasks.report(both),
        tasks.report(both, what_if={"CX": 2}),
        tasks.sweep(
            "surface_code(d)", sizes=[3, 5], ps=[0.004], noise="SD6", target=1e-9, seconds=4
        ),
        tasks.threshold(
            "surface_code(d)", sizes=[3, 5], ps=[0.004, 0.006], noise="SD6", shots=1000, seconds=0
        ),
        tasks.check(
            "surface_code(3)",
            rounds=3,
            noise="SD6",
            p=0.002,
            code="surface_code(3)",
            same_as="surface_code(3).memory(3)",
        ),
        tasks.circuit("surface_code(3)", rounds=1),
        tasks.codes(),
        tasks.codes("surface_code(3)", matrices=True),
    ]
    assert not {key for result in results for key in keys(result)} - known - {"text"}
    formats = {result["format"] for result in results}
    assert not [name for name in formats if name not in cli.guide("fields")], (
        "a format that is not described"
    )
    json.dumps(results, allow_nan=False)
