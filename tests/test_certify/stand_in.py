"""Stands for ``lean`` in tests that run without it. It gives the answers that the real Lean has given to the
same files: the exit code, the messages, and the texts that a proof writes.

``STAND_IN`` is the folder with them, one file for each module. A module without an answer is accepted in
silence. As Lean does, it wants the modules that a file imports: those of the library, and in the folder of
the proof the compiled ones. With ``STAND_IN_LEAN``, the path of the real Lean, it asks this one instead, and
keeps what it says: ``answers.json`` was made in this way.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def refuse(text: str) -> dict:
    said = {"data": text, "pos": {"column": 0, "line": 1}, "severity": "error"}
    return {"exit": 1, "said": [json.dumps(said)]}


def missing(text: str) -> str | None:
    """The first module that the file imports and that is not there."""
    project = Path(os.environ["LEAN_PATH"].split(os.pathsep)[0]).parents[3]
    for name in re.findall(r"^import (\S+)", text, re.MULTILINE):
        file = name.replace(".", "/")
        here = Path(f"{file}.lean").exists()
        found = Path(f"{file}.olean") if here else project / f"{file}.lean"
        if not found.exists() and not name.startswith("Lean."):
            return name
    return None


def ask(command: list[str]) -> dict:
    """What the real Lean says, and which texts are new or have changed."""

    def texts() -> dict[str, str]:
        return {f.name: f.read_text(encoding="utf8") for f in Path().glob("*.txt")}

    before = texts()
    run = subprocess.run(command, capture_output=True, text=True, encoding="utf8")
    wrote = {name: text for name, text in texts().items() if before.get(name) != text}
    return {
        "exit": run.returncode,
        "said": run.stdout.splitlines(),
        "error": run.stderr,
        "wrote": {name: text.splitlines() for name, text in wrote.items()},
    }


def main() -> int:
    answers, arguments = Path(os.environ["STAND_IN"]), sys.argv[1:]
    file = Path(arguments[-1])
    text, stored = file.read_text(encoding="utf8"), answers / f"{file.stem}.json"
    names = ("LEAN_PATH", "LEAN_NAT_MAX_SIZE", "ELAN_TOOLCHAIN")
    call = {"module": file.stem, "arguments": arguments} | {n: os.environ.get(n) for n in names}
    # a file for each call: on Windows, programs that write at the end of one file at the same time
    # overwrite each other
    log = answers / "asked" / f"{time.time_ns()}-{os.getpid()}.part"
    log.write_text(json.dumps(call), encoding="utf8")
    log.rename(log.with_suffix(".json"))  # nobody reads half of it
    if real := os.environ.get("STAND_IN_LEAN"):
        answer = {"text": text.splitlines(), **ask([real, *arguments])}
        stored.write_text(json.dumps(answer), encoding="utf8")
    elif name := missing(text):
        answer = refuse(f"unknown module prefix '{name}'")
    else:
        answer = json.loads(stored.read_text(encoding="utf8")) if stored.exists() else {}
        if answer.get("text", text.splitlines()) != text.splitlines():
            answer = refuse("this is not the file for which there is an answer")
        time.sleep(answer.get("wait", 0))
        for name, lines in answer.get("wrote", {}).items():
            Path(name).write_text("".join(f"{x}\n" for x in lines), encoding="utf8", newline="\n")
        if not answer.get("exit"):
            file.with_suffix(".olean").touch()
    for stream, lines in (
        (sys.stdout, answer.get("said", [])),
        (sys.stderr, [answer.get("error", "")]),
    ):
        stream.reconfigure(encoding="utf8")
        stream.write("\n".join(lines))
    return answer.get("exit", 0)


if __name__ == "__main__":
    sys.exit(main())
