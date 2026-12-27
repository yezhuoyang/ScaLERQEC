"""Asks Lean about all decoders of `scalerqec.decoders`, and about the examples in docs/decoders.md, and writes the
answers into the package, for people who do not have Lean.

    python verified/decoders/records.py    a few minutes, after `scalerqec lean --build decoders`

A test tells when this has to run again.
"""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from scalerqec import decoders
from scalerqec.decoder_language import WrittenDecoder
from scalerqec.language import check_all
from scalerqec.language.lean import fingerprint
from scalerqec.specified import RULES

PAGE = Path(__file__).parents[2] / "docs/decoders.md"


def documented() -> list[WrittenDecoder]:
    """The decoders that docs/decoders.md writes. With a record, everybody can run them."""
    found = []
    with TemporaryDirectory() as folder:
        for n, block in enumerate(
            re.findall(
                r"^```python\n(.*?)^```", PAGE.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL
            )
        ):
            if re.search(r"^@decoder\(|= decoder_language\.decoder\(", block, re.MULTILINE):
                source = block.partition("\nprint(")[0]
                file = Path(folder, f"example_{n}.py")  # a Python function reads its own source
                file.write_text(source, encoding="utf-8")
                names: dict = {}
                exec(compile(source, file, "exec"), names)
                found += [x for x in names.values() if isinstance(x, WrittenDecoder)]
    return found


def main() -> None:
    """Writes ``proofs.json``."""
    found, proved, ours = [], {}, [*decoders.ours(), *documented()]
    check_all((x.proof for x in ours), again=True)
    for x in ours:
        answer = x.proof.answer
        if answer is None or not answer.good or not answer.here:
            raise SystemExit(f"Lean does not accept {x.name}: {answer and answer.text}")
        found.append(answer)
        proved[fingerprint(x.lean)] = answer.rules
        print(x.text, flush=True)
    whole = {"lean": found[0].lean, "day": max(a.day for a in found)}
    text = json.dumps({**whole, "proved": dict(sorted(proved.items()))}, indent=1)
    RULES.records.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
