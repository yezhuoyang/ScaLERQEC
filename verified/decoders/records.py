"""Asks Lean about all decoders of `scalerqec.decoders`, and writes the answers into the package, for people who do not have
Lean.

    python verified/decoders/records.py    a few minutes, after `scalerqec lean --build decoders`

A test tells when this has to run again.
"""

import json

from scalerqec import decoders
from scalerqec.language.lean import fingerprint
from scalerqec.specified import RULES


def main() -> None:
    """Writes ``proofs.json``."""
    found, proved = [], {}
    for x in decoders.ours():
        x.check()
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
