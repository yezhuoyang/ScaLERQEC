"""Asks Lean about all decoders of `scalerqec.decoders`, and about the examples in docs/decoders.md, and writes the
answers into the package, for people who do not have Lean.

    python verified/decoders/records.py    a few minutes, after `scalerqec lean --build decoders`

A test tells when this has to run again.
"""

import json
import re
from pathlib import Path

import stim

from scalerqec import decoders
from scalerqec.decoder_language import WrittenDecoder, decoder
from scalerqec.language import check_all
from scalerqec.language.lean import fingerprint
from scalerqec.specified import RULES, DecoderProof

PAGE = Path(__file__).parents[2] / "docs/decoders.md"


def documented() -> list[WrittenDecoder]:
    """The decoders that docs/decoders.md writes. With a record, everybody can run them."""
    text = PAGE.read_text(encoding="utf-8")
    return [
        decoder(x)
        for x in re.findall(r'^\w+ = decoder\("""\n(.*?)"""\)', text, re.MULTILINE | re.DOTALL)
    ]


def shown() -> DecoderProof:
    """The proof that the page prints: its first decoder, for its first circuit."""
    text = re.search(
        r'^three = stim\.Circuit\("""\n(.*?)"""\)',
        PAGE.read_text(encoding="utf-8"),
        re.MULTILINE | re.DOTALL,
    )
    assert text is not None
    circuit = stim.Circuit(text[1])
    return documented()[0].compile(unproved=True)(circuit.detector_error_model()).proof


def proofs() -> list[DecoderProof]:
    """All that have a record."""
    return [*(x.proof for x in [*decoders.ours(), *documented()]), shown()]


def main() -> None:
    """Writes ``proofs.json``."""
    found, proved, ours = [], {}, proofs()
    check_all(ours, again=True)
    for x in ours:
        answer = x.answer
        if answer is None or not answer.good or not answer.here:
            raise SystemExit(f"Lean does not accept {x.of.name}: {answer and answer.text}")
        found.append(answer)
        proved[fingerprint(x.lean)] = answer.rules
        print(x.text, flush=True)
    whole = {"lean": found[0].lean, "day": max(a.day for a in found)}
    text = json.dumps({**whole, "proved": dict(sorted(proved.items()))}, indent=1)
    RULES.records.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
