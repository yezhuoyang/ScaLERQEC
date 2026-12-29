"""Asks Lean about all decoders of `scalerqec.decoders`, and about the examples in docs/decoders.md, in its reference
and in the description of `scalerqec.decoder_language`, and writes the answers into the package, for people who do not
have Lean.

    python verified/decoders/records.py    a few minutes, after `scalerqec lean --build decoders`
    python verified/decoders/records.py --output trial.json    a trial: the package stays as it is

A test tells when this has to run again.
"""

import json
import re
import sys
from pathlib import Path

import stim

from scalerqec import decoder_language, decoders
from scalerqec.decoder_language import WrittenDecoder, decoder
from scalerqec.language import check_all
from scalerqec.language.lean import fingerprint
from scalerqec.language.python import run
from scalerqec.specified import RULES, AboutDecoders

DOCS = Path(__file__).parents[2] / "docs"
PAGE = DOCS / "decoders.md"
REFERENCE = DOCS / "decoders_reference.md"
SEARCHES = (1, 2, 3, 5, 6, 7, 8)
"""For which numbers of errors `fewest` has a record, besides 4."""


def pages() -> str:
    """Both pages about decoders."""
    return "\n".join(page.read_text(encoding="utf-8") for page in (PAGE, REFERENCE))


def documented() -> list[WrittenDecoder]:
    """The decoders that the pages write. With a record, everybody can run them."""
    text = pages()
    found, names = [], {name: getattr(decoder_language, name) for name in decoder_language.__all__}
    for name in re.findall(r"^@decoder\ndef (\w+)", text, re.MULTILINE):
        helper = r"(?:^def G\(g\):[^\n]*\n(?: [^\n]*\n)+\n)?"
        source = re.search(
            rf"{helper}^@decoder\ndef {name}\(.*?\n    return [^\n]*\n",
            text,
            re.MULTILINE | re.DOTALL,
        )
        assert source is not None
        run(source[0], f"{PAGE.name}: {name}", here := dict(names))
        found.append(here[name])
    return found


def described() -> WrittenDecoder:
    """The decoder at the top of the module `scalerqec.decoder_language`."""
    text = re.search(r"decoder\('''\n(.*?)'''\)", decoder_language.__doc__ or "", re.DOTALL)
    assert text is not None
    return decoder(text[1])


def circuits() -> list[stim.Circuit]:
    """The circuits for the first two decoders of the pages: three qubits, and the five-qubit code."""
    text = pages()
    look = re.search(r'^look = "(.*?)"', text, re.MULTILINE)
    assert look is not None
    made = r'^\w+ = stim\.Circuit\(f?"""\n(.*?)"""\)'
    found = re.findall(made, text, re.MULTILINE | re.DOTALL)
    return [stim.Circuit(x.replace("{look}", look[1])) for x in found[:2]]


def shown() -> list[AboutDecoders]:
    """What is proved about these decoders for these circuits."""
    return [
        x.compile(unproved=True)(c.detector_error_model()).proof
        for x, c in zip(documented(), circuits(), strict=False)
    ]


def proofs() -> list[AboutDecoders]:
    """All that have a record."""
    searches = [decoders.fewest(errors) for errors in SEARCHES]
    return [
        *(x.proof for x in [*decoders.ours(), *searches, *documented(), described()]),
        *shown(),
    ]


def main() -> None:
    """Writes ``proofs.json``, or the file after ``--output``."""
    records = Path(sys.argv[2]) if sys.argv[1:2] == ["--output"] else RULES.records
    found, proved, ours = [], {}, proofs()
    check_all(ours, again=True)
    for x in ours:
        answer = x.answer
        if answer is None or not answer.good or not answer.here:
            raise SystemExit(f"Lean does not accept {x._subject}: {answer and answer.text}")
        found.append(answer)
        proved[fingerprint(x.lean)] = answer.rules
        print(x.text, flush=True)
    whole = {"lean": found[0].lean, "day": max(a.day for a in found)}
    text = json.dumps({**whole, "proved": dict(sorted(proved.items()))}, indent=1)
    records.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
