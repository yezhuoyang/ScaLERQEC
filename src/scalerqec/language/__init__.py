"""What all languages of ScaLERQEC have in common, and the lowest one of them.

==============  ==================================================================
`source`        places in a text, and errors that name them
`reader`        signs and their second spelling, tokens
`expressions`   numbers, names, sums, products, parameters and promises
`shown`         colors in a terminal and in a notebook
`latex`         the same for a paper
`forms`         texts with a fixed form, which are written and read back by one description
`checked`       specification, program, proof and status: the interface of everything
`lean`          asking Lean, and records of proofs
`hoare`         the rules of Hoare logic, for programs and for decoders
==============  ==================================================================

`clifford` is the lowest language: circuits of Stim, with names for results and with decisions. `rules` checks them before
they run. Programs and codes are in `scalerqec.logicalq`.
"""

from . import clifford, rules
from .checked import Checked, Numbered, Unproved, Written, check_all
from .expressions import Expressions, Promise
from .lean import Library
from .reader import ASCII, Reader
from .shown import Shown, Text
from .source import LanguageError, Node, Place

__all__ = [
    "ASCII",
    "Checked",
    "Expressions",
    "LanguageError",
    "Library",
    "Node",
    "Numbered",
    "Place",
    "Promise",
    "Reader",
    "Shown",
    "Text",
    "Unproved",
    "Written",
    "check_all",
    "clifford",
    "rules",
]
