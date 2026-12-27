"""The decoders that know their memory: does the text without comments give the same tree again, and does Lean print it, and give it
the same meaning?
"""

import pytest

from scalerqec import decoder_ir as ir
from scalerqec.decoder_text import FILES, MemoryProgram, written

from .in_lean import Refused, compiled, said

EVERYTHING = """
names i = x0, a = x1, b = x2, obs = x15 ;   -- a comment
words size = 0, turns = 6, room = 7 ;
numbers all = 4294967295, two = 2 ;
sandbox low = 8, turns = 6, room = 7 ;

def twice(p) ≔ { p ; p }

def least(x, y) ≔ (x · (x < y)) + (y * (x >= y))

def put(place, a) ≔ { place ← a ; require place = a }

def nothing ≔ { }

decoder Everything (g : Graph, s : Syndrome, mem : Memory) |= total, steps ≤ 70 ≔ {
  a ← 1 + 2 + size ; b ← (1 - two) - 3 ; b ← 1 - (two - 3) ; put(b, a & 7 & all) ;
  for i ← size down to 1 { twice({ a ← a ⊕ i ; b ← (b << 1) | (b >> 31) }) } ;
  if (a <± b) | (a ≤ b) { nothing } else { if a >± b { a ← least(a, b + 1) } } ;
  while ((a > 0) & (a ≠ 7)) & (a ≥± 0) { mem[8] ← a >>± 1 ; a ← mem[mem[8] − a] · 0 } ;
  put(mem[9], a ≤± b) ;
  return a + (b + 1)
}
"""


def tree(p: MemoryProgram) -> tuple:
    return p.name, p.names, p.box, p.parts, p.promises, p.steps, p.answer


@pytest.mark.parametrize(
    "text", [*(written(name).text for name in FILES), EVERYTHING], ids=[*FILES, "Everything"]
)
def test_the_printed_text_has_the_same_tree(text):
    one = MemoryProgram(text)
    again = MemoryProgram(str(one))
    assert tree(again) == tree(one) and again.program() == one.program()
    assert str(again) == str(one) != text and "--" not in str(one)


def test_how_it_is_printed():
    assert str(MemoryProgram(EVERYTHING)).endswith("""\
def twice(p) ≔ {
  p ;
  p
}

def least(x, y) ≔ (x·(x < y)) + (y·(x ≥ y))

def put(place, a) ≔ {
  place ← a ;
  require place = a
}

def nothing ≔ { }

decoder Everything (g : Graph, s : Syndrome, mem : Memory) ⊨ total, steps ≤ 70 ≔ {
  a ← 1 + 2 + size ;
  b ← (1 − two) − 3 ;
  b ← 1 − (two − 3) ;
  put(b, a & 7 & all) ;
  for i ← size down to 1 {
    twice({
      a ← a ⊕ i ;
      b ← (b << 1) | (b >> 31)
    })
  } ;
  if (a <± b) | (a ≤ b) { nothing } else { if a >± b { a ← least(a, b + 1) } } ;
  while (a > 0) & (a ≠ 7) & (a ≥± 0) {
    mem[8] ← a >>± 1 ;
    a ← mem[mem[8] − a]·0
  } ;
  put(mem[9], a ≤± b) ;
  return a + (b + 1)
}""")


def in_lean(tree: str) -> str:
    return f"""import DecoderProof.Memory
import DecoderProof.Text
open DecoderProof.IR
def written : Memory.Decoder := {tree}
"""


MEANING = '#eval IO.println ((written.program.map (·.text)).getD "nothing").quote\n'


def test_lean_prints_it_and_gives_it_the_same_meaning(library, tmp_path):
    """The library compares only the four decoders with its programs. Here is one with every sign."""
    one = MemoryProgram(EVERYTHING)
    text = in_lean(one.lean()) + f'#guard written.text = "{one}"\n' + MEANING
    (meaning,) = said(library, tmp_path, text)
    assert ir.parse(meaning) == one.program()


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"two", 2', '"two", 3'),
        ('.call "nothing" .none', '.call "twice" (.value (.number 1) .none)'),
        ('.binary "<±"', '.binary "<"'),
        ('"all", 4294967295', '"all", 4294967294'),
        ('false, "total"', 'true, "total"'),
    ],
)
def test_another_tree_has_another_text(library, tmp_path, old, new):
    one = MemoryProgram(EVERYTHING)
    assert old in one.lean()
    wrong = in_lean(one.lean().replace(old, new, 1))
    with pytest.raises(Refused, match="Expression|guard"):
        compiled(library, tmp_path, "Wrong", f'{wrong}#guard written.text = "{one}"\n')


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"two", 2', '"all", 2'),  # a name with two meanings
        ('"all", 4294967295', '"least", 4294967295'),  # a number and a part
        ('.call "least" (.value (.name "a")', '.call "least" (.value (.name "c")'),
        ('.assign (.name "a")', '.assign (.name "two")'),  # no place
        ('.call "nothing" .none', '.call "least" .none'),  # no statement
        ('.binary "<±"', '.binary "?"'),
    ],
)
def test_a_tree_without_a_meaning(library, tmp_path, old, new):
    tree = MemoryProgram(EVERYTHING).lean()
    assert old in tree
    assert said(library, tmp_path, in_lean(tree.replace(old, new, 1)) + MEANING) == ["nothing"]
