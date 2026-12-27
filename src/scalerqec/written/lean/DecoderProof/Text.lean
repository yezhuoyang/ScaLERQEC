import DecoderProof.Safe
/-!
# DecoderIR as text

`p.text` is the program `p` in the form that people read and that `scalerqec.decoder_ir` parses.  A program from outside is given to
Lean as a term.  When a claim about it is checked, its text is printed from this term, so what is printed is what was checked.
-/
namespace DecoderProof.IR

def symbol : Op → String
  | .add => "+" | .sub => "−" | .mul => "·" | .and => "&" | .or => "|" | .xor => "⊕"
  | .sll => "<<" | .srl => ">>" | .sra => ">>±" | .ltu => "<" | .lt => "<±"

def Exp.text : Exp → String
  | .num n => if n < 65536 then toString n else "0x" ++ String.ofList (Nat.toDigits 16 n)
  | .var x => s!"x{x}"
  | .at a => s!"mem[{a.text}]"
  | .op o a b => s!"{part a a.text} {symbol o} {part b b.text}"
where
  /-- Parentheses around an operation inside of another one. -/
  part : Exp → String → String
    | .op .., s => s!"({s})"
    | _, s => s

/-- The statements of a program, each with the spaces before it. -/
def Stmt.lines (indent : String) : Stmt → List String
  | .skip => []
  | .set x e => [s!"{indent}x{x} ← {e.text}"]
  | .store a e => [s!"{indent}mem[{a.text}] ← {e.text}"]
  | .seq p q => p.lines indent ++ q.lines indent
  | .ite c p q => [s!"{indent}if {c.text} {block (p.lines (indent ++ "  "))}" ++
      if (q.lines "").isEmpty then "" else s!" else {block (q.lines (indent ++ "  "))}"]
  | .loop c p => [s!"{indent}while {c.text} {block (p.lines (indent ++ "  "))}"]
  | .check c => [s!"{indent}check {c.text}"]
where
  block (l : List String) : String := if l.isEmpty then "{ }" else "{\n" ++ " ;\n".intercalate l ++ "\n" ++ indent ++ "}"

/-- The text of a program. -/
def Stmt.text (p : Stmt) : String := " ;\n".intercalate (p.lines "")

end DecoderProof.IR
